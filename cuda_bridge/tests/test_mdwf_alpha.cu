// Neff's operator D^(alpha) = D Q through the C interface alone, as a caller outside RutticeQCD
// would use it: Q made on the host (bridge_cuda_neff_q), copied to the device, then
// bridge_cuda_mdwf_dslash_alpha. Checks:
//   - alpha = 1 (d_q NULL) is bridge_cuda_mdwf_dslash, bit for bit;
//   - D Q is bridge_cuda_fifth_gemm by Q followed by bridge_cuda_mdwf_dslash, bit for bit;
//   - the dagger is the adjoint: Re <y, D^(alpha) x> = Re <D^(alpha)^dag y, x> to rounding,
//     for alpha = 1 and 0.6, on random links (any links: H^dag takes U^dag);
//   - two vectors give, vector by vector, what one vector gives, bit for bit;
//   - bridge_cuda_fifth_matrix_dense packs what bridge_cuda_fifth_matrix packs, and _f32 the
//     same entries rounded.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>
#include <cuda_runtime.h>
#include "bridge_cuda.h"

#define CUDA_CHECK(call) \
    do { \
        cudaError_t err = call; \
        if (err != cudaSuccess) { \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            std::exit(EXIT_FAILURE); \
        } \
    } while (0)

namespace {

int failures = 0;

void expect(bool ok, const char* what) {
    std::printf("%s: %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++failures;
}

// A buffer on the device with a copy on the host.
struct Field {
    std::vector<double> host;
    double* d = nullptr;
    explicit Field(size_t n) : host(n, 0.0) { CUDA_CHECK(cudaMalloc(&d, n * sizeof(double))); }
    ~Field() { cudaFree(d); }
    void upload() { CUDA_CHECK(cudaMemcpy(d, host.data(), host.size() * sizeof(double), cudaMemcpyHostToDevice)); }
    const std::vector<double>& download() {
        CUDA_CHECK(cudaMemcpy(host.data(), d, host.size() * sizeof(double), cudaMemcpyDeviceToHost));
        return host;
    }
};

// The sum of the products of the reals: Re <a, b> whatever the layout of the complex numbers.
double real_dot(const std::vector<double>& a, const std::vector<double>& b, size_t first, size_t n) {
    double sum = 0.0;
    for (size_t i = first; i < first + n; ++i) sum += a[i] * b[i];
    return sum;
}

}  // namespace

int main() {
    const int dims[4] = {4, 4, 4, 8};
    const int Ls = 6, vectors = 2;
    const int vol = dims[0] * dims[1] * dims[2] * dims[3];  // 512, a multiple of 32: no padding
    const size_t vector_reals = static_cast<size_t>(vol) * Ls * 24;
    const size_t field_reals = vectors * vector_reals;
    const size_t gauge_reals = static_cast<size_t>(vol) * 72;

    BridgeCudaGeometry geom;
    for (int mu = 0; mu < BRIDGE_CUDA_NDIM; ++mu) {
        geom.dims[mu] = dims[mu];
        geom.bc[mu] = 1;
    }
    geom.bc[3] = -1;
    geom.Ls = Ls;
    geom.vol = vol;
    geom.link_rows = 3;
    BridgeCudaMdwfParams params;
    params.M5 = 1.8;
    params.mass = 0.05;
    params.b5 = 1.5;
    params.c5 = 0.5;

    std::mt19937_64 random(2026);
    std::uniform_real_distribution<double> uniform(-1.0, 1.0);
    Field gauge(gauge_reals), x(field_reals), y(field_reals);
    for (auto& v : gauge.host) v = uniform(random);
    for (auto& v : x.host) v = uniform(random);
    for (auto& v : y.host) v = uniform(random);
    gauge.upload();
    x.upload();
    y.upload();

    Field out(field_reals), other(field_reals), scratch(2 * field_reals);
    const int q_reals = bridge_cuda_fifth_matrix_reals(Ls);
    std::vector<double> h_q(q_reals);
    double* d_q = nullptr;
    CUDA_CHECK(cudaMalloc(&d_q, q_reals * sizeof(double)));
    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));
    auto apply = [&](double* d_out, const double* d_in, const double* q, int dagger, int n) {
        bridge_cuda_mdwf_dslash_alpha_f64(d_out, d_in, gauge.d, &geom, &params, q, scratch.d, dagger, n, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CUDA_CHECK(cudaGetLastError());
    };

    // alpha = 1 is the plain operator.
    apply(out.d, x.d, nullptr, 0, vectors);
    bridge_cuda_mdwf_dslash_f64(other.d, x.d, gauge.d, &geom, &params, vectors, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    expect(out.download() == other.download(), "alpha = 1 is bridge_cuda_mdwf_dslash");

    // D Q is Q, then D.
    bridge_cuda_neff_q_f64(h_q.data(), Ls, 0.6);
    CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), q_reals * sizeof(double), cudaMemcpyHostToDevice));
    apply(out.d, x.d, d_q, 0, vectors);
    bridge_cuda_fifth_gemm_f64(scratch.d + field_reals, x.d, nullptr, d_q, vectors * vol, Ls, stream);
    bridge_cuda_mdwf_dslash_f64(other.d, scratch.d + field_reals, gauge.d, &geom, &params, vectors, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    expect(out.download() == other.download(), "alpha = 0.6 is fifth_gemm by Q, then mdwf_dslash");

    // The dagger is the adjoint, vector by vector.
    for (double alpha : {1.0, 0.6}) {
        bridge_cuda_neff_q_f64(h_q.data(), Ls, alpha);
        CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), q_reals * sizeof(double), cudaMemcpyHostToDevice));
        const double* q = (alpha == 1.0) ? nullptr : d_q;
        apply(out.d, x.d, q, 0, vectors);
        apply(other.d, y.d, q, 1, vectors);
        double worst = 0.0;
        for (int v = 0; v < vectors; ++v) {
            const double left = real_dot(y.host, out.download(), v * vector_reals, vector_reals);
            const double right = real_dot(other.download(), x.host, v * vector_reals, vector_reals);
            worst = std::fmax(worst, std::fabs(left - right) / std::fabs(left));
        }
        char what[128];
        std::snprintf(what, sizeof what, "alpha = %.1f: Re <y, D x> = Re <D^dag y, x>, relative difference %.1e",
                      alpha, worst);
        expect(worst < 1e-12, what);
    }

    // Two vectors at once are each vector alone.
    for (int dagger : {0, 1}) {
        apply(out.d, x.d, d_q, dagger, vectors);
        out.download();
        apply(other.d, x.d + vector_reals, d_q, dagger, 1);
        other.download();
        bool same = true;
        for (size_t i = 0; i < vector_reals; ++i) same = same && out.host[vector_reals + i] == other.host[i];
        expect(same, dagger ? "two vectors of the dagger are each alone" : "two vectors of D Q are each alone");
    }

    // The dense form packs the same matrix.
    std::vector<double> plus(Ls * Ls), minus(Ls * Ls), dense(4 * Ls * Ls);
    for (auto& v : plus) v = uniform(random);
    for (auto& v : minus) v = uniform(random);
    for (int r = 0; r < 2 * Ls; ++r)
        for (int c = 0; c < 2 * Ls; ++c) {
            const double p = plus[(r / 2) * Ls + c / 2], m = minus[(r / 2) * Ls + c / 2];
            dense[r + 2 * Ls * c] = 0.5 * ((r % 2 == c % 2) ? p + m : p - m);
        }
    std::vector<double> packed(q_reals), packed_dense(q_reals);
    bridge_cuda_fifth_matrix_f64(packed.data(), plus.data(), minus.data(), Ls);
    bridge_cuda_fifth_matrix_dense_f64(packed_dense.data(), dense.data(), Ls);
    expect(packed == packed_dense, "fifth_matrix_dense packs what fifth_matrix packs");

    // In single precision the same entries, rounded once.
    std::vector<float> packed_f32(q_reals);
    bridge_cuda_fifth_matrix_f32(packed_f32.data(), plus.data(), minus.data(), Ls);
    bool rounded = true;
    for (int i = 0; i < q_reals; ++i) rounded = rounded && packed_f32[i] == static_cast<float>(packed[i]);
    expect(rounded, "fifth_matrix_f32 is fifth_matrix_f64 rounded");

    CUDA_CHECK(cudaStreamDestroy(stream));
    CUDA_CHECK(cudaFree(d_q));
    std::printf("%s\n", failures == 0 ? "all checks passed" : "some checks FAILED");
    return failures == 0 ? 0 : 1;
}
