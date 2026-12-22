// bridge_cuda_gauge_from_bridge against Bridge++: the file of tests/bridge_gauge_dump.cpp holds
// the links as Bridge++ stores them on the device, in its lexical and its even-odd layout, and
// what its AFopr_Wilson (D) and AFopr_Domainwall_5din_eo (Deo, Doe) make of random spinors. The
// links converted here must give the same through bridge_cuda_hop, with 3 and with 2 rows. The
// spinors of the two programs have the same layout.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <tuple>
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

constexpr int Ls = 8;
constexpr int vol = 4 * 4 * 4 * 8;

std::vector<double> read(FILE* file, size_t reals) {
    std::vector<double> values(reals);
    if (std::fread(values.data(), sizeof(double), reals, file) != reals) {
        std::fprintf(stderr, "the file is too short\n");
        std::exit(EXIT_FAILURE);
    }
    return values;
}

template <typename Float>
Float* upload(const std::vector<double>& values) {
    const std::vector<Float> host(values.begin(), values.end());
    Float* d_values = nullptr;
    CUDA_CHECK(cudaMalloc(&d_values, host.size() * sizeof(Float)));
    CUDA_CHECK(cudaMemcpy(d_values, host.data(), host.size() * sizeof(Float), cudaMemcpyHostToDevice));
    return d_values;
}

void convert(double* d_links, const double* d_bridge, const BridgeCudaGaugeLinkDims* dims, int layout, int rows) {
    bridge_cuda_gauge_from_bridge_f64(d_links, d_bridge, dims, layout, 0, rows, nullptr);
}
void convert(float* d_links, const float* d_bridge, const BridgeCudaGaugeLinkDims* dims, int layout, int rows) {
    bridge_cuda_gauge_from_bridge_f32(d_links, d_bridge, dims, layout, 0, rows, nullptr);
}

void hop(double* d_out, const double* d_in, const double* d_links, const double* d_from,
         const BridgeCudaGeometry* geom, double kappa, double b, double c, int out_even_odd) {
    bridge_cuda_hop_f64(d_out, d_in, d_links, d_from, nullptr, geom, kappa, 0.1, b, c, 0, out_even_odd, 1, nullptr);
}
void hop(float* d_out, const float* d_in, const float* d_links, const float* d_from,
         const BridgeCudaGeometry* geom, double kappa, double b, double c, int out_even_odd) {
    bridge_cuda_hop_f32(d_out, d_in, d_links, d_from, nullptr, geom, kappa, 0.1, b, c, 0, out_even_odd, 1, nullptr);
}

// One operator applied by Bridge++: the parity of its output (-1: Wilson D on all sites).
struct Applied {
    const char* name;
    int out_even_odd;
    std::vector<double> in, out;
};

// Whether the operators on the links converted from `bridge` give Bridge++'s results to `tolerance`.
template <typename Float>
bool agrees(const std::vector<double>& bridge, int layout, const std::vector<Applied>& operators, double tolerance) {
    bool all = true;
    const BridgeCudaGaugeLinkDims dims = {{4, 4, 4, 8}, {0, 0, 0, 0}};
    Float* d_bridge = upload<Float>(bridge);

    for (const int rows : {3, 2}) {
        Float* d_links = nullptr;
        CUDA_CHECK(cudaMalloc(&d_links, static_cast<size_t>(vol) * 24 * rows * sizeof(Float)));
        convert(d_links, d_bridge, &dims, layout, rows);

        for (const Applied& a : operators) {
            const bool wilson = a.out_even_odd < 0;
            const BridgeCudaGeometry geom = {{4, 4, 4, 8}, wilson ? 1 : Ls, {1, 1, 1, -1}, vol, rows};
            Float* d_in = upload<Float>(a.in);
            Float* d_out = upload<Float>(a.out);
            if (wilson) hop(d_out, d_in, d_links, d_in, &geom, -0.12, 1.0, 0.0, -1);
            else hop(d_out, d_in, d_links, nullptr, &geom, 0.5, 1.5, 0.5, a.out_even_odd);

            std::vector<Float> out(a.out.size());
            CUDA_CHECK(cudaMemcpy(out.data(), d_out, out.size() * sizeof(Float), cudaMemcpyDeviceToHost));
            double difference = 0, size = 0;
            for (size_t i = 0; i < out.size(); ++i) {
                difference += (out[i] - a.out[i]) * (out[i] - a.out[i]);
                size += a.out[i] * a.out[i];
            }
            const double relative = std::sqrt(difference / size);
            const bool ok = size > 0 && relative < tolerance;
            std::printf("%s: %s, %s, %d rows, %s: |difference|/|out| = %.1e\n", ok ? "ok  " : "FAIL",
                        sizeof(Float) == 8 ? "double" : "single",
                        layout == BRIDGE_CUDA_BRIDGE_LEXICAL ? "lexical" : "even-odd", rows, a.name, relative);
            all = all && ok;
            CUDA_CHECK(cudaFree(d_in));
            CUDA_CHECK(cudaFree(d_out));
        }
        CUDA_CHECK(cudaFree(d_links));
    }
    CUDA_CHECK(cudaFree(d_bridge));
    return all;
}

}  // namespace

int main(int argc, char** argv) {
    FILE* file = argc == 2 ? std::fopen(argv[1], "rb") : nullptr;
    if (!file) {
        std::fprintf(stderr, "usage: %s <file of bridge_gauge_dump>\n", argv[0]);
        return EXIT_FAILURE;
    }
    const auto lexical = read(file, 72 * vol);
    const auto even_odd = read(file, 72 * vol);
    std::vector<Applied> operators;
    for (const auto& [name, parity, reals] : {std::tuple{"Wilson D", -1, 24 * vol},
                                              std::tuple{"domain-wall Deo", 0, 24 * Ls * vol / 2},
                                              std::tuple{"domain-wall Doe", 1, 24 * Ls * vol / 2}}) {
        auto in = read(file, reals);
        auto out = read(file, reals);
        operators.push_back({name, parity, std::move(in), std::move(out)});
    }
    std::fclose(file);

    bool ok = true;
    ok &= agrees<double>(lexical, BRIDGE_CUDA_BRIDGE_LEXICAL, operators, 1e-14);
    ok &= agrees<double>(even_odd, BRIDGE_CUDA_BRIDGE_EVEN_ODD, operators, 1e-14);
    ok &= agrees<float>(lexical, BRIDGE_CUDA_BRIDGE_LEXICAL, operators, 1e-6);
    ok &= agrees<float>(even_odd, BRIDGE_CUDA_BRIDGE_EVEN_ODD, operators, 1e-6);
    std::printf("%s\n", ok ? "all checks passed" : "some checks FAILED");
    return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
