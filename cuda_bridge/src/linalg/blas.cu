#include "bridge_cuda.h"
#include "linalg/blas.cuh"
#include "linalg/cast.cuh"
#include "base/gamma.cuh"
#include "base/alloc.cuh"
#include <algorithm>
#include <cstdio>

namespace {
    constexpr int BLOCK_SIZE = 256;

    // Device memory for the sums of the CUDA blocks of a reduction and for its results, and
    // page-locked host memory the results are copied to, kept between calls and grown as
    // needed: one set for each thread and device, so that threads may reduce at the same time
    // and a thread may change its device.
    struct Reduction {
        double* sums = nullptr;
        size_t sums_held = 0;
        double* results = nullptr;
        double* host = nullptr;
        size_t results_held = 0;
    };
    thread_local Reduction reductions[bridge_cuda::MaxDevices];

    // Room for `sums` and `results` doubles in *held, the set of the current device; a cudaError_t.
    int reserve(size_t sums, size_t results, Reduction** held) {
        const int device = bridge_cuda::current_device();
        if (device < 0 || device >= bridge_cuda::MaxDevices) return cudaErrorInvalidDevice;
        Reduction& r = reductions[device];
        *held = &r;
        if (sums > r.sums_held) {
            if (r.sums != nullptr) cudaFree(r.sums);
            r.sums = nullptr;
            r.sums_held = 0;
            const cudaError_t e = bridge_cuda::malloc_or_trim(&r.sums, sums * sizeof(double));
            if (e != cudaSuccess) {
                r.sums = nullptr;
                return e;
            }
            r.sums_held = sums;
        }
        if (results > r.results_held) {
            if (r.results != nullptr) cudaFree(r.results);
            if (r.host != nullptr) cudaFreeHost(r.host);
            r.results = r.host = nullptr;
            r.results_held = 0;
            cudaError_t e = bridge_cuda::malloc_or_trim(&r.results, results * sizeof(double));
            if (e == cudaSuccess) e = cudaMallocHost(&r.host, results * sizeof(double));
            if (e != cudaSuccess) {
                if (r.results != nullptr) cudaFree(r.results);
                r.results = r.host = nullptr;
                return e;
            }
            r.results_held = results;
        }
        return cudaSuccess;
    }

    // Coefficients `first` .. `first + count` of the complex numbers a (re, im).
    template <typename Float>
    bridge_cuda::BlasCoefficients<Float> coefficients(const double* a, int first, int count) {
        bridge_cuda::BlasCoefficients<Float> c{};
        for (int k = 0; k < count; ++k) {
            c.re[k] = static_cast<Float>(a[2 * (first + k)]);
            c.im[k] = static_cast<Float>(a[2 * (first + k) + 1]);
        }
        return c;
    }

    // A reduction of NQ quantities of each of `vectors` vectors of `pairs` complex numbers:
    // make(first, count) is the operation on the vectors first .. first + count (at most
    // BlasVectors, for the coefficients of a launch). On success `*results` is host memory
    // with quantity q of vector v at q * vectors + v, until the next reduction of the thread.
    template <int NQ, typename Make>
    int reduce(int pairs, int vectors, cudaStream_t stream, Make make, const double** results) {
        const int per = bridge_cuda::grid_size_for(pairs, BLOCK_SIZE);
        const size_t count_all = static_cast<size_t>(NQ) * vectors;
        Reduction* reduction = nullptr;
        if (pairs <= 0 || vectors <= 0) {
            // Every sum is zero; no kernel is launched (a grid of no blocks is an error).
            int e = reserve(count_all + 1, count_all + 1, &reduction);
            if (e != cudaSuccess) return e;
            std::fill(reduction->host, reduction->host + count_all, 0.0);
            *results = reduction->host;
            return cudaSuccess;
        }
        int e = reserve(count_all * per, count_all, &reduction);
        if (e != cudaSuccess) return e;
        for (int first = 0; first < vectors; first += bridge_cuda::BlasVectors) {
            const int count = std::min(bridge_cuda::BlasVectors, vectors - first);
            bridge_cuda::blas_reduce_kernel<NQ><<<count * per, BLOCK_SIZE, 0, stream>>>(
                make(first, count), reduction->sums, pairs, count, first, vectors);
        }
        bridge_cuda::blas_finish_kernel<<<static_cast<int>(count_all), BLOCK_SIZE, 0, stream>>>(
            reduction->results, reduction->sums, per);
        e = cudaGetLastError();
        if (e != cudaSuccess) return e;
        e = cudaMemcpyAsync(reduction->host, reduction->results, count_all * sizeof(double),
                            cudaMemcpyDeviceToHost, stream);
        if (e != cudaSuccess) return e;
        e = cudaStreamSynchronize(stream);
        if (e != cudaSuccess) return e;
        *results = reduction->host;
        return cudaSuccess;
    }

    // An operation without a result on `vectors` vectors, BlasVectors at a time.
    template <typename Make>
    void map(int pairs, int vectors, cudaStream_t stream, Make make) {
        if (pairs <= 0) return;
        for (int first = 0; first < vectors; first += bridge_cuda::BlasVectors) {
            const int count = std::min(bridge_cuda::BlasVectors, vectors - first);
            bridge_cuda::blas_map_kernel<<<bridge_cuda::grid_size_for(static_cast<size_t>(pairs) * count, BLOCK_SIZE), BLOCK_SIZE, 0, stream>>>(
                make(first, count), pairs, count);
        }
    }

    template <typename Float>
    int norm2(double* h_out, const Float* d_x, int n, int vectors, cudaStream_t stream) {
        const double* r = nullptr;
        const int e = reduce<1>(n / 2, vectors, stream, [=](int first, int) {
            return bridge_cuda::BlasNorm<Float>{d_x + static_cast<size_t>(first) * n};
        }, &r);
        if (e != cudaSuccess) return e;
        std::copy(r, r + vectors, h_out);
        return cudaSuccess;
    }

    template <typename Float>
    int dotc(double* h_re, double* h_im, const Float* d_x, const Float* d_y, int n, int vectors, cudaStream_t stream) {
        const double* r = nullptr;
        const int e = reduce<2>(n / 2, vectors, stream, [=](int first, int) {
            const size_t at = static_cast<size_t>(first) * n;
            return bridge_cuda::BlasDot<Float>{d_x + at, d_y + at};
        }, &r);
        if (e != cudaSuccess) return e;
        std::copy(r, r + vectors, h_re);
        std::copy(r + vectors, r + 2 * vectors, h_im);
        return cudaSuccess;
    }

    template <typename Float>
    int axpy_norm2(Float* d_y, const Float* d_x, const double* h_a, double* h_norm, int n, int vectors, cudaStream_t stream) {
        const double* r = nullptr;
        const int e = reduce<1>(n / 2, vectors, stream, [=](int first, int count) {
            const size_t at = static_cast<size_t>(first) * n;
            return bridge_cuda::BlasAxpyNorm<Float>{d_y + at, d_x + at, coefficients<Float>(h_a, first, count)};
        }, &r);
        if (e != cudaSuccess) return e;
        std::copy(r, r + vectors, h_norm);
        return cudaSuccess;
    }

    // Coefficients `first` .. `first + count` of the reals c, as complex numbers.
    template <typename Float>
    bridge_cuda::BlasCoefficients<Float> real_coefficients(const double* c, int first, int count) {
        bridge_cuda::BlasCoefficients<Float> r{};
        for (int k = 0; k < count; ++k) r.re[k] = static_cast<Float>(c[first + k]);
        return r;
    }

    template <typename Float>
    int scale_axpy2_norm2(Float* d_s, const double* h_c, const double* h_a, const Float* d_x, const double* h_b,
                          const Float* d_y, double* h_norm, int n, int vectors, cudaStream_t stream) {
        const double* r = nullptr;
        const int e = reduce<1>(n / 2, vectors, stream, [=](int first, int count) {
            const size_t at = static_cast<size_t>(first) * n;
            return bridge_cuda::BlasScaleAxpy2Norm<Float>{d_s + at, d_x + at, d_y + at,
                                                          real_coefficients<Float>(h_c, first, count),
                                                          coefficients<Float>(h_a, first, count),
                                                          coefficients<Float>(h_b, first, count)};
        }, &r);
        if (e != cudaSuccess) return e;
        std::copy(r, r + vectors, h_norm);
        return cudaSuccess;
    }

    // <x_i|y_j> into re[i ny + j], im[i ny + j]: blas_gram_kernel, then the sums of its CUDA
    // blocks added on the device; one wait for the stream.
    template <typename Float>
    int gram(double* h_re, double* h_im, const Float* d_x, const Float* d_y, int n, int nx, int ny, cudaStream_t stream) {
        constexpr int T = bridge_cuda::GramTile, NQ = 2 * T * T;
        if (nx <= 0 || ny <= 0) return cudaSuccess;
        if (n / 2 <= 0) {
            // Every product is zero; no kernel is launched.
            std::fill(h_re, h_re + static_cast<size_t>(nx) * ny, 0.0);
            std::fill(h_im, h_im + static_cast<size_t>(nx) * ny, 0.0);
            return cudaSuccess;
        }
        const int pairs = n / 2, tiles_y = (ny + T - 1) / T;
        const int tiles = ((nx + T - 1) / T) * tiles_y;

        // Enough CUDA blocks over all the tiles to fill the device, at least one for each.
        const int per = std::max(1, std::min(bridge_cuda::grid_size_for(pairs, BLOCK_SIZE), 2048 / tiles));
        const size_t count_all = static_cast<size_t>(tiles) * NQ;
        Reduction* reduction = nullptr;
        int e = reserve(count_all * per, count_all, &reduction);
        if (e != cudaSuccess) return e;
        bridge_cuda::blas_gram_kernel<Float><<<dim3(per, tiles), BLOCK_SIZE, 0, stream>>>(
            reduction->sums, d_x, d_y, pairs, nx, ny);
        bridge_cuda::blas_finish_kernel<<<static_cast<int>(count_all), BLOCK_SIZE, 0, stream>>>(
            reduction->results, reduction->sums, per);
        e = cudaGetLastError();
        if (e != cudaSuccess) return e;
        e = cudaMemcpyAsync(reduction->host, reduction->results, count_all * sizeof(double),
                            cudaMemcpyDeviceToHost, stream);
        if (e != cudaSuccess) return e;
        e = cudaStreamSynchronize(stream);
        if (e != cudaSuccess) return e;
        for (int tile = 0; tile < tiles; ++tile) {
            const int i0 = (tile / tiles_y) * T, j0 = (tile % tiles_y) * T;
            for (int a = 0; a < T && i0 + a < nx; ++a) {
                for (int c = 0; c < T && j0 + c < ny; ++c) {
                    const size_t q = static_cast<size_t>(tile) * NQ + 2 * (a * T + c);
                    const size_t at = static_cast<size_t>(i0 + a) * ny + j0 + c;
                    h_re[at] = reduction->host[q];
                    h_im[at] = reduction->host[q + 1];
                }
            }
        }
        return cudaSuccess;
    }

    template <typename Float>
    int xpay_norm2_dot(Float* d_s, const Float* d_x, const double* h_a, const Float* d_y, const Float* d_z,
                       double* h_norm, double* h_re, double* h_im, int n, int vectors, cudaStream_t stream) {
        const double* r = nullptr;
        const int e = reduce<3>(n / 2, vectors, stream, [=](int first, int count) {
            const size_t at = static_cast<size_t>(first) * n;
            return bridge_cuda::BlasXpayNormDot<Float>{d_s + at, d_x + at, d_y + at, d_z + at,
                                                       coefficients<Float>(h_a, first, count)};
        }, &r);
        if (e != cudaSuccess) return e;
        std::copy(r, r + vectors, h_norm);
        std::copy(r + vectors, r + 2 * vectors, h_re);
        std::copy(r + 2 * vectors, r + 3 * vectors, h_im);
        return cudaSuccess;
    }

    template <typename Float>
    int dot_norms(const Float* d_s, const Float* d_x, double* h_re, double* h_im, double* h_norm_s, double* h_norm_x,
                  int n, int vectors, cudaStream_t stream) {
        const double* r = nullptr;
        const int e = reduce<4>(n / 2, vectors, stream, [=](int first, int) {
            const size_t at = static_cast<size_t>(first) * n;
            return bridge_cuda::BlasDotNorms<Float>{d_s + at, d_x + at};
        }, &r);
        if (e != cudaSuccess) return e;
        std::copy(r, r + vectors, h_re);
        std::copy(r + vectors, r + 2 * vectors, h_im);
        std::copy(r + 2 * vectors, r + 3 * vectors, h_norm_s);
        std::copy(r + 3 * vectors, r + 4 * vectors, h_norm_x);
        return cudaSuccess;
    }

    template <typename Float>
    void xpay(Float* d_s, const Float* d_x, const double* h_a, const Float* d_y, int n, int vectors, cudaStream_t stream) {
        map(n / 2, vectors, stream, [=](int first, int count) {
            const size_t at = static_cast<size_t>(first) * n;
            return bridge_cuda::BlasXpay<Float>{d_s + at, d_x + at, d_y + at, coefficients<Float>(h_a, first, count)};
        });
    }

    template <typename Float>
    void axpy2(Float* d_s, const double* h_a, const Float* d_x, const double* h_b, const Float* d_y, int n, int vectors, cudaStream_t stream) {
        map(n / 2, vectors, stream, [=](int first, int count) {
            const size_t at = static_cast<size_t>(first) * n;
            return bridge_cuda::BlasAxpy2<Float>{d_s + at, d_x + at, d_y + at, coefficients<Float>(h_a, first, count),
                                                 coefficients<Float>(h_b, first, count)};
        });
    }

    template <typename Float>
    void axpy_aypx(Float* d_s, const double* h_a, const Float* d_x, const double* h_b, const Float* d_y, int n, int vectors, cudaStream_t stream) {
        map(n / 2, vectors, stream, [=](int first, int count) {
            const size_t at = static_cast<size_t>(first) * n;
            return bridge_cuda::BlasAxpyAypx<Float>{d_s + at, d_x + at, d_y + at, coefficients<Float>(h_a, first, count),
                                                    coefficients<Float>(h_b, first, count)};
        });
    }

    // The coefficient `value` (real) for `count` vectors.
    template <typename Float>
    bridge_cuda::BlasCoefficients<Float> constant(double value, int count) {
        bridge_cuda::BlasCoefficients<Float> c{};
        for (int k = 0; k < count; ++k) c.re[k] = static_cast<Float>(value);
        return c;
    }

    template <typename Float>
    void chebyshev_step(Float* d_out, Float* d_d, Float* d_r, const Float* d_ad, const double* h_c, const double* h_a,
                        int n, int vectors, cudaStream_t stream) {
        map(n / 2, vectors, stream, [=](int first, int count) {
            const size_t at = static_cast<size_t>(first) * n;
            return bridge_cuda::BlasChebyshevStep<Float>{d_out + at, d_d + at, d_r + at, d_ad + at,
                                                         constant<Float>(1.0, count), constant<Float>(-1.0, count),
                                                         real_coefficients<Float>(h_c, first, count),
                                                         coefficients<Float>(h_a, first, count)};
        });
    }
}

extern "C" {

int bridge_cuda_blas_norm2_f32(double* h_out, const float* d_x, int n, int vectors, cudaStream_t stream) {
    return norm2(h_out, d_x, n, vectors, stream);
}
int bridge_cuda_blas_norm2_f64(double* h_out, const double* d_x, int n, int vectors, cudaStream_t stream) {
    return norm2(h_out, d_x, n, vectors, stream);
}

int bridge_cuda_blas_dotc_f32(double* h_re, double* h_im, const float* d_x, const float* d_y, int n, int vectors, cudaStream_t stream) {
    return dotc(h_re, h_im, d_x, d_y, n, vectors, stream);
}
int bridge_cuda_blas_dotc_f64(double* h_re, double* h_im, const double* d_x, const double* d_y, int n, int vectors, cudaStream_t stream) {
    return dotc(h_re, h_im, d_x, d_y, n, vectors, stream);
}

int bridge_cuda_blas_axpy_norm2_f32(float* d_y, const float* d_x, const double* h_a, double* h_norm, int n, int vectors, cudaStream_t stream) {
    return axpy_norm2(d_y, d_x, h_a, h_norm, n, vectors, stream);
}
int bridge_cuda_blas_axpy_norm2_f64(double* d_y, const double* d_x, const double* h_a, double* h_norm, int n, int vectors, cudaStream_t stream) {
    return axpy_norm2(d_y, d_x, h_a, h_norm, n, vectors, stream);
}

int bridge_cuda_blas_xpay_norm2_dot_f32(float* d_s, const float* d_x, const double* h_a, const float* d_y, const float* d_z, double* h_norm, double* h_re, double* h_im, int n, int vectors, cudaStream_t stream) {
    return xpay_norm2_dot(d_s, d_x, h_a, d_y, d_z, h_norm, h_re, h_im, n, vectors, stream);
}
int bridge_cuda_blas_xpay_norm2_dot_f64(double* d_s, const double* d_x, const double* h_a, const double* d_y, const double* d_z, double* h_norm, double* h_re, double* h_im, int n, int vectors, cudaStream_t stream) {
    return xpay_norm2_dot(d_s, d_x, h_a, d_y, d_z, h_norm, h_re, h_im, n, vectors, stream);
}

int bridge_cuda_blas_dot_norms_f32(const float* d_s, const float* d_x, double* h_re, double* h_im, double* h_norm_s, double* h_norm_x, int n, int vectors, cudaStream_t stream) {
    return dot_norms(d_s, d_x, h_re, h_im, h_norm_s, h_norm_x, n, vectors, stream);
}
int bridge_cuda_blas_dot_norms_f64(const double* d_s, const double* d_x, double* h_re, double* h_im, double* h_norm_s, double* h_norm_x, int n, int vectors, cudaStream_t stream) {
    return dot_norms(d_s, d_x, h_re, h_im, h_norm_s, h_norm_x, n, vectors, stream);
}

int bridge_cuda_blas_gram_f32(double* h_re, double* h_im, const float* d_x, const float* d_y, int n, int nx, int ny, cudaStream_t stream) {
    return gram(h_re, h_im, d_x, d_y, n, nx, ny, stream);
}
int bridge_cuda_blas_gram_f64(double* h_re, double* h_im, const double* d_x, const double* d_y, int n, int nx, int ny, cudaStream_t stream) {
    return gram(h_re, h_im, d_x, d_y, n, nx, ny, stream);
}

int bridge_cuda_blas_scale_axpy2_norm2_f32(float* d_s, const double* h_c, const double* h_a, const float* d_x, const double* h_b, const float* d_y, double* h_norm, int n, int vectors, cudaStream_t stream) {
    return scale_axpy2_norm2(d_s, h_c, h_a, d_x, h_b, d_y, h_norm, n, vectors, stream);
}
int bridge_cuda_blas_scale_axpy2_norm2_f64(double* d_s, const double* h_c, const double* h_a, const double* d_x, const double* h_b, const double* d_y, double* h_norm, int n, int vectors, cudaStream_t stream) {
    return scale_axpy2_norm2(d_s, h_c, h_a, d_x, h_b, d_y, h_norm, n, vectors, stream);
}

void bridge_cuda_blas_xpay_f32(float* d_s, const float* d_x, const double* h_a, const float* d_y, int n, int vectors, cudaStream_t stream) {
    xpay(d_s, d_x, h_a, d_y, n, vectors, stream);
}
void bridge_cuda_blas_xpay_f64(double* d_s, const double* d_x, const double* h_a, const double* d_y, int n, int vectors, cudaStream_t stream) {
    xpay(d_s, d_x, h_a, d_y, n, vectors, stream);
}

void bridge_cuda_blas_axpy2_f32(float* d_s, const double* h_a, const float* d_x, const double* h_b, const float* d_y, int n, int vectors, cudaStream_t stream) {
    axpy2(d_s, h_a, d_x, h_b, d_y, n, vectors, stream);
}
void bridge_cuda_blas_axpy2_f64(double* d_s, const double* h_a, const double* d_x, const double* h_b, const double* d_y, int n, int vectors, cudaStream_t stream) {
    axpy2(d_s, h_a, d_x, h_b, d_y, n, vectors, stream);
}

void bridge_cuda_blas_axpy_aypx_f32(float* d_s, const double* h_a, const float* d_x, const double* h_b, const float* d_y, int n, int vectors, cudaStream_t stream) {
    axpy_aypx(d_s, h_a, d_x, h_b, d_y, n, vectors, stream);
}
void bridge_cuda_blas_axpy_aypx_f64(double* d_s, const double* h_a, const double* d_x, const double* h_b, const double* d_y, int n, int vectors, cudaStream_t stream) {
    axpy_aypx(d_s, h_a, d_x, h_b, d_y, n, vectors, stream);
}

void bridge_cuda_blas_chebyshev_step_f32(float* d_out, float* d_d, float* d_r, const float* d_ad, const double* h_c, const double* h_a, int n, int vectors, cudaStream_t stream) {
    chebyshev_step(d_out, d_d, d_r, d_ad, h_c, h_a, n, vectors, stream);
}
void bridge_cuda_blas_chebyshev_step_f64(double* d_out, double* d_d, double* d_r, const double* d_ad, const double* h_c, const double* h_a, int n, int vectors, cudaStream_t stream) {
    chebyshev_step(d_out, d_d, d_r, d_ad, h_c, h_a, n, vectors, stream);
}

void bridge_cuda_blas_scal_f32(float* d_x, const double* h_a, int n, int vectors, cudaStream_t stream) {
    for (int v = 0; v < vectors; v += bridge_cuda::BlasVectors) {
        const int count = std::min(bridge_cuda::BlasVectors, vectors - v);
        bridge_cuda::BlasCoefficients<float> c{};
        for (int k = 0; k < count; ++k) c.re[k] = static_cast<float>(h_a[v + k]);
        bridge_cuda::blas_scal_kernel<float><<<bridge_cuda::grid_size_for(static_cast<size_t>(n) * count, BLOCK_SIZE), BLOCK_SIZE, 0, stream>>>(
            d_x + static_cast<size_t>(v) * n, c, n, count);
    }
}

void bridge_cuda_blas_caxpy_f32(float* d_y, const float* d_x, const double* h_a, int n, int vectors, cudaStream_t stream) {
    for (int v = 0; v < vectors; v += bridge_cuda::BlasVectors) {
        const int count = std::min(bridge_cuda::BlasVectors, vectors - v);
        bridge_cuda::BlasCoefficients<float> c{};
        for (int k = 0; k < count; ++k) {
            c.re[k] = static_cast<float>(h_a[2 * (v + k)]);
            c.im[k] = static_cast<float>(h_a[2 * (v + k) + 1]);
        }
        bridge_cuda::blas_caxpy_kernel<float><<<bridge_cuda::grid_size_for(static_cast<size_t>(n / 2) * count, BLOCK_SIZE), BLOCK_SIZE, 0, stream>>>(
            d_y + static_cast<size_t>(v) * n, d_x + static_cast<size_t>(v) * n, c, n / 2, count);
    }
}

void bridge_cuda_blas_caypx_f32(float* d_y, const float* d_x, const double* h_a, int n, int vectors, cudaStream_t stream) {
    for (int v = 0; v < vectors; v += bridge_cuda::BlasVectors) {
        const int count = std::min(bridge_cuda::BlasVectors, vectors - v);
        bridge_cuda::BlasCoefficients<float> c{};
        for (int k = 0; k < count; ++k) {
            c.re[k] = static_cast<float>(h_a[2 * (v + k)]);
            c.im[k] = static_cast<float>(h_a[2 * (v + k) + 1]);
        }
        bridge_cuda::blas_caypx_kernel<float><<<bridge_cuda::grid_size_for(static_cast<size_t>(n / 2) * count, BLOCK_SIZE), BLOCK_SIZE, 0, stream>>>(
            d_y + static_cast<size_t>(v) * n, d_x + static_cast<size_t>(v) * n, c, n / 2, count);
    }
}

void bridge_cuda_blas_scal_f64(double* d_x, const double* h_a, int n, int vectors, cudaStream_t stream) {
    for (int v = 0; v < vectors; v += bridge_cuda::BlasVectors) {
        const int count = std::min(bridge_cuda::BlasVectors, vectors - v);
        bridge_cuda::BlasCoefficients<double> c{};
        for (int k = 0; k < count; ++k) c.re[k] = static_cast<double>(h_a[v + k]);
        bridge_cuda::blas_scal_kernel<double><<<bridge_cuda::grid_size_for(static_cast<size_t>(n) * count, BLOCK_SIZE), BLOCK_SIZE, 0, stream>>>(
            d_x + static_cast<size_t>(v) * n, c, n, count);
    }
}

void bridge_cuda_blas_caxpy_f64(double* d_y, const double* d_x, const double* h_a, int n, int vectors, cudaStream_t stream) {
    for (int v = 0; v < vectors; v += bridge_cuda::BlasVectors) {
        const int count = std::min(bridge_cuda::BlasVectors, vectors - v);
        bridge_cuda::BlasCoefficients<double> c{};
        for (int k = 0; k < count; ++k) {
            c.re[k] = static_cast<double>(h_a[2 * (v + k)]);
            c.im[k] = static_cast<double>(h_a[2 * (v + k) + 1]);
        }
        bridge_cuda::blas_caxpy_kernel<double><<<bridge_cuda::grid_size_for(static_cast<size_t>(n / 2) * count, BLOCK_SIZE), BLOCK_SIZE, 0, stream>>>(
            d_y + static_cast<size_t>(v) * n, d_x + static_cast<size_t>(v) * n, c, n / 2, count);
    }
}

void bridge_cuda_blas_caypx_f64(double* d_y, const double* d_x, const double* h_a, int n, int vectors, cudaStream_t stream) {
    for (int v = 0; v < vectors; v += bridge_cuda::BlasVectors) {
        const int count = std::min(bridge_cuda::BlasVectors, vectors - v);
        bridge_cuda::BlasCoefficients<double> c{};
        for (int k = 0; k < count; ++k) {
            c.re[k] = static_cast<double>(h_a[2 * (v + k)]);
            c.im[k] = static_cast<double>(h_a[2 * (v + k) + 1]);
        }
        bridge_cuda::blas_caypx_kernel<double><<<bridge_cuda::grid_size_for(static_cast<size_t>(n / 2) * count, BLOCK_SIZE), BLOCK_SIZE, 0, stream>>>(
            d_y + static_cast<size_t>(v) * n, d_x + static_cast<size_t>(v) * n, c, n / 2, count);
    }
}

void bridge_cuda_blas_rotate_f32(float* d_x, const double* d_c, int n, int vectors, cudaStream_t stream) {
    bridge_cuda::blas_rotate_kernel<float><<<bridge_cuda::grid_size_for(n / 2, BLOCK_SIZE), BLOCK_SIZE, 0, stream>>>(d_x, d_c, n / 2, vectors);
}

void bridge_cuda_blas_rotate_f64(double* d_x, const double* d_c, int n, int vectors, cudaStream_t stream) {
    bridge_cuda::blas_rotate_kernel<double><<<bridge_cuda::grid_size_for(n / 2, BLOCK_SIZE), BLOCK_SIZE, 0, stream>>>(d_x, d_c, n / 2, vectors);
}

void bridge_cuda_blas_combine_f32(float* d_out, const float* d_x, const double* d_c, int n, int n_in, int n_out, cudaStream_t stream) {
    for (int j0 = 0; j0 < n_out; j0 += bridge_cuda::RotateVectors) {
        const int count = std::min(bridge_cuda::RotateVectors, n_out - j0);
        bridge_cuda::blas_combine_kernel<float><<<bridge_cuda::grid_size_for(n / 2, BLOCK_SIZE), BLOCK_SIZE, 0, stream>>>(d_out, d_x, d_c, n / 2, n_in, n_out, j0, count);
    }
}

void bridge_cuda_blas_combine_f64(double* d_out, const double* d_x, const double* d_c, int n, int n_in, int n_out, cudaStream_t stream) {
    for (int j0 = 0; j0 < n_out; j0 += bridge_cuda::RotateVectors) {
        const int count = std::min(bridge_cuda::RotateVectors, n_out - j0);
        bridge_cuda::blas_combine_kernel<double><<<bridge_cuda::grid_size_for(n / 2, BLOCK_SIZE), BLOCK_SIZE, 0, stream>>>(d_out, d_x, d_c, n / 2, n_in, n_out, j0, count);
    }
}

void bridge_cuda_cast_f64_to_f32(float* d_dst, const double* d_src, size_t total_elements, cudaStream_t stream) {
    int grid = bridge_cuda::grid_size_for(total_elements, BLOCK_SIZE);
    bridge_cuda::cast_f64_to_f32_kernel<<<grid, BLOCK_SIZE, 0, stream>>>(d_dst, d_src, total_elements);
}

void bridge_cuda_cast_f32_to_f64(double* d_dst, const float* d_src, size_t total_elements, cudaStream_t stream) {
    int grid = bridge_cuda::grid_size_for(total_elements, BLOCK_SIZE);
    bridge_cuda::cast_f32_to_f64_kernel<<<grid, BLOCK_SIZE, 0, stream>>>(d_dst, d_src, total_elements);
}

int bridge_cuda_device_info(int device, char* h_name, int length, int* h_compute_capability, size_t* h_memory) {
    cudaDeviceProp properties;
    const cudaError_t error = cudaGetDeviceProperties(&properties, device);
    if (error != cudaSuccess) return error;
    std::snprintf(h_name, length, "%s", properties.name);
    *h_compute_capability = 10 * properties.major + properties.minor;
    *h_memory = properties.totalGlobalMem;
    return cudaSuccess;
}

} // extern "C"
