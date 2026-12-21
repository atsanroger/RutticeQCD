#ifndef BRIDGE_CUDA_MULTIGRID_LEVELS_CUH
#define BRIDGE_CUDA_MULTIGRID_LEVELS_CUH

#include "../base/aosoa.cuh"
#include "../base/constant.h"
#include <cuda_runtime.h>

// The levels below the coarse lattice of a multigrid (the signed multilevel V-cycle of
// solver/preconditioner/multigrid/levels.rs): every level a lattice of super-blocks of the
// sites of the level above, with nq local vectors on each, two per test vector, one for each
// half of the components of a site (its chirality).
//
// The fields of every level are coarse fields (fold.cuh): complex number q = X dim + k at
// level_at(q) (coarse_index there) and that + WarpSize of its vector. The local vectors, Q, are complex numbers
// (re, im) one after the other:
//
//   d_q[((S nq + b) block_volume + k) pd + i],
//
// for super-block S, local vector b, the k-th of its block_volume sites (d_members[S block_volume + k], a site of
// the level above, in the order of the global index there) and component i of the pd of a site
// above; d_owner[x] = S block_volume + k for the site x above.

namespace bridge_cuda {

// coarse_index and coarse_reals of fold.cuh, which is not included here: its kernels are
// defined in fold.cu.
__host__ __device__ __forceinline__ size_t level_at(size_t q) {
    return (q / WarpSize) * 2 * WarpSize + q % WarpSize;
}

__host__ __device__ __forceinline__ size_t level_reals(int n_sites, int dim) {
    return (static_cast<size_t>(n_sites) * dim + WarpSize - 1) / WarpSize * 2 * WarpSize;
}

constexpr int LevelThreads = 256;

// -------------------------------------------------------------------------
// out = Q^dag v: a warp for each (super-block, local vector), blockIdx.y the vector. The lanes
// take every WarpSize-th of the block_volume pd terms, so that a warp reads consecutive entries of Q and
// of v, and the sums are added across the warp. (A thread for each output summed its block_volume pd
// terms alone: on the last level, with fewer outputs than a block, that was one block on one
// SM, 1.2 ms a launch on the GPU.)
// -------------------------------------------------------------------------
template <typename Float>
__global__ void level_restrict_kernel(
    Float* __restrict__ d_out,
    const Float* __restrict__ d_v,
    const Float* __restrict__ d_q,
    const unsigned* __restrict__ d_members,
    int n_blocks, int nq, int block_volume, int n_parent, int pd)
{
    const int block_vector = (blockIdx.x * blockDim.x + threadIdx.x) / WarpSize;
    const int lane = threadIdx.x % WarpSize;
    if (block_vector >= n_blocks * nq) return;
    const int S = block_vector / nq;
    const Float* v = d_v + blockIdx.y * level_reals(n_parent, pd);
    const Float* q = d_q + 2 * static_cast<size_t>(block_vector) * block_volume * pd;
    Float re = 0, im = 0;
    for (int e = lane; e < block_volume * pd; e += WarpSize) {
        const int k = e / pd, i = e % pd;
        const size_t x = d_members[static_cast<size_t>(S) * block_volume + k];
        const Float a = q[2 * e], b = q[2 * e + 1];
        const size_t at = level_at(x * pd + i);
        const Float xr = v[at], xi = v[at + WarpSize];
        re += a * xr + b * xi;
        im += a * xi - b * xr;
    }
    #pragma unroll
    for (int step = WarpSize / 2; step > 0; step >>= 1) {
        re += __shfl_down_sync(0xffffffffu, re, step);
        im += __shfl_down_sync(0xffffffffu, im, step);
    }
    if (lane == 0) {
        const size_t at = blockIdx.y * level_reals(n_blocks, nq) + level_at(block_vector);
        d_out[at] = re;
        d_out[at + WarpSize] = im;
    }
}

// -------------------------------------------------------------------------
// out = Q y, or out += Q y with `add`: a thread for each (site above, component), blockIdx.y
// the vector.
// -------------------------------------------------------------------------
template <typename Float>
__global__ void level_prolong_kernel(
    Float* __restrict__ d_out,
    const Float* __restrict__ d_y,
    const Float* __restrict__ d_q,
    const unsigned* __restrict__ d_owner,
    int n_blocks, int nq, int block_volume, int n_parent, int pd, int add)
{
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= n_parent * pd) return;
    const int x = p / pd, i = p % pd;
    const unsigned o = d_owner[x];
    const int S = o / block_volume, k = o % block_volume;
    const Float* y = d_y + blockIdx.y * level_reals(n_blocks, nq);
    Float re = 0, im = 0;
    for (int b = 0; b < nq; ++b) {
        const Float* q = d_q + 2 * ((static_cast<size_t>(S) * nq + b) * block_volume * pd + k * pd + i);
        const size_t at = level_at(static_cast<size_t>(S) * nq + b);
        const Float yr = y[at], yi = y[at + WarpSize];
        re += q[0] * yr - q[1] * yi;
        im += q[0] * yi + q[1] * yr;
    }
    const size_t at = blockIdx.y * level_reals(n_parent, pd) + level_at(p);
    if (add) {
        d_out[at] += re;
        d_out[at + WarpSize] += im;
    } else {
        d_out[at] = re;
        d_out[at + WarpSize] = im;
    }
}

// -------------------------------------------------------------------------
// Q from test_vectors test vectors on the level above (d_tests, test_vectors vectors of a coarse field there), in
// double precision: a block of LevelThreads threads for each (super-block, half h); local vector
// h test_vectors + j is the part of test vector j on the sites of the super-block and on the components
// of half h, made orthogonal to the earlier ones of that half by Gram-Schmidt twice and
// normalized, or zero if its norm is not above 1e-8 then (as levels.rs).
// -------------------------------------------------------------------------
template <typename Float>
__global__ void level_basis_kernel(
    double* __restrict__ d_q,
    const Float* __restrict__ d_tests,
    const unsigned* __restrict__ d_members,
    int test_vectors, int block_volume, int n_parent, int pd)
{
    __shared__ double sum_r[LevelThreads];
    __shared__ double sum_i[LevelThreads];
    const int tid = threadIdx.x;
    const int S = blockIdx.x / 2, h = blockIdx.x % 2;
    const int nq = 2 * test_vectors, len = block_volume * pd;
    auto column = [&](int b) { return d_q + 2 * (static_cast<size_t>(S) * nq + b) * len; };
    auto total = [&](double& re, double& im) {
        sum_r[tid] = re;
        sum_i[tid] = im;
        __syncthreads();
        #pragma unroll
        for (int step = LevelThreads / 2; step > 0; step >>= 1) {
            if (tid < step) {
                sum_r[tid] += sum_r[tid + step];
                sum_i[tid] += sum_i[tid + step];
            }
            __syncthreads();
        }
        re = sum_r[0];
        im = sum_i[0];
        __syncthreads();
    };
    for (int j = 0; j < test_vectors; ++j) {
        double* c = column(h * test_vectors + j);
        const Float* test = d_tests + j * level_reals(n_parent, pd);
        for (int e = tid; e < len; e += LevelThreads) {
            const int k = e / pd, i = e % pd;
            double re = 0, im = 0;
            if ((i >= pd / 2) == (h == 1)) {
                const size_t at = level_at(static_cast<size_t>(d_members[static_cast<size_t>(S) * block_volume + k]) * pd + i);
                re = test[at];
                im = test[at + WarpSize];
            }
            c[2 * e] = re;
            c[2 * e + 1] = im;
        }
        __syncthreads();
        for (int pass = 0; pass < 2; ++pass) {
            for (int b = 0; b < j; ++b) {
                const double* w = column(h * test_vectors + b);
                double re = 0, im = 0;
                for (int e = tid; e < len; e += LevelThreads) {
                    re += w[2 * e] * c[2 * e] + w[2 * e + 1] * c[2 * e + 1];
                    im += w[2 * e] * c[2 * e + 1] - w[2 * e + 1] * c[2 * e];
                }
                total(re, im);
                for (int e = tid; e < len; e += LevelThreads) {
                    c[2 * e] -= re * w[2 * e] - im * w[2 * e + 1];
                    c[2 * e + 1] -= re * w[2 * e + 1] + im * w[2 * e];
                }
                __syncthreads();
            }
        }
        double nn = 0, unused = 0;
        for (int e = tid; e < len; e += LevelThreads) nn += c[2 * e] * c[2 * e] + c[2 * e + 1] * c[2 * e + 1];
        total(nn, unused);
        const double n = sqrt(nn);
        const double scale = (n > 1e-8) ? 1.0 / n : 0.0;
        for (int e = tid; e < len; e += LevelThreads) {
            c[2 * e] *= scale;
            c[2 * e + 1] *= scale;
        }
        __syncthreads();
    }
}

// -------------------------------------------------------------------------
// The sources of color `color` of the probing of a level's operator: vector j is 1 in
// component j of the sites of that color (d_color) and zero elsewhere.
// -------------------------------------------------------------------------
template <typename Float>
__global__ void level_sources_kernel(
    Float* __restrict__ d_e, const unsigned* __restrict__ d_color, unsigned color,
    int n_sites, int nq)
{
    const int q = blockIdx.x * blockDim.x + threadIdx.x;
    if (q >= n_sites * nq) return;
    const size_t at = blockIdx.y * level_reals(n_sites, nq) + level_at(q);
    const int site = q / nq, i = q % nq;
    d_e[at] = (d_color[site] == color && i == static_cast<int>(blockIdx.y)) ? 1 : 0;
    d_e[at + WarpSize] = 0;
}

// -------------------------------------------------------------------------
// The blocks of a level's operator from the response d_r (nq vectors, vector j that to the
// sources of `color`, level_sources_kernel), in double precision, in the layout of
// coarse_pass_kernel: the block of a site if it has the color, and its link in direction dir
// (bit dir of `used`) if the site it comes from (d_neighbor_sites[dir n + site]) has it. A thread for
// each (site, row), blockIdx.y the column.
// -------------------------------------------------------------------------
template <typename Float>
__global__ void level_probe_kernel(
    double* __restrict__ d_diag, double* __restrict__ d_links,
    const Float* __restrict__ d_r, const unsigned* __restrict__ d_color,
    const unsigned* __restrict__ d_neighbor_sites, unsigned color, unsigned used,
    int n_sites, int nq)
{
    const int q = blockIdx.x * blockDim.x + threadIdx.x;
    if (q >= n_sites * nq) return;
    const int site = q / nq, i = q % nq, j = blockIdx.y;
    const size_t at = j * level_reals(n_sites, nq) + level_at(q);
    const double re = d_r[at], im = d_r[at + WarpSize];
    const size_t entry = (static_cast<size_t>(i) * nq + j) * 2;
    const size_t matrix = static_cast<size_t>(nq) * nq * 2;
    if (d_color[site] == color) {
        d_diag[matrix * site + entry] = re;
        d_diag[matrix * site + entry + 1] = im;
    }
    for (int dir = 0; dir < 8; ++dir) {
        if (!((used >> dir) & 1u)) continue;
        const size_t link = static_cast<size_t>(dir) * n_sites + site;
        if (d_color[d_neighbor_sites[link]] == color) {
            d_links[matrix * link + entry] = re;
            d_links[matrix * link + entry + 1] = im;
        }
    }
}

// -------------------------------------------------------------------------
// The operator of the last level as one dense n x n matrix, n = n_sites nq, row-major
// (re, im), in double precision: the rows by GridStride.
// -------------------------------------------------------------------------
__global__ void level_dense_kernel(
    double* __restrict__ d_dense, const double* __restrict__ d_diag,
    const double* __restrict__ d_links, const unsigned* __restrict__ d_neighbor_sites,
    unsigned used, int n_sites, int nq)
{
    const int n = n_sites * nq;
    for (const size_t index : GridStride(static_cast<size_t>(n))) {
        const int row = static_cast<int>(index);
        const int site = row / nq, i = row % nq;
        const size_t matrix = static_cast<size_t>(nq) * nq * 2;
        double* out = d_dense + 2 * static_cast<size_t>(row) * n;
        for (int c = 0; c < 2 * n; ++c) out[c] = 0;
        auto add = [&](const double* m, int s) {
            for (int j = 0; j < nq; ++j) {
                out[2 * (s * nq + j)] += m[2 * (i * nq + j)];
                out[2 * (s * nq + j) + 1] += m[2 * (i * nq + j) + 1];
            }
        };
        add(d_diag + matrix * site, site);
        for (int dir = 0; dir < 8; ++dir) {
            if (!((used >> dir) & 1u)) continue;
            const size_t link = static_cast<size_t>(dir) * n_sites + site;
            add(d_links + matrix * link, d_neighbor_sites[link]);
        }
    }
}

// -------------------------------------------------------------------------
// The blocks of the exact adjoint of a coarse operator (coarse_pass_kernel's layout):
// out[d][X] = m[d][Y]^dag with Y = d_from[d n + X] (Y = X without d_from), for `dirs`
// directions of n_coarse matrices of dim x dim. The entries by GridStride.
// -------------------------------------------------------------------------
template <typename Float>
__global__ void coarse_adjoint_kernel(
    Float* __restrict__ d_out, const Float* __restrict__ d_m, const unsigned* __restrict__ d_from,
    int dirs, int n_coarse, int dim)
{
    const size_t matrix = static_cast<size_t>(dim) * dim;
    for (const size_t e : GridStride(matrix * n_coarse * dirs)) {
        const size_t block = e / matrix, at = e % matrix;
        const size_t d = block / n_coarse, X = block % n_coarse;
        const size_t Y = (d_from != nullptr) ? d_from[d * n_coarse + X] : X;
        const size_t i = at / dim, j = at % dim;
        const Float* m = d_m + 2 * ((d * n_coarse + Y) * matrix + j * dim + i);
        d_out[2 * e] = m[0];
        d_out[2 * e + 1] = -m[1];
    }
}

// -------------------------------------------------------------------------
// out = M r for a dense n x n matrix M, row-major (re, im), and fields of n complex numbers: a
// thread for each row, blockIdx.y the vector.
// -------------------------------------------------------------------------
template <typename Float>
__global__ void dense_apply_kernel(
    Float* __restrict__ d_out, const Float* __restrict__ d_r, const Float* __restrict__ d_m, int n)
{
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n) return;
    const Float* r = d_r + blockIdx.y * level_reals(1, n);
    const Float* m = d_m + 2 * static_cast<size_t>(row) * n;
    Float re = 0, im = 0;
    for (int c = 0; c < n; ++c) {
        const size_t at = level_at(c);
        const Float a = m[2 * c], b = m[2 * c + 1], xr = r[at], xi = r[at + WarpSize];
        re += a * xr - b * xi;
        im += a * xi + b * xr;
    }
    const size_t at = blockIdx.y * level_reals(1, n) + level_at(row);
    d_out[at] = re;
    d_out[at + WarpSize] = im;
}

} // namespace bridge_cuda

#endif
