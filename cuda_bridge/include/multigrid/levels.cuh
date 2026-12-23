#ifndef BRIDGE_CUDA_MULTIGRID_LEVELS_CUH
#define BRIDGE_CUDA_MULTIGRID_LEVELS_CUH

#include "../base/field_layout.cuh"
#include "../base/constant.h"
#include <cuda_runtime.h>

// The levels below the coarse lattice of a multigrid (the signed multilevel V-cycle of
// solver/preconditioner/multigrid/levels.rs): every level a lattice of super-blocks of the
// sites of the level above, with level_dim local vectors on each, two per test vector, one for each
// half of the components of a site (its chirality).
//
// The fields of every level are coarse fields (interpolation.cuh): complex number q = X dim + k at
// real_part_index(q) (real_part_index there) and that + WarpSize of its vector. The local vectors, Q, are complex numbers
// (re, im) one after the other:
//
//   d_q[((S level_dim + b) block_volume + k) parent_dim + i],
//
// for super-block S, local vector b, the k-th of its block_volume sites (d_members[S block_volume + k], a site of
// the level above, in the order of the global index there) and component i of the parent_dim components of a site
// above; d_owner[x] = S block_volume + k for the site x above.

namespace bridge_cuda {

constexpr int LevelThreads = 256;

// -------------------------------------------------------------------------
// out = Q^dag v: a warp for each (super-block, local vector), blockIdx.y the vector. The lanes
// take every WarpSize-th of the block_volume parent_dim terms, so that a warp reads consecutive entries of Q and
// of v, and the sums are added across the warp. A warp per output keeps the multiprocessors busy
// on the last level, which has fewer outputs than a block of threads.
// -------------------------------------------------------------------------
template <typename Float>
__global__ void level_restrict_kernel(
    Float* __restrict__ d_out,
    const Float* __restrict__ d_v,
    const Float* __restrict__ d_q,
    const unsigned* __restrict__ d_members,
    int n_blocks, int level_dim, int block_volume, int n_parent, int parent_dim)
{
    const int block_vector = (blockIdx.x * blockDim.x + threadIdx.x) / WarpSize;
    const int lane = threadIdx.x % WarpSize;
    if (block_vector >= n_blocks * level_dim) return;
    const int S = block_vector / level_dim;
    const Float* v = d_v + blockIdx.y * complex_field_reals(n_parent, parent_dim);
    const Float* q = d_q + 2 * static_cast<size_t>(block_vector) * block_volume * parent_dim;

    Float re = 0, im = 0;
    for (int e = lane; e < block_volume * parent_dim; e += WarpSize) {
        const int k = e / parent_dim, i = e % parent_dim;
        const size_t x = d_members[static_cast<size_t>(S) * block_volume + k];
        const Float a = q[2 * e], b = q[2 * e + 1];
        const size_t at = real_part_index(x * parent_dim + i);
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
        const size_t at = blockIdx.y * complex_field_reals(n_blocks, level_dim) + real_part_index(block_vector);
        d_out[at] = re;
        d_out[at + WarpSize] = im;
    }
}

// -------------------------------------------------------------------------
// out = Q y, or out += Q y with `add`, by GridStride over (site above, component), blockIdx.y
// the vector.
// -------------------------------------------------------------------------
template <typename Float>
__global__ void level_prolong_kernel(
    Float* __restrict__ d_out,
    const Float* __restrict__ d_y,
    const Float* __restrict__ d_q,
    const unsigned* __restrict__ d_owner,
    int n_blocks, int level_dim, int block_volume, int n_parent, int parent_dim, int add)
{
    for (const size_t index : GridStride(static_cast<size_t>(n_parent) * parent_dim)) {
        const int p = static_cast<int>(index);
        const int x = p / parent_dim, i = p % parent_dim;
        const unsigned o = d_owner[x];
        const int S = o / block_volume, k = o % block_volume;

        const Float* y = d_y + blockIdx.y * complex_field_reals(n_blocks, level_dim);
        Float re = 0, im = 0;
        for (int b = 0; b < level_dim; ++b) {
            const Float* q = d_q + 2 * ((static_cast<size_t>(S) * level_dim + b) * block_volume * parent_dim + k * parent_dim + i);
            const size_t at = real_part_index(static_cast<size_t>(S) * level_dim + b);
            const Float yr = y[at], yi = y[at + WarpSize];
            re += q[0] * yr - q[1] * yi;
            im += q[0] * yi + q[1] * yr;
        }

        const size_t at = blockIdx.y * complex_field_reals(n_parent, parent_dim) + real_part_index(p);
        if (add) {
            d_out[at] += re;
            d_out[at + WarpSize] += im;
        } else {
            d_out[at] = re;
            d_out[at + WarpSize] = im;
        }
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
    int test_vectors, int block_volume, int n_parent, int parent_dim)
{
    __shared__ double sum_r[LevelThreads];
    __shared__ double sum_i[LevelThreads];
    const int tid = threadIdx.x;
    const int S = blockIdx.x / 2, h = blockIdx.x % 2;
    const int level_dim = 2 * test_vectors, len = block_volume * parent_dim;
    auto column = [&](int b) { return d_q + 2 * (static_cast<size_t>(S) * level_dim + b) * len; };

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
        const Float* test = d_tests + j * complex_field_reals(n_parent, parent_dim);
        for (int e = tid; e < len; e += LevelThreads) {
            const int k = e / parent_dim, i = e % parent_dim;
            double re = 0, im = 0;
            if ((i >= parent_dim / 2) == (h == 1)) {
                const size_t at = real_part_index(static_cast<size_t>(d_members[static_cast<size_t>(S) * block_volume + k]) * parent_dim + i);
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
// The sources of one color of the graph coloring that probes a level's operator (d_graph_color
// gives the color of every site; not the SU(3) color): vector j is 1 in component j of the sites
// of color graph_color and zero elsewhere.
// -------------------------------------------------------------------------
template <typename Float>
__global__ void level_sources_kernel(
    Float* __restrict__ d_e, const unsigned* __restrict__ d_graph_color, unsigned graph_color,
    int n_sites, int level_dim)
{
    for (const size_t index : GridStride(static_cast<size_t>(n_sites) * level_dim)) {
        const int q = static_cast<int>(index);
        const size_t at = blockIdx.y * complex_field_reals(n_sites, level_dim) + real_part_index(q);
        const int site = q / level_dim, i = q % level_dim;
        d_e[at] = (d_graph_color[site] == graph_color && i == static_cast<int>(blockIdx.y)) ? 1 : 0;
        d_e[at + WarpSize] = 0;
    }
}

// -------------------------------------------------------------------------
// The blocks of a level's operator from the response d_r (level_dim vectors, vector j that to the
// sources of `graph_color`, level_sources_kernel), in double precision, in the layout of
// coarse_apply_kernel: the block of a site if it has that graph color, and its link in direction dir
// (bit dir of `used`) if the site it comes from (d_neighbor_sites[dir n + site]) has it. GridStride over
// (site, row), blockIdx.y the column.
// -------------------------------------------------------------------------
template <typename Float>
__global__ void level_probe_kernel(
    double* __restrict__ d_diag, double* __restrict__ d_links,
    const Float* __restrict__ d_r, const unsigned* __restrict__ d_graph_color,
    const unsigned* __restrict__ d_neighbor_sites, unsigned graph_color, unsigned used,
    int n_sites, int level_dim)
{
    for (const size_t index : GridStride(static_cast<size_t>(n_sites) * level_dim)) {
        const int q = static_cast<int>(index);
        const int site = q / level_dim;
        const int i = q % level_dim;
        const int j = blockIdx.y;

        const size_t at = j * complex_field_reals(n_sites, level_dim) + real_part_index(q);
        const double re = d_r[at], im = d_r[at + WarpSize];
        const size_t entry = (static_cast<size_t>(i) * level_dim + j) * 2;
        const size_t matrix = static_cast<size_t>(level_dim) * level_dim * 2;

        if (d_graph_color[site] == graph_color) {
            d_diag[matrix * site + entry] = re;
            d_diag[matrix * site + entry + 1] = im;
        }
        for (int dir = 0; dir < 8; ++dir) {
            if (!((used >> dir) & 1u)) continue;
            const size_t link = static_cast<size_t>(dir) * n_sites + site;
            if (d_graph_color[d_neighbor_sites[link]] == graph_color) {
                d_links[matrix * link + entry] = re;
                d_links[matrix * link + entry + 1] = im;
            }
        }
    }
}

// -------------------------------------------------------------------------
// The operator of the last level as one dense n x n matrix, n = n_sites level_dim, row-major
// (re, im), in double precision: the rows by GridStride.
// -------------------------------------------------------------------------
__global__ void dense_assemble_kernel(
    double* __restrict__ d_dense, const double* __restrict__ d_diag,
    const double* __restrict__ d_links, const unsigned* __restrict__ d_neighbor_sites,
    unsigned used, int n_sites, int level_dim)
{
    const int n = n_sites * level_dim;
    for (const size_t index : GridStride(static_cast<size_t>(n))) {
        const int row = static_cast<int>(index);
        const int site = row / level_dim, i = row % level_dim;
        const size_t matrix = static_cast<size_t>(level_dim) * level_dim * 2;
        double* out = d_dense + 2 * static_cast<size_t>(row) * n;
        for (int c = 0; c < 2 * n; ++c) out[c] = 0;
        auto add = [&](const double* m, int s) {
            for (int j = 0; j < level_dim; ++j) {
                out[2 * (s * level_dim + j)] += m[2 * (i * level_dim + j)];
                out[2 * (s * level_dim + j) + 1] += m[2 * (i * level_dim + j) + 1];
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
// out = M r for a dense matrix M of `rows` rows and n columns, row-major (re, im), r of n and out
// of `rows` complex numbers, by GridStride over the rows, blockIdx.y the vector.
// -------------------------------------------------------------------------
template <typename Float>
__global__ void dense_apply_kernel(
    Float* __restrict__ d_out, const Float* __restrict__ d_r, const Float* __restrict__ d_m, int rows, int n)
{
    for (const size_t index : GridStride(static_cast<size_t>(rows))) {
        const int row = static_cast<int>(index);
        const Float* r = d_r + blockIdx.y * complex_field_reals(1, n);
        const Float* m = d_m + 2 * static_cast<size_t>(row) * n;
        Float re = 0, im = 0;
        for (int c = 0; c < n; ++c) {
            const size_t at = real_part_index(c);
            const Float a = m[2 * c], b = m[2 * c + 1];
            const Float xr = r[at], xi = r[at + WarpSize];
            re += a * xr - b * xi;
            im += a * xi + b * xr;
        }
        const size_t at = blockIdx.y * complex_field_reals(1, rows) + real_part_index(row);
        d_out[at] = re;
        d_out[at + WarpSize] = im;
    }
}

} // namespace bridge_cuda

#endif
