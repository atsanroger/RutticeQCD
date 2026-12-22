#ifndef BRIDGE_CUDA_FERMION_FIFTH_GEMM_CUH
#define BRIDGE_CUDA_FERMION_FIFTH_GEMM_CUH

#include "../base/types.h"
#include "../base/constant.h"
#include "hops.cuh"
#include <cuda_runtime.h>

// What acts within a site of the four-dimensional lattice, on the fifth dimension and the
// chirality only, as a matrix product.
//
// A field with Ls spinors per site is, in every block of 32 sites, 2 Ls rows of 384 reals,
// one after the other: row 2 s + h holds the upper (h = 0) or lower (h = 1) two spin
// components of the spinors at s of the 32 sites (base/field_layout.cuh). In the Dirac
// representation gamma_5 exchanges the upper and the lower components, so P+ and P- are
// combinations of the two rows of an s, and every operator of the form
//
//   sum over s' of (A_ss' P+ + B_ss' P-)
//
// (Y, C = d+ + d- Y and its inverse, b - c Y, Neff's Q, their adjoints and their products)
// is one real (2 Ls) x (2 Ls) matrix M on the rows:
//
//   out (2 Ls x 384) = M (2 Ls x 2 Ls) in (2 Ls x 384)     in every block.
//
// Products of such operators are multiplied on the host, and applied in one pass.
//
// M is given with its rows padded to a multiple of 8 and its columns to a multiple of 4 with
// zeros, row after row: 8 EightRowTiles rows of m_row_stride = 4 ceil(2 Ls / 4) reals.

namespace bridge_cuda {

constexpr int FifthColumns = NHalfColorSpinorReals * WarpSize;   // 384
constexpr int FifthStrips = FifthColumns / 8;

// -------------------------------------------------------------------------
// The product in double precision on the tensor cores:
//
//   D (8 x 8) += A (8 x 4) B (4 x 8),    mma.sync.aligned.m8n8k4.row.col.f64.f64.f64.f64,
//
// with A a tile of M and B one of the input X (out = M X), in which thread t of a warp holds
// A[t/4][t%4] (m_fragment), B[t%4][t/4] (x_fragment) and D[t/4][2 (t%4) + i], i = 0, 1 (sum).
// A warp has a strip of 8 columns of one block: for every 4 rows of the input it reads its
// 4 x 8 reals once (B), and with the 8 x 4 tiles of M (A) adds to the EightRowTiles tiles of 8 rows of
// the result, which stay in its registers until they are written.
//
// M is in the shared memory of the block of threads. A tile of it is read by the 32 threads
// of a warp at once, 8 rows of 4 columns: with the rows one under the other they would fall
// on the same banks of the shared memory (a row is a multiple of 16 reals, and 16 reals of 8
// bytes are the 32 banks), eight threads to a bank. So real (row, k) is kept at column
// k ^ (4 (row % 4)) of its row: the four columns of a tile are then four different groups of
// four in rows that differ in row % 4, and two threads share a bank, the least there can be
// when 32 threads read 8 bytes each. The rows of the copy have
// m_shared_row_stride = 16 ceil(2 Ls / 16) reals.
//
// out = M in, or from - M in if d_from is not null. out is neither in nor from (__restrict__).
// Shared memory: 8 EightRowTiles * m_shared_row_stride doubles.
// -------------------------------------------------------------------------
template <int EightRowTiles>
__global__ void fifth_gemm_mma_kernel(
    double* __restrict__ d_out,
    const double* __restrict__ d_in,
    const double* __restrict__ d_from,
    const double* __restrict__ d_m,
    int blocks,
    int Ls)
{
    extern __shared__ double m_shared[];
    const int rows = 2 * Ls;

    // Reals in a row of M: 2 Ls padded to the 4 columns an mma takes.
    const int m_row_stride = (rows + 3) / 4 * 4;

    // Reals in a row of the copy of M in shared memory: padded to 16, so that the swizzle
    // k ^ (4 (row % 4)), which adds up to 12 to k, stays in the row.
    const int m_shared_row_stride = (rows + 15) / 16 * 16;
    for (int i = threadIdx.x; i < 8 * EightRowTiles * m_row_stride; i += blockDim.x) {
        const int row = i / m_row_stride, k = i % m_row_stride;
        m_shared[row * m_shared_row_stride + (k ^ (4 * (row % 4)))] = d_m[i];
    }
    __syncthreads();

    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) / WarpSize;
    const int lane = threadIdx.x % WarpSize;
    // A whole warp leaves, or none of it: every thread of a warp takes part in an mma.
    if (warp >= blocks * FifthStrips) return;
    const size_t base = static_cast<size_t>(warp / FifthStrips) * rows * FifthColumns;
    const int first_column = (warp % FifthStrips) * 8;

    double sum[EightRowTiles][2];
    #pragma unroll
    for (int row_tile = 0; row_tile < EightRowTiles; ++row_tile) { sum[row_tile][0] = 0.0; sum[row_tile][1] = 0.0; }

    for (int k_step = 0; k_step < m_row_stride; k_step += 4) {
        const int k = k_step + lane % 4;
        // The rows past the last one are zero; no thread branches before the mma.
        const int k_in = (k < rows) ? k : rows - 1;
        const double read = d_in[base + static_cast<size_t>(k_in) * FifthColumns + first_column + lane / 4];
        const double x_fragment = (k < rows) ? read : 0.0;
        #pragma unroll
        for (int row_tile = 0; row_tile < EightRowTiles; ++row_tile) {
            const int row = row_tile * 8 + lane / 4;
            const double m_fragment = m_shared[row * m_shared_row_stride + (k ^ (4 * (row % 4)))];
            // D = A B + C with C and D both the partial sum: "+d", read and written.
            asm volatile(
                "mma.sync.aligned.m8n8k4.row.col.f64.f64.f64.f64 {%0, %1}, {%2}, {%3}, {%0, %1};"
                : "+d"(sum[row_tile][0]), "+d"(sum[row_tile][1])
                : "d"(m_fragment), "d"(x_fragment));
        }
    }

    #pragma unroll
    for (int row_tile = 0; row_tile < EightRowTiles; ++row_tile) {
        const int row = row_tile * 8 + lane / 4;
        if (row < rows) {
            const size_t out_index = base + static_cast<size_t>(row) * FifthColumns + first_column + (lane % 4) * 2;
            if (d_from != nullptr) {
                d_out[out_index] = d_from[out_index] - sum[row_tile][0];
                d_out[out_index + 1] = d_from[out_index + 1] - sum[row_tile][1];
            } else {
                d_out[out_index] = sum[row_tile][0];
                d_out[out_index + 1] = sum[row_tile][1];
            }
        }
    }
}

// -------------------------------------------------------------------------
// The product in single precision on the tensor cores, which is TF32: the reals of M and of
// the input are rounded to ten bits of mantissa, and the sums are single precision. Not for
// an operator whose result is kept: for what is corrected afterwards (a smoother, an inner
// solve), and only where it is asked for. out is neither in nor from.
//
//   D (16 x 8) += A (16 x 8) B (8 x 8),    mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32,
//
// in which thread t of a warp, with g = t / 4 (group) and i = t % 4 (in_group), holds
// A[g][i], A[g+8][i], A[g][i+4], A[g+8][i+4] (m_fragment), B[i][g], B[i+4][g] (x_fragment),
// and D[g][2i], D[g][2i+1], D[g+8][2i], D[g+8][2i+1] (sum). A warp has a strip of 8 columns
// of one block, as in fifth_gemm_mma_kernel.
//
// M is in the shared memory, rounded already, 16 SixteenRowTiles rows of
// m_shared_row_stride = 32 ceil(2 Ls / 32) reals, real (row, k) at column k ^ (4 (row % 8)):
// the 32 threads of a warp read 8 rows of 4 columns at once, which then are the 32 banks.
// Shared memory: 16 SixteenRowTiles * m_shared_row_stride reals.
// -------------------------------------------------------------------------
__device__ __forceinline__ unsigned to_tf32(float x) {
    unsigned rounded;
    asm volatile("cvt.rna.tf32.f32 %0, %1;" : "=r"(rounded) : "f"(x));
    return rounded;
}

template <int SixteenRowTiles>
__global__ void fifth_gemm_tf32_kernel(
    float* __restrict__ d_out,
    const float* __restrict__ d_in,
    const float* __restrict__ d_from,
    const float* __restrict__ d_m,
    int blocks,
    int Ls)
{
    extern __shared__ unsigned m_tf32[];
    const int rows = 2 * Ls;
    // M as it is given: m_rows rows (2 Ls padded to 8) of m_row_stride reals (padded to 4).
    const int m_rows = (rows + 7) / 8 * 8, m_row_stride = (rows + 3) / 4 * 4;
    // Reals in a row of the copy in shared memory: padded to 32, so that the swizzle
    // k ^ (4 (row % 8)), which adds up to 28 to k, stays in the row.
    const int m_shared_row_stride = (rows + WarpSize - 1) / WarpSize * WarpSize;
    for (int i = threadIdx.x; i < 16 * SixteenRowTiles * m_rows; i += blockDim.x) {
        const int row = i / m_rows, k = i % m_rows;
        const float m = (row < m_rows && k < m_row_stride) ? d_m[row * m_row_stride + k] : 0.0f;
        m_tf32[row * m_shared_row_stride + (k ^ (4 * (row % 8)))] = to_tf32(m);
    }
    __syncthreads();

    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) / WarpSize;
    const int lane = threadIdx.x % WarpSize;
    const int group = lane / 4, in_group = lane % 4;
    // A whole warp leaves, or none of it.
    if (warp >= blocks * FifthStrips) return;
    const size_t base = static_cast<size_t>(warp / FifthStrips) * rows * FifthColumns;
    const int first_column = (warp % FifthStrips) * 8;

    float sum[SixteenRowTiles][4];
    #pragma unroll
    for (int row_tile = 0; row_tile < SixteenRowTiles; ++row_tile) {
        #pragma unroll
        for (int element = 0; element < 4; ++element) sum[row_tile][element] = 0.0f;
    }

    for (int first_k = 0; first_k < m_rows; first_k += 8) {
        unsigned x_fragment[2];
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            // The rows past the last one are zero; no thread branches before the mma.
            const int k = first_k + in_group + 4 * half;
            const int k_in = (k < rows) ? k : rows - 1;
            const float read = d_in[base + static_cast<size_t>(k_in) * FifthColumns + first_column + group];
            x_fragment[half] = to_tf32((k < rows) ? read : 0.0f);
        }
        #pragma unroll
        for (int row_tile = 0; row_tile < SixteenRowTiles; ++row_tile) {
            const int upper = (row_tile * 16 + group) * m_shared_row_stride, lower = upper + 8 * m_shared_row_stride;
            const int k_left = (first_k + in_group) ^ (4 * group), k_right = (first_k + in_group + 4) ^ (4 * group);
            const unsigned m_fragment[4] = {
                m_tf32[upper + k_left], m_tf32[lower + k_left], m_tf32[upper + k_right], m_tf32[lower + k_right]};
            asm volatile(
                "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                : "+f"(sum[row_tile][0]), "+f"(sum[row_tile][1]), "+f"(sum[row_tile][2]), "+f"(sum[row_tile][3])
                : "r"(m_fragment[0]), "r"(m_fragment[1]), "r"(m_fragment[2]), "r"(m_fragment[3]),
                  "r"(x_fragment[0]), "r"(x_fragment[1]));
        }
    }

    #pragma unroll
    for (int row_tile = 0; row_tile < SixteenRowTiles; ++row_tile) {
        #pragma unroll
        for (int element = 0; element < 4; ++element) {
            const int row = row_tile * 16 + group + 8 * (element / 2);
            if (row < rows) {
                const size_t out_index =
                    base + static_cast<size_t>(row) * FifthColumns + first_column + 2 * in_group + element % 2;
                d_out[out_index] = (d_from != nullptr) ? d_from[out_index] - sum[row_tile][element] : sum[row_tile][element];
            }
        }
    }
}

// -------------------------------------------------------------------------
// The same product in single precision without the tensor cores, exact to single precision. A thread has a column of a block: it reads the
// 2 Ls reals of the column once each and adds them to the 8 EightRowTiles reals of the result, which
// stay in its registers until they are written. M is in the shared memory of the block of
// threads; its threads read the same real of it at the same time, which is one access.
// out is neither in nor from.
// Shared memory: 8 EightRowTiles * m_row_stride reals.
// -------------------------------------------------------------------------
template <typename Float, int EightRowTiles>
__global__ void fifth_gemm_columns_kernel(
    Float* __restrict__ d_out,
    const Float* __restrict__ d_in,
    const Float* __restrict__ d_from,
    const Float* __restrict__ d_m,
    int blocks,
    int Ls)
{
    // The block's shared memory sized at launch. Bytes, because every extern shared array of a
    // file is one array whatever its type, and the templates use it as float or double.
    extern __shared__ unsigned char dynamic_shmem[];
    Float* m_shared = reinterpret_cast<Float*>(dynamic_shmem);
    const int rows = 2 * Ls;
    // Reals in a row of M: 2 Ls padded to 4.
    const int m_row_stride = (rows + 3) / 4 * 4;
    for (int i = threadIdx.x; i < 8 * EightRowTiles * m_row_stride; i += blockDim.x) m_shared[i] = d_m[i];
    __syncthreads();

    const size_t columns = static_cast<size_t>(blocks) * FifthColumns;
    for (const size_t column : GridStride(columns)) {
        const size_t base = column / FifthColumns * rows * FifthColumns + column % FifthColumns;
        Float sum[8 * EightRowTiles];
        #pragma unroll
        for (int row = 0; row < 8 * EightRowTiles; ++row) sum[row] = 0;
        for (int k = 0; k < rows; ++k) {
            const Float x = d_in[base + static_cast<size_t>(k) * FifthColumns];
            #pragma unroll
            for (int row = 0; row < 8 * EightRowTiles; ++row) sum[row] += m_shared[row * m_row_stride + k] * x;
        }
        #pragma unroll
        for (int row = 0; row < 8 * EightRowTiles; ++row) {
            if (row < rows) {
                const size_t out_index = base + static_cast<size_t>(row) * FifthColumns;
                d_out[out_index] = (d_from != nullptr) ? d_from[out_index] - sum[row] : sum[row];
            }
        }
    }
}

// Fused hop + fifth-dimension GEMM: out = M H (b - c Y) in, or from - that (H^dag for sign = -1).
// Index == Lexical acts on the whole lattice; EvenOdd writes lattice.out_even_odd and reads the other.
//
// Several processes (`ComputedSites`, as hop_kernel): BulkSites writes the sites none of whose
// neighbor terms comes from another process, BoundarySites the sites info.boundary lists, which
// take the terms across a cut from the buffers of `info`. The product by M is that of the site, so
// each part gives what the whole launch gives at its sites.
//
// Execution & constraints:
// - Grid: blockIdx.y indexes field vectors. Block: (sites_in_block, Ls), one thread per (site, s).
// - Constraints: sites_in_block % 4 == 0; (sites_in_block * Ls) % 32 == 0 in FP64 (whole warps).
// - Hops accumulate in registers and stage to shared memory as (2*Ls) x (12*sites_in_block) reals.
// - GEMM: FP64 warps process 8-column strips via Tensor Cores (as in fifth_gemm_mma_kernel);
//   FP32 threads sum their own s-slice rows directly.
//
// Shared memory:
// - Size: tile [2*Ls * 12*sites_in_block] + M [8*EightRowTiles * (m_shared_row_stride in FP64 | m_row_stride in FP32)],
//   then in FP64 with a part of the sites the site of each column [sites_in_block int] (hop_gemm_shared).
// - Tile swizzle: column ^ (8 * (row & 1)) lowers FP64 MMA 4x8 bank conflicts from 4-way to 2-way
//   (minimum for 8-byte accesses), and keeps warp writes at the same 2-way minimum (one row parity per warp).
//
// Register bounds (__launch_bounds__):
// - FP32: <= 128 regs (2 x 256-thread blocks/SM, 0 spill; unguided nvcc often picks 168 on sm_80/86).
// - FP64: <= 168 regs with block <= HopGemmThreadsDouble (0 spill via sequential hops; 128 spills ~4 KB).
constexpr int HopGemmThreadsDouble = 192;

// The shared memory of hop_gemm_kernel.
template <typename Float>
__host__ __device__ __forceinline__ size_t hop_gemm_shared(int Ls, int sites_in_block, int ComputedSites)
{
    const int rows = 2 * Ls, eight_row_tiles = (rows + 7) / 8;
    const int m_stride = (sizeof(Float) == 8) ? (rows + 15) / 16 * 16 : (rows + 3) / 4 * 4;
    const size_t tile = static_cast<size_t>(rows) * NHalfColorSpinorReals * sites_in_block * sizeof(Float);
    const size_t m = static_cast<size_t>(8 * eight_row_tiles * m_stride) * sizeof(Float);
    const bool site_list = (sizeof(Float) == 8 && ComputedSites != AllSites);
    return tile + m + (site_list ? sites_in_block * sizeof(int) : 0);
}

template <typename Float, int EightRowTiles, SiteIndex Index, int SitesInBlock = 0, int ComputedSites = AllSites>
__global__ void __launch_bounds__(sizeof(Float) == 4 ? 256 : HopGemmThreadsDouble, 2) hop_gemm_kernel(
    Float* d_out,
    const Float* __restrict__ d_in,
    const Float* __restrict__ d_gauge, int link_rows,
    const Float* d_from,
    const Float* __restrict__ d_m,
    HopLattice<Float> lattice, HopCoefficients<Float> coefficients,
    CommInfo<Float> info)
{
    const int Ls = lattice.Ls;

    // A copy in registers: a pointer into lattice would put it in local memory.
    const int dims[NDim] = {lattice.dims[0], lattice.dims[1], lattice.dims[2], lattice.dims[3]};
    extern __shared__ unsigned char dynamic_shmem[];
    Float* tile = reinterpret_cast<Float*>(dynamic_shmem);

    // blockDim.x, as a constant when the launcher knows it (SitesInBlock), which turns the
    // index arithmetic of the tile and of the fields into immediates.
    const int sites_in_block = (SitesInBlock > 0) ? SitesInBlock : static_cast<int>(blockDim.x);
    const int rows = 2 * Ls, width = NHalfColorSpinorReals * sites_in_block;

    // Reals in a row of M: 2 Ls padded to the 4 columns an mma takes.
    const int m_row_stride = (rows + 3) / 4 * 4;

    // Reals in a row of the copy of M in shared memory: padded to 16, so that the swizzle
    // k ^ (4 (row % 4)), which adds up to 12 to k, stays in the row.
    const int m_shared_row_stride = (rows + 15) / 16 * 16;
    Float* m_shared = tile + rows * width;
    const int tid = threadIdx.y * sites_in_block + threadIdx.x;
    for (int i = tid; i < 8 * EightRowTiles * m_row_stride; i += sites_in_block * Ls) {
        if constexpr (sizeof(Float) == 8) {
            // The layout of fifth_gemm_mma_kernel, for the tensor cores.
            const int row = i / m_row_stride, k = i % m_row_stride;
            m_shared[row * m_shared_row_stride + (k ^ (4 * (row % 4)))] = d_m[i];
        } else {
            m_shared[i] = d_m[i];
        }
    }

    const int site_in_block = threadIdx.x;
    const int s_5th = threadIdx.y;
    constexpr bool half_lattice = (Index == SiteIndex::EvenOdd);
    const int sites = (half_lattice ? dims[0] / 2 : dims[0]) * dims[1] * dims[2] * dims[3];
    // The site's place among the sites of the launch: all sites, or the boundary list.
    const int position = blockIdx.x * sites_in_block + site_in_block;
    const int computed = (ComputedSites == BoundarySites) ? info.boundary_sites : sites;
    // A thread past the last site, or on the boundary in the bulk part, still takes part: no
    // thread leaves before the barrier, and none of a warp before its mma. It only writes nothing.
    bool has_site = (position < computed);
    const int site = (ComputedSites == BoundarySites && has_site) ? info.boundary[position] : position;
    const size_t floats_before_vector = (gridDim.y == 1) ? 0 : blockIdx.y * floats_per_vector(sites, Ls);
    d_out += floats_before_vector;
    d_in += floats_before_vector;
    if (d_from != nullptr) d_from += floats_before_vector;

    {
        Float site_out[NSpin][NColor][NComplex] = {0};
        if (has_site) {
            int xc[NDim];
            if constexpr (half_lattice) {
                half_site_to_coords(site, lattice.out_even_odd, xc, dims);
            } else {
                site_to_coords(site, xc, dims);
            }
            if constexpr (ComputedSites == BulkSites) has_site = !on_boundary(info, xc, dims);
            // kappa 1/2 as a constant, so that the compiler multiplies by it at compile time.
            coefficients.kappa = static_cast<Float>(0.5);
            if constexpr (ComputedSites == BoundarySites) {
                hops<Float, true, Index>(site_out, d_in, d_gauge, link_rows, xc, s_5th, lattice, coefficients,
                                         0xFF, &info, blockIdx.y);
            } else if (has_site) {
                hops<Float, false, Index>(site_out, d_in, d_gauge, link_rows, xc, s_5th, lattice, coefficients);
            }
        }
        // The upper two spin components are row 2 s, the lower two row 2 s + 1.
        #pragma unroll
        for (int k = 0; k < NColorSpinorReals; ++k) {
            const int row = 2 * s_5th + k / NHalfColorSpinorReals, column = (k % NHalfColorSpinorReals) * sites_in_block + site_in_block;
            tile[row * width + (column ^ (8 * (row & 1)))] = (&site_out[0][0][0])[k];
        }
    }
    // With a part of the sites in double precision, the site of each column of the tile, -1 for
    // none: the warps of the product write the columns of other threads.
    int* column_site = reinterpret_cast<int*>(m_shared + 8 * EightRowTiles * m_shared_row_stride);
    if constexpr (sizeof(Float) == 8 && ComputedSites != AllSites) {
        if (s_5th == 0) column_site[site_in_block] = has_site ? site : -1;
    }
    __syncthreads();

    // Where real `comp` of the upper (row even) or lower (row odd) half of row `row` of site `at`
    // goes in the fields.
    auto in_field = [&](int row, int comp, int at) {
        return aosoa_5d_idx(comp + NHalfColorSpinorReals * (row % 2), row / 2, Ls, at);
    };

    if constexpr (sizeof(Float) == 8) {
        const int warp = tid / 32;
        const int lane = tid % 32;
        const int warps = sites_in_block * Ls / 32;
        for (int strip = warp; strip < width / 8; strip += warps) {
            const int first_column = strip * 8;
            double sum[EightRowTiles][2];
            #pragma unroll
            for (int row_tile = 0; row_tile < EightRowTiles; ++row_tile) { 
                sum[row_tile][0] = 0.0; 
                sum[row_tile][1] = 0.0; 
            }
            for (int k_step = 0; k_step < m_row_stride; k_step += 4) {
                const int k = k_step + lane % 4;
                const int k_in = (k < rows) ? k : rows - 1;
                const double read = tile[k_in * width + ((first_column + lane / 4) ^ (8 * (k_in & 1)))];
                const double x_fragment = (k < rows) ? read : 0.0;
                #pragma unroll
                for (int row_tile = 0; row_tile < EightRowTiles; ++row_tile) {
                    const int row = row_tile * 8 + lane / 4;
                    const double m_fragment = m_shared[row * m_shared_row_stride + (k ^ (4 * (row % 4)))];

                    // D = A B + C with C and D both the partial sum: "+d", read and written.
                    asm volatile(
                        "mma.sync.aligned.m8n8k4.row.col.f64.f64.f64.f64 {%0, %1}, {%2}, {%3}, {%0, %1};"
                        : "+d"(sum[row_tile][0]), "+d"(sum[row_tile][1])
                        : "d"(m_fragment), "d"(x_fragment));
                }
            }

            #pragma unroll
            for (int row_tile = 0; row_tile < EightRowTiles; ++row_tile) {
                const int row = row_tile * 8 + lane / 4;
                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const int column = first_column + (lane % 4) * 2 + i;
                    int at = blockIdx.x * sites_in_block + column % sites_in_block;
                    if constexpr (ComputedSites != AllSites) at = column_site[column % sites_in_block];
                    const bool written = (ComputedSites != AllSites) ? (at >= 0) : (at < sites);
                    if (row < rows && written) {
                        const int field_index = in_field(row, column / sites_in_block, at);
                        d_out[field_index] = (d_from != nullptr) ? d_from[field_index] - sum[row_tile][i] : sum[row_tile][i];
                    }
                }
            }
        }
    } else {
        // What the result is subtracted from, read before the product so that its latency
        // passes while the product is summed rather than after it.
        Float from_upper[NHalfColorSpinorReals], from_lower[NHalfColorSpinorReals];
        if (d_from != nullptr && has_site) {
            #pragma unroll
            for (int comp = 0; comp < NHalfColorSpinorReals; ++comp) {
                from_upper[comp] = d_from[in_field(2 * s_5th, comp, site)];
                from_lower[comp] = d_from[in_field(2 * s_5th + 1, comp, site)];
            }
        }

        Float upper[NHalfColorSpinorReals], lower[NHalfColorSpinorReals];
        #pragma unroll
        for (int comp = 0; comp < NHalfColorSpinorReals; ++comp) { upper[comp] = 0; lower[comp] = 0; }
        for (int k = 0; k < rows; ++k) {
            const Float m_upper = m_shared[(2 * s_5th) * m_row_stride + k], m_lower = m_shared[(2 * s_5th + 1) * m_row_stride + k];

            // With sites_in_block a multiple of 16 the swizzle flips bit 3 of site_in_block only:
            // (comp * sites_in_block + site_in_block) ^ 8 = comp * sites_in_block + (site_in_block ^ 8).
            // A fixed SitesInBlock then makes comp * sites_in_block an immediate offset of the load.
            constexpr bool split_swizzle = (SitesInBlock > 0 && SitesInBlock % 16 == 0);
            const int x_row = split_swizzle ? k * width + (site_in_block ^ (8 * (k & 1))) : k * width;
            #pragma unroll
            for (int comp = 0; comp < NHalfColorSpinorReals; ++comp) {
                const Float x = split_swizzle
                    ? tile[x_row + comp * sites_in_block]
                    : tile[x_row + ((comp * sites_in_block + site_in_block) ^ (8 * (k & 1)))];
                upper[comp] += m_upper * x;
                lower[comp] += m_lower * x;
            }
        }
        if (has_site) {
            #pragma unroll
            for (int comp = 0; comp < NHalfColorSpinorReals; ++comp) {
                const int upper_index = in_field(2 * s_5th, comp, site);
                const int lower_index = in_field(2 * s_5th + 1, comp, site);
                d_out[upper_index] = (d_from != nullptr) ? from_upper[comp] - upper[comp] : upper[comp];
                d_out[lower_index] = (d_from != nullptr) ? from_lower[comp] - lower[comp] : lower[comp];
            }
        }
    }
}

} // namespace bridge_cuda

#endif // BRIDGE_CUDA_FERMION_FIFTH_GEMM_CUH
