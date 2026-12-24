#ifndef BRIDGE_CUDA_MULTIGRID_INTERPOLATION_CUH
#define BRIDGE_CUDA_MULTIGRID_INTERPOLATION_CUH

#include "../base/types.h"
#include "../base/constant.h"
#include "../base/field_layout.cuh"
#include "../fermion/hops.cuh"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_pipeline.h>

// The prolongation P of the multigrid of domain-wall fermions and its adjoint.
//
// The aggregates keep the whole fifth dimension and are split by the chirality of
// Gamma_5 = gamma_5 R (R reverses the fifth dimension): with n test vectors a coarse site has
// 2 n complex numbers, number c n + i for test vector i and chirality c (0 positive; in the
// code test_vectors is n, chirality_part is c, s_5th the fifth coordinate and spin the spin). P is
// stored folded: of test vector i and chirality c at a fine site the spinors at s < Ls/2 only
// (12 Ls reals, kept_reals in the code), those at Ls - 1 - s following from Gamma_5. A
// four-dimensional field (Ls = 1, the Wilson and clover multigrid, Gamma_5 = gamma_5) is folded
// in spin instead: a vector of
// chirality c is (1 + c gamma_5) v, whose spins 2 and 3 are c times its spins 0 and 1
// (gamma_5 = [[0, 1], [1, 0]]), so the 12 reals of spins 0 and 1 are kept, the same formula
// with s = Ls - 1 - s = 0 and the kept entries those of spins 0 and 1:
//
//   d_p[((x n + i) 2 + c) 12 Ls + 24 s + 2 (color + 3 spin) + ri],   x a site of the whole lattice,
//
// in single precision, or in half precision (`Stored`: float or __half), which halves what is
// the largest thing a multigrid keeps; the coarse operator is built from P as it is stored, so
// the correction stays the Galerkin one. gamma_5 has one entry in a row:
// (gamma_5 w)_a = sign[a] w_(col[a]).
//
// A coarse field has complex number q = X dim + k of coarse site X at real_part_index(q) (real
// part) and that + WarpSize (imaginary part) of its vector: blocks of WarpSize real parts and WarpSize imaginary
// parts, as linalg/blas.cuh takes them; complex_field_reals reals to a vector, the vectors one after
// the other. The fine fields are those of fermion/hops.cuh, on the whole lattice (even_odd < 0)
// or on the even or the odd sites: then only those sites of an aggregate take part.

namespace bridge_cuda {

struct FoldGeometry {
    int nx, ny, nz, nt;
    int Ls;
    int even_odd;
    int col[NSpin];
    int sign[NSpin];
    // neighbor >= 0: the field is the face of neighbor term `neighbor` of the aggregates of `block` sites, on the
    // face lattice (fermion/hops.cuh, index_in_aggregate_face), for the field on the whole lattice
    // that is zero off the face; only the sites of the face are read. neighbor < 0: all sites.
    int neighbor;
    int block[NDim];
};

__device__ __forceinline__ float from_stored(float x) { return x; }
__device__ __forceinline__ float from_stored(__half x) { return __half2float(x); }
__device__ __forceinline__ void to_stored(float& slot, float x) { slot = x; }
__device__ __forceinline__ void to_stored(__half& slot, float x) { slot = __float2half(x); }

// Entry a of one of the arrays of FoldGeometry, without indexing it at run time: an index known
// only at run time puts the whole struct (a kernel argument) on the stack, in local memory
// (fold_restrict_tiled_kernel had a 96-byte stack frame and 0.5 GB of local loads a launch).
__device__ __forceinline__ int fold_pick(const int (&v)[NDim], int a) {
    return a == 0 ? v[0] : a == 1 ? v[1] : a == 2 ? v[2] : v[3];
}

// The face of neighbor term g.neighbor (fermion/hops.cuh: on_aggregate_face, index_in_aggregate_face) with
// fold_pick for the entries, so that no array is indexed at run time: whether site xc is on it,
// and if so its number on the face lattice in `at`.
__device__ __forceinline__ bool fold_face_site(const int (&xc)[NDim], const FoldGeometry& g, int& at) {
    const int mu = g.neighbor % 4;
    const int b = fold_pick(g.block, mu);
    const int x = fold_pick(xc, mu);
    if (x % b != (g.neighbor < 4 ? b - 1 : 0)) return false;
    const int f[NDim] = {mu == 0 ? x / b : xc[0], mu == 1 ? x / b : xc[1],
                      mu == 2 ? x / b : xc[2], mu == 3 ? x / b : xc[3]};
    const int d[NDim] = {mu == 0 ? g.nx / b : g.nx, mu == 1 ? g.ny / b : g.ny,
                      mu == 2 ? g.nz / b : g.nz, mu == 3 ? g.nt / b : g.nt};
    at = coords_to_site(f, d);
    return true;
}

// Sites of the fields a kernel below reads: the face lattice of g.neighbor, the even or the odd sites
// or the whole lattice.
__device__ __forceinline__ int fold_fine_sites(const FoldGeometry& g) {
    const int whole = g.nx * g.ny * g.nz * g.nt;
    if (g.neighbor >= 0) return whole / fold_pick(g.block, g.neighbor % 4);
    return g.even_odd != WholeLattice ? whole / 2 : whole;
}

// The complex number (re, im) of P at p, an even index: one 4-byte (half) or 8-byte (float) load.
template <typename Float>
__device__ __forceinline__ void fold_load_pair(const __half* p, Float& re, Float& im) {
    const __half2 h = *reinterpret_cast<const __half2*>(p);
    re = __low2float(h);
    im = __high2float(h);
}
template <typename Float>
__device__ __forceinline__ void fold_load_pair(const float* p, Float& re, Float& im) {
    const float2 f = *reinterpret_cast<const float2*>(p);
    re = f.x;
    im = f.y;
}

// FoldPerThread = 8 complex numbers of P from p (16-byte aligned) in 16-byte words: two of half
// precision, four of single.
template <typename Float>
__device__ __forceinline__ void fold_load_eight(const __half* p, Float (&re)[8], Float (&im)[8]) {
    #pragma unroll
    for (int w = 0; w < 2; ++w) {
        const uint4 word = reinterpret_cast<const uint4*>(p)[w];
        const unsigned parts[4] = {word.x, word.y, word.z, word.w};
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const __half2 h = *reinterpret_cast<const __half2*>(&parts[j]);
            re[4 * w + j] = __low2float(h);
            im[4 * w + j] = __high2float(h);
        }
    }
}
template <typename Float>
__device__ __forceinline__ void fold_load_eight(const float* p, Float (&re)[8], Float (&im)[8]) {
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
        const float4 word = reinterpret_cast<const float4*>(p)[w];
        re[2 * w] = word.x;
        im[2 * w] = word.y;
        re[2 * w + 1] = word.z;
        im[2 * w + 1] = word.w;
    }
}

// Reading P is most of what the two kernels below cost: a thread reads its part of P once
// for up to FoldVectors vectors of the fields, blockIdx.y the group of vectors.
constexpr int FoldVectors = 8;

// -------------------------------------------------------------------------
// coarse = P^dag fine, by GridStride over (coarse site, component).
// d_sites: the block_volume sites (of the whole lattice) of every coarse site.
// A field of g.neighbor is the face of that neighbor term (FoldGeometry), read at its own numbering.
// -------------------------------------------------------------------------
template <typename Float, typename Stored>
__global__ void fold_restrict_kernel(
    Float* __restrict__ d_coarse,
    const Float* __restrict__ d_fine,
    const Stored* __restrict__ d_p,
    const unsigned* __restrict__ d_sites,
    int n_coarse, int block_volume, int test_vectors, int vectors,
    FoldGeometry g)
{
    const int dim = 2 * test_vectors;
    for (const size_t index : GridStride(static_cast<size_t>(n_coarse) * dim)) {
        const int X = index / dim;
        const int k = index % dim;
        const int chirality_part = k / test_vectors;
        const int i = k % test_vectors;
        const int Ls = g.Ls, kept_reals = NHalfColorSpinorReals * Ls;
        const bool half_lattice = (g.even_odd != WholeLattice);
        const int sites = fold_fine_sites(g);
        const int first = blockIdx.y * FoldVectors;
        const int count = (vectors - first < FoldVectors) ? vectors - first : FoldVectors;
        const size_t fine_reals = floats_per_vector(sites, Ls);
        const Float* fine = d_fine + first * fine_reals;
        const Float chirality = (chirality_part == 0) ? static_cast<Float>(1.0) : static_cast<Float>(-1.0);

        Float zr[FoldVectors], zi[FoldVectors];
        #pragma unroll
        for (int v = 0; v < FoldVectors; ++v) {
            zr[v] = 0;
            zi[v] = 0;
        }
        for (int j = 0; j < block_volume; ++j) {
            const int x = d_sites[static_cast<size_t>(X) * block_volume + j];
            int at = x;
            if (half_lattice || g.neighbor >= 0) {
                int xc[NDim];
                const int dims[NDim] = {g.nx, g.ny, g.nz, g.nt};
                site_to_coords(x, xc, dims);
                if (half_lattice) {
                    if (((xc[0] + xc[1] + xc[2] + xc[3]) & 1) != g.even_odd) continue;
                    at = xc[0] / 2 + (g.nx / 2) * (x / g.nx);
                }
                if (g.neighbor >= 0 && !fold_face_site(xc, g, at)) continue;
            }
            const Stored* b = d_p + ((static_cast<size_t>(x) * test_vectors + i) * 2 + chirality_part) * kept_reals;

            // The kept numbers in order: s, spin, color (Ls = 1: the spins 0 and 1 of s = 0,
            // whose mirrors col[a] are 2 and 3 of the same s; see the top of the file).
            for (int e = 0; e < kept_reals; e += NComplex) {
                const int s_5th = e / NColorSpinorReals, spin = (e % NColorSpinorReals) / (NComplex * NColor);
                const int color = (e % NColorSpinorReals) / NComplex % NColor;
                const Float sign = chirality * fold_pick(g.sign, spin);
                const Float br = from_stored(b[e]), bi = from_stored(b[e + 1]);
                const int near_r = aosoa_5d_spinor_idx(color, spin, 0, s_5th, Ls, at);
                const int near_i = aosoa_5d_spinor_idx(color, spin, 1, s_5th, Ls, at);
                const int far_r = aosoa_5d_spinor_idx(color, fold_pick(g.col, spin), 0, Ls - 1 - s_5th, Ls, at);
                const int far_i = aosoa_5d_spinor_idx(color, fold_pick(g.col, spin), 1, Ls - 1 - s_5th, Ls, at);
                for (int v = 0; v < count; ++v) {
                    // f_s + or - gamma_5 f_(Ls-1-s)
                    const Float* f = fine + v * fine_reals;
                    const Float fr = f[near_r] + sign * f[far_r];
                    const Float fi = f[near_i] + sign * f[far_i];
                    zr[v] += br * fr + bi * fi;
                    zi[v] += br * fi - bi * fr;
                }
            }
        }
        const size_t q = real_part_index(static_cast<size_t>(X) * dim + k);
        for (int v = 0; v < count; ++v) {
            Float* coarse = d_coarse + (first + v) * complex_field_reals(n_coarse, dim);
            coarse[q] = zr[v];
            coarse[q + WarpSize] = zi[v];
        }
    }
}

// -------------------------------------------------------------------------
// coarse = P^dag fine as fold_restrict_kernel, with P read coalesced: a block for each coarse
// site and each `chunk` of the dim rows of P (blockIdx.z; one chunk of all dim rows where dim
// is at most 256, so that a block has at most 256 threads), `groups` = blockDim.x / chunk of its
// fine sites at a time. Row 2 i + c of P gives output k = c n + i; with one chunk thread
// (group, k) takes output k, with several thread (group, r) row row0 + r (row0 = blockIdx.z
// chunk). A row is summed in the same order whatever the chunk, so the result does not depend
// on it. The block reads the P of those
// sites (dim rows of `kept_reals` numbers each, one after the other in d_p) in 16-byte words into
// shared memory, its rows fold_row_stride apart so that the threads of a warp, one row each,
// read different banks; and the fine spinors of the sites folded by chirality,
// f_s +- gamma_5 f_(Ls-1-s), which every thread of a group reads alike. Thread (group, k) adds
// row k against them; at the end the groups are added in order, so the result does not depend
// on the timing.
//
// Shared memory: groups dim fold_row_stride Stored, then groups `per_site` 2 kept Float (the
// folded fine fields of up to `per_site` vectors), then the active sites (x and its index in
// the field) of the coarse site: fold_restrict_shared.
// -------------------------------------------------------------------------
template <typename Stored>
__host__ __device__ __forceinline__ int fold_row_stride(int kept_reals)
{
    // An odd number of 4-byte words: kept is a multiple of 24.
    return sizeof(Stored) == 2 ? kept_reals + 2 : kept_reals + 1;
}

__host__ __device__ __forceinline__ size_t fold_align(size_t bytes) { return (bytes + 15) / 16 * 16; }

// The first part: P of `groups` sites, which at the end holds the sums of the groups.
template <typename Float, typename Stored>
__host__ __device__ __forceinline__ size_t fold_restrict_p_bytes(int groups, int dim, int kept_reals)
{
    const size_t p = static_cast<size_t>(groups) * dim * fold_row_stride<Stored>(kept_reals) * sizeof(Stored);
    const size_t sums = static_cast<size_t>(groups) * dim * FoldVectors * 2 * sizeof(Float);
    return fold_align(p > sums ? p : sums);
}

template <typename Float, typename Stored>
__host__ __device__ __forceinline__ size_t fold_restrict_shared(int groups, int dim, int kept_reals, int per_site, int block_volume)
{
    return fold_restrict_p_bytes<Float, Stored>(groups, dim, kept_reals) +
           fold_align(static_cast<size_t>(groups) * per_site * 2 * kept_reals * sizeof(Float)) +
           static_cast<size_t>(2) * block_volume * sizeof(int);
}


// The sites of aggregate X that take part, in their order: their numbers on the whole lattice and
// in the field. Run by the threads of warp 0, 32 sites at a time.
__device__ __forceinline__ void fold_active_sites(
    int* active_x, int* active_at, int& n_active, const unsigned* d_sites, int X, int block_volume, const FoldGeometry& g)
{
    const int lane = threadIdx.x;
    const bool half_lattice = (g.even_odd != WholeLattice);
    int found = 0;
    for (int base = 0; base < block_volume; base += WarpSize) {
        const int j = base + lane;
        bool take = false;
        int x = 0, at = 0;
        if (j < block_volume) {
            x = d_sites[static_cast<size_t>(X) * block_volume + j];
            at = x;
            take = true;
            if (half_lattice || g.neighbor >= 0) {
                int xc[NDim];
                const int dims[NDim] = {g.nx, g.ny, g.nz, g.nt};
                site_to_coords(x, xc, dims);
                if (half_lattice) {
                    take = ((xc[0] + xc[1] + xc[2] + xc[3]) & 1) == g.even_odd;
                    at = xc[0] / 2 + (g.nx / 2) * (x / g.nx);
                }
                if (take && g.neighbor >= 0) take = fold_face_site(xc, g, at);
            }
        }
        const unsigned mask = __ballot_sync(0xffffffffu, take);
        if (take) {
            const int to = found + __popc(mask & ((1u << lane) - 1u));
            active_x[to] = x;
            active_at[to] = at;
        }
        found += __popc(mask);
    }
    if (lane == 0) n_active = found;
}

template <typename Float, typename Stored, bool Chunked>
__global__ void fold_restrict_tiled_kernel(
    Float* __restrict__ d_coarse,
    const Float* __restrict__ d_fine,
    const Stored* __restrict__ d_p,
    const unsigned* __restrict__ d_sites,
    int n_coarse, int block_volume, int test_vectors, int vectors, int per_site, int chunk_rows,
    FoldGeometry g)
{
    // The block's shared memory sized at launch. Bytes, because every extern shared array of a
    // file is one array whatever its type, and the templates use it as float or double.
    extern __shared__ __align__(16) unsigned char dynamic_shmem[];
    const int dim = 2 * test_vectors;
    const int Ls = g.Ls;
    const int kept_reals = NHalfColorSpinorReals * Ls;

    // Without Chunked the chunk is all dim rows, known to the compiler as such.
    const int chunk = Chunked ? chunk_rows : dim;
    const int groups = blockDim.x / chunk, stride = fold_row_stride<Stored>(kept_reals);
    const int tid = threadIdx.x;
    const int slot = tid / chunk;
    const int r = tid % chunk;
    const int row0 = Chunked ? blockIdx.z * chunk : 0;
    const int rows_here = Chunked ? ((dim - row0 < chunk) ? dim - row0 : chunk) : dim;

    // One chunk: thread r gives output k = r (row 2 (r mod n) + r / n), which reads the rows of
    // P two apart; several chunks: the rows of the chunk in order.
    const int row = Chunked ? row0 + r : 2 * (r % test_vectors) + r / test_vectors;
    const int chirality_part = row % 2;
    const int i = row / 2;
    const int k = chirality_part * test_vectors + i;
    const int local = row - row0;
    const int X = blockIdx.x;
    const int sites = fold_fine_sites(g);
    const int first = blockIdx.y * FoldVectors;
    const int count = (vectors - first < FoldVectors) ? vectors - first : FoldVectors;
    const size_t fine_reals = floats_per_vector(sites, Ls);
    const Float* fine = d_fine + first * fine_reals;

    Stored* p_sh = reinterpret_cast<Stored*>(dynamic_shmem);
    const size_t p_bytes = fold_restrict_p_bytes<Float, Stored>(groups, chunk, kept_reals);
    Float* f_sh = reinterpret_cast<Float*>(dynamic_shmem + p_bytes);
    const size_t f_bytes = fold_align(static_cast<size_t>(groups) * per_site * 2 * kept_reals * sizeof(Float));
    int* active_x = reinterpret_cast<int*>(dynamic_shmem + p_bytes + f_bytes);
    int* active_at = active_x + block_volume;
    __shared__ int n_active;

    if (tid < WarpSize) fold_active_sites(active_x, active_at, n_active, d_sites, X, block_volume, g);
    __syncthreads();

    Float zr[FoldVectors], zi[FoldVectors];
    #pragma unroll
    for (int v = 0; v < FoldVectors; ++v) {
        zr[v] = 0;
        zi[v] = 0;
    }
    constexpr int per_word = 16 / sizeof(Stored);
    const int words = rows_here * kept_reals / per_word;
    for (int a0 = 0; a0 < n_active; a0 += groups) {
        const int here = (n_active - a0 < groups) ? n_active - a0 : groups;

        // P of the sites, a 16-byte word at a time, copied to shared memory without going
        // through registers (cp.async), so that all of a thread's copies are in flight at once
        // and the folding of the fine fields below runs while they arrive. The rows are 4-byte
        // aligned (stride and col even for half precision): four 4-byte copies a word.
        for (int w = tid; w < here * words; w += blockDim.x) {
            const int s_slot = w / words, word = w % words;
            const size_t x = active_x[a0 + s_slot];
            const unsigned* from = reinterpret_cast<const unsigned*>(
                reinterpret_cast<const uint4*>(d_p + (x * dim + row0) * kept_reals) + word);
            const int e0 = word * per_word;
            const int rr = e0 / kept_reals;
            const int col = e0 % kept_reals;
            unsigned* to = reinterpret_cast<unsigned*>(p_sh + (static_cast<size_t>(s_slot) * chunk + rr) * stride + col);
            #pragma unroll
            for (int m = 0; m < 4; ++m) __pipeline_memcpy_async(to + m, from + m, sizeof(unsigned));
        }
        __pipeline_commit();

        // The fine fields folded by chirality.
        for (int w = tid; w < here * count * kept_reals; w += blockDim.x) {
            const int s_slot = w / (count * kept_reals), rest = w % (count * kept_reals);
            const int v = rest / kept_reals, e = rest % kept_reals;
            const int at = active_at[a0 + s_slot];
            const int s_5th = e / NColorSpinorReals;
            const int q = (e % NColorSpinorReals) / NComplex;
            const int ri = e % 2;
            const int spin = q / NColor;
            const int color = q % NColor;
            const Float* f = fine + v * fine_reals;
            const Float near = f[aosoa_5d_spinor_idx(color, spin, ri, s_5th, Ls, at)];
            const Float far = fold_pick(g.sign, spin) * f[aosoa_5d_spinor_idx(color, fold_pick(g.col, spin), ri, Ls - 1 - s_5th, Ls, at)];
            Float* to = f_sh + ((static_cast<size_t>(s_slot) * per_site + v) * 2) * kept_reals + e;
            to[0] = near + far;
            to[kept_reals] = near - far;
        }

        __pipeline_wait_prior(0);
        __syncthreads();
        if (slot < here && r < rows_here) {
            const Stored* b = p_sh + (static_cast<size_t>(slot) * chunk + local) * stride;
            const Float* fs = f_sh + (static_cast<size_t>(slot) * per_site * 2 + chirality_part) * kept_reals;
            for (int e = 0; e < kept_reals; e += 2) {
                const Float br = from_stored(b[e]), bi = from_stored(b[e + 1]);
                #pragma unroll
                for (int v = 0; v < FoldVectors; ++v) {
                    if (v < count) {
                        const Float fr = fs[v * 2 * kept_reals + e], fi = fs[v * 2 * kept_reals + e + 1];
                        zr[v] += br * fr + bi * fi;
                        zi[v] += br * fi - bi * fr;
                    }
                }
            }
        }
        __syncthreads();
    }

    // The groups added in order, through the space of P.
    Float* part = reinterpret_cast<Float*>(dynamic_shmem);
    if (slot < groups && r < rows_here) {
        #pragma unroll
        for (int v = 0; v < FoldVectors; ++v) {
            if (v < count) {
                part[((static_cast<size_t>(slot) * chunk + r) * FoldVectors + v) * 2] = zr[v];
                part[((static_cast<size_t>(slot) * chunk + r) * FoldVectors + v) * 2 + 1] = zi[v];
            }
        }
    }
    __syncthreads();
    if (slot == 0 && r < rows_here) {
        const size_t q = real_part_index(static_cast<size_t>(X) * dim + k);
        for (int v = 0; v < count; ++v) {
            Float re = 0, im = 0;
            for (int s_slot = 0; s_slot < groups; ++s_slot) {
                re += part[((static_cast<size_t>(s_slot) * chunk + r) * FoldVectors + v) * 2];
                im += part[((static_cast<size_t>(s_slot) * chunk + r) * FoldVectors + v) * 2 + 1];
            }
            Float* coarse = d_coarse + (first + v) * complex_field_reals(n_coarse, dim);
            coarse[q] = re;
            coarse[q + WarpSize] = im;
        }
    }
}

// -------------------------------------------------------------------------
// coarse = P^dag fine in single precision from P in half precision, on the tensor cores.
//
// A row of P and a folded fine vector have kept_reals / 2 complex entries p_e and f_e a site, and
//
//   Re z = sum_e (Re p_e Re f_e + Im p_e Im f_e),   Im z = sum_e (Re p_e Im f_e - Im p_e Re f_e),
//
// which is one real matrix product: a row (Re p_e, Im p_e) of P times two columns for each
// vector, (Re f_e, Im f_e) for Re z and (Im f_e, -Re f_e) for Im z. The product is
//
//   D (16 x 8) += A (16 x 8) B (8 x 8),   mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32,
//
// with sixteen rows of P, four vectors and four complex entries; fifth_gemm_tf32_kernel says which
// thread holds which element. The order of the eight products is free, so elements i and i + 4
// are the real and the imaginary part of entry i: a thread then reads both in one word.
//
// TF32 has ten bits of mantissa, as half precision has, so P is exact. A fine number f is not. It
// goes in as two, h = tf32(f) and tf32(f - h), where f - h is exact, so that what is left out is
// about 2^-22 f.
//
// The mma cuts its sums off where an addition rounds, so every one errs the same way, and the
// error grew with the number of terms to 1e-4 on an aggregate of 4^4 sites. The mma therefore sums one
// site, and an ordinary addition adds the sites.
//
// A block for each (coarse site, group of 4 VectorTiles vectors), a warp for each (chirality,
// sixteen test vectors). The block takes FoldMmaSites fine sites at a time: P goes into shared
// memory by cp.async, 16 bytes a copy, the rows of a chirality together, and the fine spinors
// folded by chirality. Rows of P and vectors that are not there are zero, so no thread branches
// before the mma. Every warp adds the sites in the same order, so the result does not depend on
// the timing.
//
// Banks: the 32 threads of a warp read eight rows of four words of P at once, and four vectors of
// eight words. The rows are an odd multiple of 4 words apart and the vectors an odd multiple of 8, so
// that the 32 words are in the 32 banks.
//
// Ls is even (a row of P is whole 16-byte words) and there are at most 64 test vectors (8 warps).
// -------------------------------------------------------------------------
constexpr int FoldMmaSites = 2;
constexpr int FoldMmaVectors = 4;

__device__ __forceinline__ unsigned fold_to_tf32(float x) {
    unsigned rounded;
    asm volatile("cvt.rna.tf32.f32 %0, %1;" : "=r"(rounded) : "f"(x));
    return rounded;
}

// Rows of P of a chirality in shared memory: whole tiles of sixteen.
__host__ __device__ __forceinline__ int fold_mma_rows(int test_vectors) { return (test_vectors + 15) / 16 * 16; }

// 4-byte words from a row of P (kept_reals / 2 words) to the next, and from a vector to the next.
__host__ __device__ __forceinline__ int fold_mma_p_stride(int kept_reals) { return (kept_reals / 8 | 1) * 4; }
__host__ __device__ __forceinline__ int fold_mma_fine_stride(int kept_reals) { return ((kept_reals + 7) / 8 | 1) * 8; }

__host__ __device__ __forceinline__ size_t fold_mma_p_bytes(int test_vectors, int kept_reals) {
    return static_cast<size_t>(FoldMmaSites) * 2 * fold_mma_rows(test_vectors) * fold_mma_p_stride(kept_reals) * 4;
}
__host__ __device__ __forceinline__ size_t fold_mma_shared(int test_vectors, int kept_reals, int vector_tiles, int block_volume) {
    return fold_mma_p_bytes(test_vectors, kept_reals)
         + static_cast<size_t>(FoldMmaSites) * 2 * vector_tiles * FoldMmaVectors * fold_mma_fine_stride(kept_reals) * 4
         + static_cast<size_t>(2) * block_volume * sizeof(int);
}

template <int VectorTiles>
__global__ void fold_restrict_mma_kernel(
    float* __restrict__ d_coarse,
    const float* __restrict__ d_fine,
    const __half* __restrict__ d_p,
    const unsigned* __restrict__ d_sites,
    int n_coarse, int block_volume, int test_vectors, int vectors,
    FoldGeometry g)
{
    extern __shared__ __align__(16) unsigned char dynamic_shmem[];
    constexpr int Vectors = VectorTiles * FoldMmaVectors;
    const int dim = 2 * test_vectors;
    const int Ls = g.Ls;
    const int kept_reals = NHalfColorSpinorReals * Ls;
    const int entries = kept_reals / 2;
    const int rows = fold_mma_rows(test_vectors);
    const int p_stride = fold_mma_p_stride(kept_reals), fine_stride = fold_mma_fine_stride(kept_reals);
    const int tid = threadIdx.x;
    const int X = blockIdx.x;
    const int first = blockIdx.y * Vectors;
    const int count = (vectors - first < Vectors) ? vectors - first : Vectors;
    const size_t fine_reals = floats_per_vector(fold_fine_sites(g), Ls);
    const float* fine = d_fine + first * fine_reals;

    // Row i of chirality c at slot s: p_sh + ((2 s + c) rows + i) p_stride. Vector v folded with
    // chirality c: f_sh + ((2 s + c) Vectors + v) fine_stride.
    unsigned* p_sh = reinterpret_cast<unsigned*>(dynamic_shmem);
    float* f_sh = reinterpret_cast<float*>(dynamic_shmem + fold_mma_p_bytes(test_vectors, kept_reals));
    int* active_x = reinterpret_cast<int*>(f_sh + FoldMmaSites * 2 * Vectors * fine_stride);
    int* active_at = active_x + block_volume;
    __shared__ int n_active;
    if (tid < WarpSize) fold_active_sites(active_x, active_at, n_active, d_sites, X, block_volume, g);

    // Zero, for the rows and the vectors that are not there.
    for (int w = tid; w < FoldMmaSites * 2 * rows * p_stride; w += blockDim.x) p_sh[w] = 0;
    for (int w = tid; w < FoldMmaSites * 2 * Vectors * fine_stride; w += blockDim.x) f_sh[w] = 0;
    __syncthreads();

    // The rows this warp makes, and the elements of the mma this thread holds.
    const int warp = tid / WarpSize, lane = tid % WarpSize;
    const int group = lane / 4, in_group = lane % 4;
    const int chirality_part = warp / (rows / 16);
    const int first_row = warp % (rows / 16) * 16;
    float sum[VectorTiles][4];
    #pragma unroll
    for (int tile = 0; tile < VectorTiles; ++tile) {
        #pragma unroll
        for (int element = 0; element < 4; ++element) sum[tile][element] = 0.0f;
    }

    const int words_in_row = kept_reals / 8;
    for (int a0 = 0; a0 < n_active; a0 += FoldMmaSites) {
        const int here = (n_active - a0 < FoldMmaSites) ? n_active - a0 : FoldMmaSites;

        // P of the sites, 16 bytes a copy.
        for (int w = tid; w < here * dim * words_in_row; w += blockDim.x) {
            const int word = w % words_in_row;
            const int row = w / words_in_row % dim;
            const int slot = w / words_in_row / dim;
            const size_t x = active_x[a0 + slot];
            const __half* from = d_p + (x * dim + row) * kept_reals + word * 8;
            unsigned* to = p_sh + ((2 * slot + row % 2) * rows + row / 2) * p_stride + word * 4;
            __pipeline_memcpy_async(to, from, 16);
        }
        __pipeline_commit();

        // The fine fields folded by chirality.
        for (int w = tid; w < here * count * kept_reals; w += blockDim.x) {
            const int e = w % kept_reals;
            const int v = w / kept_reals % count;
            const int slot = w / kept_reals / count;
            const int at = active_at[a0 + slot];
            const int s_5th = e / NColorSpinorReals;
            const int q = (e % NColorSpinorReals) / NComplex;
            const int ri = e % 2;
            const int spin = q / NColor;
            const int color = q % NColor;
            const float* f = fine + v * fine_reals;
            const float near = f[aosoa_5d_spinor_idx(color, spin, ri, s_5th, Ls, at)];
            const float far = fold_pick(g.sign, spin) * f[aosoa_5d_spinor_idx(color, fold_pick(g.col, spin), ri, Ls - 1 - s_5th, Ls, at)];
            float* to = f_sh + (2 * slot * Vectors + v) * fine_stride + e;
            to[0] = near + far;
            to[Vectors * fine_stride] = near - far;
        }
        __pipeline_wait_prior(0);
        __syncthreads();

        for (int slot = 0; slot < here; ++slot) {
            const unsigned* p_upper = p_sh + ((2 * slot + chirality_part) * rows + first_row + group) * p_stride + in_group;
            const unsigned* p_lower = p_upper + 8 * p_stride;
            const float* f = f_sh + ((2 * slot + chirality_part) * Vectors + group / 2) * fine_stride + 2 * in_group;
            float site_sum[VectorTiles][4];
            #pragma unroll
            for (int tile = 0; tile < VectorTiles; ++tile) {
                #pragma unroll
                for (int element = 0; element < 4; ++element) site_sum[tile][element] = 0.0f;
            }
            for (int e = 0; e < entries; e += 4) {
                const __half2 upper = *reinterpret_cast<const __half2*>(p_upper + e);
                const __half2 lower = *reinterpret_cast<const __half2*>(p_lower + e);
                const float a[4] = {__low2float(upper), __low2float(lower), __high2float(upper), __high2float(lower)};
                #pragma unroll
                for (int tile = 0; tile < VectorTiles; ++tile) {
                    const float2 z = *reinterpret_cast<const float2*>(f + tile * FoldMmaVectors * fine_stride + 2 * e);
                    float b[2] = {group % 2 ? z.y : z.x, group % 2 ? -z.x : z.y};
                    const unsigned high[2] = {fold_to_tf32(b[0]), fold_to_tf32(b[1])};
                    b[0] -= __uint_as_float(high[0]);
                    b[1] -= __uint_as_float(high[1]);
                    const unsigned low[2] = {fold_to_tf32(b[0]), fold_to_tf32(b[1])};
                    float* d = site_sum[tile];
                    #pragma unroll
                    for (int part = 0; part < 2; ++part) {
                        const unsigned* h = part ? high : low;
                        asm volatile(
                            "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
                            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                            : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                            : "r"(__float_as_uint(a[0])), "r"(__float_as_uint(a[1])),
                              "r"(__float_as_uint(a[2])), "r"(__float_as_uint(a[3])), "r"(h[0]), "r"(h[1]));
                    }
                }
            }
            #pragma unroll
            for (int tile = 0; tile < VectorTiles; ++tile) {
                #pragma unroll
                for (int element = 0; element < 4; ++element) sum[tile][element] += site_sum[tile][element];
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int tile = 0; tile < VectorTiles; ++tile) {
        const int v = tile * FoldMmaVectors + in_group;
        if (v >= count) continue;
        float* coarse = d_coarse + (first + v) * complex_field_reals(n_coarse, dim);
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int i = first_row + group + 8 * half;
            if (i >= test_vectors) continue;
            const size_t q = real_part_index(static_cast<size_t>(X) * dim + chirality_part * test_vectors + i);
            coarse[q] = sum[tile][2 * half];
            coarse[q + WarpSize] = sum[tile][2 * half + 1];
        }
    }
}

// -------------------------------------------------------------------------
// fine = P coarse, by GridStride over (fine site, s < Ls/2, spin, color); each writes the
// spinor at s and its mirror at Ls - 1 - s.
// d_coarse_of: the coarse site of every site of the whole lattice.
// -------------------------------------------------------------------------
template <typename Float, typename Stored>
__global__ void fold_prolong_kernel(
    Float* __restrict__ d_fine,
    const Float* __restrict__ d_coarse,
    const Stored* __restrict__ d_p,
    const unsigned* __restrict__ d_coarse_of,
    int n_coarse, int test_vectors, int vectors,
    FoldGeometry g)
{
    const int dim = 2 * test_vectors;
    const int Ls = g.Ls;
    const int kept_reals = NHalfColorSpinorReals * Ls;
    const int entries = 6 * Ls;
    const bool half_lattice = (g.even_odd != WholeLattice);
    const int sites = (half_lattice ? g.nx / 2 : g.nx) * g.ny * g.nz * g.nt;

    for (const size_t index : GridStride(static_cast<size_t>(sites) * entries)) {
        const int at = index / entries, e = index % entries;
        int x = at;
        if (half_lattice) {
            int xc[NDim];
            const int dims[NDim] = {g.nx, g.ny, g.nz, g.nt};
            half_site_to_coords(at, g.even_odd, xc, dims);
            x = coords_to_site(xc, dims);
        }

        const int first_vector = blockIdx.y * FoldVectors;
        const int count = (vectors - first_vector < FoldVectors) ? vectors - first_vector : FoldVectors;
        const size_t reals = complex_field_reals(n_coarse, dim);
        const Float* coarse = d_coarse + first_vector * reals;
        const size_t first = static_cast<size_t>(d_coarse_of[x]) * dim;

        // a_c = sum_i coefficient(c, i) b(i, c), for the two chiralities.
        Float ar[2][FoldVectors], ai[2][FoldVectors];
        #pragma unroll
        for (int chirality_part = 0; chirality_part < 2; ++chirality_part) {
            #pragma unroll
            for (int v = 0; v < FoldVectors; ++v) {
                ar[chirality_part][v] = 0;
                ai[chirality_part][v] = 0;
            }
            for (int i = 0; i < test_vectors; ++i) {
                const size_t q = real_part_index(first + chirality_part * test_vectors + i);
                Float br, bi;
                fold_load_pair(d_p + ((static_cast<size_t>(x) * test_vectors + i) * 2 + chirality_part) * kept_reals + 2 * e, br, bi);
                for (int v = 0; v < count; ++v) {
                    const Float cr = coarse[v * reals + q], ci = coarse[v * reals + q + WarpSize];
                    ar[chirality_part][v] += cr * br - ci * bi;
                    ai[chirality_part][v] += cr * bi + ci * br;
                }
            }
        }
        const int s_5th = e / (NColor * NSpin);
        const int spin = (e % (NColor * NSpin)) / NColor;
        const int color = e % NColor;

        // The mirror: gamma_5 (a_+ - a_-), whose row `to` takes this spin.
        int to = 0;
        #pragma unroll
        for (int row = 0; row < NSpin; ++row) {
            if (g.col[row] == spin) to = row;
        }
        const Float sign = fold_pick(g.sign, to);
        for (int v = 0; v < count; ++v) {
            Float* fine = d_fine + (first_vector + v) * floats_per_vector(sites, Ls);
            fine[aosoa_5d_spinor_idx(color, spin, 0, s_5th, Ls, at)] = ar[0][v] + ar[1][v];
            fine[aosoa_5d_spinor_idx(color, spin, 1, s_5th, Ls, at)] = ai[0][v] + ai[1][v];
            fine[aosoa_5d_spinor_idx(color, to, 0, Ls - 1 - s_5th, Ls, at)] = sign * (ar[0][v] - ar[1][v]);
            fine[aosoa_5d_spinor_idx(color, to, 1, Ls - 1 - s_5th, Ls, at)] = sign * (ai[0][v] - ai[1][v]);
        }
    }
}

// -------------------------------------------------------------------------
// fine = P coarse as fold_prolong_kernel, for one vector, with P read in 32-byte sectors and
// the fine field written whole: a block for each 32 sites of the fine field (one block of its
// layout, base/field_layout.cuh), thread (lane, k) for site lane and the FoldPerThread entries
// k FoldPerThread ... of its 6 Ls (s < Ls/2, spin, color). A thread reads its entries of P for
// every (i, c) at once, two 16-byte words of half precision; the results go into the shared
// memory in the order of the field, which the block then writes as one stretch in 16-byte
// words. The sums are those of
// fold_prolong_kernel in the same order. 6 Ls a multiple of FoldPerThread.
// Shared memory: 24 Ls WarpSize Float.
// -------------------------------------------------------------------------
constexpr int FoldPerThread = 8;   // fold_load_eight

template <typename Float, typename Stored>
__global__ void fold_prolong_tiled_kernel(
    Float* __restrict__ d_fine,
    const Float* __restrict__ d_coarse,
    const Stored* __restrict__ d_p,
    const unsigned* __restrict__ d_coarse_of,
    int n_coarse, int test_vectors,
    FoldGeometry g)
{
    extern __shared__ __align__(16) unsigned char dynamic_shmem[];
    Float* tile = reinterpret_cast<Float*>(dynamic_shmem);
    const int dim = 2 * test_vectors;
    const int Ls = g.Ls;
    const int kept_reals = NHalfColorSpinorReals * Ls;
    const bool half_lattice = (g.even_odd != WholeLattice);
    const int sites = (half_lattice ? g.nx / 2 : g.nx) * g.ny * g.nz * g.nt;
    // The threads of a site next to each other, so that a warp reads P of a few sites, each as
    // one stretch.
    const int per_site = blockDim.x / WarpSize;
    const int lane = threadIdx.x / per_site, k = threadIdx.x % per_site;
    const int at = blockIdx.x * WarpSize + lane;
    const int e0 = k * FoldPerThread;

    Float ar[2][FoldPerThread], ai[2][FoldPerThread];
    #pragma unroll
    for (int chirality_part = 0; chirality_part < 2; ++chirality_part) {
        #pragma unroll
        for (int j = 0; j < FoldPerThread; ++j) {
            ar[chirality_part][j] = 0;
            ai[chirality_part][j] = 0;
        }
    }

    if (at < sites) {
        int x = at;
        if (half_lattice) {
            int xc[NDim];
            const int dims[NDim] = {g.nx, g.ny, g.nz, g.nt};
            half_site_to_coords(at, g.even_odd, xc, dims);
            x = coords_to_site(xc, dims);
        }
        const size_t first = static_cast<size_t>(d_coarse_of[x]) * dim;
        #pragma unroll
        for (int chirality_part = 0; chirality_part < 2; ++chirality_part) {
            #pragma unroll 4
            for (int i = 0; i < test_vectors; ++i) {
                const size_t q = real_part_index(first + chirality_part * test_vectors + i);
                const Float cr = d_coarse[q], ci = d_coarse[q + WarpSize];
                const Stored* b = d_p + ((static_cast<size_t>(x) * test_vectors + i) * 2 + chirality_part) * kept_reals + 2 * e0;
                Float br[FoldPerThread], bi[FoldPerThread];
                fold_load_eight(b, br, bi);
                #pragma unroll
                for (int j = 0; j < FoldPerThread; ++j) {
                    ar[chirality_part][j] += cr * br[j] - ci * bi[j];
                    ai[chirality_part][j] += cr * bi[j] + ci * br[j];
                }
            }
        }
    }

    // Into the tile in the order of the field: row (s 24 + component), column lane.
    #pragma unroll
    for (int j = 0; j < FoldPerThread; ++j) {
        const int e = e0 + j;
        const int s_5th = e / (NColor * NSpin);
        const int spin = (e % (NColor * NSpin)) / NColor;
        const int color = e % NColor;
        int to = 0;
        #pragma unroll
        for (int row = 0; row < NSpin; ++row) {
            if (g.col[row] == spin) to = row;
        }
        const Float sign = fold_pick(g.sign, to);
        const int near = (s_5th * (NSpin * NColor * NComplex) + 2 * (color + NColor * spin)) * WarpSize + lane;
        const int far = ((Ls - 1 - s_5th) * (NSpin * NColor * NComplex) + 2 * (color + NColor * to)) * WarpSize + lane;
        tile[near] = ar[0][j] + ar[1][j];
        tile[near + WarpSize] = ai[0][j] + ai[1][j];
        tile[far] = sign * (ar[0][j] - ar[1][j]);
        tile[far + WarpSize] = sign * (ai[0][j] - ai[1][j]);
    }
    __syncthreads();

    // The block of the field, 16 bytes at a time (the sites past the last are zero).
    constexpr int per_word = 16 / sizeof(Float);
    const int words = Ls * (NSpin * NColor * NComplex) * WarpSize / per_word;
    Float* out = d_fine + static_cast<size_t>(blockIdx.x) * Ls * (NSpin * NColor * NComplex) * WarpSize;
    for (int w = threadIdx.x; w < words; w += blockDim.x) {
        reinterpret_cast<uint4*>(out)[w] = reinterpret_cast<const uint4*>(tile)[w];
    }
}

// -------------------------------------------------------------------------
// Making P. First the chirality parts (1 +- Gamma_5) v / 2 of the test vectors, as they are
// kept: vector blockIdx.y of the field d_fine on the whole lattice is test vector
// first + blockIdx.y. GridStride over (site, s < Ls/2, spin, color).
// -------------------------------------------------------------------------
template <typename Float, typename Stored>
__global__ void fold_fill_kernel(
    Stored* __restrict__ d_p,
    const Float* __restrict__ d_fine,
    int test_vectors, int first,
    FoldGeometry g)
{
    const int Ls = g.Ls;
    const int kept_reals = NHalfColorSpinorReals * Ls;
    const int entries = 6 * Ls;
    const int sites = g.nx * g.ny * g.nz * g.nt;
    for (const size_t index : GridStride(static_cast<size_t>(sites) * entries)) {
        const int x = index / entries, e = index % entries;
        const int s_5th = e / (NColor * NSpin);
        const int spin = (e % (NColor * NSpin)) / NColor;
        const int color = e % NColor;
        const Float* fine = d_fine + blockIdx.y * floats_per_vector(sites, Ls);
        #pragma unroll
        for (int ri = 0; ri < NComplex; ++ri) {
            // (Gamma_5 v)_s = gamma_5 v_(Ls-1-s)
            const Float near = fine[aosoa_5d_spinor_idx(color, spin, ri, s_5th, Ls, x)];
            const Float far = fold_pick(g.sign, spin) * fine[aosoa_5d_spinor_idx(color, fold_pick(g.col, spin), ri, Ls - 1 - s_5th, Ls, x)];
            Stored* b = d_p + (static_cast<size_t>(x) * test_vectors + first + blockIdx.y) * 2 * kept_reals + 2 * e + ri;
            to_stored(b[0], static_cast<float>(static_cast<Float>(0.5) * (near + far)));
            to_stored(b[kept_reals], static_cast<float>(static_cast<Float>(0.5) * (near - far)));
        }
    }
}

// -------------------------------------------------------------------------
// Then the parts of either chirality made orthonormal over every aggregate, by the modified
// Gram-Schmidt procedure in double precision, and scaled (P keeps half of the fifth
// dimension, which carries half of every inner product: scale = 1/sqrt(2)).
//
// A block of FoldThreads threads for each (coarse site first_site + blockIdx.x / 2,
// chirality blockIdx.x % 2). d_w: the vectors of the block in double precision, n vectors of
// block_volume * kept / 2 complex numbers for every block of threads. d_fail[blockIdx.x]: 0,
// or 1 + the first vector that is in the span of the earlier ones (the block then stops).
// -------------------------------------------------------------------------
constexpr int FoldThreads = 256;

template <typename Stored>
__global__ void fold_orthonormalize_kernel(
    Stored* __restrict__ d_p,
    double* __restrict__ d_w,
    const unsigned* __restrict__ d_sites,
    unsigned* __restrict__ d_fail,
    int first_site, int block_volume, int test_vectors, int kept_reals,
    double scale)
{
    __shared__ double sum_r[FoldThreads];
    __shared__ double sum_i[FoldThreads];
    const int tid = threadIdx.x;
    const int X = first_site + blockIdx.x / 2, c = blockIdx.x % 2;
    const int per_site = kept_reals / 2;
    const int dim = block_volume * per_site;
    double* w = d_w + static_cast<size_t>(blockIdx.x) * test_vectors * dim * 2;

    // Where complex number e of vector i of this block is in P.
    auto in_p = [&](int i, int e) {
        const size_t x = d_sites[static_cast<size_t>(X) * block_volume + e / per_site];
        return ((x * test_vectors + i) * 2 + c) * kept_reals + 2 * (e % per_site);
    };

    // The sum over the threads of (re, im), for all of them.
    auto total = [&](double& re, double& im) {
        sum_r[tid] = re;
        sum_i[tid] = im;
        __syncthreads();
        #pragma unroll
        for (int step = FoldThreads / 2; step > 0; step >>= 1) {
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
    auto norm = [&](const double* v) {
        double re = 0, im = 0;
        for (int e = tid; e < dim; e += FoldThreads) re += v[2 * e] * v[2 * e] + v[2 * e + 1] * v[2 * e + 1];
        total(re, im);
        return re;
    };

    for (int k = tid; k < test_vectors * dim; k += FoldThreads) {
        const size_t at = in_p(k / dim, k % dim);
        w[2 * k] = from_stored(d_p[at]);
        w[2 * k + 1] = from_stored(d_p[at + 1]);
    }
    if (tid == 0) d_fail[blockIdx.x] = 0;
    __syncthreads();

    for (int i = 0; i < test_vectors; ++i) {
        double* wi = w + static_cast<size_t>(i) * dim * 2;
        const double before = norm(wi);
        for (int j = 0; j < i; ++j) {
            const double* wj = w + static_cast<size_t>(j) * dim * 2;
            double re = 0, im = 0;
            for (int e = tid; e < dim; e += FoldThreads) {
                re += wj[2 * e] * wi[2 * e] + wj[2 * e + 1] * wi[2 * e + 1];
                im += wj[2 * e] * wi[2 * e + 1] - wj[2 * e + 1] * wi[2 * e];
            }
            total(re, im);
            for (int e = tid; e < dim; e += FoldThreads) {
                wi[2 * e] -= re * wj[2 * e] - im * wj[2 * e + 1];
                wi[2 * e + 1] -= re * wj[2 * e + 1] + im * wj[2 * e];
            }
            __syncthreads();
        }
        const double after = norm(wi);
        if (!(after > 1e-24 * before)) {
            if (tid == 0) d_fail[blockIdx.x] = i + 1;
            return;
        }
        const double factor = rsqrt(after);
        for (int e = tid; e < dim; e += FoldThreads) {
            wi[2 * e] *= factor;
            wi[2 * e + 1] *= factor;
        }
        __syncthreads();
    }

    for (int k = tid; k < test_vectors * dim; k += FoldThreads) {
        const size_t at = in_p(k / dim, k % dim);
        to_stored(d_p[at], static_cast<float>(scale * w[2 * k]));
        to_stored(d_p[at + 1], static_cast<float>(scale * w[2 * k + 1]));
    }
}

// -------------------------------------------------------------------------
// fold_orthonormalize_kernel by CholeskyQR2: twice, the Gram matrix G = W^dag W of the n
// vectors of a block, G = R^dag R (Cholesky), W = W R^-1. W is read twice a pass, where the
// modified Gram-Schmidt procedure reads it once for every pair of vectors. The
// result is the Q of W = Q R with the positive diagonal of R, which modified Gram-Schmidt
// gives too; only the rounding differs.
//
// The Cholesky factorization in double precision loses what Gram-Schmidt keeps when the vectors
// are nearly dependent (it squares their condition number). So where a pivot of the first pass
// is below 1e-12 of its diagonal element, the block leaves P alone and sets d_fail to
// FoldCholeskyFallback: then fold_orthonormalize_kernel is to be run again on these sites.
// Shared memory: fold_cholesky_shared(n).
// -------------------------------------------------------------------------
constexpr unsigned FoldCholeskyFallback = 0xffffffffu;
// The most vectors it takes (its shared memory), and the elements of a tile.
constexpr int FoldCholeskyMost = 48;
constexpr int FoldCholeskyTile = 32;
// Doubles per row of the tile: its 32 complex numbers and one more. In the Gram matrix the
// threads of a warp read element e of rows j, j + 1, ...; with rows of 64 doubles (512 bytes, a
// multiple of the 128 bytes of the 32 banks) all would be on the same banks, 32 threads to a
// bank. With 65, row j starts 2 j banks further: 16 places, two threads each, the least for
// 8 bytes a thread.
constexpr int FoldCholeskyTileRow = 2 * FoldCholeskyTile + 1;
__host__ __device__ __forceinline__ size_t fold_cholesky_shared(int test_vectors)
{
    // G (then R in its upper triangle), R^-1 (n x n complex each), the tile (n rows of
    // FoldCholeskyTileRow doubles), and a flag.
    return (static_cast<size_t>(4) * test_vectors * test_vectors + static_cast<size_t>(test_vectors) * FoldCholeskyTileRow) * sizeof(double) +
           sizeof(double);
}

template <typename Stored>
__global__ void fold_orthonormalize_cholesky_kernel(
    Stored* __restrict__ d_p,
    double* __restrict__ d_w,
    const unsigned* __restrict__ d_sites,
    unsigned* __restrict__ d_fail,
    int first_site, int block_volume, int test_vectors, int kept_reals,
    double scale)
{
    extern __shared__ __align__(16) unsigned char dynamic_shmem[];
    constexpr int tile = FoldCholeskyTile, tile_row = FoldCholeskyTileRow;
    double* g = reinterpret_cast<double*>(dynamic_shmem);         // n x n complex
    double* r_inv = g + 2 * test_vectors * test_vectors;                                // n x n complex
    double* w_tile = r_inv + 2 * test_vectors * test_vectors;                                // n rows of tile_row doubles
    int* flag = reinterpret_cast<int*>(w_tile + test_vectors * tile_row);
    const int tid = threadIdx.x, threads = blockDim.x;
    const int X = first_site + blockIdx.x / 2, c = blockIdx.x % 2;
    const int per_site = kept_reals / 2;
    const int dim = block_volume * per_site;
    double* w = d_w + static_cast<size_t>(blockIdx.x) * test_vectors * dim * 2;
    auto in_p = [&](int i, int e) {
        const size_t x = d_sites[static_cast<size_t>(X) * block_volume + e / per_site];
        return ((x * test_vectors + i) * 2 + c) * kept_reals + 2 * (e % per_site);
    };
    auto W = [&](int i, int e) { return w + 2 * (static_cast<size_t>(i) * dim + e); };

    // The tile of the elements from e0 on, `here` of them, of every vector.
    auto load_tile = [&](int e0, int here) {
        for (int k = tid; k < test_vectors * tile; k += threads) {
            const int i = k / tile, e = k % tile;
            w_tile[i * tile_row + 2 * e] = (e < here) ? W(i, e0 + e)[0] : 0.0;
            w_tile[i * tile_row + 2 * e + 1] = (e < here) ? W(i, e0 + e)[1] : 0.0;
        }
    };
    for (int k = tid; k < test_vectors * dim; k += threads) {
        const size_t at = in_p(k / dim, k % dim);
        w[2 * k] = from_stored(d_p[at]);
        w[2 * k + 1] = from_stored(d_p[at + 1]);
    }
    if (tid == 0) {
        d_fail[blockIdx.x] = 0;
        *flag = 0;
    }
    __syncthreads();

    const int pairs = test_vectors * (test_vectors + 1) / 2;
    for (int pass = 0; pass < 2; ++pass) {
        // G_ij = sum_e conj(w_i(e)) w_j(e), i <= j: a thread for each pair, over tiles of
        // the elements in shared memory.
        for (int p = tid; p < test_vectors * test_vectors; p += threads) {
            g[2 * p] = 0;
            g[2 * p + 1] = 0;
        }
        __syncthreads();
        for (int e0 = 0; e0 < dim; e0 += tile) {
            const int here = (dim - e0 < tile) ? dim - e0 : tile;
            load_tile(e0, here);
            __syncthreads();
            for (int p = tid; p < pairs; p += threads) {
                // Pair p: row i, column j >= i.
                int i = 0, rest = p;
                while (rest >= test_vectors - i) {
                    rest -= test_vectors - i;
                    ++i;
                }
                const int j = i + rest;
                double re = 0, im = 0;
                for (int e = 0; e < here; ++e) {
                    const double ar = w_tile[i * tile_row + 2 * e], ai = w_tile[i * tile_row + 2 * e + 1];
                    const double br = w_tile[j * tile_row + 2 * e], bi = w_tile[j * tile_row + 2 * e + 1];
                    re += ar * br + ai * bi;
                    im += ar * bi - ai * br;
                }
                g[2 * (i * test_vectors + j)] += re;
                g[2 * (i * test_vectors + j) + 1] += im;
            }
            __syncthreads();
        }

        // G = R^dag R in place (R in the upper triangle of g), and R^-1, by one thread.
        if (tid == 0) {
            for (int j = 0; j < test_vectors && *flag == 0; ++j) {
                const double diagonal = g[2 * (j * test_vectors + j)];
                double d = diagonal;
                for (int k = 0; k < j; ++k) d -= g[2 * (k * test_vectors + j)] * g[2 * (k * test_vectors + j)] + g[2 * (k * test_vectors + j) + 1] * g[2 * (k * test_vectors + j) + 1];
                if (!(d > 1e-12 * diagonal)) {
                    *flag = 1;
                    break;
                }
                const double rjj = sqrt(d);
                g[2 * (j * test_vectors + j)] = rjj;
                g[2 * (j * test_vectors + j) + 1] = 0;
                for (int i = j + 1; i < test_vectors; ++i) {
                    // R_ji = (G_ji - sum_k conj(R_kj) R_ki) / R_jj
                    double re = g[2 * (j * test_vectors + i)], im = g[2 * (j * test_vectors + i) + 1];
                    for (int k = 0; k < j; ++k) {
                        const double ar = g[2 * (k * test_vectors + j)], ai = g[2 * (k * test_vectors + j) + 1];
                        const double br = g[2 * (k * test_vectors + i)], bi = g[2 * (k * test_vectors + i) + 1];
                        re -= ar * br + ai * bi;
                        im -= ar * bi - ai * br;
                    }
                    g[2 * (j * test_vectors + i)] = re / rjj;
                    g[2 * (j * test_vectors + i) + 1] = im / rjj;
                }
            }

            if (*flag == 0) {
                // R^-1, upper triangular: column by column, from the diagonal up.
                for (int k = 0; k < 2 * test_vectors * test_vectors; ++k) r_inv[k] = 0;
                for (int col = 0; col < test_vectors; ++col) {
                    for (int row = col; row >= 0; --row) {
                        double re = (row == col) ? 1.0 : 0.0, im = 0;
                        for (int k = row + 1; k <= col; ++k) {
                            const double ar = g[2 * (row * test_vectors + k)], ai = g[2 * (row * test_vectors + k) + 1];
                            const double br = r_inv[2 * (k * test_vectors + col)], bi = r_inv[2 * (k * test_vectors + col) + 1];
                            re -= ar * br - ai * bi;
                            im -= ar * bi + ai * br;
                        }
                        const double rd = g[2 * (row * test_vectors + row)];
                        r_inv[2 * (row * test_vectors + col)] = re / rd;
                        r_inv[2 * (row * test_vectors + col) + 1] = im / rd;
                    }
                }
            }
        }

        __syncthreads();
        if (*flag != 0) {
            if (tid == 0) d_fail[blockIdx.x] = FoldCholeskyFallback;
            return;
        }

        // W = W R^-1, a tile at a time: element e of vector j = sum_{i <= j} w_i(e) (R^-1)_ij.
        for (int e0 = 0; e0 < dim; e0 += tile) {
            const int here = (dim - e0 < tile) ? dim - e0 : tile;
            load_tile(e0, here);
            __syncthreads();
            for (int k = tid; k < test_vectors * tile; k += threads) {
                const int j = k / tile, e = k % tile;
                if (e >= here) continue;
                double re = 0, im = 0;
                for (int i = 0; i <= j; ++i) {
                    const double xr = w_tile[i * tile_row + 2 * e], xi = w_tile[i * tile_row + 2 * e + 1];
                    const double br = r_inv[2 * (i * test_vectors + j)], bi = r_inv[2 * (i * test_vectors + j) + 1];
                    re += xr * br - xi * bi;
                    im += xr * bi + xi * br;
                }
                W(j, e0 + e)[0] = re;
                W(j, e0 + e)[1] = im;
            }
            __syncthreads();
        }
    }

    for (int k = tid; k < test_vectors * dim; k += threads) {
        const size_t at = in_p(k / dim, k % dim);
        to_stored(d_p[at], static_cast<float>(scale * w[2 * k]));
        to_stored(d_p[at + 1], static_cast<float>(scale * w[2 * k + 1]));
    }
}

} // namespace bridge_cuda

#endif // BRIDGE_CUDA_MULTIGRID_INTERPOLATION_CUH
