#ifndef BRIDGE_CUDA_MULTIGRID_FOLD_CUH
#define BRIDGE_CUDA_MULTIGRID_FOLD_CUH

#include "../base/types.h"
#include "../base/constant.h"
#include "../base/aosoa.cuh"
#include "../fermion/hops.cuh"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_pipeline.h>

// The prolongation P of the multigrid of domain-wall fermions and its adjoint.
//
// The aggregates keep the whole fifth dimension and are split by the chirality of
// Gamma_5 = gamma_5 R (R reverses the fifth dimension): with n test vectors a coarse site has
// 2 n complex numbers, number c n + i for test vector i and chirality c (0 positive). P is
// stored folded: of test vector i and chirality c at a fine site the spinors at s < Ls/2 only
// (12 Ls reals), those at Ls - 1 - s following from Gamma_5. A four-dimensional field (Ls = 1,
// the Wilson and clover multigrid, Gamma_5 = gamma_5) is folded in spin instead: a vector of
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
// A coarse field has complex number q = X dim + k of coarse site X at coarse_index(q) (real
// part) and that + WarpSize (imaginary part) of its vector: blocks of WarpSize real parts and WarpSize imaginary
// parts, as linalg/blas.cuh takes them; coarse_reals reals to a vector, the vectors one after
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
    const int mu = g.neighbor % 4, b = fold_pick(g.block, mu), x = fold_pick(xc, mu);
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

__host__ __device__ __forceinline__ size_t coarse_index(size_t q) {
    return (q / WarpSize) * 2 * WarpSize + q % WarpSize;
}

__host__ __device__ __forceinline__ size_t coarse_reals(int n_coarse, int dim) {
    return (static_cast<size_t>(n_coarse) * dim + WarpSize - 1) / WarpSize * 2 * WarpSize;
}

// Reading P is most of what the two kernels below cost: a thread reads its part of P once
// for up to FoldVectors vectors of the fields, blockIdx.y the group of vectors.
constexpr int FoldVectors = 8;

// -------------------------------------------------------------------------
// coarse = P^dag fine. A thread for each (coarse site, component).
// d_sites: the block_volume sites (of the whole lattice) of every coarse site.
// A field of g.neighbor is the face of that neighbor term (FoldGeometry), read at its own numbering.
// -------------------------------------------------------------------------
template <typename Float, typename Stored>
__global__ void fold_restrict_kernel(
    Float* __restrict__ d_coarse,
    const Float* __restrict__ d_fine,
    const Stored* __restrict__ d_p,
    const unsigned* __restrict__ d_sites,
    int n_coarse, int block_volume, int n, int vectors,
    FoldGeometry g)
{
    const int dim = 2 * n;
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= n_coarse * dim) return;
    const int X = index / dim, k = index % dim, c = k / n, i = k % n;
    const int Ls = g.Ls, kept = 12 * Ls;
    const bool half_lattice = (g.even_odd != WholeLattice);
    const int sites = fold_fine_sites(g);
    const int first = blockIdx.y * FoldVectors;
    const int count = (vectors - first < FoldVectors) ? vectors - first : FoldVectors;
    const size_t fine_reals = floats_per_vector(sites, Ls);
    const Float* fine = d_fine + first * fine_reals;
    const Float chirality = (c == 0) ? static_cast<Float>(1.0) : static_cast<Float>(-1.0);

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
        const Stored* b = d_p + ((static_cast<size_t>(x) * n + i) * 2 + c) * kept;
        // The kept numbers in order: s, spin, color (Ls = 1: the spins 0 and 1 of s = 0,
        // whose mirrors col[a] are 2 and 3 of the same s; see the top of the file).
        for (int e = 0; e < kept; e += NComplex) {
            const int s = e / NSpinor, a = (e % NSpinor) / (NComplex * NColor);
            const int color = (e % NSpinor) / NComplex % NColor;
            const Float sign = chirality * fold_pick(g.sign, a);
            const Float br = from_stored(b[e]), bi = from_stored(b[e + 1]);
            const int near_r = aosoa_5d_spinor_idx(color, a, 0, s, Ls, at);
            const int near_i = aosoa_5d_spinor_idx(color, a, 1, s, Ls, at);
            const int far_r = aosoa_5d_spinor_idx(color, fold_pick(g.col, a), 0, Ls - 1 - s, Ls, at);
            const int far_i = aosoa_5d_spinor_idx(color, fold_pick(g.col, a), 1, Ls - 1 - s, Ls, at);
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
    const size_t q = coarse_index(static_cast<size_t>(X) * dim + k);
    for (int v = 0; v < count; ++v) {
        Float* coarse = d_coarse + (first + v) * coarse_reals(n_coarse, dim);
        coarse[q] = zr[v];
        coarse[q + WarpSize] = zi[v];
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
// sites (dim rows of `kept` numbers each, one after the other in d_p) in 16-byte words into
// shared memory, its rows fold_row_stride apart so that the threads of a warp, one row each,
// read different banks; and the fine spinors of the sites folded by chirality,
// f_s +- gamma_5 f_(Ls-1-s), which every thread of a group reads alike. Thread (group, k) adds
// row k against them; at the end the groups are added in order, so the result does not depend
// on the timing. (A thread for each output read its own row of P one number at a time, its
// neighbors 192 bytes away: on the GPU 11% of the bandwidth, held up by the load units.)
//
// Shared memory: groups dim fold_row_stride Stored, then groups `per_site` 2 kept Float (the
// folded fine fields of up to `per_site` vectors), then the active sites (x and its index in
// the field) of the coarse site: fold_restrict_shared.
// -------------------------------------------------------------------------
template <typename Stored>
__host__ __device__ __forceinline__ int fold_row_stride(int kept)
{
    // An odd number of 4-byte words: kept is a multiple of 24.
    return sizeof(Stored) == 2 ? kept + 2 : kept + 1;
}

__host__ __device__ __forceinline__ size_t fold_align(size_t bytes) { return (bytes + 15) / 16 * 16; }

// The first part: P of `groups` sites, which at the end holds the sums of the groups.
template <typename Float, typename Stored>
__host__ __device__ __forceinline__ size_t fold_restrict_p_bytes(int groups, int dim, int kept)
{
    const size_t p = static_cast<size_t>(groups) * dim * fold_row_stride<Stored>(kept) * sizeof(Stored);
    const size_t sums = static_cast<size_t>(groups) * dim * FoldVectors * 2 * sizeof(Float);
    return fold_align(p > sums ? p : sums);
}

template <typename Float, typename Stored>
__host__ __device__ __forceinline__ size_t fold_restrict_shared(int groups, int dim, int kept, int per_site, int block_volume)
{
    return fold_restrict_p_bytes<Float, Stored>(groups, dim, kept) +
           fold_align(static_cast<size_t>(groups) * per_site * 2 * kept * sizeof(Float)) +
           static_cast<size_t>(2) * block_volume * sizeof(int);
}

template <typename Float, typename Stored, bool Chunked>
__global__ void fold_restrict_tiled_kernel(
    Float* __restrict__ d_coarse,
    const Float* __restrict__ d_fine,
    const Stored* __restrict__ d_p,
    const unsigned* __restrict__ d_sites,
    int n_coarse, int block_volume, int n, int vectors, int per_site, int chunk_rows,
    FoldGeometry g)
{
    // The block's shared memory sized at launch. Bytes, because every extern shared array of a
    // file is one array whatever its type, and the templates use it as float or double.
    extern __shared__ __align__(16) unsigned char dynamic_shmem[];
    const int dim = 2 * n, Ls = g.Ls, kept = 12 * Ls;
    // Without Chunked the chunk is all dim rows, known to the compiler as such.
    const int chunk = Chunked ? chunk_rows : dim;
    const int groups = blockDim.x / chunk, stride = fold_row_stride<Stored>(kept);
    const int tid = threadIdx.x, slot = tid / chunk, r = tid % chunk;
    const int row0 = Chunked ? blockIdx.z * chunk : 0;
    const int rows_here = Chunked ? ((dim - row0 < chunk) ? dim - row0 : chunk) : dim;
    // One chunk: thread r gives output k = r (row 2 (r mod n) + r / n), which reads the rows of
    // P two apart; several chunks: the rows of the chunk in order.
    const int row = Chunked ? row0 + r : 2 * (r % n) + r / n;
    const int c = row % 2, i = row / 2, k = c * n + i, local = row - row0;
    const int X = blockIdx.x;
    const bool half_lattice = (g.even_odd != WholeLattice);
    const int sites = fold_fine_sites(g);
    const int first = blockIdx.y * FoldVectors;
    const int count = (vectors - first < FoldVectors) ? vectors - first : FoldVectors;
    const size_t fine_reals = floats_per_vector(sites, Ls);
    const Float* fine = d_fine + first * fine_reals;

    Stored* p_sh = reinterpret_cast<Stored*>(dynamic_shmem);
    const size_t p_bytes = fold_restrict_p_bytes<Float, Stored>(groups, chunk, kept);
    Float* f_sh = reinterpret_cast<Float*>(dynamic_shmem + p_bytes);
    const size_t f_bytes = fold_align(static_cast<size_t>(groups) * per_site * 2 * kept * sizeof(Float));
    int* active_x = reinterpret_cast<int*>(dynamic_shmem + p_bytes + f_bytes);
    int* active_at = active_x + block_volume;
    __shared__ int n_active;

    // The sites of the aggregate that take part, in their order: warp 0, 32 at a time.
    if (tid < WarpSize) {
        int found = 0;
        for (int base = 0; base < block_volume; base += WarpSize) {
            const int j = base + tid;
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
                const int to = found + __popc(mask & ((1u << tid) - 1u));
                active_x[to] = x;
                active_at[to] = at;
            }
            found += __popc(mask);
        }
        if (tid == 0) n_active = found;
    }
    __syncthreads();

    Float zr[FoldVectors], zi[FoldVectors];
    #pragma unroll
    for (int v = 0; v < FoldVectors; ++v) {
        zr[v] = 0;
        zi[v] = 0;
    }
    constexpr int per_word = 16 / sizeof(Stored);
    const int words = rows_here * kept / per_word;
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
                reinterpret_cast<const uint4*>(d_p + (x * dim + row0) * kept) + word);
            const int e0 = word * per_word, rr = e0 / kept, col = e0 % kept;
            unsigned* to = reinterpret_cast<unsigned*>(p_sh + (static_cast<size_t>(s_slot) * chunk + rr) * stride + col);
            #pragma unroll
            for (int m = 0; m < 4; ++m) __pipeline_memcpy_async(to + m, from + m, sizeof(unsigned));
        }
        __pipeline_commit();
        // The fine fields folded by chirality.
        for (int w = tid; w < here * count * kept; w += blockDim.x) {
            const int s_slot = w / (count * kept), rest = w % (count * kept);
            const int v = rest / kept, e = rest % kept;
            const int at = active_at[a0 + s_slot];
            const int s = e / 24, q = (e % 24) / 2, ri = e % 2, a = q / NColor, color = q % NColor;
            const Float* f = fine + v * fine_reals;
            const Float near = f[aosoa_5d_spinor_idx(color, a, ri, s, Ls, at)];
            const Float far = fold_pick(g.sign, a) * f[aosoa_5d_spinor_idx(color, fold_pick(g.col, a), ri, Ls - 1 - s, Ls, at)];
            Float* to = f_sh + ((static_cast<size_t>(s_slot) * per_site + v) * 2) * kept + e;
            to[0] = near + far;
            to[kept] = near - far;
        }
        __pipeline_wait_prior(0);
        __syncthreads();
        if (slot < here && r < rows_here) {
            const Stored* b = p_sh + (static_cast<size_t>(slot) * chunk + local) * stride;
            const Float* fs = f_sh + (static_cast<size_t>(slot) * per_site * 2 + c) * kept;
            for (int e = 0; e < kept; e += 2) {
                const Float br = from_stored(b[e]), bi = from_stored(b[e + 1]);
                #pragma unroll
                for (int v = 0; v < FoldVectors; ++v) {
                    if (v < count) {
                        const Float fr = fs[v * 2 * kept + e], fi = fs[v * 2 * kept + e + 1];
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
        const size_t q = coarse_index(static_cast<size_t>(X) * dim + k);
        for (int v = 0; v < count; ++v) {
            Float re = 0, im = 0;
            for (int s_slot = 0; s_slot < groups; ++s_slot) {
                re += part[((static_cast<size_t>(s_slot) * chunk + r) * FoldVectors + v) * 2];
                im += part[((static_cast<size_t>(s_slot) * chunk + r) * FoldVectors + v) * 2 + 1];
            }
            Float* coarse = d_coarse + (first + v) * coarse_reals(n_coarse, dim);
            coarse[q] = re;
            coarse[q + WarpSize] = im;
        }
    }
}

// -------------------------------------------------------------------------
// fine = P coarse. A thread for each (fine site, s < Ls/2, spin, color), which writes the
// spinor at s and its mirror at Ls - 1 - s.
// d_coarse_of: the coarse site of every site of the whole lattice.
// -------------------------------------------------------------------------
template <typename Float, typename Stored>
__global__ void fold_prolong_kernel(
    Float* __restrict__ d_fine,
    const Float* __restrict__ d_coarse,
    const Stored* __restrict__ d_p,
    const unsigned* __restrict__ d_coarse_of,
    int n_coarse, int n, int vectors,
    FoldGeometry g)
{
    const int dim = 2 * n;
    const int Ls = g.Ls, kept = 12 * Ls, entries = 6 * Ls;
    const bool half_lattice = (g.even_odd != WholeLattice);
    const int sites = (half_lattice ? g.nx / 2 : g.nx) * g.ny * g.nz * g.nt;
    const size_t index = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= static_cast<size_t>(sites) * entries) return;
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
    const size_t reals = coarse_reals(n_coarse, dim);
    const Float* coarse = d_coarse + first_vector * reals;
    const size_t first = static_cast<size_t>(d_coarse_of[x]) * dim;

    // a_c = sum_i coefficient(c, i) b(i, c), for the two chiralities.
    Float ar[2][FoldVectors], ai[2][FoldVectors];
    #pragma unroll
    for (int c = 0; c < 2; ++c) {
        #pragma unroll
        for (int v = 0; v < FoldVectors; ++v) {
            ar[c][v] = 0;
            ai[c][v] = 0;
        }
        for (int i = 0; i < n; ++i) {
            const size_t q = coarse_index(first + c * n + i);
            Float br, bi;
            fold_load_pair(d_p + ((static_cast<size_t>(x) * n + i) * 2 + c) * kept + 2 * e, br, bi);
            for (int v = 0; v < count; ++v) {
                const Float cr = coarse[v * reals + q], ci = coarse[v * reals + q + WarpSize];
                ar[c][v] += cr * br - ci * bi;
                ai[c][v] += cr * bi + ci * br;
            }
        }
    }
    const int s = e / 12, a = (e % 12) / NColor, color = e % NColor;
    // The mirror: gamma_5 (a_+ - a_-), whose row `to` takes this spin.
    int to = 0;
    #pragma unroll
    for (int row = 0; row < NSpin; ++row) {
        if (g.col[row] == a) to = row;
    }
    const Float sign = fold_pick(g.sign, to);
    for (int v = 0; v < count; ++v) {
        Float* fine = d_fine + (first_vector + v) * floats_per_vector(sites, Ls);
        fine[aosoa_5d_spinor_idx(color, a, 0, s, Ls, at)] = ar[0][v] + ar[1][v];
        fine[aosoa_5d_spinor_idx(color, a, 1, s, Ls, at)] = ai[0][v] + ai[1][v];
        fine[aosoa_5d_spinor_idx(color, to, 0, Ls - 1 - s, Ls, at)] = sign * (ar[0][v] - ar[1][v]);
        fine[aosoa_5d_spinor_idx(color, to, 1, Ls - 1 - s, Ls, at)] = sign * (ai[0][v] - ai[1][v]);
    }
}

// -------------------------------------------------------------------------
// fine = P coarse as fold_prolong_kernel, for one vector, with P read in 32-byte sectors and
// the fine field written whole: a block for each 32 sites of the fine field (one block of its
// layout, base/aosoa.cuh), thread (lane, k) for site lane and the FoldPerThread entries
// k FoldPerThread ... of its 6 Ls (s < Ls/2, spin, color). A thread reads its entries of P for
// every (i, c) at once, two 16-byte words of half precision; the results go into the shared
// memory in the order of the field, which the block then writes as one stretch in 16-byte
// words. (A thread for each entry read P 4 bytes at a time, and wrote the field 32 reals apart:
// 15.9 ms for 20 test vectors on 24^4, Ls 8, on the GPU, about 175 GB/s.) The sums are those of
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
    int n_coarse, int n,
    FoldGeometry g)
{
    extern __shared__ __align__(16) unsigned char dynamic_shmem[];
    Float* tile = reinterpret_cast<Float*>(dynamic_shmem);
    const int dim = 2 * n, Ls = g.Ls, kept = 12 * Ls;
    const bool half_lattice = (g.even_odd != WholeLattice);
    const int sites = (half_lattice ? g.nx / 2 : g.nx) * g.ny * g.nz * g.nt;
    // The threads of a site next to each other, so that a warp reads P of a few sites, each as
    // one stretch (with a site to each lane of a warp it read 32 places 7.7 kB apart: slower
    // than fold_prolong_kernel).
    const int per_site = blockDim.x / WarpSize;
    const int lane = threadIdx.x / per_site, k = threadIdx.x % per_site;
    const int at = blockIdx.x * WarpSize + lane;
    const int e0 = k * FoldPerThread;

    Float ar[2][FoldPerThread], ai[2][FoldPerThread];
    #pragma unroll
    for (int c = 0; c < 2; ++c) {
        #pragma unroll
        for (int j = 0; j < FoldPerThread; ++j) {
            ar[c][j] = 0;
            ai[c][j] = 0;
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
        for (int c = 0; c < 2; ++c) {
            #pragma unroll 4
            for (int i = 0; i < n; ++i) {
                const size_t q = coarse_index(first + c * n + i);
                const Float cr = d_coarse[q], ci = d_coarse[q + WarpSize];
                const Stored* b = d_p + ((static_cast<size_t>(x) * n + i) * 2 + c) * kept + 2 * e0;
                Float br[FoldPerThread], bi[FoldPerThread];
                fold_load_eight(b, br, bi);
                #pragma unroll
                for (int j = 0; j < FoldPerThread; ++j) {
                    ar[c][j] += cr * br[j] - ci * bi[j];
                    ai[c][j] += cr * bi[j] + ci * br[j];
                }
            }
        }
    }
    // Into the tile in the order of the field: row (s 24 + component), column lane.
    #pragma unroll
    for (int j = 0; j < FoldPerThread; ++j) {
        const int e = e0 + j;
        const int s = e / 12, a = (e % 12) / NColor, color = e % NColor;
        int to = 0;
        #pragma unroll
        for (int row = 0; row < NSpin; ++row) {
            if (g.col[row] == a) to = row;
        }
        const Float sign = fold_pick(g.sign, to);
        const int near = (s * (NSpin * NColor * NComplex) + 2 * (color + NColor * a)) * WarpSize + lane;
        const int far = ((Ls - 1 - s) * (NSpin * NColor * NComplex) + 2 * (color + NColor * to)) * WarpSize + lane;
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
// first + blockIdx.y. A thread for each (site, s < Ls/2, spin, color).
// -------------------------------------------------------------------------
template <typename Float, typename Stored>
__global__ void fold_fill_kernel(
    Stored* __restrict__ d_p,
    const Float* __restrict__ d_fine,
    int n, int first,
    FoldGeometry g)
{
    const int Ls = g.Ls, kept = 12 * Ls, entries = 6 * Ls;
    const int sites = g.nx * g.ny * g.nz * g.nt;
    const size_t index = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= static_cast<size_t>(sites) * entries) return;
    const int x = index / entries, e = index % entries;
    const int s = e / 12, a = (e % 12) / NColor, color = e % NColor;
    const Float* fine = d_fine + blockIdx.y * floats_per_vector(sites, Ls);
    #pragma unroll
    for (int ri = 0; ri < NComplex; ++ri) {
        // (Gamma_5 v)_s = gamma_5 v_(Ls-1-s)
        const Float near = fine[aosoa_5d_spinor_idx(color, a, ri, s, Ls, x)];
        const Float far = fold_pick(g.sign, a) * fine[aosoa_5d_spinor_idx(color, fold_pick(g.col, a), ri, Ls - 1 - s, Ls, x)];
        Stored* b = d_p + (static_cast<size_t>(x) * n + first + blockIdx.y) * 2 * kept + 2 * e + ri;
        to_stored(b[0], static_cast<float>(static_cast<Float>(0.5) * (near + far)));
        to_stored(b[kept], static_cast<float>(static_cast<Float>(0.5) * (near - far)));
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
    int first_site, int block_volume, int n, int kept,
    double scale)
{
    __shared__ double sum_r[FoldThreads];
    __shared__ double sum_i[FoldThreads];
    const int tid = threadIdx.x;
    const int X = first_site + blockIdx.x / 2, c = blockIdx.x % 2;
    const int per_site = kept / 2;
    const int dim = block_volume * per_site;
    double* w = d_w + static_cast<size_t>(blockIdx.x) * n * dim * 2;
    // Where complex number e of vector i of this block is in P.
    auto in_p = [&](int i, int e) {
        const size_t x = d_sites[static_cast<size_t>(X) * block_volume + e / per_site];
        return ((x * n + i) * 2 + c) * kept + 2 * (e % per_site);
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

    for (int k = tid; k < n * dim; k += FoldThreads) {
        const size_t at = in_p(k / dim, k % dim);
        w[2 * k] = from_stored(d_p[at]);
        w[2 * k + 1] = from_stored(d_p[at + 1]);
    }
    if (tid == 0) d_fail[blockIdx.x] = 0;
    __syncthreads();

    for (int i = 0; i < n; ++i) {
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

    for (int k = tid; k < n * dim; k += FoldThreads) {
        const size_t at = in_p(k / dim, k % dim);
        to_stored(d_p[at], static_cast<float>(scale * w[2 * k]));
        to_stored(d_p[at + 1], static_cast<float>(scale * w[2 * k + 1]));
    }
}

// -------------------------------------------------------------------------
// fold_orthonormalize_kernel by CholeskyQR2: twice, the Gram matrix G = W^dag W of the n
// vectors of a block, G = R^dag R (Cholesky), W = W R^-1. W is read twice a pass, where the
// modified Gram-Schmidt procedure reads it once for every pair of vectors and is held up by
// that (on 24^4 with 20 test vectors 46 ms a launch of 34 coarse sites, about 2 s for P). The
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
__host__ __device__ __forceinline__ size_t fold_cholesky_shared(int n)
{
    // G (then R in its upper triangle), R^-1 (n x n complex each), the tile (n rows of
    // FoldCholeskyTileRow doubles), and a flag.
    return (static_cast<size_t>(4) * n * n + static_cast<size_t>(n) * FoldCholeskyTileRow) * sizeof(double) +
           sizeof(double);
}

template <typename Stored>
__global__ void fold_orthonormalize_cholesky_kernel(
    Stored* __restrict__ d_p,
    double* __restrict__ d_w,
    const unsigned* __restrict__ d_sites,
    unsigned* __restrict__ d_fail,
    int first_site, int block_volume, int n, int kept,
    double scale)
{
    extern __shared__ __align__(16) unsigned char dynamic_shmem[];
    constexpr int tile = FoldCholeskyTile, tile_row = FoldCholeskyTileRow;
    double* g = reinterpret_cast<double*>(dynamic_shmem);         // n x n complex
    double* r_inv = g + 2 * n * n;                                // n x n complex
    double* w_tile = r_inv + 2 * n * n;                                // n rows of tile_row doubles
    int* flag = reinterpret_cast<int*>(w_tile + n * tile_row);
    const int tid = threadIdx.x, threads = blockDim.x;
    const int X = first_site + blockIdx.x / 2, c = blockIdx.x % 2;
    const int per_site = kept / 2;
    const int dim = block_volume * per_site;
    double* w = d_w + static_cast<size_t>(blockIdx.x) * n * dim * 2;
    auto in_p = [&](int i, int e) {
        const size_t x = d_sites[static_cast<size_t>(X) * block_volume + e / per_site];
        return ((x * n + i) * 2 + c) * kept + 2 * (e % per_site);
    };
    auto W = [&](int i, int e) { return w + 2 * (static_cast<size_t>(i) * dim + e); };
    // The tile of the elements from e0 on, `here` of them, of every vector.
    auto load_tile = [&](int e0, int here) {
        for (int k = tid; k < n * tile; k += threads) {
            const int i = k / tile, e = k % tile;
            w_tile[i * tile_row + 2 * e] = (e < here) ? W(i, e0 + e)[0] : 0.0;
            w_tile[i * tile_row + 2 * e + 1] = (e < here) ? W(i, e0 + e)[1] : 0.0;
        }
    };
    for (int k = tid; k < n * dim; k += threads) {
        const size_t at = in_p(k / dim, k % dim);
        w[2 * k] = from_stored(d_p[at]);
        w[2 * k + 1] = from_stored(d_p[at + 1]);
    }
    if (tid == 0) {
        d_fail[blockIdx.x] = 0;
        *flag = 0;
    }
    __syncthreads();

    const int pairs = n * (n + 1) / 2;
    for (int pass = 0; pass < 2; ++pass) {
        // G_ij = sum_e conj(w_i(e)) w_j(e), i <= j: a thread for each pair, over tiles of
        // the elements in shared memory.
        for (int p = tid; p < n * n; p += threads) {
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
                while (rest >= n - i) {
                    rest -= n - i;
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
                g[2 * (i * n + j)] += re;
                g[2 * (i * n + j) + 1] += im;
            }
            __syncthreads();
        }
        // G = R^dag R in place (R in the upper triangle of g), and R^-1, by one thread.
        if (tid == 0) {
            for (int j = 0; j < n && *flag == 0; ++j) {
                const double diagonal = g[2 * (j * n + j)];
                double d = diagonal;
                for (int k = 0; k < j; ++k) d -= g[2 * (k * n + j)] * g[2 * (k * n + j)] + g[2 * (k * n + j) + 1] * g[2 * (k * n + j) + 1];
                if (!(d > 1e-12 * diagonal)) {
                    *flag = 1;
                    break;
                }
                const double rjj = sqrt(d);
                g[2 * (j * n + j)] = rjj;
                g[2 * (j * n + j) + 1] = 0;
                for (int i = j + 1; i < n; ++i) {
                    // R_ji = (G_ji - sum_k conj(R_kj) R_ki) / R_jj
                    double re = g[2 * (j * n + i)], im = g[2 * (j * n + i) + 1];
                    for (int k = 0; k < j; ++k) {
                        const double ar = g[2 * (k * n + j)], ai = g[2 * (k * n + j) + 1];
                        const double br = g[2 * (k * n + i)], bi = g[2 * (k * n + i) + 1];
                        re -= ar * br + ai * bi;
                        im -= ar * bi - ai * br;
                    }
                    g[2 * (j * n + i)] = re / rjj;
                    g[2 * (j * n + i) + 1] = im / rjj;
                }
            }
            if (*flag == 0) {
                // R^-1, upper triangular: column by column, from the diagonal up.
                for (int k = 0; k < 2 * n * n; ++k) r_inv[k] = 0;
                for (int col = 0; col < n; ++col) {
                    for (int row = col; row >= 0; --row) {
                        double re = (row == col) ? 1.0 : 0.0, im = 0;
                        for (int k = row + 1; k <= col; ++k) {
                            const double ar = g[2 * (row * n + k)], ai = g[2 * (row * n + k) + 1];
                            const double br = r_inv[2 * (k * n + col)], bi = r_inv[2 * (k * n + col) + 1];
                            re -= ar * br - ai * bi;
                            im -= ar * bi + ai * br;
                        }
                        const double rd = g[2 * (row * n + row)];
                        r_inv[2 * (row * n + col)] = re / rd;
                        r_inv[2 * (row * n + col) + 1] = im / rd;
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
            for (int k = tid; k < n * tile; k += threads) {
                const int j = k / tile, e = k % tile;
                if (e >= here) continue;
                double re = 0, im = 0;
                for (int i = 0; i <= j; ++i) {
                    const double xr = w_tile[i * tile_row + 2 * e], xi = w_tile[i * tile_row + 2 * e + 1];
                    const double br = r_inv[2 * (i * n + j)], bi = r_inv[2 * (i * n + j) + 1];
                    re += xr * br - xi * bi;
                    im += xr * bi + xi * br;
                }
                W(j, e0 + e)[0] = re;
                W(j, e0 + e)[1] = im;
            }
            __syncthreads();
        }
    }

    for (int k = tid; k < n * dim; k += threads) {
        const size_t at = in_p(k / dim, k % dim);
        to_stored(d_p[at], static_cast<float>(scale * w[2 * k]));
        to_stored(d_p[at + 1], static_cast<float>(scale * w[2 * k + 1]));
    }
}

// -------------------------------------------------------------------------
// The coarse operator D_c = P^dag D P: at every coarse site X a block A(X) and a link
// B_dir(X) for each of the eight hops, dim x dim complex matrices, row-major (re, im):
//
//   d_diag[(X dim + row) dim + col],   d_links[((dir n_coarse + X) dim + row) dim + col],
//
// with d_neighbor_sites[dir n_coarse + X] the site the hop dir of X comes from. Everything that is
// done with it is one pass over the even or odd coarse sites (the others are set to zero;
// even_odd < 0: all of them),
//
//   out(X) = [M(X)] ( base(X) + A(X) d(X) + sign sum_dir B_dir(X) h(X + dir) ),
//
// every part optional (a null pointer): the fields base, d (d_diag_of) and h (d_hops_of),
// and the matrices M (d_inverse: the inverses of the blocks, or any others). With `gamma5`,
// Gamma_5 (+1 on the first half of the components of a site, -1 on the second) acts on d and
// h and on the result: Gamma_5 D_c Gamma_5, the adjoint of D_c.
//
// A block of threads for each (coarse site, vector), blockIdx.y the vector, of
// coarse_pass_warps(dim) warps: a warp for each row (warp w the rows w, w + warps, ...), its
// lanes the pairs of columns (2 lane, 2 lane + 1), (2 lane + 64, ...), ..., so that a warp reads
// a row of a matrix as one stretch of memory in 16-byte words (a thread for each row read the
// rows 2 dim reals apart: about a third of the bandwidth on 2592 sites of dim 64). The fields
// at X and its eight neighbors, the same for every row, are read once into shared memory
// (Gamma_5 applied); the eight links of a row are read before they are used. The sum of a row
// is the lanes' parts added in a fixed order (the butterfly of coarse_pass_sum), so the result
// does not depend on timing. out must be none of the fields. dim is even.
// Shared memory: coarse_pass_shared(dim, hops) bytes.
// -------------------------------------------------------------------------

template <typename Float>
__host__ __device__ __forceinline__ size_t coarse_pass_shared(int dim, bool hops) {
    // The sums of the rows (2 dim), then the fields at X and, with the hops, its eight
    // neighbors (9 x 2 dim).
    return static_cast<size_t>(hops ? 20 : 4) * dim * sizeof(Float);
}

// Columns 2c and 2c + 1 of a row of a matrix (re, im, re, im), 16 bytes at a time.
__device__ __forceinline__ void coarse_pass_pair(const float* p, float& a0, float& b0, float& a1, float& b1) {
    const float4 pair = *reinterpret_cast<const float4*>(p);
    a0 = pair.x; b0 = pair.y; a1 = pair.z; b1 = pair.w;
}
__device__ __forceinline__ void coarse_pass_pair(const double* p, double& a0, double& b0, double& a1, double& b1) {
    const double2 first_pair = reinterpret_cast<const double2*>(p)[0], second_pair = reinterpret_cast<const double2*>(p)[1];
    a0 = first_pair.x; b0 = first_pair.y; a1 = second_pair.x; b1 = second_pair.y;
}

// Warps in a block of coarse_pass_kernel: one for each row, at most 8.
__host__ __device__ __forceinline__ int coarse_pass_warps(int dim) {
    return dim < 8 ? dim : 8;
}

// The sum over the lanes of a warp, in every lane.
template <typename Float>
__device__ __forceinline__ Float coarse_pass_sum(Float x) {
    #pragma unroll
    for (int step = WarpSize / 2; step > 0; step >>= 1) x += __shfl_xor_sync(0xffffffffu, x, step);
    return x;
}

// Hops: whether d_hops_of is given. A pass without the hops is a kernel of its own, so that it
// does not carry the registers of the eight links unrolled (128 against about 80: on the GPU
// its occupancy fell from 35 to 24% and the passes without hops took 18% longer).
// With the hops at most 85 registers, three blocks an SM: CUDA 13 gave it 128 for sm_80 (two
// blocks, 24% warps active on the GPU); CUDA 12.5 gives 62 under this bound, without spills.
template <typename Float, bool Hops>
__global__ void __launch_bounds__(256, Hops ? 3 : 5) coarse_pass_kernel(
    Float* __restrict__ d_out,
    const Float* __restrict__ d_base,
    const Float* __restrict__ d_diag_of,
    const Float* __restrict__ d_hops_of,
    const Float* __restrict__ d_diag,
    const Float* __restrict__ d_links,
    const Float* __restrict__ d_inverse,
    const unsigned* __restrict__ d_neighbor_sites,
    const unsigned* __restrict__ d_odd,
    int n_coarse, int dim,
    int even_odd, Float sign, int gamma5,
    const Float* __restrict__ d_ghost = nullptr, int n_ghost = 0)
{
    extern __shared__ __align__(16) unsigned char dynamic_shmem[];
    Float* sum = reinterpret_cast<Float*>(dynamic_shmem);
    // Site s (0: X, 1 + dir: the neighbor of hop dir): re at fields[2 s dim + col], im dim further.
    Float* fields = sum + 2 * dim;
    const int X = blockIdx.x;
    const int lane = threadIdx.x % WarpSize, warp = threadIdx.x / WarpSize, warps = blockDim.x / WarpSize;
    const size_t first = blockIdx.y * coarse_reals(n_coarse, dim);
    const size_t matrix = static_cast<size_t>(dim) * dim;
    auto at_row = [&](int row) { return first + coarse_index(static_cast<size_t>(X) * dim + row); };
    // The whole block of threads leaves, or none of it.
    if (even_odd != WholeLattice && static_cast<int>(d_odd[X]) != even_odd) {
        for (int row = threadIdx.x; row < dim; row += blockDim.x) {
            d_out[at_row(row)] = 0;
            d_out[at_row(row) + WarpSize] = 0;
        }
        return;
    }

    for (int e = threadIdx.x; e < (Hops ? 9 : 1) * dim; e += blockDim.x) {
        const int s = e / dim, col = e % dim;
        const Float* v = (s == 0) ? d_diag_of : d_hops_of;
        if (v == nullptr) continue;
        size_t Y = (s == 0) ? X : d_neighbor_sites[static_cast<size_t>(s - 1) * n_coarse + X];
        // On several processes a neighbor Y >= n_coarse is a ghost: site Y - n_coarse of
        // d_ghost, a field of n_ghost sites (the faces of the neighboring processes).
        size_t q;
        if (Y >= static_cast<size_t>(n_coarse)) {
            Y -= n_coarse;
            v = d_ghost;
            q = blockIdx.y * coarse_reals(n_ghost, dim) + coarse_index(Y * dim + col);
        } else {
            q = first + coarse_index(Y * dim + col);
        }
        const Float flip = (gamma5 && col >= dim / 2) ? static_cast<Float>(-1.0) : static_cast<Float>(1.0);
        fields[2 * s * dim + col] = flip * v[q];
        fields[(2 * s + 1) * dim + col] = flip * v[q + WarpSize];
    }
    __syncthreads();

    // This lane's part of (m v)_row for the matrix m and the field of site s: its pairs of columns.
    auto times = [&](const Float* m, int s, int row, Float& re, Float& im) {
        const Float* m_row = m + 2 * static_cast<size_t>(dim) * row;
        const Float* xr = fields + 2 * s * dim;
        const Float* xi = xr + dim;
        for (int col = 2 * lane; col < dim; col += 2 * WarpSize) {
            Float a0, b0, a1, b1;
            coarse_pass_pair(m_row + 2 * col, a0, b0, a1, b1);
            re += a0 * xr[col] - b0 * xi[col];
            im += a0 * xi[col] + b0 * xr[col];
            re += a1 * xr[col + 1] - b1 * xi[col + 1];
            im += a1 * xi[col + 1] + b1 * xr[col + 1];
        }
    };
    // The row as it leaves the kernel: Gamma_5 on it with `gamma5`.
    auto store = [&](int row, Float re, Float im) {
        const Float flip = (gamma5 && row >= dim / 2) ? static_cast<Float>(-1.0) : static_cast<Float>(1.0);
        d_out[at_row(row)] = flip * re;
        d_out[at_row(row) + WarpSize] = flip * im;
    };

    for (int row = warp; row < dim; row += warps) {
        Float re = 0, im = 0;
        if (d_diag_of != nullptr) {
            times(d_diag + 2 * matrix * X, 0, row, re, im);
        }
        if constexpr (Hops) {
            Float hr = 0, hi = 0;
            #pragma unroll
            for (int dir = 0; dir < 8; ++dir) {
                const size_t link = static_cast<size_t>(dir) * n_coarse + X;
                times(d_links + 2 * matrix * link, 1 + dir, row, hr, hi);
            }
            re += sign * hr;
            im += sign * hi;
        }
        re = coarse_pass_sum(re);
        im = coarse_pass_sum(im);
        if (d_base != nullptr) {
            re += d_base[at_row(row)];
            im += d_base[at_row(row) + WarpSize];
        }
        if (d_inverse != nullptr) {
            if (lane == 0) {
                sum[row] = re;
                sum[dim + row] = im;
            }
        } else if (lane == 0) {
            store(row, re, im);
        }
    }
    if (d_inverse == nullptr) return;
    __syncthreads();
    for (int row = warp; row < dim; row += warps) {
        Float re = 0, im = 0;
        const Float* m_row = d_inverse + 2 * (matrix * X + static_cast<size_t>(dim) * row);
        for (int col = 2 * lane; col < dim; col += 2 * WarpSize) {
            Float a0, b0, a1, b1;
            coarse_pass_pair(m_row + 2 * col, a0, b0, a1, b1);
            re += a0 * sum[col] - b0 * sum[dim + col];
            im += a0 * sum[dim + col] + b0 * sum[col];
            re += a1 * sum[col + 1] - b1 * sum[dim + col + 1];
            im += a1 * sum[dim + col + 1] + b1 * sum[col + 1];
        }
        re = coarse_pass_sum(re);
        im = coarse_pass_sum(im);
        if (lane == 0) store(row, re, im);
    }
}

// Columns per lane of coarse_adjoint_pass_kernel: 2 lane + 2 WarpSize i, i < this, so dim at
// most 2 WarpSize CoarseAdjointChunks.
constexpr int CoarseAdjointChunks = 4;

// Shared memory of coarse_adjoint_pass_kernel: the fields at X and at the eight sites whose hops
// reach X (9 x 2 dim), and the sums of every warp (warps x 2 dim).
template <typename Float>
__host__ __device__ __forceinline__ size_t coarse_adjoint_pass_shared(int dim) {
    return static_cast<size_t>(18 + 2 * coarse_pass_warps(dim)) * dim * sizeof(Float);
}

// The exact adjoint of the coarse operator applied without building it:
//   out(X) = A(X)^dag v(X) + sum_dir B_dir(Y)^dag v(Y),  Y = d_from[dir][X],
// the site whose hop dir reaches X (d_neighbor_sites[dir][Y] = X). The matrices are read as
// coarse_pass_kernel reads them, a row at a time across the lanes of a warp: warp w takes the
// rows k = w, w + warps, ... of every matrix M and adds conj(M[k][c]) v_k into column c, a lane
// holding the columns 2 lane + 2 WarpSize i. The sums of the warps are then added in the order
// of the warps, so the result does not depend on the scheduling (no atomics).
template <typename Float>
__global__ void __launch_bounds__(256) coarse_adjoint_pass_kernel(
    Float* __restrict__ d_out,
    const Float* __restrict__ d_v,
    const Float* __restrict__ d_diag,
    const Float* __restrict__ d_links,
    const unsigned* __restrict__ d_from,
    int n_coarse, int dim)
{
    extern __shared__ __align__(16) unsigned char dynamic_shmem[];
    // Site s (0: X, 1 + dir: the site hop dir comes from): re at fields[2 s dim + k], im dim further.
    Float* fields = reinterpret_cast<Float*>(dynamic_shmem);
    Float* part = fields + 18 * dim;
    const int X = blockIdx.x;
    const int lane = threadIdx.x % WarpSize, warp = threadIdx.x / WarpSize, warps = blockDim.x / WarpSize;
    const size_t first = blockIdx.y * coarse_reals(n_coarse, dim);
    const size_t matrix = static_cast<size_t>(dim) * dim;

    for (int e = threadIdx.x; e < 9 * dim; e += blockDim.x) {
        const int s = e / dim, k = e % dim;
        const size_t Y = (s == 0) ? X : d_from[static_cast<size_t>(s - 1) * n_coarse + X];
        const size_t q = first + coarse_index(Y * dim + k);
        fields[2 * s * dim + k] = d_v[q];
        fields[(2 * s + 1) * dim + k] = d_v[q + WarpSize];
    }
    __syncthreads();

    Float re[2 * CoarseAdjointChunks], im[2 * CoarseAdjointChunks];
    #pragma unroll
    for (int i = 0; i < 2 * CoarseAdjointChunks; ++i) re[i] = im[i] = 0;
    for (int s = 0; s < 9; ++s) {
        const Float* m = (s == 0)
            ? d_diag + 2 * matrix * X
            : d_links + 2 * matrix * (static_cast<size_t>(s - 1) * n_coarse
                                      + d_from[static_cast<size_t>(s - 1) * n_coarse + X]);
        const Float* vr = fields + 2 * s * dim;
        const Float* vi = vr + dim;
        for (int k = warp; k < dim; k += warps) {
            const Float* m_row = m + 2 * static_cast<size_t>(dim) * k;
            const Float xr = vr[k], xi = vi[k];
            #pragma unroll
            for (int i = 0; i < CoarseAdjointChunks; ++i) {
                const int col = 2 * lane + 2 * WarpSize * i;
                if (col < dim) {
                    Float a0, b0, a1, b1;
                    coarse_pass_pair(m_row + 2 * col, a0, b0, a1, b1);
                    // conj(a + i b) (xr + i xi) = (a xr + b xi) + i (a xi - b xr)
                    re[2 * i] += a0 * xr + b0 * xi;
                    im[2 * i] += a0 * xi - b0 * xr;
                    re[2 * i + 1] += a1 * xr + b1 * xi;
                    im[2 * i + 1] += a1 * xi - b1 * xr;
                }
            }
        }
    }
    Float* mine = part + 2 * static_cast<size_t>(dim) * warp;
    #pragma unroll
    for (int i = 0; i < CoarseAdjointChunks; ++i) {
        const int col = 2 * lane + 2 * WarpSize * i;
        if (col < dim) {
            mine[col] = re[2 * i];
            mine[col + 1] = re[2 * i + 1];
            mine[dim + col] = im[2 * i];
            mine[dim + col + 1] = im[2 * i + 1];
        }
    }
    __syncthreads();
    for (int c = threadIdx.x; c < dim; c += blockDim.x) {
        Float r = 0, i = 0;
        for (int w = 0; w < warps; ++w) {
            r += part[2 * static_cast<size_t>(dim) * w + c];
            i += part[2 * static_cast<size_t>(dim) * w + dim + c];
        }
        const size_t at = first + coarse_index(static_cast<size_t>(X) * dim + c);
        d_out[at] = r;
        d_out[at + WarpSize] = i;
    }
}

// Several processes: the sites d_sites[0 .. n) of a coarse field of n_coarse sites to d_buf, a
// coarse field of n sites (a face to send), and such a field to sites first .. first + n of a
// field of n_ghost sites (the ghosts of a face received). A thread for each complex number,
// blockIdx.y the vector.
template <typename Float>
__global__ void coarse_gather_kernel(Float* __restrict__ d_buf, const Float* __restrict__ d_field,
                                     const unsigned* __restrict__ d_sites, int n, int n_coarse, int dim)
{
    const size_t q = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (q >= static_cast<size_t>(n) * dim) return;
    const size_t site = d_sites[q / dim], k = q % dim;
    const size_t to = blockIdx.y * coarse_reals(n, dim) + coarse_index(q);
    const size_t from = blockIdx.y * coarse_reals(n_coarse, dim) + coarse_index(site * dim + k);
    d_buf[to] = d_field[from];
    d_buf[to + WarpSize] = d_field[from + WarpSize];
}

template <typename Float>
__global__ void coarse_place_kernel(Float* __restrict__ d_ghost, const Float* __restrict__ d_buf,
                                    int first, int n, int n_ghost, int dim)
{
    const size_t q = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (q >= static_cast<size_t>(n) * dim) return;
    const size_t from = blockIdx.y * coarse_reals(n, dim) + coarse_index(q);
    const size_t to = blockIdx.y * coarse_reals(n_ghost, dim) + coarse_index(static_cast<size_t>(first) * dim + q);
    d_ghost[to] = d_buf[from];
    d_ghost[to + WarpSize] = d_buf[from + WarpSize];
}

// v = Gamma_5 v on the coarse lattice, every vector.
template <typename Float>
__global__ void coarse_gamma5_kernel(Float* __restrict__ d_v, int n_coarse, int dim)
{
    const int q = blockIdx.x * blockDim.x + threadIdx.x;
    if (q >= n_coarse * dim || q % dim < dim / 2) return;
    const size_t at = blockIdx.y * coarse_reals(n_coarse, dim) + coarse_index(q);
    d_v[at] = -d_v[at];
    d_v[at + WarpSize] = -d_v[at + WarpSize];
}

// The coarse unit vectors of the components first .. first + vectors: vector v (blockIdx.y) is 1
// at component first + v of every coarse site and 0 at the others. A thread for each (site,
// component); the padding of the field is left as it is (zero).
template <typename Float>
__global__ void coarse_units_kernel(Float* __restrict__ d_v, int n_coarse, int dim, int first)
{
    const int q = blockIdx.x * blockDim.x + threadIdx.x;
    if (q >= n_coarse * dim) return;
    const int v = blockIdx.y;
    const size_t at = static_cast<size_t>(v) * coarse_reals(n_coarse, dim) + coarse_index(q);
    d_v[at] = (q % dim == first + v) ? static_cast<Float>(1) : static_cast<Float>(0);
    d_v[at + WarpSize] = 0;
}

// Column first + v of the matrix of every coarse site (dim x dim, row-major (re, im), in the
// precision Target: the layout of coarse_pass_kernel) = vector v (blockIdx.y) of the coarse field
// d_c, whose component row at site X is entry (row, first + v) of the matrix of X. A thread for
// each (site, row): the coarse operator is put together on the device as it is made, in the
// precision it is kept in.
template <typename Float, typename Target>
__global__ void coarse_columns_kernel(Target* __restrict__ d_target, const Float* __restrict__ d_c,
                                      int n_coarse, int dim, int first)
{
    const int q = blockIdx.x * blockDim.x + threadIdx.x;
    if (q >= n_coarse * dim) return;
    const int v = blockIdx.y;
    const size_t at = static_cast<size_t>(v) * coarse_reals(n_coarse, dim) + coarse_index(q);
    const size_t k = 2 * (static_cast<size_t>(q) * dim + first + v);
    // Through double, as the matrices made on the host and converted on the device were.
    d_target[k] = static_cast<Target>(static_cast<double>(d_c[at]));
    d_target[k + 1] = static_cast<Target>(static_cast<double>(d_c[at + WarpSize]));
}

// -------------------------------------------------------------------------
// Dense matrices on the coarse sites, dim x dim complex numbers each, row-major (re, im), in
// double precision. A block for each site (dim at most 1024), of at most 256 threads; thread t
// takes the rows (or columns) t, t + T, t + 2T, ... (T the threads of the block). OneRow: a
// block of dim threads, one row each, with T = dim known to the compiler, so the loops over the
// rows are one pass. The sums over the rows go in row order whatever T is, so the result does
// not depend on T.
//
// The inverses, by Gauss-Jordan elimination with a pivot in the column: the rows of
// [A | 1] (d_scratch: 4 dim^2 reals per site), each row a thread's; in the steps along a row the
// columns. [A | 1] is kept column after column, so the threads of a warp, which hold
// consecutive rows, read consecutive addresses. d_fail[site]: 1 where a pivot is zero.
// -------------------------------------------------------------------------
template <bool OneRow>
__global__ void blocks_inverse_kernel(
    double* __restrict__ d_out,
    const double* __restrict__ d_a,
    double* __restrict__ d_scratch,
    unsigned* __restrict__ d_fail,
    int dim)
{
    __shared__ double size[1024];
    __shared__ double pivot_value[2];
    __shared__ int pivot_row;
    const int tid = threadIdx.x, T = OneRow ? dim : blockDim.x, wide = 2 * dim;
    const size_t site = blockIdx.x;
    double* m = d_scratch + site * dim * wide * 2;
    const double* a = d_a + site * dim * dim * 2;
    for (int r = tid; r < dim; r += T) {
        for (int c = 0; c < dim; ++c) {
            m[2 * (c * dim + r)] = a[2 * (r * dim + c)];
            m[2 * (c * dim + r) + 1] = a[2 * (r * dim + c) + 1];
            m[2 * ((dim + c) * dim + r)] = (r == c) ? 1.0 : 0.0;
            m[2 * ((dim + c) * dim + r) + 1] = 0.0;
        }
    }
    if (tid == 0) d_fail[site] = 0;
    __syncthreads();

    for (int k = 0; k < dim; ++k) {
        for (int r = tid; r < dim; r += T) {
            const double re = m[2 * (k * dim + r)], im = m[2 * (k * dim + r) + 1];
            size[r] = (r >= k) ? re * re + im * im : -1.0;
        }
        __syncthreads();
        if (tid == 0) {
            int best = k;
            for (int i = k + 1; i < dim; ++i) {
                if (size[i] > size[best]) best = i;
            }
            pivot_row = (size[best] > 0.0) ? best : -1;
        }
        __syncthreads();
        const int p = pivot_row;
        if (p < 0) {
            if (tid == 0) d_fail[site] = 1;
            return;
        }
        // Rows k and p change places, a column at a time.
        if (p != k) {
            for (int c = tid; c < wide; c += T) {
                #pragma unroll
                for (int ri = 0; ri < 2; ++ri) {
                    const double swapped = m[2 * (c * dim + k) + ri];
                    m[2 * (c * dim + k) + ri] = m[2 * (c * dim + p) + ri];
                    m[2 * (c * dim + p) + ri] = swapped;
                }
            }
        }
        __syncthreads();
        if (tid == 0) {
            pivot_value[0] = m[2 * (k * dim + k)];
            pivot_value[1] = m[2 * (k * dim + k) + 1];
        }
        __syncthreads();
        // Row k over the pivot.
        {
            const double pr = pivot_value[0], pi = pivot_value[1];
            const double inverse = 1.0 / (pr * pr + pi * pi);
            for (int c = tid; c < wide; c += T) {
                const double x = m[2 * (c * dim + k)], y = m[2 * (c * dim + k) + 1];
                m[2 * (c * dim + k)] = (x * pr + y * pi) * inverse;
                m[2 * (c * dim + k) + 1] = (y * pr - x * pi) * inverse;
            }
        }
        __syncthreads();
        // The other rows: column k away (row k is only read here).
        for (int r = tid; r < dim; r += T) {
            if (r == k) continue;
            const double fr = m[2 * (k * dim + r)], fi = m[2 * (k * dim + r) + 1];
            for (int c = 0; c < wide; ++c) {
                const double x = m[2 * (c * dim + k)], y = m[2 * (c * dim + k) + 1];
                m[2 * (c * dim + r)] -= fr * x - fi * y;
                m[2 * (c * dim + r) + 1] -= fr * y + fi * x;
            }
        }
        __syncthreads();
    }

    double* out = d_out + site * dim * dim * 2;
    for (int r = tid; r < dim; r += T) {
        for (int c = 0; c < dim; ++c) {
            out[2 * (r * dim + c)] = m[2 * ((dim + c) * dim + r)];
            out[2 * (r * dim + c) + 1] = m[2 * ((dim + c) * dim + r) + 1];
        }
    }
}

// -------------------------------------------------------------------------
// |H|^-1 = V |Lambda|^-1 V^dag for H the Hermitian part of A Gamma_5 (Gamma_5: -1 on the
// second half of the columns), or of A itself without `gamma5`, by the cyclic Jacobi method
// as numerics::hermitian_eigen has it on the CPU: for every pair (p, q), a phase on column
// and row q that makes a_pq real, then a rotation. Index k of the loops of that method is
// taken by the threads as the rows of blocks_inverse_kernel. With cutoff > 0 the eigenvalues
// not above cutoff times the largest in magnitude are left out (abs_inverse of levels.rs);
// else 1 / max(|lambda|, 1e-300). d_scratch: H and V, 4 dim^2 reals a site.
// -------------------------------------------------------------------------
template <bool OneRow>
__global__ void blocks_abs_inverse_gamma5_kernel(
    double* __restrict__ d_out,
    const double* __restrict__ d_a,
    double* __restrict__ d_scratch,
    int dim, int gamma5, double cutoff)
{
    __shared__ double part[1024];
    __shared__ double sum;
    const int tid = threadIdx.x, T = OneRow ? dim : blockDim.x, n = dim;
    const size_t site = blockIdx.x;
    double* h = d_scratch + site * n * n * 4;
    double* v = h + static_cast<size_t>(n) * n * 2;
    const double* a = d_a + site * n * n * 2;
    auto flip = [&](int col) { return (gamma5 && col >= n / 2) ? -1.0 : 1.0; };
    for (int k = tid; k < n; k += T) {
        for (int c = 0; c < n; ++c) {
            // ((A Gamma_5) + (A Gamma_5)^dag) / 2
            h[2 * (k * n + c)] = 0.5 * (flip(c) * a[2 * (k * n + c)] + flip(k) * a[2 * (c * n + k)]);
            h[2 * (k * n + c) + 1] = 0.5 * (flip(c) * a[2 * (k * n + c) + 1] - flip(k) * a[2 * (c * n + k) + 1]);
            v[2 * (k * n + c)] = (k == c) ? 1.0 : 0.0;
            v[2 * (k * n + c) + 1] = 0.0;
        }
    }
    __syncthreads();
    // The sum over the rows k of row_value(k), in row order, for all threads.
    auto total = [&](auto row_value) {
        for (int k = tid; k < n; k += T) part[k] = row_value(k);
        __syncthreads();
        if (tid == 0) {
            double in_order = 0;
            for (int i = 0; i < n; ++i) in_order += part[i];
            sum = in_order;
        }
        __syncthreads();
        const double result = sum;
        __syncthreads();
        return result;
    };
    const double all = total([&](int k) {
        double x = 0;
        for (int c = 0; c < n; ++c) x += h[2 * (k * n + c)] * h[2 * (k * n + c)] + h[2 * (k * n + c) + 1] * h[2 * (k * n + c) + 1];
        return x;
    });

    for (int sweep = 0; sweep < 100; ++sweep) {
        const double off = total([&](int k) {
            double x = 0;
            for (int c = k + 1; c < n; ++c) x += h[2 * (k * n + c)] * h[2 * (k * n + c)] + h[2 * (k * n + c) + 1] * h[2 * (k * n + c) + 1];
            return x;
        });
        if (sqrt(off) <= 1e-15 * sqrt(all)) break;
        for (int p = 0; p < n; ++p) {
            for (int q = p + 1; q < n; ++q) {
                const double gr = h[2 * (p * n + q)], gi = h[2 * (p * n + q) + 1];
                const double g = sqrt(gr * gr + gi * gi);
                // Every thread has read a_pq before the thread of row p overwrites it below (h is
                // in global memory and the block may be several warps); all of them then take
                // the same branch.
                __syncthreads();
                if (g <= 1e-300) continue;
                // d = conj(a_pq) / |a_pq|: column q of H and V times d, then row q of H times conj(d).
                const double dr = gr / g, di = -gi / g;
                for (int k = tid; k < n; k += T) {
                    double* x = h + 2 * (k * n + q);
                    const double xr = x[0], xi = x[1];
                    x[0] = xr * dr - xi * di;
                    x[1] = xr * di + xi * dr;
                    double* y = v + 2 * (k * n + q);
                    const double yr = y[0], yi = y[1];
                    y[0] = yr * dr - yi * di;
                    y[1] = yr * di + yi * dr;
                }
                __syncthreads();
                for (int k = tid; k < n; k += T) {
                    double* x = h + 2 * (q * n + k);
                    const double xr = x[0], xi = x[1];
                    x[0] = xr * dr + xi * di;
                    x[1] = xi * dr - xr * di;
                }
                __syncthreads();
                const double theta = (h[2 * (q * n + q)] - h[2 * (p * n + p)]) / (2.0 * g);
                const double tangent = ((theta >= 0.0) ? 1.0 : -1.0) / (fabs(theta) + sqrt(theta * theta + 1.0));
                const double c = 1.0 / sqrt(tangent * tangent + 1.0), s = tangent * c;
                __syncthreads();
                for (int k = tid; k < n; k += T) {
                    #pragma unroll
                    for (int which = 0; which < 2; ++which) {
                        double* m = which == 0 ? h : v;
                        #pragma unroll
                        for (int ri = 0; ri < 2; ++ri) {
                            const double kp = m[2 * (k * n + p) + ri], kq = m[2 * (k * n + q) + ri];
                            m[2 * (k * n + p) + ri] = c * kp - s * kq;
                            m[2 * (k * n + q) + ri] = s * kp + c * kq;
                        }
                    }
                }
                __syncthreads();
                for (int k = tid; k < n; k += T) {
                    #pragma unroll
                    for (int ri = 0; ri < 2; ++ri) {
                        const double pk = h[2 * (p * n + k) + ri], qk = h[2 * (q * n + k) + ri];
                        h[2 * (p * n + k) + ri] = c * pk - s * qk;
                        h[2 * (q * n + k) + ri] = s * pk + c * qk;
                    }
                }
                __syncthreads();
                if (tid == 0) {
                    h[2 * (p * n + q)] = 0.0;
                    h[2 * (p * n + q) + 1] = 0.0;
                    h[2 * (q * n + p)] = 0.0;
                    h[2 * (q * n + p) + 1] = 0.0;
                }
                __syncthreads();
            }
        }
    }

    // out_ik = sum_j v_ij conj(v_kj) / |lambda_j|, for the rows i = k of the thread.
    double top = 0;
    for (int j = 0; j < n; ++j) top = fmax(top, fabs(h[2 * (j * n + j)]));
    double* out = d_out + site * n * n * 2;
    for (int k = tid; k < n; k += T) {
        for (int col = 0; col < n; ++col) {
            double re = 0, im = 0;
            for (int j = 0; j < n; ++j) {
                const double l = fabs(h[2 * (j * n + j)]);
                const double w = (cutoff > 0) ? ((l > cutoff * top) ? 1.0 / l : 0.0) : 1.0 / fmax(l, 1e-300);
                const double xr = v[2 * (k * n + j)], xi = v[2 * (k * n + j) + 1];
                const double yr = v[2 * (col * n + j)], yi = v[2 * (col * n + j) + 1];
                re += (xr * yr + xi * yi) * w;
                im += (xi * yr - xr * yi) * w;
            }
            out[2 * (k * n + col)] = re;
            out[2 * (k * n + col) + 1] = im;
        }
    }
}

// -------------------------------------------------------------------------
// blocks_abs_inverse_gamma5_kernel with the rotations of disjoint pairs at the same time and H
// in shared memory. The pairs (p, q) of a sweep in the round-robin order: n - 1 rounds of n/2
// pairs that share no index (a dummy index, never rotated, when n is odd), so that in a round
// every pair's phase and rotation act on columns (then rows) no other pair touches; the entry
// (p, q) after a round is that of its own rotation alone, and is set to zero as there.
// (blocks_abs_inverse_gamma5_kernel went through the pairs one at a time with H and V in global
// memory: 3.8 s a launch for 2592 sites of dim 64 on the GPU, 1.15 TB of DRAM traffic.)
//
// H in shared memory, rows abs_inverse_stride(n) doubles apart (an odd number, so that the
// threads of a warp, one row each, read different banks); V there too with VShared (it fits
// the 164 kB of the GPU at n = 64, not the 99 kB of an RTX 3080; in global memory the warps
// waited on it: 6% warps active, long scoreboard), else in d_scratch as before.
// Shared memory: abs_inverse_shared(n, VShared).
// -------------------------------------------------------------------------
__host__ __device__ __forceinline__ int abs_inverse_stride(int n) { return 2 * n + 1; }

__host__ __device__ __forceinline__ size_t abs_inverse_shared(int n, bool v_shared)
{
    // H (and V), then per pair of a round its index pair, phase (2), cosine and sine.
    return static_cast<size_t>(v_shared ? 2 : 1) * n * abs_inverse_stride(n) * sizeof(double) +
           static_cast<size_t>((n + 1) / 2) * (2 * sizeof(int) + 4 * sizeof(double)) +
           static_cast<size_t>(n + 2) * sizeof(double);
}

template <bool VShared, bool OneRow>
__global__ void blocks_abs_inverse_gamma5_rounds_kernel(
    double* __restrict__ d_out,
    const double* __restrict__ d_a,
    double* __restrict__ d_scratch,
    int dim, int gamma5, double cutoff)
{
    extern __shared__ __align__(16) unsigned char dynamic_shmem[];
    const int tid = threadIdx.x, T = OneRow ? dim : blockDim.x, n = dim, ld = abs_inverse_stride(n);
    const int m = n + (n & 1), pairs = m / 2;
    const size_t site = blockIdx.x;
    double* h = reinterpret_cast<double*>(dynamic_shmem);
    double* v_shared = h + static_cast<size_t>(n) * ld;
    double* pair_d = h + static_cast<size_t>(VShared ? 2 : 1) * n * ld;  // re, im
    double* pair_c = pair_d + 2 * pairs;
    double* pair_s = pair_c + pairs;
    double* part = pair_s + pairs;                      // n + 2
    int* pair_p = reinterpret_cast<int*>(part + n + 2);
    int* pair_q = pair_p + pairs;
    double* v = d_scratch + site * n * n * 4 + static_cast<size_t>(n) * n * 2;
    const double* a = d_a + site * n * n * 2;
    auto H = [&](int r, int c) -> double* { return h + static_cast<size_t>(r) * ld + 2 * c; };
    auto V = [&](int r, int c) -> double* {
        if constexpr (VShared) {
            return v_shared + static_cast<size_t>(r) * ld + 2 * c;
        } else {
            return v + 2 * (static_cast<size_t>(r) * n + c);
        }
    };
    auto flip = [&](int col) { return (gamma5 && col >= n / 2) ? -1.0 : 1.0; };
    for (int k = tid; k < n; k += T) {
        for (int c = 0; c < n; ++c) {
            // ((A Gamma_5) + (A Gamma_5)^dag) / 2
            H(k, c)[0] = 0.5 * (flip(c) * a[2 * (k * n + c)] + flip(k) * a[2 * (c * n + k)]);
            H(k, c)[1] = 0.5 * (flip(c) * a[2 * (k * n + c) + 1] - flip(k) * a[2 * (c * n + k) + 1]);
            V(k, c)[0] = (k == c) ? 1.0 : 0.0;
            V(k, c)[1] = 0.0;
        }
    }
    __syncthreads();
    // The sum over the rows k of row_value(k), in row order, for all threads.
    auto total = [&](auto row_value) {
        for (int k = tid; k < n; k += T) part[k] = row_value(k);
        __syncthreads();
        if (tid == 0) {
            double in_order = 0;
            for (int i = 0; i < n; ++i) in_order += part[i];
            part[n] = in_order;
        }
        __syncthreads();
        const double result = part[n];
        __syncthreads();
        return result;
    };
    const double all = total([&](int k) {
        double row_all = 0;
        for (int c = 0; c < n; ++c) row_all += H(k, c)[0] * H(k, c)[0] + H(k, c)[1] * H(k, c)[1];
        return row_all;
    });

    for (int sweep = 0; sweep < 100; ++sweep) {
        const double off = total([&](int k) {
            double row_off = 0;
            for (int c = k + 1; c < n; ++c) row_off += H(k, c)[0] * H(k, c)[0] + H(k, c)[1] * H(k, c)[1];
            return row_off;
        });
        if (sqrt(off) <= 1e-15 * sqrt(all)) break;
        for (int round = 0; round < m - 1; ++round) {
            // The pairs of this round and their phases and rotations.
            for (int k = tid; k < pairs; k += T) {
                int x = (k == 0) ? round : (round + k) % (m - 1);
                int y = (k == 0) ? m - 1 : (round + m - 1 - k) % (m - 1);
                const int p = x < y ? x : y, q = x < y ? y : x;
                double dr = 1, di = 0, c = 1, s = 0;
                bool rotate = false;
                if (q < n) {
                    const double gr = H(p, q)[0], gi = H(p, q)[1];
                    const double g = sqrt(gr * gr + gi * gi);
                    if (g > 1e-300) {
                        rotate = true;
                        // d = conj(a_pq) / |a_pq|; theta from the diagonal, which the phase leaves.
                        dr = gr / g;
                        di = -gi / g;
                        const double theta = (H(q, q)[0] - H(p, p)[0]) / (2.0 * g);
                        const double tangent = ((theta >= 0.0) ? 1.0 : -1.0) / (fabs(theta) + sqrt(theta * theta + 1.0));
                        c = 1.0 / sqrt(tangent * tangent + 1.0);
                        s = tangent * c;
                    }
                }
                pair_p[k] = p;
                pair_q[k] = rotate ? q : -1;
                pair_d[2 * k] = dr;
                pair_d[2 * k + 1] = di;
                pair_c[k] = c;
                pair_s[k] = s;
            }
            __syncthreads();
            // Columns: q times d, then (p, q) rotated, in row k of H and of V.
            for (int k = tid; k < n; k += T) {
                for (int pair = 0; pair < pairs; ++pair) {
                    const int p = pair_p[pair], q = pair_q[pair];
                    if (q < 0) continue;
                    const double dr = pair_d[2 * pair], di = pair_d[2 * pair + 1], c = pair_c[pair], s = pair_s[pair];
                    #pragma unroll
                    for (int which = 0; which < 2; ++which) {
                        double* xp = which == 0 ? H(k, p) : V(k, p);
                        double* xq = which == 0 ? H(k, q) : V(k, q);
                        const double qr = xq[0] * dr - xq[1] * di, qi = xq[0] * di + xq[1] * dr;
                        const double pr = xp[0], pi = xp[1];
                        xp[0] = c * pr - s * qr;
                        xp[1] = c * pi - s * qi;
                        xq[0] = s * pr + c * qr;
                        xq[1] = s * pi + c * qi;
                    }
                }
            }
            __syncthreads();
            // Rows: q times conj(d), then (p, q) rotated, in column k of H.
            for (int k = tid; k < n; k += T) {
                for (int pair = 0; pair < pairs; ++pair) {
                    const int p = pair_p[pair], q = pair_q[pair];
                    if (q < 0) continue;
                    const double dr = pair_d[2 * pair], di = pair_d[2 * pair + 1], c = pair_c[pair], s = pair_s[pair];
                    double* xp = H(p, k);
                    double* xq = H(q, k);
                    const double qr = xq[0] * dr + xq[1] * di, qi = xq[1] * dr - xq[0] * di;
                    const double pr = xp[0], pi = xp[1];
                    xp[0] = c * pr - s * qr;
                    xp[1] = c * pi - s * qi;
                    xq[0] = s * pr + c * qr;
                    xq[1] = s * pi + c * qi;
                }
            }
            __syncthreads();
            for (int k = tid; k < pairs; k += T) {
                if (pair_q[k] < 0) continue;
                const int p = pair_p[k], q = pair_q[k];
                H(p, q)[0] = 0.0;
                H(p, q)[1] = 0.0;
                H(q, p)[0] = 0.0;
                H(q, p)[1] = 0.0;
            }
            __syncthreads();
        }
    }

    // out_ik = sum_j v_ij conj(v_kj) / |lambda_j|, for the rows i = k of the thread.
    double top = 0;
    for (int j = 0; j < n; ++j) top = fmax(top, fabs(H(j, j)[0]));
    double* out = d_out + site * n * n * 2;
    for (int k = tid; k < n; k += T) {
        for (int col = 0; col < n; ++col) {
            double re = 0, im = 0;
            for (int j = 0; j < n; ++j) {
                const double l = fabs(H(j, j)[0]);
                const double w = (cutoff > 0) ? ((l > cutoff * top) ? 1.0 / l : 0.0) : 1.0 / fmax(l, 1e-300);
                const double xr = V(k, j)[0], xi = V(k, j)[1];
                const double yr = V(col, j)[0], yi = V(col, j)[1];
                re += (xr * yr + xi * yi) * w;
                im += (xi * yr - xr * yi) * w;
            }
            out[2 * (k * n + col)] = re;
            out[2 * (k * n + col) + 1] = im;
        }
    }
}

} // namespace bridge_cuda

#endif // BRIDGE_CUDA_MULTIGRID_FOLD_CUH
