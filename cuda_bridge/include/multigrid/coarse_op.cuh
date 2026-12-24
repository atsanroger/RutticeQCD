#ifndef BRIDGE_CUDA_MULTIGRID_COARSE_OP_CUH
#define BRIDGE_CUDA_MULTIGRID_COARSE_OP_CUH

#include "../base/types.h"
#include "../base/constant.h"
#include "../base/field_layout.cuh"
#include <cuda_runtime.h>

// The coarse operator of the multigrid: its passes over a coarse field, the exchange of its
// neighbor copies, and the pieces that build it and its adjoint. Coarse fields as interpolation.cuh says.

namespace bridge_cuda {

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
// A block of threads for each (coarse site, group of Vectors vectors), blockIdx.y the group, of
// coarse_apply_warps(dim) warps: a warp for each row (warp w the rows w, w + warps, ...), its
// lanes the pairs of columns (2 lane, 2 lane + 1), (2 lane + 64, ...), ..., so that a warp reads
// a row of a matrix as one stretch of memory in 16-byte words (a thread for each row read the
// rows 2 dim reals apart: about a third of the bandwidth on 2592 sites of dim 64). The fields
// at X and its eight neighbors, the same for every row, are read once into shared memory
// (Gamma_5 applied); the eight links of a row are read before they are used. The sum of a row
// is the lanes' parts added in a fixed order (the butterfly of coarse_apply_sum), so the result
// does not depend on timing. out must be none of the fields. dim is even.
// The matrices are nearly all that is read. With Vectors > 1 a thread multiplies each element it
// has read into that many vectors, each summed in the same order as with one.
// With the hops and d_sites the blocks take the sites d_sites[blockIdx.x] in place of blockIdx.x
// (a pass without the hops reads no neighbor copy and takes every site): a list of
// some of the sites, so that the sites whose hops read no neighbor copy are computed while the
// copies travel and the others after (each site by one block, the same sums in the same order).
// Shared memory: coarse_apply_shared(dim, hops, vectors) bytes.
// -------------------------------------------------------------------------

template <typename Float>
__host__ __device__ __forceinline__ size_t coarse_apply_shared(int dim, bool hops, int vectors) {
    // For each vector the sums of the rows (2 dim), then for each vector the fields at X and,
    // with the hops, its eight neighbors (9 x 2 dim).
    return static_cast<size_t>(hops ? 20 : 4) * dim * vectors * sizeof(Float);
}

// Columns 2c and 2c + 1 of a row of a matrix (re, im, re, im), 16 bytes at a time.
__device__ __forceinline__ void coarse_apply_pair(const float* p, float& a0, float& b0, float& a1, float& b1) {
    const float4 pair = *reinterpret_cast<const float4*>(p);
    a0 = pair.x; b0 = pair.y; a1 = pair.z; b1 = pair.w;
}
__device__ __forceinline__ void coarse_apply_pair(const double* p, double& a0, double& b0, double& a1, double& b1) {
    const double2 first_pair = reinterpret_cast<const double2*>(p)[0], second_pair = reinterpret_cast<const double2*>(p)[1];
    a0 = first_pair.x; b0 = first_pair.y; a1 = second_pair.x; b1 = second_pair.y;
}

// Warps in a block of coarse_apply_kernel: one for each row, at most 8.
// At most CoarseApplyMaxWarps warps, the bound the kernels are compiled for.
constexpr int CoarseApplyMaxWarps = 8;

__host__ __device__ __forceinline__ int coarse_apply_warps(int dim) {
    return dim < CoarseApplyMaxWarps ? dim : CoarseApplyMaxWarps;
}

// The sum over the lanes of a warp, in every lane.
template <typename Float>
__device__ __forceinline__ Float coarse_apply_sum(Float x) {
    #pragma unroll
    for (int step = WarpSize / 2; step > 0; step >>= 1) x += __shfl_xor_sync(0xffffffffu, x, step);
    return x;
}

// Vectors of a group: a launch of fewer than this takes them one by one (Vectors = 1).
constexpr int CoarseApplyVectors = 8;

// Hops: whether d_hops_of is given. A pass without the hops is a kernel of its own, so that it
// does not carry the registers of the eight links unrolled.
// With the hops at most 85 registers, so that three blocks fit on a multiprocessor.
// A group of vectors has at most 80 registers in single precision, and 128 in double, whose sums
// do not fit in 80.
template <typename Float, bool Hops, int Vectors>
constexpr int CoarseApplyBlocks = (Vectors == 1) ? (Hops ? 3 : 5) : (sizeof(Float) == 4 ? 3 : 2);

template <typename Float, bool Hops, int Vectors = 1>
__global__ void __launch_bounds__(WarpSize * CoarseApplyMaxWarps, CoarseApplyBlocks<Float, Hops, Vectors>) coarse_apply_kernel(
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
    const Float* __restrict__ d_neighbor_copies = nullptr, int n_neighbor_copies = 0,
    const unsigned* __restrict__ d_sites = nullptr)
{
    extern __shared__ __align__(16) unsigned char dynamic_shmem[];
    Float* sum = reinterpret_cast<Float*>(dynamic_shmem);

    // Vector v at site s (0: X, 1 + dir: the neighbor of hop dir): re at
    // fields[v next_field + 2 s dim + col], im dim further.
    Float* fields = sum + 2 * dim * Vectors;
    const int next_field = (Hops ? 18 : 2) * dim;
    // Without the hops the list is not read: that kernel runs at its register cap.
    const int X = (Hops && d_sites != nullptr) ? static_cast<int>(d_sites[blockIdx.x]) : blockIdx.x;
    const int lane = threadIdx.x % WarpSize;
    const int warp = threadIdx.x / WarpSize;
    const int warps = blockDim.x / WarpSize;
    const size_t field_reals = complex_field_reals(n_coarse, dim);
    const size_t first = blockIdx.y * Vectors * field_reals;
    const size_t matrix = static_cast<size_t>(dim) * dim;
    auto at_row = [&](int row, int v) {
        return first + v * field_reals + real_part_index(static_cast<size_t>(X) * dim + row);
    };

    // The whole block of threads leaves, or none of it.
    if (even_odd != WholeLattice && static_cast<int>(d_odd[X]) != even_odd) {
        for (int v = 0; v < Vectors; ++v) {
            for (int row = threadIdx.x; row < dim; row += blockDim.x) {
                d_out[at_row(row, v)] = 0;
                d_out[at_row(row, v) + WarpSize] = 0;
            }
        }
        return;
    }

    for (int e = threadIdx.x; e < (Hops ? 9 : 1) * dim; e += blockDim.x) {
        const int s = e / dim, col = e % dim;
        const Float* f = (s == 0) ? d_diag_of : d_hops_of;
        if (f == nullptr) continue;
        size_t Y = (s == 0) ? X : d_neighbor_sites[static_cast<size_t>(s - 1) * n_coarse + X];
        // On several processes a neighbor Y >= n_coarse is a neighbor copy: site Y - n_coarse of
        // d_neighbor_copies, a field of n_neighbor_copies sites (the faces of the neighboring processes).
        size_t q, reals = field_reals;
        if (Y >= static_cast<size_t>(n_coarse)) {
            Y -= n_coarse;
            f = d_neighbor_copies;
            reals = complex_field_reals(n_neighbor_copies, dim);
        }
        q = blockIdx.y * Vectors * reals + real_part_index(Y * dim + col);
        const Float flip = (gamma5 && col >= dim / 2) ? static_cast<Float>(-1.0) : static_cast<Float>(1.0);
        #pragma unroll
        for (int v = 0; v < Vectors; ++v) {
            Float* to = fields + v * next_field + 2 * s * dim + col;
            to[0] = flip * f[q + v * reals];
            to[dim] = flip * f[q + v * reals + WarpSize];
        }
    }
    __syncthreads();

    // This lane's part of (m x)_row for the matrix m and each vector x, whose real parts are at
    // x0 + v next and imaginary parts dim further: its pairs of columns, read once.
    auto times = [&](const Float* m, const Float* x0, int next, int row, Float (&re)[Vectors], Float (&im)[Vectors]) {
        const Float* m_row = m + 2 * static_cast<size_t>(dim) * row;
        for (int col = 2 * lane; col < dim; col += 2 * WarpSize) {
            Float a0, b0;
            Float a1, b1;
            coarse_apply_pair(m_row + 2 * col, a0, b0, a1, b1);
            #pragma unroll
            for (int v = 0; v < Vectors; ++v) {
                const Float* xr = x0 + v * next;
                const Float* xi = xr + dim;
                re[v] += a0 * xr[col] - b0 * xi[col];
                im[v] += a0 * xi[col] + b0 * xr[col];
                re[v] += a1 * xr[col + 1] - b1 * xi[col + 1];
                im[v] += a1 * xi[col + 1] + b1 * xr[col + 1];
            }
        }
    };
    // The row as it leaves the kernel: Gamma_5 on it with `gamma5`.
    auto store = [&](int row, int v, Float re, Float im) {
        const Float flip = (gamma5 && row >= dim / 2) ? static_cast<Float>(-1.0) : static_cast<Float>(1.0);
        d_out[at_row(row, v)] = flip * re;
        d_out[at_row(row, v) + WarpSize] = flip * im;
    };

    for (int row = warp; row < dim; row += warps) {
        Float re[Vectors], im[Vectors];
        #pragma unroll
        for (int v = 0; v < Vectors; ++v) re[v] = im[v] = 0;
        if (d_diag_of != nullptr) {
            times(d_diag + 2 * matrix * X, fields, next_field, row, re, im);
        }

        if constexpr (Hops) {
            Float hr[Vectors], hi[Vectors];
            #pragma unroll
            for (int v = 0; v < Vectors; ++v) hr[v] = hi[v] = 0;
            #pragma unroll
            for (int dir = 0; dir < 8; ++dir) {
                const size_t link = static_cast<size_t>(dir) * n_coarse + X;
                times(d_links + 2 * matrix * link, fields + 2 * (1 + dir) * dim, next_field, row, hr, hi);
            }
            #pragma unroll
            for (int v = 0; v < Vectors; ++v) {
                re[v] += sign * hr[v];
                im[v] += sign * hi[v];
            }
        }

        #pragma unroll
        for (int v = 0; v < Vectors; ++v) {
            re[v] = coarse_apply_sum(re[v]);
            im[v] = coarse_apply_sum(im[v]);
            if (d_base != nullptr) {
                re[v] += d_base[at_row(row, v)];
                im[v] += d_base[at_row(row, v) + WarpSize];
            }
            if (d_inverse != nullptr) {
                if (lane == 0) {
                    sum[2 * dim * v + row] = re[v];
                    sum[2 * dim * v + dim + row] = im[v];
                }
            } else if (lane == 0) {
                store(row, v, re[v], im[v]);
            }
        }
    }

    if (d_inverse == nullptr) return;
    __syncthreads();
    for (int row = warp; row < dim; row += warps) {
        Float re[Vectors], im[Vectors];
        #pragma unroll
        for (int v = 0; v < Vectors; ++v) re[v] = im[v] = 0;
        times(d_inverse + 2 * matrix * X, sum, 2 * dim, row, re, im);
        #pragma unroll
        for (int v = 0; v < Vectors; ++v) {
            re[v] = coarse_apply_sum(re[v]);
            im[v] = coarse_apply_sum(im[v]);
            if (lane == 0) store(row, v, re[v], im[v]);
        }
    }
}

// Columns per lane of coarse_adjoint_apply_kernel: 2 lane + 2 WarpSize i, i < this, so dim at
// most 2 WarpSize CoarseAdjointChunks.
constexpr int CoarseAdjointChunks = 4;

// Shared memory of coarse_adjoint_apply_kernel: the fields at X and at the eight sites whose hops
// reach X (9 x 2 dim), and the sums of every warp (warps x 2 dim).
template <typename Float>
__host__ __device__ __forceinline__ size_t coarse_adjoint_apply_shared(int dim) {
    return static_cast<size_t>(18 + 2 * coarse_apply_warps(dim)) * dim * sizeof(Float);
}

// The exact adjoint of the coarse operator applied without building it:
//   out(X) = A(X)^dag v(X) + sum_dir B_dir(Y)^dag v(Y),  Y = d_from[dir][X],
// the site whose hop dir reaches X (d_neighbor_sites[dir][Y] = X). The matrices are read as
// coarse_apply_kernel reads them, a row at a time across the lanes of a warp: warp w takes the
// rows k = w, w + warps, ... of every matrix M and adds conj(M[k][c]) v_k into column c, a lane
// holding the columns 2 lane + 2 WarpSize i. The sums of the warps are then added in the order
// of the warps, so the result does not depend on the scheduling (no atomics).
template <typename Float>
__global__ void __launch_bounds__(WarpSize * CoarseApplyMaxWarps) coarse_adjoint_apply_kernel(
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
    const int lane = threadIdx.x % WarpSize;
    const int warp = threadIdx.x / WarpSize;
    const int warps = blockDim.x / WarpSize;
    const size_t first = blockIdx.y * complex_field_reals(n_coarse, dim);
    const size_t matrix = static_cast<size_t>(dim) * dim;

    for (int e = threadIdx.x; e < 9 * dim; e += blockDim.x) {
        const int s = e / dim, k = e % dim;
        const size_t Y = (s == 0) ? X : d_from[static_cast<size_t>(s - 1) * n_coarse + X];
        const size_t q = first + real_part_index(Y * dim + k);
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
                    Float a0, b0;
                    Float a1, b1;
                    coarse_apply_pair(m_row + 2 * col, a0, b0, a1, b1);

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
        const size_t at = first + real_part_index(static_cast<size_t>(X) * dim + c);
        d_out[at] = r;
        d_out[at + WarpSize] = i;
    }
}

// Several processes: the sites d_sites[0 .. n) of a coarse field of n_coarse sites to d_buf, a
// coarse field of n sites (a face to send), and such a field to sites first .. first + n of a
// field of n_neighbor_copies sites (the neighbor copies of a face received). GridStride over the complex numbers,
// blockIdx.y the vector.
template <typename Float>
__global__ void coarse_gather_kernel(Float* __restrict__ d_buf, const Float* __restrict__ d_field,
                                     const unsigned* __restrict__ d_sites, int n, int n_coarse, int dim)
{
    for (const size_t q : GridStride(static_cast<size_t>(n) * dim)) {
        const size_t site = d_sites[q / dim], k = q % dim;
        const size_t to = blockIdx.y * complex_field_reals(n, dim) + real_part_index(q);
        const size_t from = blockIdx.y * complex_field_reals(n_coarse, dim) + real_part_index(site * dim + k);
        d_buf[to] = d_field[from];
        d_buf[to + WarpSize] = d_field[from + WarpSize];
    }
}

template <typename Float>
__global__ void coarse_place_kernel(Float* __restrict__ d_neighbor_copies, const Float* __restrict__ d_buf,
                                    int first, int n, int n_neighbor_copies, int dim)
{
    for (const size_t q : GridStride(static_cast<size_t>(n) * dim)) {
        const size_t from = blockIdx.y * complex_field_reals(n, dim) + real_part_index(q);
        const size_t to = blockIdx.y * complex_field_reals(n_neighbor_copies, dim) + real_part_index(static_cast<size_t>(first) * dim + q);
        d_neighbor_copies[to] = d_buf[from];
        d_neighbor_copies[to + WarpSize] = d_buf[from + WarpSize];
    }
}

// v = Gamma_5 v on the coarse lattice, every vector.
template <typename Float>
__global__ void coarse_gamma5_kernel(Float* __restrict__ d_v, int n_coarse, int dim)
{
    for (const size_t index : GridStride(static_cast<size_t>(n_coarse) * dim)) {
        const int q = static_cast<int>(index);
        if (q % dim < dim / 2) continue;
        const size_t at = blockIdx.y * complex_field_reals(n_coarse, dim) + real_part_index(q);
        d_v[at] = -d_v[at];
        d_v[at + WarpSize] = -d_v[at + WarpSize];
    }
}

// The coarse unit vectors of the components first .. first + vectors: vector v (blockIdx.y) is 1
// at component first + v of every coarse site and 0 at the others. GridStride over (site,
// component); the padding of the field is left as it is (zero).
template <typename Float>
__global__ void coarse_unit_vectors_kernel(Float* __restrict__ d_v, int n_coarse, int dim, int first)
{
    for (const size_t index : GridStride(static_cast<size_t>(n_coarse) * dim)) {
        const int q = static_cast<int>(index);
        const int v = blockIdx.y;
        const size_t at = static_cast<size_t>(v) * complex_field_reals(n_coarse, dim) + real_part_index(q);
        d_v[at] = (q % dim == first + v) ? static_cast<Float>(1) : static_cast<Float>(0);
        d_v[at + WarpSize] = 0;
    }
}

// Column first + v of the matrix of every coarse site (dim x dim, row-major (re, im), in the
// precision Target: the layout of coarse_apply_kernel) = vector v (blockIdx.y) of the coarse field
// d_c, whose component row at site X is entry (row, first + v) of the matrix of X. GridStride over
// (site, row): the coarse operator is put together on the device as it is made, in the
// precision it is kept in.
template <typename Float, typename Target>
__global__ void coarse_store_columns_kernel(Target* __restrict__ d_target, const Float* __restrict__ d_c,
                                      int n_coarse, int dim, int first)
{
    for (const size_t index : GridStride(static_cast<size_t>(n_coarse) * dim)) {
        const int q = static_cast<int>(index);
        const int v = blockIdx.y;
        const size_t at = static_cast<size_t>(v) * complex_field_reals(n_coarse, dim) + real_part_index(q);
        const size_t k = 2 * (static_cast<size_t>(q) * dim + first + v);
        // Through double, as the matrices made on the host and converted on the device were.
        d_target[k] = static_cast<Target>(static_cast<double>(d_c[at]));
        d_target[k + 1] = static_cast<Target>(static_cast<double>(d_c[at + WarpSize]));
    }
}

// -------------------------------------------------------------------------
// The blocks of the exact adjoint of a coarse operator (coarse_apply_kernel's layout):
// out[d][X] = m[d][Y]^dag with Y = d_from[d n + X] (Y = X without d_from), for `dirs`
// directions of n_coarse matrices of dim x dim. The entries by GridStride.
// -------------------------------------------------------------------------
template <typename Float>
__global__ void coarse_adjoint_assemble_kernel(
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

} // namespace bridge_cuda

#endif // BRIDGE_CUDA_MULTIGRID_COARSE_OP_CUH
