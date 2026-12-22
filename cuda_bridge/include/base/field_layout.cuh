#ifndef BRIDGE_CUDA_BASE_FIELD_LAYOUT_CUH
#define BRIDGE_CUDA_BASE_FIELD_LAYOUT_CUH

#include "types.h"
#include <cuda_runtime.h>

namespace bridge_cuda {

// -------------------------------------------------------------------------
// AoSoA Indexing functions (aligned with RutticeQCD Aosoa<32>)
// -------------------------------------------------------------------------

// Generic AoSoA array index: float `float_in_site` of the N floats a field holds at each site
__host__ __device__ __forceinline__ int aosoa_idx(int float_in_site, int site, int N) {
    int chunk    = site / WarpSize;
    int in_chunk = site % WarpSize;
    return (chunk * N + float_in_site) * WarpSize + in_chunk;
}

// 4D spinor field index: color < NColor, spin < NSpin, ri 0 (real) or 1 (imaginary);
// site is the site's number in the field
__host__ __device__ __forceinline__ int aosoa_spinor_idx(int color, int spin, int ri, int site) {
    int float_in_spinor = ri + NComplex * (color + NColor * spin);
    return aosoa_idx(float_in_spinor, site, NColorSpinorReals);
}

// 5D spinor field index of float float_in_spinor of the spinor at s_5th < Ls of `site`.
// A chunk is WarpSize sites at one s_5th: the Ls chunks of a group of sites follow one another.
__host__ __device__ __forceinline__ int aosoa_5d_idx(int float_in_spinor, int s_5th, int Ls, int site) {
    int chunk    = (site / WarpSize) * Ls + s_5th;
    int in_chunk = site % WarpSize;
    return (chunk * NColorSpinorReals + float_in_spinor) * WarpSize + in_chunk;
}

// The same by color, spin and ri, as in aosoa_spinor_idx.
__host__ __device__ __forceinline__ int aosoa_5d_spinor_idx(int color, int spin, int ri, int s_5th, int Ls, int site) {
    return aosoa_5d_idx(ri + NComplex * (color + NColor * spin), s_5th, Ls, site);
}

// Floats of one vector (one field) of `sites` sites with Ls spinors each, the sites padded to a
// multiple of WarpSize; vector v of a field begins at v * floats_per_vector(sites, Ls).
__host__ __device__ __forceinline__ size_t floats_per_vector(int sites, int Ls) {
    return static_cast<size_t>((sites + WarpSize - 1) / WarpSize) * WarpSize * Ls * NColorSpinorReals;
}

// Fields of complex numbers (coarse fields, and every field as BLAS sees it) hold them in blocks
// of WarpSize, the real parts of a block before its imaginary parts. The real part of number q
// is here; its imaginary part is WarpSize further.
__host__ __device__ __forceinline__ size_t real_part_index(size_t q) {
    return (q / WarpSize) * 2 * WarpSize + q % WarpSize;
}

// Reals of such a field of n sites with dim complex numbers each, padded to whole blocks.
__host__ __device__ __forceinline__ size_t complex_field_reals(int n, int dim) {
    return (static_cast<size_t>(n) * dim + WarpSize - 1) / WarpSize * 2 * WarpSize;
}

// -------------------------------------------------------------------------
// 4D Site Index and Coordinates Mapping
// -------------------------------------------------------------------------
// The coordinates xc of site `site` of a lattice of extent dims, x running fastest, t slowest.
__host__ __device__ __forceinline__ void site_to_coords(int site, int xc[NDim], const int dims[NDim])
{
    xc[0] = site % dims[0];
    int rem = site / dims[0];
    xc[1] = rem % dims[1];
    rem = rem / dims[1];
    xc[2] = rem % dims[2];
    xc[3] = rem / dims[2];
}

// The number of the site at coordinates xc of a lattice of extent dims.
__host__ __device__ __forceinline__ int coords_to_site(const int xc[NDim], const int dims[NDim])
{
    return xc[0] + dims[0] * (xc[1] + dims[1] * (xc[2] + dims[2] * xc[3]));
}

// Which sites a field holds, or a kernel writes: (x + y + z + t) % 2 = 0 or 1, or all of them.
enum EvenOdd { EvenSites = 0, OddSites = 1, WholeLattice = -1 };
static_assert(static_cast<int>(EvenSites) == static_cast<int>(BRIDGE_CUDA_EVEN_SITES) &&
              static_cast<int>(OddSites) == static_cast<int>(BRIDGE_CUDA_ODD_SITES) &&
              static_cast<int>(WholeLattice) == static_cast<int>(BRIDGE_CUDA_WHOLE_LATTICE),
              "the values of BridgeCudaEvenOdd (base/types.h)");

// How a field numbers its sites, as Bridge++'s Index_lex and Index_eo: all sites in lexical
// order, or the even or the odd sites alone, numbered x/2. A template parameter of the hop
// kernels, so that the other case leaves no branch in the code.
enum class SiteIndex { Lexical, EvenOdd };

// The coordinates of site `site` of a field on the even (even_odd 0) or the odd (1) sites of a lattice of extent dims.
__host__ __device__ __forceinline__ void half_site_to_coords(
    int site, int even_odd, int xc[NDim], const int dims[NDim])
{
    int rem = site / (dims[0] / 2);
    xc[1] = rem % dims[1]; rem /= dims[1];
    xc[2] = rem % dims[2];
    xc[3] = rem / dims[2];
    xc[0] = 2 * (site % (dims[0] / 2)) + ((even_odd + xc[1] + xc[2] + xc[3]) & 1);
}

// Where the site at coordinates xc is in a field: coords_to_site, or on a field of the even or the odd sites
// the inverse of half_site_to_coords, x/2 + (dims[0]/2) rest. dims[0] is even, so that is the
// lexical number halved, which needs no register for dims[0]/2 beside dims[0].
__host__ __device__ __forceinline__ int coords_to_field_site(const int xc[NDim], const int dims[NDim], bool half_lattice)
{
    const int lexical = xc[0] + dims[0] * (xc[1] + dims[1] * (xc[2] + dims[2] * xc[3]));
    return half_lattice ? lexical / 2 : lexical;
}

// -------------------------------------------------------------------------
/*
Usage of GridStride:

    for (size_t i : GridStride(n)) {
        // content
    }

=>>>


    GridStride range(n);
    auto it  = range.begin();
    auto end = range.end();
    for (; it != end; ++it) {
        size_t i = *it;
        // content
    }

*/
// -------------------------------------------------------------------------
// For kernels whose elements are independent; kernels whose threads must share a site use site_block (hops.cuh).
struct GridStride {
    size_t start;
    size_t stride;
    size_t total;

    __device__ __forceinline__ explicit GridStride(size_t n)
        : start(static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x),
          stride(static_cast<size_t>(blockDim.x) * gridDim.x),
          total(n) {}

    struct Iterator {
        size_t i;
        size_t stride;
        __device__ __forceinline__ size_t operator*() const { return i; }
        __device__ __forceinline__ Iterator& operator++() { i += stride; return *this; }
        __device__ __forceinline__ bool operator!=(const Iterator& end) const { return i < end.i; }
    };

    __device__ __forceinline__ Iterator begin() const { return {start, stride}; }
    __device__ __forceinline__ Iterator end() const { return {total, stride}; }
};

// Blocks of block_size threads for a GridStride launch over n elements, at most 2^18 threads in all.
inline int grid_size_for(size_t n, int block_size) {
    const size_t blocks = (n + block_size - 1) / block_size;
    const size_t most = (1u << 18) / block_size;
    return static_cast<int>(blocks < most ? blocks : most);
}

} // namespace bridge_cuda

#endif // BRIDGE_CUDA_BASE_FIELD_LAYOUT_CUH
