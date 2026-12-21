#ifndef BRIDGE_CUDA_FERMION_CLOVER_CUH
#define BRIDGE_CUDA_FERMION_CLOVER_CUH

#include "../base/types.h"
#include "../base/field_layout.cuh"
#include "../base/su3.cuh"
#include "../base/gamma.cuh"
#include "hops.cuh"

// The clover operator D = T - kappa hops, Dirac representation.
//
// T, the block of D within a site (1 - kappa c_SW sigma F, or its inverse), commutes with
// gamma_5 and is stored as RutticeQCD stores it: 72 reals per site, the block on gamma_5 = +1
// and then the one on gamma_5 = -1, each a packed Hermitian 6 x 6 matrix (index color +
// 3 spin): the six real diagonal entries, then the upper triangle row by row as (re, im).
// In the Dirac representation gamma_5 = [[0, 1], [1, 0]], with eigenvectors
// (e_a +- e_(a+2)) / sqrt(2).

namespace bridge_cuda {

// -------------------------------------------------------------------------
// out = T in, with the blocks of T (or of its inverse) in d_clover: on the whole lattice
// (even_odd < 0), or in and out on the even (0) or the odd (1) sites. The blocks are those of every site of
// the lattice. Every vector of the fields; the spinors of a site (hops.cuh) are its vectors,
// which read the same block.
// -------------------------------------------------------------------------
template <typename Float>
__global__ void clover_term_kernel(
    Float* __restrict__ d_out,
    const Float* __restrict__ d_in,
    const Float* __restrict__ d_clover,
    int nx, int ny, int nz, int nt,
    int even_odd,
    int vectors)
{
    const int sites = ((even_odd != WholeLattice) ? nx / 2 : nx) * ny * nz * nt;
    const int at = blockIdx.x * blockDim.x + threadIdx.x;
    const int v = blockIdx.y * blockDim.y + threadIdx.y;
    if (at >= sites || v >= vectors) return;
    const Float* __restrict__ in = d_in + v * floats_per_vector(sites, 1);
    Float* __restrict__ out = d_out + v * floats_per_vector(sites, 1);
    int site = at;
    if (even_odd != WholeLattice) {
        int xc[NDim];
        const int dims[NDim] = {nx, ny, nz, nt};
        half_site_to_coords(at, even_odd, xc, dims);
        site = coords_to_site(xc, dims);
    }
    Float site_out[NSpin][NColor][NComplex];
    clover_site<Float>(site_out, in, d_clover, at, site);
    #pragma unroll
    for (int s = 0; s < NSpin; ++s) {
        #pragma unroll
        for (int c = 0; c < NColor; ++c) {
            out[aosoa_spinor_idx(c, s, 0, at)] = site_out[s][c][0];
            out[aosoa_spinor_idx(c, s, 1, at)] = site_out[s][c][1];
        }
    }
}

} // namespace bridge_cuda

#endif // BRIDGE_CUDA_FERMION_CLOVER_CUH
