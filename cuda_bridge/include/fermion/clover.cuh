#ifndef BRIDGE_CUDA_FERMION_CLOVER_CUH
#define BRIDGE_CUDA_FERMION_CLOVER_CUH

#include "../base/types.h"
#include "../base/field_layout.cuh"
#include "../base/su3.cuh"
#include "../base/constant.h"
#include "../base/gamma.cuh"

// The clover operator D = T - kappa hops, Dirac representation.
//
// T, the block of D within a site (1 - kappa c_SW sigma F, or its inverse), commutes with
// gamma_5 and is stored as RutticeQCD stores it: 72 reals per site, the block on gamma_5 = +1
// and then the one on gamma_5 = -1, each a packed Hermitian 6 x 6 matrix (index color +
// 3 spin): the six real diagonal entries, then the upper triangle row by row as (re, im).
// In the Dirac representation gamma_5 = [[0, 1], [1, 0]], with eigenvectors
// (e_a +- e_(a+2)) / sqrt(2).

namespace bridge_cuda {

// y = M x for the packed Hermitian 6 x 6 matrix `which` (0 or 1) of `site`.
template <typename Float>
__device__ __forceinline__ void hermitian6_mul(
    Float y[NCloverBlockRows][NComplex],
    const Float* __restrict__ d_clover,
    int which, int site,
    const Float x[NCloverBlockRows][NComplex])
{
    const int base = (NCloverReals / 2) * which;
    #pragma unroll
    for (int r = 0; r < NCloverBlockRows; ++r) {
        const Float d = d_clover[aosoa_idx(base + r, site, NCloverReals)];
        y[r][0] = mul_rn(d, x[r][0]);
        y[r][1] = mul_rn(d, x[r][1]);
    }
    int k = NCloverBlockRows;
    #pragma unroll
    for (int r = 0; r < NCloverBlockRows; ++r) {
        #pragma unroll
        for (int c = r + 1; c < NCloverBlockRows; ++c) {
            const Float zr = d_clover[aosoa_idx(base + k, site, NCloverReals)];
            const Float zi = d_clover[aosoa_idx(base + k + 1, site, NCloverReals)];
            // y_r += z x_c,  y_c += conj(z) x_r, fused in a fixed order (su3.cuh, mul_rn)
            c_macc(y[r][0], y[r][1], zr, zi, x[c][0], x[c][1]);
            c_conj_macc(y[c][0], y[c][1], zr, zi, x[r][0], x[r][1]);
            k += NComplex;
        }
    }
}

// out = T psi, with psi at `at` of d_in and T that of the site `site` of the lattice; the
// hops of the clover operator start from it (hops.cuh, hop_kernel with Clover).
template <typename Float>
__device__ __forceinline__ void clover_site(
    Float out[NSpin][NColor][NComplex],
    const Float* __restrict__ d_in,
    const Float* __restrict__ d_clover,
    int at, int site)
{
    // The components along e_a + e_(a+2) and e_a - e_(a+2), without the 1/sqrt(2).
    Float plus[NCloverBlockRows][NComplex], minus[NCloverBlockRows][NComplex];
    #pragma unroll
    for (int spin = 0; spin < NSpinHalf; ++spin) {
        #pragma unroll
        for (int c = 0; c < NColor; ++c) {
            #pragma unroll
            for (int ri = 0; ri < NComplex; ++ri) {
                const Float upper = d_in[aosoa_spinor_idx(c, spin, ri, at)];
                const Float lower = d_in[aosoa_spinor_idx(c, spin + NSpinHalf, ri, at)];
                plus[c + NColor * spin][ri]  = upper + lower;
                minus[c + NColor * spin][ri] = upper - lower;
            }
        }
    }
    Float p[NCloverBlockRows][NComplex], m[NCloverBlockRows][NComplex];
    hermitian6_mul<Float>(p, d_clover, 0, site, plus);
    hermitian6_mul<Float>(m, d_clover, 1, site, minus);

    // Back to spin components; the two 1/sqrt(2) make 1/2.
    #pragma unroll
    for (int spin = 0; spin < NSpinHalf; ++spin) {
        #pragma unroll
        for (int c = 0; c < NColor; ++c) {
            #pragma unroll
            for (int ri = 0; ri < NComplex; ++ri) {
                const int k = c + NColor * spin;
                out[spin][c][ri]     = static_cast<Float>(0.5) * (p[k][ri] + m[k][ri]);
                out[spin + NSpinHalf][c][ri] = static_cast<Float>(0.5) * (p[k][ri] - m[k][ri]);
            }
        }
    }
}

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
    for (int spin = 0; spin < NSpin; ++spin) {
        #pragma unroll
        for (int c = 0; c < NColor; ++c) {
            out[aosoa_spinor_idx(c, spin, 0, at)] = site_out[spin][c][0];
            out[aosoa_spinor_idx(c, spin, 1, at)] = site_out[spin][c][1];
        }
    }
}

} // namespace bridge_cuda

#endif // BRIDGE_CUDA_FERMION_CLOVER_CUH
