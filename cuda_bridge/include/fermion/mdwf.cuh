#ifndef BRIDGE_CUDA_FERMION_MDWF_CUH
#define BRIDGE_CUDA_FERMION_MDWF_CUH

#include "../base/types.h"
#include "../base/constant.h"
#include "../base/field_layout.cuh"
#include "../base/su3.cuh"
#include "../base/gamma.cuh"
#include "hops.cuh"
#include <cuda_runtime.h>

// The plain Möbius domain-wall operator (Neff's alpha = 1), Dirac representation. With
// P+- = (1 +- gamma_5)/2 and the hop in the fifth dimension
//
//   (Y psi)_s = - P- psi_{s+1} - P+ psi_{s-1}     (+ m instead of - 1 across the walls),
//
//   D psi = d+ psi + d- Y psi + H (b - c Y) psi,   d+ = 1 + b (4 - M5),   d- = 1 - c (4 - M5),
//
// and D^dag psi = d+ psi + d- Y^dag psi + (b - c Y^dag) H^dag psi, with H the hops of
// hops.cuh at kappa = 1/2. C = d+ + d- Y is the part of D within a site of the
// four-dimensional lattice. The fields are those of hops.cuh.
//
// What acts within a site (C and its inverse, Neff's Q, the factor b - c Y^dag of the adjoint
// hops, and their products) is a matrix product: fifth_gemm.cuh.

namespace bridge_cuda {

// -------------------------------------------------------------------------
// out = D in on the whole lattice, in one pass. One thread for each (site, vector, s), as in
// hop_kernel; with several processes its bulk or its boundary (`ComputedSites`, as in hop_kernel).
// -------------------------------------------------------------------------
template <typename Float, bool MultiRHS, int ComputedSites = AllSites>
__global__ void mdwf_dslash_kernel(
    Float* __restrict__ d_out,
    const Float* __restrict__ d_in,
    const Float* __restrict__ d_gauge, int link_rows,
    HopLattice<Float> lattice, HopCoefficients<Float> coefficients, int vectors,
    Float M5,
    CommInfo<Float> info = {})
{
    // A copy in registers: a pointer into lattice would put it in local memory.
    const int dims[NDim] = {lattice.dims[0], lattice.dims[1], lattice.dims[2], lattice.dims[3]};
    const int Ls = lattice.Ls, sites = dims[0] * dims[1] * dims[2] * dims[3];
    const Float mass = coefficients.mass;
    const Float b5 = coefficients.b5;
    const Float c5 = coefficients.c5;
    const int thread = blockIdx.x * blockDim.x + threadIdx.x;
    const int site_spinor = blockIdx.y * blockDim.y + threadIdx.y;
    if (thread >= (ComputedSites == BoundarySites ? info.boundary_sites : sites) || site_spinor >= Ls * vectors) return;
    const int site = (ComputedSites == BoundarySites) ? info.boundary[thread] : thread;
    const int s_5th = MultiRHS ? site_spinor % Ls : site_spinor;
    const size_t floats_before_vector = MultiRHS ? (site_spinor / Ls) * floats_per_vector(sites, Ls) : 0;
    d_out += floats_before_vector;
    d_in += floats_before_vector;

    int xc[NDim];
    site_to_coords(site, xc, dims);
    if (ComputedSites == BulkSites && on_boundary(info, xc, dims)) return;
    const Float d_plus  = static_cast<Float>(1.0) + b5 * (static_cast<Float>(4.0) - M5);
    const Float d_minus = static_cast<Float>(1.0) - c5 * (static_cast<Float>(4.0) - M5);

    // H (not H^dag) and kappa 1/2 set here as constants: the compiler then drops their branches in
    // hops (from the launcher they would be known only at run time).
    coefficients.dagger = false;
    coefficients.kappa = static_cast<Float>(0.5);
    Float site_out[NSpin][NColor][NComplex];
    a_plus_y_Y<Float>(site_out, d_in, s_5th, Ls, site, mass, d_plus, d_minus, false);
    if constexpr (ComputedSites == BoundarySites) {
        hops<Float, true>(site_out, d_in, d_gauge, link_rows, xc, s_5th, lattice, coefficients, 0xFF, &info,
                          MultiRHS ? site_spinor / Ls : 0);
    } else {
        hops<Float>(site_out, d_in, d_gauge, link_rows, xc, s_5th, lattice, coefficients);
    }
    #pragma unroll
    for (int spin = 0; spin < NSpin; ++spin) {
        #pragma unroll
        for (int c = 0; c < NColor; ++c) {
            d_out[aosoa_5d_spinor_idx(c, spin, 0, s_5th, Ls, site)] = site_out[spin][c][0];
            d_out[aosoa_5d_spinor_idx(c, spin, 1, s_5th, Ls, site)] = site_out[spin][c][1];
        }
    }
}

// -------------------------------------------------------------------------
// out = (a1 + y1 Y) x + (a2 + y2 Y) z, or with Y^dag, on `sites` sites; d_z may be null
// (no second term). out must be neither x nor z.
// -------------------------------------------------------------------------
template <typename Float>
__global__ void mdwf_fifth_kernel(
    Float* __restrict__ d_out,
    const Float* __restrict__ d_x,
    const Float* __restrict__ d_z,
    int sites,
    int Ls,
    Float mass,
    Float a1, Float y1, Float a2, Float y2,
    int dagger)
{
    for (size_t at : GridStride(sites)) {
        const int site = static_cast<int>(at);
        for (int s_5th = 0; s_5th < Ls; ++s_5th) {
            Float site_out[NSpin][NColor][NComplex];
            a_plus_y_Y<Float>(site_out, d_x, s_5th, Ls, site, mass, a1, y1, dagger != 0);

            if (d_z != nullptr) {
                Float second[NSpin][NColor][NComplex];
                a_plus_y_Y<Float>(second, d_z, s_5th, Ls, site, mass, a2, y2, dagger != 0);
                #pragma unroll
                for (int spin = 0; spin < NSpin; ++spin) {
                    #pragma unroll
                    for (int c = 0; c < NColor; ++c) {
                        site_out[spin][c][0] += second[spin][c][0];
                        site_out[spin][c][1] += second[spin][c][1];
                    }
                }
            }

            #pragma unroll
            for (int spin = 0; spin < NSpin; ++spin) {
                #pragma unroll
                for (int c = 0; c < NColor; ++c) {
                    d_out[aosoa_5d_spinor_idx(c, spin, 0, s_5th, Ls, site)] = site_out[spin][c][0];
                    d_out[aosoa_5d_spinor_idx(c, spin, 1, s_5th, Ls, site)] = site_out[spin][c][1];
                }
            }
        }
    }
}

// -------------------------------------------------------------------------
// out = gamma_5 in on `sites` sites of Ls spinors (Ls = 1: a four-dimensional field); with
// `reflect` the fifth dimension is reflected as well, out_s = gamma_5 in_(Ls-1-s), which
// is the Gamma_5 of domain-wall fermions. out must not be in.
// -------------------------------------------------------------------------
template <typename Float>
__global__ void gamma5_kernel(
    Float* __restrict__ d_out,
    const Float* __restrict__ d_in,
    int sites,
    int Ls,
    int reflect)
{
    for (size_t at : GridStride(sites)) {
        const int site = static_cast<int>(at);
        for (int s_5th = 0; s_5th < Ls; ++s_5th) {
            const int from = reflect ? Ls - 1 - s_5th : s_5th;
            Float phi[NSpin][NColor][NComplex], g[NSpin][NColor][NComplex];
            #pragma unroll
            for (int spin = 0; spin < NSpin; ++spin) {
                #pragma unroll
                for (int c = 0; c < NColor; ++c) {
                    phi[spin][c][0] = d_in[aosoa_5d_spinor_idx(c, spin, 0, from, Ls, site)];
                    phi[spin][c][1] = d_in[aosoa_5d_spinor_idx(c, spin, 1, from, Ls, site)];
                }
            }

            mult_gamma5<Float, BRIDGE_CUDA_GAMMA_DIRAC>(g, phi);

            #pragma unroll
            for (int spin = 0; spin < NSpin; ++spin) {
                #pragma unroll
                for (int c = 0; c < NColor; ++c) {
                    d_out[aosoa_5d_spinor_idx(c, spin, 0, s_5th, Ls, site)] = g[spin][c][0];
                    d_out[aosoa_5d_spinor_idx(c, spin, 1, s_5th, Ls, site)] = g[spin][c][1];
                }
            }
        }
    }
}

// -------------------------------------------------------------------------
// Between a field of one spinor per site and the walls of one of Ls, on the `sites` sites of
// the lattice, for every vector (the spinors of a site, hops.cuh):
//
//   to_4d:   out = P- in_(s_minus) + P+ in_(s_plus)
//   from_4d: out_(s_minus) = P- in, out_(s_plus) = P+ in; the other s are left as they are.
// -------------------------------------------------------------------------
template <typename Float>
__global__ void mdwf_walls_kernel(
    Float* __restrict__ d_out,
    const Float* __restrict__ d_in,
    int sites,
    int Ls,
    int s_minus, int s_plus,
    int to_4d,
    int vectors)
{
    const int site = blockIdx.x * blockDim.x + threadIdx.x;
    const int v = blockIdx.y * blockDim.y + threadIdx.y;
    if (site >= sites || v >= vectors) return;
    const size_t four = v * floats_per_vector(sites, 1), five = v * floats_per_vector(sites, Ls);
    const Float* __restrict__ in = d_in + (to_4d ? five : four);
    Float* __restrict__ out = d_out + (to_4d ? four : five);

    Float m[NSpin][NColor][NComplex], p[NSpin][NColor][NComplex];
    #pragma unroll
    for (int spin = 0; spin < NSpin; ++spin) {
        #pragma unroll
        for (int c = 0; c < NColor; ++c) {
            #pragma unroll
            for (int ri = 0; ri < NComplex; ++ri) {
                if (to_4d) {
                    m[spin][c][ri] = in[aosoa_5d_spinor_idx(c, spin, ri, s_minus, Ls, site)];
                    p[spin][c][ri] = in[aosoa_5d_spinor_idx(c, spin, ri, s_plus, Ls, site)];
                } else {
                    m[spin][c][ri] = in[aosoa_spinor_idx(c, spin, ri, site)];
                    p[spin][c][ri] = m[spin][c][ri];
                }
            }
        }
    }

    Float minus[NSpin][NColor][NComplex], plus[NSpin][NColor][NComplex];
    proj_pl<Float, BRIDGE_CUDA_GAMMA_DIRAC>(minus, m);
    proj_pr<Float, BRIDGE_CUDA_GAMMA_DIRAC>(plus, p);
    #pragma unroll
    for (int spin = 0; spin < NSpin; ++spin) {
        #pragma unroll
        for (int c = 0; c < NColor; ++c) {
            #pragma unroll
            for (int ri = 0; ri < NComplex; ++ri) {
                if (to_4d) {
                    out[aosoa_spinor_idx(c, spin, ri, site)] = minus[spin][c][ri] + plus[spin][c][ri];
                } else {
                    out[aosoa_5d_spinor_idx(c, spin, ri, s_minus, Ls, site)] = minus[spin][c][ri];
                    out[aosoa_5d_spinor_idx(c, spin, ri, s_plus, Ls, site)] = plus[spin][c][ri];
                }
            }
        }
    }
}

} // namespace bridge_cuda

#endif // BRIDGE_CUDA_FERMION_MDWF_CUH
