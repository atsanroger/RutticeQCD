#ifndef BRIDGE_CUDA_FERMION_FORCE_CUH
#define BRIDGE_CUDA_FERMION_FORCE_CUH

#include "hops.cuh"

// The derivative of a fermion action by the links, for the hops of the Wilson kernel (as
// hmc/fermion_action.rs's kernel_derivative): for every link,
//
//   M_mu(x) = -2 c sum_s sum_spin [U_mu(x) (1 - gamma_mu) eta(x + mu, s)] zeta(x, s)^dag
//            + 2 c sum_s sum_spin [gamma5 eta(x, s)] [U_mu(x) (1 - gamma_mu) gamma5 zeta(x + mu, s)]^dag,
//
// a color matrix (dS = Re tr X M for dU = X U), with eta the field the hops act on and the
// boundary signs of the hops. In double precision; M in the layout of gauge/link_matrix.cuh's
// fields of matrices (real c of direction mu at site x at ((x / WarpSize) 72 + 18 mu + c) WarpSize + x % WarpSize).
//
// On several processes (`Comm`), eta and gamma5 zeta at x + mu across a cut come from the
// buffers of comm_eta and comm_g5zeta (hops.cuh, CommInfo): the half spinors of the forward neighbor terms.

namespace bridge_cuda {

template <bool Comm = false>
__global__ void hop_force_kernel(
    double* __restrict__ d_m,
    const double* __restrict__ d_zeta, const double* __restrict__ d_eta,
    const double* __restrict__ d_g5zeta, const double* __restrict__ d_g5eta,
    const double* __restrict__ d_gauge, int link_rows,
    HopLattice<double> lattice, double coef,
    CommInfo<double> comm_eta = {}, CommInfo<double> comm_g5zeta = {})
{
    // A copy in registers: a pointer into lattice would put it in local memory.
    const int dims[NDim] = {lattice.dims[0], lattice.dims[1], lattice.dims[2], lattice.dims[3]};
    const int Ls = lattice.Ls, sites = dims[0] * dims[1] * dims[2] * dims[3];

    // The forward hop alone, with coefficient +1: kappa -1, b 1, c 0.
    const HopCoefficients<double> forward{false, -1.0, 0.0, 1.0, 0.0};
    for (const size_t index : GridStride(sites)) {
        const int site = static_cast<int>(index);
        int xc[NDim];
        site_to_coords(site, xc, dims);

        auto load = [&](double v[NSpin][NColor][NComplex], const double* f, int s_5th) {
            #pragma unroll
            for (int spin = 0; spin < NSpin; ++spin)
                #pragma unroll
                for (int c = 0; c < NColor; ++c)
                    #pragma unroll
                    for (int ri = 0; ri < NComplex; ++ri) v[spin][c][ri] = f[aosoa_5d_spinor_idx(c, spin, ri, s_5th, Ls, site)];
        };

        for (int mu = 0; mu < NDim; ++mu) {
            double m_r[NColor][NColor] = {{0}}, m_i[NColor][NColor] = {{0}};
            for (int s_5th = 0; s_5th < Ls; ++s_5th) {
                // The forward hop of eta and of gamma5 zeta: U (1 - gamma_mu) w(x + mu), with the
                // boundary sign (kappa = -1 makes the coefficient of hops +1).
                double h1[NSpin][NColor][NComplex] = {{{0}}}, h2[NSpin][NColor][NComplex] = {{{0}}};
                hops<double, Comm>(h1, d_eta, d_gauge, link_rows, xc, s_5th, lattice, forward, 1 << mu, &comm_eta);
                hops<double, Comm>(h2, d_g5zeta, d_gauge, link_rows, xc, s_5th, lattice, forward, 1 << mu, &comm_g5zeta);

                double z[NSpin][NColor][NComplex], e[NSpin][NColor][NComplex];
                load(z, d_zeta, s_5th);
                load(e, d_g5eta, s_5th);
                #pragma unroll
                for (int spin = 0; spin < NSpin; ++spin)
                    #pragma unroll
                    for (int i = 0; i < NColor; ++i)
                        #pragma unroll
                        for (int j = 0; j < NColor; ++j) {
                            // a b^dag: a_i conj(b_j)
                            m_r[i][j] += -2.0 * coef * (h1[spin][i][0] * z[spin][j][0] + h1[spin][i][1] * z[spin][j][1])
                                       + 2.0 * coef * (e[spin][i][0] * h2[spin][j][0] + e[spin][i][1] * h2[spin][j][1]);
                            m_i[i][j] += -2.0 * coef * (h1[spin][i][1] * z[spin][j][0] - h1[spin][i][0] * z[spin][j][1])
                                       + 2.0 * coef * (e[spin][i][1] * h2[spin][j][0] - e[spin][i][0] * h2[spin][j][1]);
                        }
            }

            #pragma unroll
            for (int i = 0; i < NColor; ++i)
                #pragma unroll
                for (int j = 0; j < NColor; ++j) {
                    const size_t c = NLinkMatrixReals * mu + NComplex * (NColor * i + j);
                    const size_t at = ((static_cast<size_t>(site) / WarpSize) * (NDim * NLinkMatrixReals) + c) * WarpSize + site % WarpSize;
                    d_m[at] = m_r[i][j];
                    d_m[at + WarpSize] = m_i[i][j];
                }
        }
    }
}

} // namespace bridge_cuda

#endif
