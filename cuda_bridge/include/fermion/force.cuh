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
// boundary signs of the hops. In double precision; M in the layout of gauge/stout.cuh's
// fields of matrices (real c of direction mu at site x at ((x / WarpSize) 72 + 18 mu + c) WarpSize + x % WarpSize).
//
// On several processes (`Comm`), eta and gamma5 zeta at x + mu across a cut come from the
// buffers of h_eta and h_g5zeta (hops.cuh, CommInfo): the half spinors of the forward neighbor terms.

namespace bridge_cuda {

template <bool Comm = false>
__global__ void hop_force_kernel(
    double* __restrict__ d_m,
    const double* __restrict__ d_zeta, const double* __restrict__ d_eta,
    const double* __restrict__ d_g5zeta, const double* __restrict__ d_g5eta,
    const double* __restrict__ d_gauge, int link_rows,
    int nx, int ny, int nz, int nt,
    double bcx, double bcy, double bcz, double bct,
    int Ls, double coef,
    CommInfo<double> h_eta = {}, CommInfo<double> h_g5zeta = {})
{
    const int sites = nx * ny * nz * nt;
    for (const size_t index : GridStride(sites)) {
        const int site = static_cast<int>(index);
        const int dims[NDim] = {nx, ny, nz, nt};
        const double bc[NDim] = {bcx, bcy, bcz, bct};
        int xc[NDim];
        site_to_coords(site, xc, dims);
        auto load = [&](double v[NSpin][NColor][NComplex], const double* f, int s_slice) {
            #pragma unroll
            for (int s = 0; s < NSpin; ++s)
                #pragma unroll
                for (int c = 0; c < NColor; ++c)
                    #pragma unroll
                    for (int ri = 0; ri < NComplex; ++ri) v[s][c][ri] = f[aosoa_5d_spinor_idx(c, s, ri, s_slice, Ls, site)];
        };
        for (int mu = 0; mu < NDim; ++mu) {
            double m_r[NColor][NColor] = {{0}}, m_i[NColor][NColor] = {{0}};
            for (int s_slice = 0; s_slice < Ls; ++s_slice) {
                // The forward hop of eta and of gamma5 zeta: U (1 - gamma_mu) w(x + mu), with the
                // boundary sign (kappa = -1 makes the coefficient of hops +1).
                double h1[NSpin][NColor][NComplex] = {{{0}}}, h2[NSpin][NColor][NComplex] = {{{0}}};
                hops<double, Comm>(h1, d_eta, d_gauge, link_rows, xc, s_slice, Ls, dims, bc, false, 1.0, -1.0, 0.0, 1.0, 0.0, 1 << mu, &h_eta);
                hops<double, Comm>(h2, d_g5zeta, d_gauge, link_rows, xc, s_slice, Ls, dims, bc, false, 1.0, -1.0, 0.0, 1.0, 0.0, 1 << mu, &h_g5zeta);
                double z[NSpin][NColor][NComplex], e[NSpin][NColor][NComplex];
                load(z, d_zeta, s_slice);
                load(e, d_g5eta, s_slice);
                #pragma unroll
                for (int s = 0; s < NSpin; ++s)
                    #pragma unroll
                    for (int i = 0; i < NColor; ++i)
                        #pragma unroll
                        for (int j = 0; j < NColor; ++j) {
                            // a b^dag: a_i conj(b_j)
                            m_r[i][j] += -2.0 * coef * (h1[s][i][0] * z[s][j][0] + h1[s][i][1] * z[s][j][1])
                                       + 2.0 * coef * (e[s][i][0] * h2[s][j][0] + e[s][i][1] * h2[s][j][1]);
                            m_i[i][j] += -2.0 * coef * (h1[s][i][1] * z[s][j][0] - h1[s][i][0] * z[s][j][1])
                                       + 2.0 * coef * (e[s][i][1] * h2[s][j][0] - e[s][i][0] * h2[s][j][1]);
                        }
            }
            #pragma unroll
            for (int i = 0; i < NColor; ++i)
                #pragma unroll
                for (int j = 0; j < NColor; ++j) {
                    const size_t c = NLinkMatrix * mu + NComplex * (NColor * i + j);
                    const size_t at = ((static_cast<size_t>(site) / WarpSize) * (NDim * NLinkMatrix) + c) * WarpSize + site % WarpSize;
                    d_m[at] = m_r[i][j];
                    d_m[at + WarpSize] = m_i[i][j];
                }
        }
    }
}

} // namespace bridge_cuda

#endif
