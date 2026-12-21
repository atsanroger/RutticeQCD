#ifndef BRIDGE_CUDA_GAUGE_STOUT_CUH
#define BRIDGE_CUDA_GAUGE_STOUT_CUH

#include "link_matrix.cuh"

// Stout smearing of the links and the chain rule of its force (Morningstar and Peardon,
// hep-lat/0311018), in double precision, as gauge/smearing.rs has them on the CPU. The fields and
// the extended lattice are those of link_matrix.cuh.

namespace bridge_cuda {

// The kernels below use the matrices of link_matrix.cuh unqualified.
using namespace link_math;

// a 1 + b Q + c Q^2, with Q = -i iQ and Q^2 = -(iQ)^2.
__device__ __forceinline__ LinkMatrix poly(Complex a, Complex b, Complex c, const LinkMatrix& iq, const LinkMatrix& iq2) {
    LinkMatrix m;
    #pragma unroll
    for (int i = 0; i < NColor; ++i)
        #pragma unroll
        for (int j = 0; j < NColor; ++j) {
            Complex one = (i == j) ? a : Complex{0.0, 0.0};
            const Complex q{iq.im[i][j], -iq.re[i][j]};
            const Complex q2{iq2.re[i][j], iq2.im[i][j]};
            Complex v = csub(cadd(one, cmul(b, q)), cmul(c, q2));
            m.re[i][j] = v.re;
            m.im[i][j] = v.im;
        }
    return m;
}

__device__ __forceinline__ double xi0(double w) { return (w == 0.0) ? 1.0 : sin(w) / w; }

__device__ __forceinline__ double xi1(double w) {
    if (w < 0.25) {
        const double w2 = w * w;
        const double c0 = -1.0 / 3.0;
        const double c1 = 1.0 / 30.0;
        const double c2 = -1.0 / 840.0;
        const double c3 = 1.0 / 45360.0;
        const double c4 = -1.0 / 3991680.0;
        return c0 + w2 * (c1 + w2 * (c2 + w2 * (c3 + w2 * c4)));
    }
    return (w * cos(w) - sin(w)) / (w * w * w);
}

// exp(iQ) for the link u with weighted staple sum c (StoutExp of the CPU).
struct StoutExp {
    LinkMatrix iq, iq2;
    Complex f[3];
    double u, w;
    bool zero;

    __device__ StoutExp(const LinkMatrix& c, const LinkMatrix& link) {
        iq = traceless_antihermitian(mul(c, adj(link)));
        iq2 = mul(iq, iq);
        const LinkMatrix iq3 = mul(iq, iq2);
        double norm = 0;
        #pragma unroll
        for (int i = 0; i < NColor; ++i)
            #pragma unroll
            for (int j = 0; j < NColor; ++j) norm += iq.re[i][j] * iq.re[i][j] + iq.im[i][j] * iq.im[i][j];

        if (norm <= 1e-10) {
            f[0] = f[1] = f[2] = Complex{0.0, 0.0};
            u = w = 0.0;
            zero = true;
            return;
        }
        zero = false;

        // u and w from the invariants c_0 and c_1 of Q.
        const double c0 = -trace(iq3).im / 3.0;
        const double c1 = -0.5 * trace(iq2).re;
        const double c13r = sqrt(c1 / 3.0);
        const double c0max = 2.0 * c13r * c13r * c13r;
        const double theta = acos(c0 / c0max);
        u = c13r * cos(theta / 3.0);
        w = sqrt(c1) * sin(theta / 3.0);

        // f_j = h_j / (9 u^2 - w^2).
        const double u2 = u * u, w2 = w * w;
        const double cos_w = cos(w);
        const double cos_u = cos(u), sin_u = sin(u);
        const double x0 = xi0(w);
        const Complex emiu{cos_u, -sin_u};
        const Complex e2iu{cos_u * cos_u - sin_u * sin_u, 2.0 * sin_u * cos_u};
        const Complex h0 = cadd(cmul(e2iu, Complex{u2 - w2, 0.0}),
                                cmul(emiu, Complex{8.0 * u2 * cos_w, 2.0 * u * (3.0 * u2 + w2) * x0}));
        const Complex h1 = csub(cmul(Complex{2.0 * u, 0.0}, e2iu),
                                cmul(emiu, Complex{2.0 * u * cos_w, -(3.0 * u2 - w2) * x0}));
        const Complex h2 = csub(e2iu, cmul(emiu, Complex{cos_w, 3.0 * u * x0}));
        const double fden = 1.0 / (9.0 * u2 - w2);
        f[0] = cscale(h0, fden);
        f[1] = cscale(h1, fden);
        f[2] = cscale(h2, fden);
    }

    __device__ LinkMatrix exp() const {
        if (zero) return identity_matrix();
        return poly(f[0], f[1], f[2], iq, iq2);
    }

    // i Lambda of Morningstar-Peardon (73) for Sigma' at this link.
    __device__ LinkMatrix lambda(const LinkMatrix& sigma, const LinkMatrix& link) const {
        if (zero) return zero_matrix();

        // r_j^(1) and r_j^(2) of Morningstar and Peardon.
        const double x0 = xi0(w), x1 = xi1(w);
        const double u2 = u * u, w2 = w * w;
        const double cos_w = cos(w);
        const Complex emiu{cos(u), -sin(u)};
        const Complex e2iu{cos(2.0 * u), sin(2.0 * u)};
        const Complex r01 = cadd(cmul(Complex{2.0 * u, 2.0 * (u2 - w2)}, e2iu),
                                 cmul(emiu, Complex{16.0 * u * cos_w + 2.0 * u * (3.0 * u2 + w2) * x0,
                                                    -8.0 * u2 * cos_w + 2.0 * (9.0 * u2 + w2) * x0}));
        const Complex r11 = cadd(cmul(Complex{2.0, 4.0 * u}, e2iu),
                                 cmul(emiu, Complex{-2.0 * cos_w + (3.0 * u2 - w2) * x0,
                                                    2.0 * u * cos_w + 6.0 * u * x0}));
        const Complex r21 = cadd(cmul(Complex{0.0, 2.0}, e2iu), cmul(emiu, Complex{-3.0 * u * x0, cos_w - 3.0 * x0}));
        const Complex r02 = cadd(cmul(Complex{-2.0, 0.0}, e2iu),
                                 cmul(emiu, Complex{-8.0 * u2 * x0, 2.0 * u * (cos_w + x0 + 3.0 * u2 * x1)}));
        const Complex r12 = cmul(emiu, Complex{2.0 * u * x0, -cos_w - x0 + 3.0 * u2 * x1});
        const Complex r22 = cmul(emiu, Complex{x0, -3.0 * u * x1});

        // b_1j and b_2j, then B_1 and B_2.
        const double fden = 1.0 / (2.0 * (9.0 * u2 - w2) * (9.0 * u2 - w2));
        const Complex k1{2.0 * u, 0.0}, k2{3.0 * u2 - w2, 0.0};
        const Complex k3{30.0 * u2 + 2.0 * w2, 0.0};
        const Complex b10 = cscale(csub(cadd(cmul(k1, r01), cmul(k2, r02)), cmul(k3, f[0])), fden);
        const Complex b11 = cscale(csub(cadd(cmul(k1, r11), cmul(k2, r12)), cmul(k3, f[1])), fden);
        const Complex b12 = cscale(csub(cadd(cmul(k1, r21), cmul(k2, r22)), cmul(k3, f[2])), fden);
        const Complex k4{3.0 * u, 0.0}, k5{24.0 * u, 0.0};
        const Complex b20 = cscale(csub(csub(r01, cmul(k4, r02)), cmul(k5, f[0])), fden);
        const Complex b21 = cscale(csub(csub(r11, cmul(k4, r12)), cmul(k5, f[1])), fden);
        const Complex b22 = cscale(csub(csub(r21, cmul(k4, r22)), cmul(k5, f[2])), fden);
        const LinkMatrix b1 = poly(b10, b11, b12, iq, iq2);
        const LinkMatrix b2 = poly(b20, b21, b22, iq, iq2);

        // i Gamma from tr(U Sigma' B_1), tr(U Sigma' B_2) and the products with Q, then its
        // traceless anti-Hermitian part.
        const LinkMatrix us = mul(link, sigma);
        const Complex tr1 = trace(mul(us, b1));
        const Complex tr2 = trace(mul(us, b2));
        const LinkMatrix iqus = mul(iq, us);
        const LinkMatrix iusq = mul(us, iq);
        LinkMatrix gamma;
        #pragma unroll
        for (int i = 0; i < NColor; ++i)
            #pragma unroll
            for (int j = 0; j < NColor; ++j) {
                const Complex q{iq.im[i][j], -iq.re[i][j]};
                const Complex a{iqus.im[i][j], -iqus.re[i][j]};
                const Complex b{iusq.im[i][j], -iusq.re[i][j]};
                const Complex usij{us.re[i][j], us.im[i][j]};
                const Complex q2{iq2.re[i][j], iq2.im[i][j]};
                Complex qt = csub(cmul(tr1, q), cmul(tr2, q2));
                qt = cadd(qt, cmul(f[1], usij));
                qt = cadd(qt, cmul(f[2], a));
                qt = cadd(qt, cmul(f[2], b));
                gamma.re[i][j] = -qt.im;
                gamma.im[i][j] = qt.re;
            }
        return traceless_antihermitian(gamma);
    }
};

// C_mu(x) = sum_(nu != mu) rho_mu,nu [U_nu(x) U_mu(x+nu) U_nu(x+mu)^dag
//                                  + U_nu(x-nu)^dag U_mu(x-nu) U_nu(x-nu+mu)].
__device__ __forceinline__ LinkMatrix staples(const double* u, int mu, size_t x, const StoutGeometry& g) {
    LinkMatrix c = zero_matrix();
    for (int nu = 0; nu < 4; ++nu) {
        if (nu == mu) continue;
        const double r = g.rho[mu][nu];
        if (r == 0.0) continue;
        const size_t xn = shift(x, nu, 1, g);
        const size_t xm = shift(x, mu, 1, g);
        const size_t y = shift(x, nu, -1, g);
        const size_t ym = shift(y, mu, 1, g);
        const LinkMatrix upper = mul(mul(load(u, nu, x), load(u, mu, xn)), adj(load(u, nu, xm)));
        const LinkMatrix lower = mul(mul(adj(load(u, nu, y)), load(u, mu, y)), load(u, nu, ym));
        c = add(c, scale(add(upper, lower), r));
    }
    return c;
}

// v = exp(iQ) U for every link (site, direction), by GridStride.
__global__ void stout_step_kernel(double* __restrict__ d_v, const double* __restrict__ d_u, StoutGeometry g)
{
    for (const size_t link_index : GridStride(static_cast<size_t>(g.vol) * 4)) {
        const int mu = static_cast<int>(link_index / g.vol);
        const size_t here = link_index % g.vol, x = extended(here, g);
        const LinkMatrix link = load(d_u, mu, x);
        const StoutExp e(staples(d_u, mu, x, g), link);
        store(d_v, mu, here, mul(e.exp(), link));
    }
}

// The local part of a step of the chain rule: Sigma = Sigma' exp(iQ) + C^dag i Lambda and
// i Theta = i Lambda U.
__global__ void stout_chain_local_kernel(
    double* __restrict__ d_sigma, double* __restrict__ d_itheta, const double* __restrict__ d_sigma_prime,
    const double* __restrict__ d_u, StoutGeometry g)
{
    for (const size_t link_index : GridStride(static_cast<size_t>(g.vol) * 4)) {
        const int mu = static_cast<int>(link_index / g.vol);
        const size_t here = link_index % g.vol, x = extended(here, g);
        const LinkMatrix link = load(d_u, mu, x);
        const LinkMatrix c = staples(d_u, mu, x, g);
        const LinkMatrix s = load(d_sigma_prime, mu, here);
        const StoutExp e(c, link);
        const LinkMatrix lambda = e.lambda(s, link);
        store(d_itheta, mu, here, mul(lambda, link));
        store(d_sigma, mu, here, add(mul(s, e.exp()), mul(adj(c), lambda)));
    }
}

// The terms of Sigma from the links whose staples contain U_mu(x), added to it (d_u and d_itheta
// extended).
__global__ void stout_chain_staples_kernel(
    double* __restrict__ d_sigma, const double* __restrict__ d_u, const double* __restrict__ d_itheta,
    StoutGeometry g)
{
    for (const size_t link_index : GridStride(static_cast<size_t>(g.vol) * 4)) {
        const int mu = static_cast<int>(link_index / g.vol);
        const size_t here = link_index % g.vol, x = extended(here, g);
        LinkMatrix acc = load(d_sigma, mu, here);
        for (int nu = 0; nu < 4; ++nu) {
            if (nu == mu) continue;
            const double r = g.rho[mu][nu];
            if (r == 0.0) continue;
            const size_t xm = shift(x, mu, 1, g);
            const size_t xn = shift(x, nu, 1, g);
            const size_t y = shift(x, nu, -1, g);
            const size_t ym = shift(y, mu, 1, g);
            const LinkMatrix vnu_xm = load(d_u, nu, xm);
            const LinkMatrix vmu_xn_d = adj(load(d_u, mu, xn));
            const LinkMatrix vnu_d = adj(load(d_u, nu, x));
            const LinkMatrix vnu_ym_d = adj(load(d_u, nu, ym));
            const LinkMatrix vmu_y_d = adj(load(d_u, mu, y));
            const LinkMatrix vnu_y = load(d_u, nu, y);

            LinkMatrix each = mul(mul(vnu_xm, vmu_xn_d), adj(load(d_itheta, nu, x)));
            each = add(each, mul(mul(vnu_ym_d, adj(load(d_itheta, mu, y))), vnu_y));
            each = add(each, mul(mul(vnu_ym_d, vmu_y_d), load(d_itheta, nu, y)));
            each = add(each, mul(mul(adj(load(d_itheta, nu, ym)), vmu_y_d), vnu_y));
            each = add(each, mul(mul(load(d_itheta, nu, xm), vmu_xn_d), vnu_d));
            each = add(each, mul(mul(vnu_xm, adj(load(d_itheta, mu, xn))), vnu_d));
            acc = add(acc, scale(each, r));
        }
        store(d_sigma, mu, here, acc);
    }
}

} // namespace bridge_cuda

#endif
