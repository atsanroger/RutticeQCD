#ifndef BRIDGE_CUDA_GAUGE_LINKS_CUH
#define BRIDGE_CUDA_GAUGE_LINKS_CUH

#include "link_matrix.cuh"

// What HMC does with the links and the momenta on the device, in double precision, on the
// fields of matrices of link_matrix.cuh (one 3 x 3 complex matrix per link): the momentum update,
// U <- exp(eps iP) U with the reunitarization of Bridge++, the traceless anti-Hermitian part,
// products link by link, the force and the energy density of the plaquette and rectangle
// gauge actions, and |P|^2 by site. As hmc/mod.rs and hmc/gauge_action.rs on the CPU.

namespace bridge_cuda {
namespace gauge {

// y += a x for n reals.
__global__ void links_axpy_kernel(double* __restrict__ d_y, double a, const double* __restrict__ d_x, size_t n)
{
    for (const size_t i : GridStride(n)) d_y[i] += a * d_x[i];
}

// reunitarize of hmc/mod.rs: the first row normalized, the second made orthogonal to it and
// normalized, the third the complex conjugate of their cross product.
__device__ __forceinline__ LinkMatrix reunitarize(const LinkMatrix& m)
{
    LinkMatrix r;
    double n0 = 0;
    #pragma unroll
    for (int k = 0; k < NColor; ++k) n0 += m.re[0][k] * m.re[0][k] + m.im[0][k] * m.im[0][k];
    n0 = 1.0 / sqrt(n0);
    #pragma unroll
    for (int k = 0; k < NColor; ++k) {
        r.re[0][k] = m.re[0][k] * n0;
        r.im[0][k] = m.im[0][k] * n0;
    }

    // dot = conj(r0) . r1
    double dr = 0, di = 0;
    #pragma unroll
    for (int k = 0; k < NColor; ++k) {
        dr += r.re[0][k] * m.re[1][k] + r.im[0][k] * m.im[1][k];
        di += r.re[0][k] * m.im[1][k] - r.im[0][k] * m.re[1][k];
    }

    double n1 = 0;
    #pragma unroll
    for (int k = 0; k < NColor; ++k) {
        r.re[1][k] = m.re[1][k] - (dr * r.re[0][k] - di * r.im[0][k]);
        r.im[1][k] = m.im[1][k] - (dr * r.im[0][k] + di * r.re[0][k]);
        n1 += r.re[1][k] * r.re[1][k] + r.im[1][k] * r.im[1][k];
    }
    n1 = 1.0 / sqrt(n1);
    #pragma unroll
    for (int k = 0; k < NColor; ++k) {
        r.re[1][k] *= n1;
        r.im[1][k] *= n1;
    }

    // r2 = conj(r0 x r1)
    #pragma unroll
    for (int k = 0; k < NColor; ++k) {
        const int a = (k + 1) % 3, b = (k + 2) % 3;
        const double xr = (r.re[0][a] * r.re[1][b] - r.im[0][a] * r.im[1][b])
                        - (r.re[0][b] * r.re[1][a] - r.im[0][b] * r.im[1][a]);
        const double xi = (r.re[0][a] * r.im[1][b] + r.im[0][a] * r.re[1][b])
                        - (r.re[0][b] * r.im[1][a] + r.im[0][b] * r.re[1][a]);
        r.re[2][k] = xr;
        r.im[2][k] = -xi;
    }
    return r;
}

// U <- exp(eps iP) U by the nested Taylor series to order n, then reunitarized.
__global__ void links_exp_update_kernel(double* __restrict__ d_u, const double* __restrict__ d_p, double eps, int n, int vol)
{
    for (const size_t link_index : GridStride(static_cast<size_t>(vol) * NDim)) {
        const int mu = static_cast<int>(link_index / vol);
        const size_t x = link_index % vol;
        const LinkMatrix u0 = load(d_u, mu, x), h = load(d_p, mu, x);
        LinkMatrix u1 = u0;
        for (int k = 0; k < n; ++k) u1 = add(scale(mul(h, u1), eps / (n - k)), u0);
        store(d_u, mu, x, reunitarize(u1));
    }
}

// out = coef TA(m) for every link.
__global__ void links_traceless_antihermitian_kernel(double* __restrict__ d_out, const double* __restrict__ d_m, double coef, int vol)
{
    for (const size_t link_index : GridStride(static_cast<size_t>(vol) * NDim)) {
        const int mu = static_cast<int>(link_index / vol);
        const size_t x = link_index % vol;
        store(d_out, mu, x, scale(traceless_antihermitian(load(d_m, mu, x)), coef));
    }
}

// out = a b, or a^dag b, link by link.
__global__ void links_mul_kernel(double* __restrict__ d_out, const double* __restrict__ d_a, const double* __restrict__ d_b, int adjoint_a, int vol)
{
    for (const size_t link_index : GridStride(static_cast<size_t>(vol) * NDim)) {
        const int mu = static_cast<int>(link_index / vol);
        const size_t x = link_index % vol;
        const LinkMatrix ma = load(d_a, mu, x);
        store(d_out, mu, x, mul(adjoint_a ? adj(ma) : ma, load(d_b, mu, x)));
    }
}

// F_mu(x) = -(beta/3) TA[U_mu(x) Sigma_mu(x)^dag], Sigma the staples of the plaquettes (weight
// c_plaq) and of the 1 x 2 rectangles (c_rect), the paths of staple_paths of gauge_action.rs.
__global__ void gauge_force_kernel(double* __restrict__ d_f, const double* __restrict__ d_u, double beta, double c_plaq, double c_rect, GaugeLinkGeometry g)
{
    for (const size_t link_index : GridStride(static_cast<size_t>(g.vol) * NDim)) {
        const int mu = static_cast<int>(link_index / g.vol);
        const size_t here = link_index % g.vol, x = extended(here, g);
        LinkMatrix sigma = zero_matrix();
        for (int nu = 0; nu < NDim; ++nu) {
            if (nu == mu) continue;
            // (nu, f), (mu, f), (nu, b) | (nu, b), (mu, f), (nu, f)
            const int p1d[3] = {nu, mu, nu}, p1f[3] = {1, 1, 0};
            const int p2d[3] = {nu, mu, nu}, p2f[3] = {0, 1, 1};
            if (c_plaq != 0.0) {
                sigma = add(sigma, scale(walk(d_u, x, p1d, p1f, 3, g), c_plaq));
                sigma = add(sigma, scale(walk(d_u, x, p2d, p2f, 3, g), c_plaq));
            }
            if (c_rect != 0.0) {
                const int r[6][5] = {{nu, mu, mu, nu, mu}, {mu, nu, mu, mu, nu}, {nu, nu, mu, nu, nu},
                                     {nu, mu, mu, nu, mu}, {mu, nu, mu, mu, nu}, {nu, nu, mu, nu, nu}};
                const int rf[6][5] = {{1, 1, 1, 0, 0}, {0, 1, 1, 1, 0}, {1, 1, 1, 0, 0},
                                      {0, 1, 1, 1, 0}, {0, 0, 1, 1, 1}, {0, 0, 1, 1, 1}};
                #pragma unroll
                for (int k = 0; k < 6; ++k) sigma = add(sigma, scale(walk(d_u, x, r[k], rf[k], 5, g), c_rect));
            }
        }
        const LinkMatrix m = mul(load(d_u, mu, x), adj(sigma));
        store(d_f, mu, here, scale(traceless_antihermitian(m), -beta / 3.0));
    }
}

// Per site: the sum of Re tr of the six plaquettes (mu < nu) and of the twelve rectangles
// (2 mu x nu for every ordered pair), as RectangleAction::action walks them.
__global__ void gauge_traces_kernel(double* __restrict__ d_plaq, double* __restrict__ d_rect, const double* __restrict__ d_u, int with_rect, GaugeLinkGeometry g)
{
    for (const size_t here : GridStride(static_cast<size_t>(g.vol))) {
        const size_t x = extended(here, g);
        double p = 0, r = 0;
        for (int mu = 0; mu < NDim; ++mu) {
            for (int nu = 0; nu < NDim; ++nu) {
                if (nu == mu) continue;
                if (mu < nu) {
                    const int d[4] = {mu, nu, mu, nu}, f[4] = {1, 1, 0, 0};
                    p += trace(walk(d_u, x, d, f, 4, g)).re;
                }
                if (with_rect) {
                    const int d[6] = {mu, mu, nu, mu, mu, nu}, f[6] = {1, 1, 1, 0, 0, 0};
                    r += trace(walk(d_u, x, d, f, 6, g)).re;
                }
            }
        }
        d_plaq[here] = p;
        d_rect[here] = r;
    }
}

// The local field d_local into the interior of the extended one (link_matrix.cuh).
__global__ void links_extend_kernel(double* __restrict__ d_ext, const double* __restrict__ d_local, GaugeLinkGeometry g)
{
    for (const size_t here : GridStride(static_cast<size_t>(g.vol))) {
        const size_t x = extended(here, g);
        #pragma unroll 4
        for (int c = 0; c < NDim * NLinkMatrixReals; ++c) d_ext[link_at(c, x)] = d_local[link_at(c, here)];
    }
}

// The layers first .. first + depth[mu] - 1 of direction mu of the extended field, all of their
// extent in the other directions (the extensions filled so far with them), to the buffer (`pack`) or
// from it. In the buffer site after site, numbered lexically over the layers, NDim * NLinkMatrixReals reals each,
// real fastest across a warp of sites: (c / (NDim * NLinkMatrixReals) ...) as link_at with the layer's sites.
__global__ void links_comm_layers_kernel(double* __restrict__ d_buf, double* __restrict__ d_ext, int mu, int first, int pack, GaugeLinkGeometry g)
{
    int extent[NDim] = {g.dims[0], g.dims[1], g.dims[2], g.dims[3]};
    extent[mu] = g.depth[mu];
    const size_t sites = static_cast<size_t>(extent[0]) * extent[1] * extent[2] * extent[3];
    for (const size_t s : GridStride(sites)) {
        int c[NDim];
        size_t r = s;
        #pragma unroll
        for (int nu = 0; nu < NDim; ++nu) {
            c[nu] = static_cast<int>(r % extent[nu]);
            r /= extent[nu];
        }
        c[mu] += first;
        const size_t x = c[0] + static_cast<size_t>(g.dims[0]) * (c[1] + static_cast<size_t>(g.dims[1]) * (c[2] + static_cast<size_t>(g.dims[2]) * c[3]));
        #pragma unroll 4
        for (int k = 0; k < NDim * NLinkMatrixReals; ++k) {
            if (pack) {
                d_buf[link_at(k, s)] = d_ext[link_at(k, x)];
            } else {
                d_ext[link_at(k, x)] = d_buf[link_at(k, s)];
            }
        }
    }
}

// Per site: the sum of the squares of the reals of its four matrices.
__global__ void links_norm2_kernel(double* __restrict__ d_out, const double* __restrict__ d_m, int vol)
{
    for (const size_t x : GridStride(static_cast<size_t>(vol))) {
        double s = 0;
        for (int c = 0; c < NDim * NLinkMatrixReals; ++c) {
            const double v = d_m[link_at(c, x)];
            s += v * v;
        }
        d_out[x] = s;
    }
}

// The larger of two deviations, NaN if either is NaN. fmax would drop the NaN.
__device__ __forceinline__ double larger_deviation(double worst, double d)
{
    return isnan(d) || d > worst ? d : worst;
}

// How far a link is from SU(3), as su3_deviation of fermion/wilson/sweep.rs: the largest
// |(U U^dag - 1)_ab| and |det U - 1|.
__device__ __forceinline__ double su3_deviation(const LinkMatrix& u)
{
    const LinkMatrix product = mul(u, adj(u));
    double worst = 0;
    #pragma unroll
    for (int a = 0; a < NColor; ++a) {
        #pragma unroll
        for (int b = 0; b < NColor; ++b) {
            const double re = product.re[a][b] - (a == b ? 1.0 : 0.0);
            const double im = product.im[a][b];
            worst = larger_deviation(worst, sqrt(re * re + im * im));
        }
    }

    // det U along the first row: U_0k (U_1a U_2b - U_1b U_2a), a = k + 1, b = k + 2 mod 3.
    double det_re = 0, det_im = 0;
    #pragma unroll
    for (int k = 0; k < NColor; ++k) {
        const int a = (k + 1) % NColor, b = (k + 2) % NColor;
        const Complex p = cmul({u.re[1][a], u.im[1][a]}, {u.re[2][b], u.im[2][b]});
        const Complex q = cmul({u.re[1][b], u.im[1][b]}, {u.re[2][a], u.im[2][a]});
        const Complex term = cmul({u.re[0][k], u.im[0][k]}, {p.re - q.re, p.im - q.im});
        det_re += term.re;
        det_im += term.im;
    }
    det_re -= 1.0;
    return larger_deviation(worst, sqrt(det_re * det_re + det_im * det_im));
}

// The first link of d_u farther than `tolerance` from SU(3), as first_not_su3 of
// fermion/wilson/sweep.rs finds it. The link in direction mu at site x has the number
// mu * vol + x. Block b writes the smallest number among its failing links to d_link[b], -1 if
// it has none, and the deviation of that link to d_deviation[b]. A double holds the number
// exactly. The smallest over the blocks does not depend on how the links are dealt to them.
constexpr int SU3CheckThreads = 128;

__global__ void __launch_bounds__(SU3CheckThreads) links_su3_check_kernel(
    double* __restrict__ d_deviation, double* __restrict__ d_link, const double* __restrict__ d_u, double tolerance, int vol)
{
    __shared__ double shared_deviation[SU3CheckThreads];
    __shared__ long long shared_link[SU3CheckThreads];

    // A thread takes its links in increasing order, so the first that fails is its smallest.
    double first_deviation = 0;
    long long first_link = -1;
    for (const size_t link_index : GridStride(static_cast<size_t>(vol) * NDim)) {
        const int mu = static_cast<int>(link_index / vol);
        const size_t x = link_index % vol;
        const double deviation = su3_deviation(load(d_u, mu, x));
        if (isnan(deviation) || deviation > tolerance) {
            first_deviation = deviation;
            first_link = static_cast<long long>(link_index);
            break;
        }
    }
    shared_deviation[threadIdx.x] = first_deviation;
    shared_link[threadIdx.x] = first_link;
    __syncthreads();

    for (int half = SU3CheckThreads / 2; half > 0; half /= 2) {
        if (threadIdx.x < half) {
            const long long mine = shared_link[threadIdx.x];
            const long long other = shared_link[threadIdx.x + half];
            if (other >= 0 && (mine < 0 || other < mine)) {
                shared_link[threadIdx.x] = other;
                shared_deviation[threadIdx.x] = shared_deviation[threadIdx.x + half];
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        d_deviation[blockIdx.x] = shared_deviation[0];
        d_link[blockIdx.x] = static_cast<double>(shared_link[0]);
    }
}

// The first two rows of every link of d_u, in the layout that load_link of fermion/hops.cuh
// reads with rows = 2: real 12 mu + j of site x at aosoa_idx(12 mu + j, x, 48).
template <typename Float>
__global__ void links_two_rows_kernel(Float* __restrict__ d_out, const double* __restrict__ d_u, int vol)
{
    constexpr int TwoRowReals = 2 * NColor * NComplex;
    for (const size_t x : GridStride(static_cast<size_t>(vol))) {
        #pragma unroll
        for (int mu = 0; mu < NDim; ++mu) {
            #pragma unroll
            for (int j = 0; j < TwoRowReals; ++j) {
                const int out = aosoa_idx(TwoRowReals * mu + j, static_cast<int>(x), NDim * TwoRowReals);
                d_out[out] = static_cast<Float>(d_u[link_at(NLinkMatrixReals * mu + j, x)]);
            }
        }
    }
}

} // namespace gauge
} // namespace bridge_cuda

#endif
