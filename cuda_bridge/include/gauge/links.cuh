#ifndef BRIDGE_CUDA_GAUGE_LINKS_CUH
#define BRIDGE_CUDA_GAUGE_LINKS_CUH

#include "stout.cuh"

// What HMC does with the links and the momenta on the device, in double precision, on the
// fields of matrices of stout.cuh (one 3 x 3 complex matrix per link): the momentum update,
// U <- exp(eps iP) U with the reunitarization of Bridge++, the traceless anti-Hermitian part,
// products link by link, the force and the energy density of the plaquette and rectangle
// gauge actions, and |P|^2 by site. As hmc/mod.rs and hmc/gauge_action.rs on the CPU.

namespace bridge_cuda {

// y += a x for n reals.
__global__ void links_axpy_kernel(double* __restrict__ y, double a, const double* __restrict__ x, size_t n)
{
    for (const size_t i : GridStride(n)) y[i] += a * x[i];
}

// reunitarize of hmc/mod.rs: the first row normalized, the second made orthogonal to it and
// normalized, the third the complex conjugate of their cross product.
__device__ __forceinline__ M3 reunitarize(const M3& m)
{
    M3 r;
    double n0 = 0;
    #pragma unroll
    for (int k = 0; k < Nc; ++k) n0 += m.re[0][k] * m.re[0][k] + m.im[0][k] * m.im[0][k];
    n0 = 1.0 / sqrt(n0);
    #pragma unroll
    for (int k = 0; k < Nc; ++k) {
        r.re[0][k] = m.re[0][k] * n0;
        r.im[0][k] = m.im[0][k] * n0;
    }
    // dot = conj(r0) . r1
    double dr = 0, di = 0;
    #pragma unroll
    for (int k = 0; k < Nc; ++k) {
        dr += r.re[0][k] * m.re[1][k] + r.im[0][k] * m.im[1][k];
        di += r.re[0][k] * m.im[1][k] - r.im[0][k] * m.re[1][k];
    }
    double n1 = 0;
    #pragma unroll
    for (int k = 0; k < Nc; ++k) {
        r.re[1][k] = m.re[1][k] - (dr * r.re[0][k] - di * r.im[0][k]);
        r.im[1][k] = m.im[1][k] - (dr * r.im[0][k] + di * r.re[0][k]);
        n1 += r.re[1][k] * r.re[1][k] + r.im[1][k] * r.im[1][k];
    }
    n1 = 1.0 / sqrt(n1);
    #pragma unroll
    for (int k = 0; k < Nc; ++k) {
        r.re[1][k] *= n1;
        r.im[1][k] *= n1;
    }
    // r2 = conj(r0 x r1)
    #pragma unroll
    for (int k = 0; k < Nc; ++k) {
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
__global__ void links_exp_update_kernel(double* __restrict__ u, const double* __restrict__ p, double eps, int n, int vol)
{
    for (const size_t t : GridStride(static_cast<size_t>(vol) * 4)) {
        const int mu = static_cast<int>(t / vol);
        const size_t x = t % vol;
        const M3 u0 = load(u, mu, x), h = load(p, mu, x);
        M3 u1 = u0;
        for (int k = 0; k < n; ++k) u1 = add(scale(mul(h, u1), eps / (n - k)), u0);
        store(u, mu, x, reunitarize(u1));
    }
}

// out = s TA(m) for every link.
__global__ void links_ta_kernel(double* __restrict__ out, const double* __restrict__ m, double s, int vol)
{
    for (const size_t t : GridStride(static_cast<size_t>(vol) * 4)) {
        const int mu = static_cast<int>(t / vol);
        const size_t x = t % vol;
        store(out, mu, x, scale(traceless_antihermitian(load(m, mu, x)), s));
    }
}

// out = a b, or a^dag b, link by link.
__global__ void links_mul_kernel(double* __restrict__ out, const double* __restrict__ a, const double* __restrict__ b, int adjoint_a, int vol)
{
    for (const size_t t : GridStride(static_cast<size_t>(vol) * 4)) {
        const int mu = static_cast<int>(t / vol);
        const size_t x = t % vol;
        const M3 ma = load(a, mu, x);
        store(out, mu, x, mul(adjoint_a ? adj(ma) : ma, load(b, mu, x)));
    }
}

// The product of the links along a path from x: steps (d, forward), returning where it ends.
__device__ __forceinline__ M3 walk(const double* u, size_t x, const int* dirs, const int* fwd, int len, const StoutGeometry& g, size_t* end = nullptr)
{
    M3 m = m3_identity();
    size_t y = x;
    for (int k = 0; k < len; ++k) {
        if (fwd[k]) {
            m = mul(m, load(u, dirs[k], y));
            y = shift(y, dirs[k], 1, g);
        } else {
            y = shift(y, dirs[k], -1, g);
            m = mul(m, adj(load(u, dirs[k], y)));
        }
    }
    if (end != nullptr) *end = y;
    return m;
}

// F_mu(x) = -(beta/3) TA[U_mu(x) Sigma_mu(x)^dag], Sigma the staples of the plaquettes (weight
// c_plaq) and of the 1 x 2 rectangles (c_rect), the paths of staple_paths of gauge_action.rs.
__global__ void gauge_force_kernel(double* __restrict__ f, const double* __restrict__ u, double beta, double c_plaq, double c_rect, StoutGeometry g)
{
    for (const size_t t : GridStride(static_cast<size_t>(g.vol) * 4)) {
        const int mu = static_cast<int>(t / g.vol);
        const size_t here = t % g.vol, x = extended(here, g);
        M3 sigma = m3_zero();
        for (int nu = 0; nu < 4; ++nu) {
            if (nu == mu) continue;
            // (nu, f), (mu, f), (nu, b) | (nu, b), (mu, f), (nu, f)
            const int p1d[3] = {nu, mu, nu}, p1f[3] = {1, 1, 0};
            const int p2d[3] = {nu, mu, nu}, p2f[3] = {0, 1, 1};
            if (c_plaq != 0.0) {
                sigma = add(sigma, scale(walk(u, x, p1d, p1f, 3, g), c_plaq));
                sigma = add(sigma, scale(walk(u, x, p2d, p2f, 3, g), c_plaq));
            }
            if (c_rect != 0.0) {
                const int r[6][5] = {{nu, mu, mu, nu, mu}, {mu, nu, mu, mu, nu}, {nu, nu, mu, nu, nu},
                                     {nu, mu, mu, nu, mu}, {mu, nu, mu, mu, nu}, {nu, nu, mu, nu, nu}};
                const int rf[6][5] = {{1, 1, 1, 0, 0}, {0, 1, 1, 1, 0}, {1, 1, 1, 0, 0},
                                      {0, 1, 1, 1, 0}, {0, 0, 1, 1, 1}, {0, 0, 1, 1, 1}};
                #pragma unroll
                for (int k = 0; k < 6; ++k) sigma = add(sigma, scale(walk(u, x, r[k], rf[k], 5, g), c_rect));
            }
        }
        const M3 m = mul(load(u, mu, x), adj(sigma));
        store(f, mu, here, scale(traceless_antihermitian(m), -beta / 3.0));
    }
}

// Per site: the sum of Re tr of the six plaquettes (mu < nu) and of the twelve rectangles
// (2 mu x nu for every ordered pair), as RectangleAction::action walks them.
__global__ void gauge_traces_kernel(double* __restrict__ plaq, double* __restrict__ rect, const double* __restrict__ u, int with_rect, StoutGeometry g)
{
    for (const size_t here : GridStride(static_cast<size_t>(g.vol))) {
        const size_t x = extended(here, g);
        double p = 0, r = 0;
        for (int mu = 0; mu < 4; ++mu) {
            for (int nu = 0; nu < 4; ++nu) {
                if (nu == mu) continue;
                if (mu < nu) {
                    const int d[4] = {mu, nu, mu, nu}, f[4] = {1, 1, 0, 0};
                    p += trace(walk(u, x, d, f, 4, g)).re;
                }
                if (with_rect) {
                    const int d[6] = {mu, mu, nu, mu, mu, nu}, f[6] = {1, 1, 1, 0, 0, 0};
                    r += trace(walk(u, x, d, f, 6, g)).re;
                }
            }
        }
        plaq[here] = p;
        rect[here] = r;
    }
}

// The local field `local` into the interior of the extended one (see stout.cuh).
__global__ void links_extend_kernel(double* __restrict__ ext, const double* __restrict__ local, StoutGeometry g)
{
    for (const size_t here : GridStride(static_cast<size_t>(g.vol))) {
        const size_t x = extended(here, g);
        #pragma unroll 4
        for (int c = 0; c < 72; ++c) ext[link_at(c, x)] = local[link_at(c, here)];
    }
}

// The layers first .. first + depth[mu] - 1 of direction mu of the extended field, all of their
// extent in the other directions (the extensions filled so far with them), to the buffer (`pack`) or
// from it. In the buffer site after site, numbered lexically over the layers, 72 reals each,
// real fastest across a warp of sites: (c / 72 ...) as link_at with the layer's sites.
__global__ void links_layers_kernel(double* __restrict__ buf, double* __restrict__ ext, int mu, int first, int pack, StoutGeometry g)
{
    int extent[4] = {g.dims[0], g.dims[1], g.dims[2], g.dims[3]};
    extent[mu] = g.depth[mu];
    const size_t sites = static_cast<size_t>(extent[0]) * extent[1] * extent[2] * extent[3];
    for (const size_t s : GridStride(sites)) {
        int c[4];
        size_t r = s;
        #pragma unroll
        for (int nu = 0; nu < 4; ++nu) {
            c[nu] = static_cast<int>(r % extent[nu]);
            r /= extent[nu];
        }
        c[mu] += first;
        const size_t x = c[0] + static_cast<size_t>(g.dims[0]) * (c[1] + static_cast<size_t>(g.dims[1]) * (c[2] + static_cast<size_t>(g.dims[2]) * c[3]));
        #pragma unroll 4
        for (int k = 0; k < 72; ++k) {
            if (pack) {
                buf[link_at(k, s)] = ext[link_at(k, x)];
            } else {
                ext[link_at(k, x)] = buf[link_at(k, s)];
            }
        }
    }
}

// Per site: the sum of the squares of the reals of its four matrices.
__global__ void links_norm2_kernel(double* __restrict__ out, const double* __restrict__ m, int vol)
{
    for (const size_t x : GridStride(static_cast<size_t>(vol))) {
        double s = 0;
        for (int c = 0; c < 72; ++c) {
            const double v = m[link_at(c, x)];
            s += v * v;
        }
        out[x] = s;
    }
}

// How far a link is from SU(3), as su3_deviation of fermion/wilson/sweep.rs: the largest
// |(U U^dag - 1)_ab| and |det U - 1|. Real c of the link is u[link_at(c0 + c, x)].
__device__ __forceinline__ double su3_deviation(const double* __restrict__ u, int c0, size_t x)
{
    double r[3][3], i[3][3];
    for (int a = 0; a < 3; ++a) {
        for (int b = 0; b < 3; ++b) {
            r[a][b] = u[link_at(c0 + 6 * a + 2 * b, x)];
            i[a][b] = u[link_at(c0 + 6 * a + 2 * b + 1, x)];
        }
    }
    double worst = 0;
    for (int a = 0; a < 3; ++a) {
        for (int b = 0; b < 3; ++b) {
            // (U U^dag)_ab = sum_k U_ak conj(U_bk).
            double pr = 0, pi = 0;
            for (int k = 0; k < 3; ++k) {
                pr += r[a][k] * r[b][k] + i[a][k] * i[b][k];
                pi += i[a][k] * r[b][k] - r[a][k] * i[b][k];
            }
            if (a == b) pr -= 1;
            worst = fmax(worst, sqrt(pr * pr + pi * pi));
        }
    }
    // det U by the first row: U_0k times the cofactor (U_1(k+1) U_2(k+2) - U_1(k+2) U_2(k+1)).
    double dr = 0, di = 0;
    for (int k = 0; k < 3; ++k) {
        const int p = (k + 1) % 3, q = (k + 2) % 3;
        const double cr = r[1][p] * r[2][q] - i[1][p] * i[2][q] - (r[1][q] * r[2][p] - i[1][q] * i[2][p]);
        const double ci = r[1][p] * i[2][q] + i[1][p] * r[2][q] - (r[1][q] * i[2][p] + i[1][q] * r[2][p]);
        dr += r[0][k] * cr - i[0][k] * ci;
        di += r[0][k] * ci + i[0][k] * cr;
    }
    dr -= 1;
    return fmax(worst, sqrt(dr * dr + di * di));
}

// The first link of u not in SU(3) to `tol` (deviation NaN or above tol), as fermion::
// first_not_su3 finds it on the host: the link of direction mu at site x is numbered mu vol + x,
// and block b writes the smallest number among the failing links its threads take to at[b] (a
// double, exact below 2^53; -1 for none) and that link's deviation to dev[b]. The host takes
// the smallest over the blocks. blockDim.x: SU3CheckThreads.
constexpr int SU3CheckThreads = 256;

__global__ void __launch_bounds__(SU3CheckThreads) links_su3_check_kernel(
    double* __restrict__ dev, double* __restrict__ at, const double* __restrict__ u, double tol, int vol)
{
    __shared__ double d_shared[SU3CheckThreads];
    __shared__ long long a_shared[SU3CheckThreads];
    double first_d = 0;
    long long first = -1;
    for (const size_t k : GridStride(4 * static_cast<size_t>(vol))) {
        const double d = su3_deviation(u, Ndf * static_cast<int>(k / vol), k % vol);
        // A thread takes its links in increasing order: the first failing one is its smallest.
        if (first < 0 && (isnan(d) || d > tol)) {
            first_d = d;
            first = static_cast<long long>(k);
        }
    }
    d_shared[threadIdx.x] = first_d;
    a_shared[threadIdx.x] = first;
    __syncthreads();
    for (int half = SU3CheckThreads / 2; half > 0; half /= 2) {
        if (threadIdx.x < half) {
            const int o = threadIdx.x + half;
            const long long mine = a_shared[threadIdx.x], other = a_shared[o];
            if (other >= 0 && (mine < 0 || other < mine)) {
                d_shared[threadIdx.x] = d_shared[o];
                a_shared[threadIdx.x] = other;
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        dev[blockIdx.x] = d_shared[0];
        at[blockIdx.x] = static_cast<double>(a_shared[0]);
    }
}

// The first two rows of every link of u (whole links, double precision, 72 reals per site) into
// out, which keeps 48 reals per site as fermion/hops.cuh's load_link reads them with rows 2:
// real 2 (c + Nc (r + 2 mu)) + ri at aosoa_idx(.., x, 48).
template <typename Float>
__global__ void links_two_rows_kernel(Float* __restrict__ out, const double* __restrict__ u, int vol)
{
    constexpr int Kept = 2 * Nc * 2;  // reals of the two rows of one link
    const size_t n = static_cast<size_t>(vol) * Ndim * Kept;
    for (const size_t k : GridStride(n)) {
        // Consecutive threads take consecutive sites, so reads and writes are coalesced.
        const size_t x = k % vol;
        const int c = static_cast<int>(k / vol);  // 0 .. 47: mu, then the 12 reals of its rows
        const int mu = c / Kept, j = c % Kept;
        out[aosoa_idx(c, static_cast<int>(x), Ndim * Kept)] = static_cast<Float>(u[link_at(Ndf * mu + j, x)]);
    }
}

} // namespace bridge_cuda

#endif
