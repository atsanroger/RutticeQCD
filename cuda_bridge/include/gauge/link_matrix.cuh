#ifndef BRIDGE_CUDA_GAUGE_LINK_MATRIX_CUH
#define BRIDGE_CUDA_GAUGE_LINK_MATRIX_CUH

#include "../base/types.h"
#include "../base/field_layout.cuh"
#include "../base/constant.h"
#include <cuda_runtime.h>

// The 3 x 3 complex matrices of the kernels that walk paths of links (gauge/stout.cuh,
// gauge/links.cuh, fermion/clover_links.cuh), and the extended lattice they walk on. In double
// precision.
//
// Links and the fields of matrices that go with them (staples, Sigma, i Theta, momenta, forces)
// are whole 3 x 3 complex matrices, row-major (re, im), 18 reals for each direction: real c of
// direction mu at site x is at link_at(18 mu + c, x), in blocks of WarpSize sites. Sites are
// numbered x + nx (y + ny (z + nz t)), the lattice periodic.
//
// On several processes the fields a kernel reads at the neighbors of a site are extended: the
// local lattice extended by `depth[mu]` sites on both sides of every direction cut between
// processes, corners included (gauge/paths.rs's Extended on the device; links.cuh fills it).
// dims are the extents of the extended lattice, which shift walks periodically as before (a path
// from a local site never leaves it); local the extents of the local lattice, whose sites the
// kernels compute, vol their number, and the fields they write and the others they read at the
// site itself are local. On one process depth is 0 and both lattices are the same.
//
// base/su3.cuh keeps the matrices of the hops apart from these. Its sums are explicit fma in a
// fixed order, so that several kernels round them alike; these follow the CPU's a * b + c, so a
// merge would change the rounding of one side.

namespace bridge_cuda {
namespace gauge {

__host__ __device__ __forceinline__ size_t link_at(int c, size_t x) {
    return ((x / WarpSize) * (NDim * NLinkMatrixReals) + c) * WarpSize + x % WarpSize;
}

struct GaugeLinkGeometry {
    int dims[NDim];
    int vol;
    double rho[NDim][NDim];
    int local[NDim];
    int depth[NDim];
};

// The geometry of the local lattice and the depths of its extension, with the weights rho.
inline GaugeLinkGeometry geometry(const BridgeCudaGaugeLinkDims* dims, const double* rho)
{
    GaugeLinkGeometry g;
    g.vol = 1;
    for (int mu = 0; mu < NDim; ++mu) {
        g.local[mu] = dims->local[mu];
        g.depth[mu] = dims->depth[mu];
        g.dims[mu] = dims->local[mu] + 2 * dims->depth[mu];
        g.vol *= dims->local[mu];
        for (int nu = 0; nu < NDim; ++nu) g.rho[mu][nu] = rho[NDim * mu + nu];
    }
    return g;
}

// The same for the kernels that do not smear, with unit weights off the diagonal.
inline GaugeLinkGeometry geometry(const BridgeCudaGaugeLinkDims* dims)
{
    static const double ones[16] = {0, 1, 1, 1, 1, 0, 1, 1, 1, 1, 0, 1, 1, 1, 1, 0};
    return geometry(dims, ones);
}

// The extended number of local site x.
__host__ __device__ __forceinline__ size_t extended(size_t x, const GaugeLinkGeometry& g) {
    int c[NDim];
    #pragma unroll
    for (int mu = 0; mu < NDim; ++mu) {
        c[mu] = static_cast<int>(x % g.local[mu]) + g.depth[mu];
        x /= g.local[mu];
    }
    return c[0] + static_cast<size_t>(g.dims[0]) * (c[1] + static_cast<size_t>(g.dims[1]) * (c[2] + static_cast<size_t>(g.dims[2]) * c[3]));
}

// The extended site `step` sites from x in direction mu.
__device__ __forceinline__ size_t shift(size_t x, int mu, int step, const GaugeLinkGeometry& g) {
    int c[NDim];
    size_t r = x;
    #pragma unroll
    for (int nu = 0; nu < NDim; ++nu) {
        c[nu] = static_cast<int>(r % g.dims[nu]);
        r /= g.dims[nu];
    }
    c[mu] = (c[mu] + step + g.dims[mu]) % g.dims[mu];
    return c[0] + static_cast<size_t>(g.dims[0]) * (c[1] + static_cast<size_t>(g.dims[1]) * (c[2] + static_cast<size_t>(g.dims[2]) * c[3]));
}

struct LinkMatrix {
    double re[NColor][NColor], im[NColor][NColor];
};

__device__ __forceinline__ LinkMatrix zero_matrix() {
    LinkMatrix m;
    #pragma unroll
    for (int i = 0; i < NColor; ++i)
        #pragma unroll
        for (int j = 0; j < NColor; ++j) m.re[i][j] = m.im[i][j] = 0;
    return m;
}

__device__ __forceinline__ LinkMatrix identity_matrix() {
    LinkMatrix m = zero_matrix();
    #pragma unroll
    for (int i = 0; i < NColor; ++i) m.re[i][i] = 1;
    return m;
}

__device__ __forceinline__ LinkMatrix load(const double* f, int mu, size_t x) {
    LinkMatrix m;
    #pragma unroll
    for (int i = 0; i < NColor; ++i)
        #pragma unroll
        for (int j = 0; j < NColor; ++j) {
            m.re[i][j] = f[link_at(NLinkMatrixReals * mu + NComplex * (NColor * i + j), x)];
            m.im[i][j] = f[link_at(NLinkMatrixReals * mu + NComplex * (NColor * i + j) + 1, x)];
        }
    return m;
}

__device__ __forceinline__ void store(double* f, int mu, size_t x, const LinkMatrix& m) {
    #pragma unroll
    for (int i = 0; i < NColor; ++i)
        #pragma unroll
        for (int j = 0; j < NColor; ++j) {
            f[link_at(NLinkMatrixReals * mu + NComplex * (NColor * i + j), x)] = m.re[i][j];
            f[link_at(NLinkMatrixReals * mu + NComplex * (NColor * i + j) + 1, x)] = m.im[i][j];
        }
}

__device__ __forceinline__ LinkMatrix mul(const LinkMatrix& a, const LinkMatrix& b) {
    LinkMatrix m;
    #pragma unroll
    for (int i = 0; i < NColor; ++i)
        #pragma unroll
        for (int j = 0; j < NColor; ++j) {
            double re = 0, im = 0;
            #pragma unroll
            for (int k = 0; k < NColor; ++k) {
                re += a.re[i][k] * b.re[k][j] - a.im[i][k] * b.im[k][j];
                im += a.re[i][k] * b.im[k][j] + a.im[i][k] * b.re[k][j];
            }
            m.re[i][j] = re;
            m.im[i][j] = im;
        }
    return m;
}

__device__ __forceinline__ LinkMatrix adj(const LinkMatrix& a) {
    LinkMatrix m;
    #pragma unroll
    for (int i = 0; i < NColor; ++i)
        #pragma unroll
        for (int j = 0; j < NColor; ++j) {
            m.re[i][j] = a.re[j][i];
            m.im[i][j] = -a.im[j][i];
        }
    return m;
}

__device__ __forceinline__ LinkMatrix add(const LinkMatrix& a, const LinkMatrix& b) {
    LinkMatrix m;
    #pragma unroll
    for (int i = 0; i < NColor; ++i)
        #pragma unroll
        for (int j = 0; j < NColor; ++j) {
            m.re[i][j] = a.re[i][j] + b.re[i][j];
            m.im[i][j] = a.im[i][j] + b.im[i][j];
        }
    return m;
}

__device__ __forceinline__ LinkMatrix sub(const LinkMatrix& a, const LinkMatrix& b) {
    LinkMatrix m;
    #pragma unroll
    for (int i = 0; i < NColor; ++i)
        #pragma unroll
        for (int j = 0; j < NColor; ++j) {
            m.re[i][j] = a.re[i][j] - b.re[i][j];
            m.im[i][j] = a.im[i][j] - b.im[i][j];
        }
    return m;
}

__device__ __forceinline__ LinkMatrix scale(const LinkMatrix& a, double s) {
    LinkMatrix m;
    #pragma unroll
    for (int i = 0; i < NColor; ++i)
        #pragma unroll
        for (int j = 0; j < NColor; ++j) {
            m.re[i][j] = s * a.re[i][j];
            m.im[i][j] = s * a.im[i][j];
        }
    return m;
}

struct Complex {
    double re, im;
};

__device__ __forceinline__ Complex cmul(Complex a, Complex b) { return {a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re}; }
__device__ __forceinline__ Complex cadd(Complex a, Complex b) { return {a.re + b.re, a.im + b.im}; }
__device__ __forceinline__ Complex csub(Complex a, Complex b) { return {a.re - b.re, a.im - b.im}; }
__device__ __forceinline__ Complex cscale(Complex a, double s) { return {s * a.re, s * a.im}; }

__device__ __forceinline__ Complex trace(const LinkMatrix& a) {
    return {a.re[0][0] + a.re[1][1] + a.re[2][2], a.im[0][0] + a.im[1][1] + a.im[2][2]};
}

// (M - M^dag)/2 - tr(M - M^dag)/(2 N_c), as traceless_antihermitian of the CPU.
__device__ __forceinline__ LinkMatrix traceless_antihermitian(const LinkMatrix& m) {
    LinkMatrix a = scale(sub(m, adj(m)), 0.5);
    const double shift = trace(a).im / 3.0;
    #pragma unroll
    for (int c = 0; c < NColor; ++c) {
        a.re[c][c] = 0.0;
        a.im[c][c] = a.im[c][c] - shift;
    }
    return a;
}

// The product of the links along a path from x: steps (d, forward), returning where it ends.
__device__ __forceinline__ LinkMatrix walk(const double* u, size_t x, const int* dirs, const int* fwd, int len, const GaugeLinkGeometry& g, size_t* end = nullptr)
{
    LinkMatrix m = identity_matrix();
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

} // namespace gauge
} // namespace bridge_cuda

#endif
