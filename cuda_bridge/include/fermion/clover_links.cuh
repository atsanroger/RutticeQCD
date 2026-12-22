#ifndef BRIDGE_CUDA_FERMION_CLOVER_LINKS_CUH
#define BRIDGE_CUDA_FERMION_CLOVER_LINKS_CUH

#include "../base/field_layout.cuh"
#include "../base/gamma.cuh"
#include <cfloat>
#include "../gauge/link_matrix.cuh"

// What the clover term makes of the links: its blocks T and T^-1 (clover.cuh's layout), and the
// derivative of the clover term by the links (hmc/fermion_action.rs's CloverInsertion and
// clover_leaves). All in double precision.
//
// T = 1 - kappa c_SW sum_(mu<nu) (gamma_mu gamma_nu) (x) F_munu, F_munu = (Q - Q^dag)/8 with Q the
// four leaves at x (gauge/mod.rs's field_strength). T commutes with gamma_5; on the eigenvectors
// (e_a + s e_(a+2))/sqrt(2) of gamma_5 (s = +1, -1; a = 0, 1) it is two Hermitian 6 x 6 blocks,
// index color + 3 a.
//
// The derivative goes in two steps. For every pair (zeta, eta) of the force,
//
//   B_munu(x) += kappa c_SW (A - A^dag)/4,   A_ij = sum_s (gamma_mu gamma_nu eta)_(s,i) conj(zeta_(s,j)),
//
// a matrix per site and plane; then once for all pairs, the leaves through every link with B
// inserted at their corner. B of planes 0-3 is kept as the four directions of a field of links,
// that of planes 4-5 as the first two of another, so the code of the extended links extends them.
//
// The links and B are extended (link_matrix.cuh) one site deep: a leaf leaves its corner by one step in
// each of two directions.

namespace bridge_cuda {
namespace clover_links {

// The matrices of the paths of links, unqualified within this namespace.
using namespace gauge;

// The leaves of a plane at a site, the links of a leaf, and the blocks of T (gamma_5 = +1, -1).
constexpr int Leaves = 4;
constexpr int LeafLinks = 4;
constexpr int Chiralities = 2;

// The planes (mu, nu), mu < nu, in the order of gauge/mod.rs's PLANES.
__device__ __forceinline__ void plane_of(int plane, int& mu, int& nu) {
    const int m[NFieldStrength] = {0, 0, 0, 1, 1, 2}, n[NFieldStrength] = {1, 2, 3, 2, 3, 3};
    mu = m[plane];
    nu = n[plane];
}

// gamma_mu gamma_nu in the Dirac representation (gamma.cuh's table): row r has one entry, in
// column col[r], of value re[r] + i im[r]. (gamma_mu gamma_nu)_(r, col_nu[col_mu[r]]) =
// val_mu[r] val_nu[col_mu[r]].
__device__ __forceinline__ void gamma_pair(int mu, int nu, int col[NSpin], double re[NSpin], double im[NSpin]) {
    #pragma unroll
    for (int r = 0; r < NSpin; ++r) {
        const int k = dirac_col(mu, r);
        col[r] = dirac_col(nu, k);
        const double a = dirac_re(mu, r), b = dirac_im(mu, r);
        const double c = dirac_re(nu, k), d = dirac_im(nu, k);
        re[r] = a * c - b * d;
        im[r] = a * d + b * c;
    }
}

// The four leaves of the plane (mu, nu) at a site, as steps (direction, forward): x -> x+mu ->
// x+mu+nu -> x+nu -> x, then the three others turning the same way.
__device__ __forceinline__ void leaves_of(int mu, int nu, int d[Leaves][LeafLinks], int f[Leaves][LeafLinks]) {
    const int dd[Leaves][LeafLinks] = {{mu, nu, mu, nu}, {nu, mu, nu, mu}, {mu, nu, mu, nu}, {nu, mu, nu, mu}};
    const int ff[Leaves][LeafLinks] = {{1, 1, 0, 0}, {1, 0, 0, 1}, {0, 0, 1, 1}, {0, 1, 1, 0}};
    #pragma unroll
    for (int l = 0; l < Leaves; ++l)
        #pragma unroll
        for (int k = 0; k < LeafLinks; ++k) {
            d[l][k] = dd[l][k];
            f[l][k] = ff[l][k];
        }
}

// F_munu at the extended site x.
__device__ __forceinline__ LinkMatrix field_strength(const double* u, size_t x, int mu, int nu, const GaugeLinkGeometry& g) {
    int d[Leaves][LeafLinks], f[Leaves][LeafLinks];
    leaves_of(mu, nu, d, f);
    LinkMatrix q = zero_matrix();
    #pragma unroll
    for (int l = 0; l < Leaves; ++l) q = add(q, walk(u, x, d[l], f[l], LeafLinks, g));
    return scale(sub(q, adj(q)), 0.125);
}

// Real k of block w (0: gamma_5 = +1) of `site` in the blocks t.
__device__ __forceinline__ size_t block_at(int w, int k, size_t site) {
    return (site / WarpSize * NCloverReals + (NCloverReals / 2) * w + k) * WarpSize + site % WarpSize;
}

// Entry (r, c) of the packed Hermitian block w of `site`: the NCloverBlockRows real diagonal entries, then
// the upper triangle row by row as (re, im); before row a come a (NCloverBlockRows - 1) - a (a - 1) / 2 of
// them (row q has NCloverBlockRows - 1 - q).
__device__ __forceinline__ Complex packed_entry(const double* t, int w, size_t site, int r, int c) {
    if (r == c) return {t[block_at(w, r, site)], 0.0};
    const bool upper = r < c;
    const int a = upper ? r : c, b = upper ? c : r;
    const int k = NCloverBlockRows + NComplex * (a * (NCloverBlockRows - 1) - a * (a - 1) / 2 + b - a - 1);
    const double im = t[block_at(w, k + 1, site)];
    return {t[block_at(w, k, site)], upper ? im : -im};
}

// Entry (spin a, color i; spin b, color j) of the 12 x 12 matrix of the two blocks of `site`:
// sum_s <a i|v_s> B_s <v_s|b j>, the components of v_s along e_(a+2) carrying s, those of the two
// 1/sqrt(2) making 1/2.
__device__ __forceinline__ Complex clover_entry(const double* t, size_t site, int a, int i, int b, int j) {
    Complex z = {0.0, 0.0};
    #pragma unroll
    for (int w = 0; w < Chiralities; ++w) {
        const double chirality_sign = (w == 0) ? 1.0 : -1.0;
        const double f = 0.5 * ((a >= NSpinHalf) ? chirality_sign : 1.0) * ((b >= NSpinHalf) ? chirality_sign : 1.0);
        const int r = i + NColor * (a % NSpinHalf), c = j + NColor * (b % NSpinHalf);
        z = cadd(z, cscale(packed_entry(t, w, site, r, c), f));
    }
    return z;
}

// Each (site, block w), by GridStride: block w of T, of T^-1 (Gauss-Jordan with partial pivoting, as
// numerics::invert_complex), and ln |det| of the block, the sum of ln |pivot|. A pivot below the
// scale of the block sets d_singular to the site plus one (any such site).
__global__ void clover_blocks_kernel(
    double* __restrict__ d_t, double* __restrict__ d_t_inv, double* __restrict__ d_ln_det,
    double* __restrict__ d_singular, const double* __restrict__ d_u, double kappa_csw, GaugeLinkGeometry g)
{
    for (const size_t id : GridStride(Chiralities * static_cast<size_t>(g.vol))) {
        const int w = static_cast<int>(id / g.vol);
        const size_t here = id % g.vol, x = extended(here, g);
        const double chirality_sign = (w == 0) ? 1.0 : -1.0;

        double ar[NCloverBlockRows][NCloverBlockRows], ai[NCloverBlockRows][NCloverBlockRows];
        #pragma unroll
        for (int r = 0; r < NCloverBlockRows; ++r)
            #pragma unroll
            for (int c = 0; c < NCloverBlockRows; ++c) {
                ar[r][c] = (r == c) ? 1.0 : 0.0;
                ai[r][c] = 0.0;
            }

        // T = 1 - kappa c_SW sum over the planes of the block of gamma_mu gamma_nu times F_munu.
        for (int plane = 0; plane < NFieldStrength; ++plane) {
            int mu, nu;
            plane_of(plane, mu, nu);
            const LinkMatrix fs = field_strength(d_u, x, mu, nu, g);
            int col[NSpin];
            double gre[NSpin], gim[NSpin];
            gamma_pair(mu, nu, col, gre, gim);

            // The 2 x 2 block of gamma_mu gamma_nu between the chiral vectors of sign s (chirality_sign):
            // h_ab = (G_ab + s G_a,b+2 + s G_a+2,b + G_a+2,b+2) / 2.
            double hr[NSpinHalf][NSpinHalf] = {{0, 0}, {0, 0}}, hi[NSpinHalf][NSpinHalf] = {{0, 0}, {0, 0}};
            #pragma unroll
            for (int r = 0; r < NSpin; ++r) {
                const double f = 0.5 * ((r >= NSpinHalf) ? chirality_sign : 1.0) * ((col[r] >= NSpinHalf) ? chirality_sign : 1.0);
                hr[r % NSpinHalf][col[r] % NSpinHalf] += f * gre[r];
                hi[r % NSpinHalf][col[r] % NSpinHalf] += f * gim[r];
            }

            #pragma unroll
            for (int a = 0; a < NSpinHalf; ++a)
                #pragma unroll
                for (int b = 0; b < NSpinHalf; ++b)
                    #pragma unroll
                    for (int i = 0; i < NColor; ++i)
                        #pragma unroll
                        for (int j = 0; j < NColor; ++j) {
                            const double zr = hr[a][b] * fs.re[i][j] - hi[a][b] * fs.im[i][j];
                            const double zi = hr[a][b] * fs.im[i][j] + hi[a][b] * fs.re[i][j];
                            ar[i + NColor * a][j + NColor * b] -= kappa_csw * zr;
                            ai[i + NColor * a][j + NColor * b] -= kappa_csw * zi;
                        }
        }

        // Pack T before the elimination overwrites it.
        double scale_of = 0.0;
        int k = NCloverBlockRows;
        #pragma unroll
        for (int r = 0; r < NCloverBlockRows; ++r) {
            d_t[block_at(w, r, here)] = ar[r][r];
            #pragma unroll
            for (int c = r + 1; c < NCloverBlockRows; ++c) {
                d_t[block_at(w, k, here)] = ar[r][c];
                d_t[block_at(w, k + 1, here)] = ai[r][c];
                k += NComplex;
            }
            #pragma unroll
            for (int c = 0; c < NCloverBlockRows; ++c) scale_of = fmax(scale_of, fmax(fabs(ar[r][c]), fabs(ai[r][c])));
        }

        double br[NCloverBlockRows][NCloverBlockRows], bi[NCloverBlockRows][NCloverBlockRows];
        #pragma unroll
        for (int r = 0; r < NCloverBlockRows; ++r)
            #pragma unroll
            for (int c = 0; c < NCloverBlockRows; ++c) {
                br[r][c] = (r == c) ? 1.0 : 0.0;
                bi[r][c] = 0.0;
            }

        // Gauss-Jordan on the block, the same row operations on the identity.
        double log_det = 0.0;
        for (int col = 0; col < NCloverBlockRows; ++col) {
            int pivot = col;
            double best = 0.0;
            for (int r = col; r < NCloverBlockRows; ++r) {
                const double size = ar[r][col] * ar[r][col] + ai[r][col] * ai[r][col];
                if (size > best) {
                    best = size;
                    pivot = r;
                }
            }
            if (sqrt(best) <= scale_of * DBL_EPSILON * NCloverBlockRows) {
                *d_singular = static_cast<double>(here + 1);
                best = 1.0;
            }

            if (pivot != col) {
                for (int c = 0; c < NCloverBlockRows; ++c) {
                    double tmp;
                    tmp = ar[pivot][c]; ar[pivot][c] = ar[col][c]; ar[col][c] = tmp;
                    tmp = ai[pivot][c]; ai[pivot][c] = ai[col][c]; ai[col][c] = tmp;
                    tmp = br[pivot][c]; br[pivot][c] = br[col][c]; br[col][c] = tmp;
                    tmp = bi[pivot][c]; bi[pivot][c] = bi[col][c]; bi[col][c] = tmp;
                }
            }

            log_det += 0.5 * log(best);
            // The pivot row times 1/pivot = conj(pivot)/|pivot|^2.
            const double ir = ar[col][col] / best, ii = -ai[col][col] / best;
            for (int c = 0; c < NCloverBlockRows; ++c) {
                double xr = ar[col][c], xi = ai[col][c];
                ar[col][c] = xr * ir - xi * ii;
                ai[col][c] = xr * ii + xi * ir;
                xr = br[col][c];
                xi = bi[col][c];
                br[col][c] = xr * ir - xi * ii;
                bi[col][c] = xr * ii + xi * ir;
            }

            for (int r = 0; r < NCloverBlockRows; ++r) {
                if (r == col) continue;
                const double fr = ar[r][col], fi = ai[r][col];
                if (fr == 0.0 && fi == 0.0) continue;
                for (int c = 0; c < NCloverBlockRows; ++c) {
                    ar[r][c] -= fr * ar[col][c] - fi * ai[col][c];
                    ai[r][c] -= fr * ai[col][c] + fi * ar[col][c];
                    br[r][c] -= fr * br[col][c] - fi * bi[col][c];
                    bi[r][c] -= fr * bi[col][c] + fi * br[col][c];
                }
            }
        }

        // The inverse of a Hermitian matrix is Hermitian up to rounding: pack its upper triangle.
        k = NCloverBlockRows;
        #pragma unroll
        for (int r = 0; r < NCloverBlockRows; ++r) {
            d_t_inv[block_at(w, r, here)] = br[r][r];
            #pragma unroll
            for (int c = r + 1; c < NCloverBlockRows; ++c) {
                d_t_inv[block_at(w, k, here)] = br[r][c];
                d_t_inv[block_at(w, k + 1, here)] = bi[r][c];
                k += NComplex;
            }
        }
        d_ln_det[id] = log_det;
    }
}

// B += coef (A - A^dag) for the six planes, A_ij = sum_s (G eta)_(s,i) conj(zeta_(s,j)), G =
// gamma_mu gamma_nu, at every site; zeta and eta spinor fields of one vector on the whole local
// lattice.
__global__ void clover_insertion_kernel(
    double* __restrict__ d_b_lo, double* __restrict__ d_b_hi,
    const double* __restrict__ d_zeta, const double* __restrict__ d_eta, double coef, int vol)
{
    for (const size_t index : GridStride(vol)) {
        const int here = static_cast<int>(index);
        double er[NSpin][NColor], ei[NSpin][NColor];
        double zr[NSpin][NColor], zi[NSpin][NColor];
        #pragma unroll
        for (int spin = 0; spin < NSpin; ++spin)
            #pragma unroll
            for (int c = 0; c < NColor; ++c) {
                er[spin][c] = d_eta[aosoa_spinor_idx(c, spin, 0, here)];
                ei[spin][c] = d_eta[aosoa_spinor_idx(c, spin, 1, here)];
                zr[spin][c] = d_zeta[aosoa_spinor_idx(c, spin, 0, here)];
                zi[spin][c] = d_zeta[aosoa_spinor_idx(c, spin, 1, here)];
            }

        for (int plane = 0; plane < NFieldStrength; ++plane) {
            int mu, nu;
            plane_of(plane, mu, nu);
            int col[NSpin];
            double gre[NSpin], gim[NSpin];
            gamma_pair(mu, nu, col, gre, gim);
            LinkMatrix a = zero_matrix();
            #pragma unroll
            for (int spin = 0; spin < NSpin; ++spin) {
                const int spin_col = col[spin];
                #pragma unroll
                for (int i = 0; i < NColor; ++i) {
                    const double gr = gre[spin] * er[spin_col][i] - gim[spin] * ei[spin_col][i];
                    const double gi = gre[spin] * ei[spin_col][i] + gim[spin] * er[spin_col][i];
                    #pragma unroll
                    for (int j = 0; j < NColor; ++j) {
                        // (gr + i gi) conj(zr + i zi)
                        a.re[i][j] += gr * zr[spin][j] + gi * zi[spin][j];
                        a.im[i][j] += gi * zr[spin][j] - gr * zi[spin][j];
                    }
                }
            }
            double* b = (plane < NDim) ? d_b_lo : d_b_hi;
            const int p = plane % NDim;
            store(b, p, here, add(load(b, p, here), scale(sub(a, adj(a)), coef)));
        }
    }
}

// The insertion of the derivative of -2 ln |det T| on the sites with (x + y + z + t) % 2 = `even_odd` (in the
// local coordinates; the caller turns the global one into it): the pairs (T^-1 e_k, e_k) of
// the twelve unit vectors, A_ij = sum_s G_(s,col s) conj((T^-1)_(s j, col_s i)). d_t_inv are the
// blocks of T^-1 of the local lattice; g the local lattice (depths 0).
__global__ void clover_log_det_insertion_kernel(
    double* __restrict__ d_b_lo, double* __restrict__ d_b_hi,
    const double* __restrict__ d_t_inv, double coef, int even_odd, GaugeLinkGeometry g)
{
    for (const size_t index : GridStride(g.vol)) {
        const int here = static_cast<int>(index);
        int c[NDim];
        int r = here;
        int sum = 0;
        #pragma unroll
        for (int mu = 0; mu < NDim; ++mu) {
            c[mu] = r % g.local[mu];
            r /= g.local[mu];
            sum += c[mu];
        }
        if (sum % 2 != even_odd) continue;

        for (int plane = 0; plane < NFieldStrength; ++plane) {
            int mu, nu;
            plane_of(plane, mu, nu);
            int col[NSpin];
            double gre[NSpin], gim[NSpin];
            gamma_pair(mu, nu, col, gre, gim);
            LinkMatrix a = zero_matrix();
            #pragma unroll
            for (int spin = 0; spin < NSpin; ++spin)
                #pragma unroll
                for (int i = 0; i < NColor; ++i)
                    #pragma unroll
                    for (int j = 0; j < NColor; ++j) {
                        const Complex z = clover_entry(d_t_inv, here, spin, j, col[spin], i);
                        // (gre + i gim) conj(z)
                        a.re[i][j] += gre[spin] * z.re + gim[spin] * z.im;
                        a.im[i][j] += gim[spin] * z.re - gre[spin] * z.im;
                    }
            double* b = (plane < NDim) ? d_b_lo : d_b_hi;
            const int p = plane % NDim;
            store(b, p, here, add(load(b, p, here), scale(sub(a, adj(a)), coef)));
        }
    }
}

// M_rho(x) = sum of the leaves through the link (x, rho) with B inserted at their corner: for a
// leaf that takes the link forward, + W1 B W2; backward, - W1 B W2, W1 the rest of the leaf from
// the link to the corner and W2 from the corner back (hmc/fermion_action.rs's clover_leaves). d_u,
// d_b_lo and d_b_hi extended one site deep; the links by GridStride.
__global__ void clover_leaves_kernel(
    double* __restrict__ d_m, const double* __restrict__ d_u,
    const double* __restrict__ d_b_lo, const double* __restrict__ d_b_hi, GaugeLinkGeometry g)
{
    for (const size_t id : GridStride(NDim * static_cast<size_t>(g.vol))) {
        const int rho = static_cast<int>(id / g.vol);
        const size_t here = id % g.vol, x = extended(here, g);
        LinkMatrix acc = zero_matrix();
        for (int plane = 0; plane < NFieldStrength; ++plane) {
            int mu, nu;
            plane_of(plane, mu, nu);
            if (rho != mu && rho != nu) continue;
            int d[Leaves][LeafLinks], f[Leaves][LeafLinks];
            leaves_of(mu, nu, d, f);
            const double* b = (plane < NDim) ? d_b_lo : d_b_hi;
            for (int l = 0; l < Leaves; ++l)
                for (int k = 0; k < LeafLinks; ++k) {
                    if (d[l][k] != rho) continue;
                    const int cut = f[l][k] ? k : k + 1;
                    size_t corner;
                    const LinkMatrix w1 = walk(d_u, x, d[l] + cut, f[l] + cut, LeafLinks - cut, g, &corner);
                    const LinkMatrix w2 = walk(d_u, corner, d[l], f[l], cut, g);
                    const LinkMatrix term = mul(mul(w1, load(b, plane % NDim, corner)), w2);
                    acc = f[l][k] ? add(acc, term) : sub(acc, term);
                }
        }
        store(d_m, rho, here, acc);
    }
}

} // namespace clover_links
} // namespace bridge_cuda

#endif
