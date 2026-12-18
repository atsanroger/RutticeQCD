#ifndef BRIDGE_CUDA_FERMION_HOPS_CUH
#define BRIDGE_CUDA_FERMION_HOPS_CUH

#include "../base/types.h"
#include "../base/constant.h"
#include "../base/aosoa.cuh"
#include "../base/su3.cuh"
#include "../base/gamma.cuh"
#include <cuda_runtime.h>
#include <algorithm>
#include <type_traits>

/*
    In the Dirac representation: the hopping of the Wilson kernel,

    Hw = - kappa sum_mu [ (1 - gamma_mu) U_mu(x) w(x+mu) + 
        (1 + gamma_mu) U_mu(x-mu)^dag w(x-mu) ],

        , and the hop in the fifth dimension of domain-wall fermions,

    (Y psi)_s = - P- psi_{s+1} - P+ psi_{s-1}  (+ m instead of - 1 across the walls),

    with P+- = (1 +- gamma_5)/2.

    Field & boundary layout (full lattice or even_odd p = (x+y+z+t)&1, nx even):
    parity_idx = x/2 + (nx/2) * (y + ny * (z + nz * t))
    Links: full-lattice(lexical in bridge++), periodic.
    bc[mu]: multiplies spinor arriving across mu boundary (+1 periodic, -1 antiperiodic, 0 open).
    Vectors packed contiguously (stride = floats_per_vector; Ls = 1 for 4D).

    Thread mapping (site_block):
    threadIdx.x -> site (coalesced across warp)
    threadIdx.y -> site_spinor = vector * Ls + s (shares 4D gauge links)
*/

namespace bridge_cuda {

// Floats of one vector (one field) of `sites` sites with Ls spinors each, the sites padded to a
// multiple of WarpSize; vector v of a field begins at v * floats_per_vector(sites, Ls).
__host__ __device__ __forceinline__ size_t floats_per_vector(int sites, int Ls) {
    return static_cast<size_t>((sites + WarpSize - 1) / WarpSize) * WarpSize * Ls * NSpinor;
}

// スレッドあたりのレジスト上限は255
constexpr int MaxThreads = 256;
// MAX_LS = 32 に合わせるだけ、どんな数字が一番いいのかまたわからない, wlchen 2026 Dec17
constexpr int MaxSiteSpinorsInBlock = 32;

// The block of threads for fields of `vectors` vectors with Ls spinors to a site: as many
// sites as MaxThreads allow, a power of two, and of each
// - in four dimensions its vectors (up to MaxSiteSpinorsInBlock of them), which read the same links;
// - in five the Ls spinors of one vector. More vectors in the block would leave it fewer
//   sites, and a warp fewer neighboring reals of a field to read at once: that costs more
//   than the links read again.
// For kernels where the spinors of a site share its links; independent elements use GridStride (aosoa.cuh).
inline dim3 site_block(int Ls, int vectors) {
    // 5D: the Ls spinors of one vector (other vectors in other blocks); 4D: all vectors.
    const int spinors_in_block = std::min((Ls > 1) ? Ls : vectors, MaxSiteSpinorsInBlock);
    int sites_in_block = 1;
    while (2 * sites_in_block * spinors_in_block <= MaxThreads) sites_in_block *= 2;
    return dim3(sites_in_block, spinors_in_block);
}
inline dim3 site_grid(int sites, int Ls, int vectors) {
    dim3 block = site_block(Ls, vectors);
    return dim3((sites + block.x - 1) / block.x, (Ls * vectors + block.y - 1) / block.y);
}

// w = a psi_s + y (Y psi)_s, or with Y^dag, at fifth coordinate `s_slice` of site `site`.
template <typename Float>
__device__ __forceinline__ void a_plus_y_Y(
    Float w[NSpin][NColor][NComplex],
    const Float* __restrict__ d_in,
    int s_slice, int Ls, int site,
    Float mass, Float a, Float y, bool dagger)
{
    #pragma unroll
    for (int s = 0; s < NSpin; ++s) {
        #pragma unroll
        for (int c = 0; c < NColor; ++c) {
            w[s][c][0] = a * d_in[aosoa_5d_spinor_idx(c, s, 0, s_slice, Ls, site)];
            w[s][c][1] = a * d_in[aosoa_5d_spinor_idx(c, s, 1, s_slice, Ls, site)];
        }
    }
    if (y == static_cast<Float>(0.0)) return;
    // The coefficient of the projected neighbor in Y: -1, or +m across the walls.
    const int is_p = (s_slice + 1 < Ls) ? (s_slice + 1) : 0;
    const int is_m = (s_slice >= 1) ? (s_slice - 1) : (Ls - 1);
    const Float factor_p = y * ((s_slice + 1 < Ls) ? static_cast<Float>(-1.0) : mass);
    const Float factor_m = y * ((s_slice >= 1) ? static_cast<Float>(-1.0) : mass);
    Float above[NSpin][NColor][NComplex], below[NSpin][NColor][NComplex];
    #pragma unroll
    for (int s = 0; s < NSpin; ++s) {
        #pragma unroll
        for (int c = 0; c < NColor; ++c) {
            above[s][c][0] = factor_p * d_in[aosoa_5d_spinor_idx(c, s, 0, is_p, Ls, site)];
            above[s][c][1] = factor_p * d_in[aosoa_5d_spinor_idx(c, s, 1, is_p, Ls, site)];
            below[s][c][0] = factor_m * d_in[aosoa_5d_spinor_idx(c, s, 0, is_m, Ls, site)];
            below[s][c][1] = factor_m * d_in[aosoa_5d_spinor_idx(c, s, 1, is_m, Ls, site)];
        }
    }
    // Y takes P- from above and P+ from below; Y^dag the other way round.
    Float from_above[NSpin][NColor][NComplex], from_below[NSpin][NColor][NComplex];
    if (dagger) {
        proj_pr<Float, BRIDGE_CUDA_GAMMA_DIRAC>(from_above, above);
        proj_pl<Float, BRIDGE_CUDA_GAMMA_DIRAC>(from_below, below);
    } else {
        proj_pl<Float, BRIDGE_CUDA_GAMMA_DIRAC>(from_above, above);
        proj_pr<Float, BRIDGE_CUDA_GAMMA_DIRAC>(from_below, below);
    }
    #pragma unroll
    for (int s = 0; s < NSpin; ++s) {
        #pragma unroll
        for (int c = 0; c < NColor; ++c) {
            w[s][c][0] += from_above[s][c][0] + from_below[s][c][0];
            w[s][c][1] += from_above[s][c][1] + from_below[s][c][1];
        }
    }
}

// The link in direction mu at `site`. The operators keep `rows` rows of every link: all three
// (18 reals, the links of base/aosoa.cuh), or the first two (12 reals), for links in SU(3),
// whose third row is the conjugate of the cross product of the first two. A third less to read
// for a link, which is most of what a four-dimensional operator reads.
template <typename Float>
__device__ __forceinline__ void load_link(
    Float u_r[NColor][NColor], Float u_i[NColor][NColor],
    const Float* __restrict__ d_gauge,
    int mu, int site, int rows)
{
    const int reals = 4 * 2 * NColor * rows;
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        #pragma unroll
        for (int c = 0; c < NColor; ++c) {
            const int comp = 2 * (c + NColor * (r + rows * mu));
            u_r[r][c] = d_gauge[aosoa_idx(comp, site, reals)];
            u_i[r][c] = d_gauge[aosoa_idx(comp + 1, site, reals)];
        }
    }
    if (rows == 2) {
        #pragma unroll
        for (int c = 0; c < NColor; ++c) {
            const int a = (c + 1) % NColor, b = (c + 2) % NColor;
            // conj(u0[a] u1[b] - u0[b] u1[a]), the fused products fixed (su3.cuh, mul_rn).
            u_r[2][c] = fma(u_r[0][a], u_r[1][b], -mul_rn(u_i[0][a], u_i[1][b]))
                      - fma(u_r[0][b], u_r[1][a], -mul_rn(u_i[0][b], u_i[1][a]));
            u_i[2][c] = fma(u_r[0][b], u_i[1][a], mul_rn(u_i[0][b], u_r[1][a]))
                      - fma(u_r[0][a], u_i[1][b], mul_rn(u_i[0][a], u_r[1][b]));
        }
    } else {
        #pragma unroll
        for (int c = 0; c < NColor; ++c) {
            const int comp = 2 * (c + NColor * (2 + rows * mu));
            u_r[2][c] = d_gauge[aosoa_idx(comp, site, reals)];
            u_i[2][c] = d_gauge[aosoa_idx(comp + 1, site, reals)];
        }
    }
}

// site_out += coef U (1 + gamma_mu) spinor if plus_gamma, U (1 - gamma_mu) spinor if not, or with
// U^dag (`adjoint`), in three steps as Bridge++'s set_sp2, U, set_sp4; a process that sends a
// face does the first, the one that receives the last. gamma_mu as in gamma.cuh.

// The two independent rows half_0, half_1 of (1 + gamma_mu) spinor if plus_gamma, of
// (1 - gamma_mu) spinor if not.
template <typename Float>
__device__ __forceinline__ void spin_project(
    Float half_re[2][NColor], Float half_im[2][NColor],
    const Float spinor[NSpin][NColor][NComplex],
    int mu, bool plus_gamma)
{
    // The rows below are those of (1 - sign gamma_mu); sign times a value is exact.
    const Float sign = plus_gamma ? static_cast<Float>(-1.0) : static_cast<Float>(1.0);
    #pragma unroll
    for (int c = 0; c < NColor; ++c) {
        switch (mu) {
        case 0:  // half_0 = spinor_0 + i sign spinor_3, half_1 = spinor_1 + i sign spinor_2
            half_re[0][c] = spinor[0][c][0] - sign * spinor[3][c][1];
            half_im[0][c] = spinor[0][c][1] + sign * spinor[3][c][0];
            half_re[1][c] = spinor[1][c][0] - sign * spinor[2][c][1];
            half_im[1][c] = spinor[1][c][1] + sign * spinor[2][c][0];
            break;
        case 1:  // half_0 = spinor_0 + sign spinor_3, half_1 = spinor_1 - sign spinor_2
            half_re[0][c] = spinor[0][c][0] + sign * spinor[3][c][0];
            half_im[0][c] = spinor[0][c][1] + sign * spinor[3][c][1];
            half_re[1][c] = spinor[1][c][0] - sign * spinor[2][c][0];
            half_im[1][c] = spinor[1][c][1] - sign * spinor[2][c][1];
            break;
        case 2:  // half_0 = spinor_0 + i sign spinor_2, half_1 = spinor_1 - i sign spinor_3
            half_re[0][c] = spinor[0][c][0] - sign * spinor[2][c][1];
            half_im[0][c] = spinor[0][c][1] + sign * spinor[2][c][0];
            half_re[1][c] = spinor[1][c][0] + sign * spinor[3][c][1];
            half_im[1][c] = spinor[1][c][1] - sign * spinor[3][c][0];
            break;
        default:  // gamma_4 diagonal, half = 2 spinor_0, 2 spinor_1 (plus_gamma) or 2 spinor_2, 2 spinor_3
            // A choice between registers: an index computed from plus_gamma would put spinor
            // in local memory.
            half_re[0][c] = static_cast<Float>(2.0) * (plus_gamma ? spinor[0][c][0] : spinor[2][c][0]);
            half_im[0][c] = static_cast<Float>(2.0) * (plus_gamma ? spinor[0][c][1] : spinor[2][c][1]);
            half_re[1][c] = static_cast<Float>(2.0) * (plus_gamma ? spinor[1][c][0] : spinor[3][c][0]);
            half_im[1][c] = static_cast<Float>(2.0) * (plus_gamma ? spinor[1][c][1] : spinor[3][c][1]);
        }
    }
}

// site_out += coef times the two rows of (1 + gamma_mu) spinor (plus_gamma) or (1 - gamma_mu)
// spinor that linked = U half_{half_row} (or U^dag) gives. Fused in a fixed order (su3.cuh, mul_rn).
template <typename Float>
__device__ __forceinline__ void spin_reconstruct_add(
    Float site_out[NSpin][NColor][NComplex],
    const Float t_r[NColor], const Float t_i[NColor],
    int mu, int half_row, bool plus_gamma, Float coef)
{
    // The rows below are those of (1 - sign gamma_mu); sign times a value is exact.
    const Float sign = plus_gamma ? static_cast<Float>(-1.0) : static_cast<Float>(1.0);
    if (mu == 3) {  // gamma_4 diagonal, the rows 0, 1 (plus_gamma) or 2, 3
        // Two branches with constant rows: a row computed from plus_gamma would put site_out
        // in local memory.
        #pragma unroll
        for (int c = 0; c < NColor; ++c) {
            if (plus_gamma) {
                site_out[half_row][c][0] = fma(coef, t_r[c], site_out[half_row][c][0]);
                site_out[half_row][c][1] = fma(coef, t_i[c], site_out[half_row][c][1]);
            } else {
                site_out[half_row + 2][c][0] = fma(coef, t_r[c], site_out[half_row + 2][c][0]);
                site_out[half_row + 2][c][1] = fma(coef, t_i[c], site_out[half_row + 2][c][1]);
            }
        }
        return;
    }
    #pragma unroll
    for (int c = 0; c < NColor; ++c) {
        site_out[half_row][c][0] = fma(coef, t_r[c], site_out[half_row][c][0]);
        site_out[half_row][c][1] = fma(coef, t_i[c], site_out[half_row][c][1]);
        switch (2 * mu + half_row) {
        case 0:  // mu = 0, row 3 = -i sign linked_0
            site_out[3][c][0] = fma(coef, sign * t_i[c], site_out[3][c][0]);
            site_out[3][c][1] = fma(coef, -sign * t_r[c], site_out[3][c][1]);
            break;
        case 1:  // mu = 0, row 2 = -i sign linked_1
            site_out[2][c][0] = fma(coef, sign * t_i[c], site_out[2][c][0]);
            site_out[2][c][1] = fma(coef, -sign * t_r[c], site_out[2][c][1]);
            break;
        case 2:  // mu = 1, row 3 = sign linked_0
            site_out[3][c][0] = fma(coef, sign * t_r[c], site_out[3][c][0]);
            site_out[3][c][1] = fma(coef, sign * t_i[c], site_out[3][c][1]);
            break;
        case 3:  // mu = 1, row 2 = -sign linked_1
            site_out[2][c][0] = fma(coef, -sign * t_r[c], site_out[2][c][0]);
            site_out[2][c][1] = fma(coef, -sign * t_i[c], site_out[2][c][1]);
            break;
        case 4:  // mu = 2, row 2 = -i sign linked_0
            site_out[2][c][0] = fma(coef, sign * t_i[c], site_out[2][c][0]);
            site_out[2][c][1] = fma(coef, -sign * t_r[c], site_out[2][c][1]);
            break;
        default:  // mu = 2, row 3 = i sign linked_1
            site_out[3][c][0] = fma(coef, -sign * t_i[c], site_out[3][c][0]);
            site_out[3][c][1] = fma(coef, sign * t_r[c], site_out[3][c][1]);
        }
    }
}

template <typename Float>
__device__ __forceinline__ void hop_neighbor(
    Float site_out[NSpin][NColor][NComplex],
    const Float spinor[NSpin][NColor][NComplex],
    const Float u_r[NColor][NColor], const Float u_i[NColor][NColor],
    bool adjoint, int mu, bool plus_gamma, Float coef)
{
    Float half_re[2][NColor], half_im[2][NColor];
    spin_project<Float>(half_re, half_im, spinor, mu, plus_gamma);
    #pragma unroll
    for (int half_row = 0; half_row < 2; ++half_row) {
        Float t_r[NColor], t_i[NColor];
        if (adjoint) {
            su3_dagger_mult_vec(t_r, t_i, u_r, u_i, half_re[half_row], half_im[half_row]);
        } else {
            su3_mult_vec(t_r, t_i, u_r, u_i, half_re[half_row], half_im[half_row]);
        }
        spin_reconstruct_add<Float>(site_out, t_r, t_i, mu, half_row, plus_gamma, coef);
    }
}

// -------------------------------------------------------------------------
template <typename Float>
struct CommInfo {
    const Float* recv[8];
    Float bc[8];
    int do_comm[NDim];
    // The sites of the boundary, in the numbering of the output; their number.
    const int* boundary;
    int boundary_sites;
};

// The sites a launch computes.
enum Sites { AllSites = 0, BulkSites = 1, BoundarySites = 2 };

// The number of site xc on the face orthogonal to mu; with half_lattice the fastest axis of the
// face is halved.
__host__ __device__ __forceinline__ int index_in_face(const int xc[NDim], int mu, const int dims[NDim], bool half_lattice)
{
    int face_axes[3], n = 0;
    #pragma unroll
    for (int nu = 0; nu < 4; ++nu) if (nu != mu) face_axes[n++] = nu;
    const int a0 = face_axes[0], a1 = face_axes[1], a2 = face_axes[2];
    const int c0 = half_lattice ? xc[a0] / 2 : xc[a0];
    const int d0 = half_lattice ? dims[a0] / 2 : dims[a0];
    return c0 + d0 * (xc[a1] + dims[a1] * xc[a2]);
}

// The number of sites on the face orthogonal to mu.
__host__ __device__ __forceinline__ int sites_in_face(int mu, const int dims[NDim], bool half_lattice)
{
    const int all = dims[0] * dims[1] * dims[2] * dims[3] / dims[mu];
    return half_lattice ? all / 2 : all;
}

// Where (color, ri) of row half_row of the half spinor (vector, s_slice) at face_site is in a
// face buffer of face_sites sites.
__host__ __device__ __forceinline__ size_t face_buffer_index(
    int vector, int s_slice, int Ls, int half_row, int color, int ri, int face_site, int face_sites)
{
    const int float_in_half_spinor = half_row * NColorVector + NComplex * color + ri;
    return (static_cast<size_t>(vector * Ls + s_slice) * NSpinorHalf + float_in_half_spinor) * face_sites
        + face_site;
}

// Whether a neighbor term of the site xc comes across a face cut between processes (info.cut).
template <typename Float>
__device__ __forceinline__ bool on_boundary(const CommInfo<Float>& info, const int xc[NDim], const int dims[NDim])
{
    bool on = false;
    #pragma unroll
    for (int mu = 0; mu < NDim; ++mu) {
        on |= info.do_comm[mu] && (xc[mu] == 0 || xc[mu] + 1 == dims[mu]);
    }
    return on;
}

// The local lattice of a hop: its extents, the boundary condition of each direction (the
// factor of a neighbor term across the edge), Ls, and on fields of SiteIndex::EvenOdd the sites
// the output is on (EvenSites or OddSites; the input is then on the others).
template <typename Float>
struct HopLattice {
    int dims[NDim];
    Float bc[NDim];
    int Ls;
    int out_even_odd;
};

// The coefficients of a hop: site_out += -kappa sum over the neighbor terms of
// U (1 -+ gamma_mu) (b5 - c5 Y) psi, Y with `mass` across the walls; `dagger` gives H^dag.
template <typename Float>
struct HopCoefficients {
    bool dagger;
    Float kappa;
    Float mass, b5, c5;
};

// The HopLattice of the geometry a launcher is given.
template <typename Float>
inline HopLattice<Float> hop_lattice(const BridgeCudaGeometry* geom, int out_even_odd = EvenSites)
{
    HopLattice<Float> lattice{};
    for (int mu = 0; mu < NDim; ++mu) {
        lattice.dims[mu] = geom->dims[mu];
        lattice.bc[mu] = static_cast<Float>(geom->bc[mu]);
    }
    lattice.Ls = geom->Ls;
    lattice.out_even_odd = out_even_odd;
    return lattice;
}

// site_out += H spinor at the site of coordinates xc and fifth coordinate `s_slice`, with
// spinor = (b - c Y) psi of d_in; `dagger` gives H^dag. With SiteIndex::EvenOdd, d_in holds the sites
// of the other kind (even or odd) than xc. For a four-dimensional field: Ls = 1, b = 1, c = 0. The links
// are kept as load_link says.
//
// With `Comm` (distributed memory system), the neighbor terms across a cut direction come from the buffers of
// `info` (the spinor `vector`, `s_slice` of the site), and every neighbor term is taken one after the other, in the order of one
// process: forward then backward, mu = 0 to 3, the same sums into site_out.
template <typename Float, bool Comm = false, SiteIndex Index = SiteIndex::Lexical>
__device__ __forceinline__ void hops(
    Float site_out[NSpin][NColor][NComplex],
    const Float* __restrict__ d_in,
    const Float* __restrict__ d_gauge, int link_rows,
    const int xc[NDim], int s_slice,
    HopLattice<Float> lattice, HopCoefficients<Float> coefficients,
    int neighbors = 0xFF,
    const CommInfo<Float>* info = nullptr, int vector = 0)
{
    // Copies in registers: a pointer into lattice would put it in local memory.
    const int dims[NDim] = {lattice.dims[0], lattice.dims[1], lattice.dims[2], lattice.dims[3]};
    const Float bc[NDim] = {lattice.bc[0], lattice.bc[1], lattice.bc[2], lattice.bc[3]};
    const int Ls = lattice.Ls;
    constexpr bool half_lattice = (Index == SiteIndex::EvenOdd);
    // H: the forward neighbor term with (1 - gamma_mu), the backward one with (1 + gamma_mu);
    // H^dag the other way round. So a forward term has plus_gamma = dagger, a backward !dagger.
    const bool dagger = coefficients.dagger;
    const Float kappa = coefficients.kappa;
    const Float mass = coefficients.mass, b5 = coefficients.b5, c5 = coefficients.c5;
    const int site = coords_to_site(xc, dims);
    if constexpr (Comm) {
        #pragma unroll
        for (int mu = 0; mu < NDim; ++mu) {
            int xc_forward[NDim] = {xc[0], xc[1], xc[2], xc[3]};
            int xc_backward[NDim] = {xc[0], xc[1], xc[2], xc[3]};
            const bool at_forward_edge = (xc[mu] + 1 == dims[mu]);
            const bool at_backward_edge = (xc[mu] == 0);
            const bool forward_remote = info->do_comm[mu] && at_forward_edge;
            const bool backward_remote = info->do_comm[mu] && at_backward_edge;
            xc_forward[mu] = at_forward_edge ? 0 : xc[mu] + 1;
            xc_backward[mu] = at_backward_edge ? dims[mu] - 1 : xc[mu] - 1;
            const int site_backward = coords_to_site(xc_backward, dims);
            const int field_site_forward = coords_to_field_site(xc_forward, dims, half_lattice);
            const int field_site_backward = coords_to_field_site(xc_backward, dims, half_lattice);
            if (neighbors & (1 << mu)) {
                Float u_r[NColor][NColor], u_i[NColor][NColor];
                load_link<Float>(u_r, u_i, d_gauge, mu, site, link_rows);
                if (forward_remote) {
                    const int face_site = index_in_face(xc, mu, dims, half_lattice);
                    const int face_sites = sites_in_face(mu, dims, half_lattice);
                    const Float* buf = info->recv[mu];
                    const Float coef = -kappa * info->bc[mu];
                    #pragma unroll
                    for (int half_row = 0; half_row < 2; ++half_row) {
                        Float half_re[NColor], half_im[NColor], t_r[NColor], t_i[NColor];
                        #pragma unroll
                        for (int c = 0; c < NColor; ++c) {
                            half_re[c] = buf[face_buffer_index(vector, s_slice, Ls, half_row, c, 0, face_site, face_sites)];
                            half_im[c] = buf[face_buffer_index(vector, s_slice, Ls, half_row, c, 1, face_site, face_sites)];
                        }
                        su3_mult_vec(t_r, t_i, u_r, u_i, half_re, half_im);
                        spin_reconstruct_add<Float>(site_out, t_r, t_i, mu, half_row, dagger, coef);
                    }
                } else {
                    Float spinor[NSpin][NColor][NComplex];
                    a_plus_y_Y<Float>(spinor, d_in, s_slice, Ls, field_site_forward, mass, b5, -c5, false);
                    const Float bc_forward = at_forward_edge ? bc[mu] : static_cast<Float>(1.0);
                    hop_neighbor<Float>(site_out, spinor, u_r, u_i, false, mu, dagger, -kappa * bc_forward);
                }
            }
            if (neighbors & (1 << (NDim + mu))) {
                if (backward_remote) {
                    const int face_site = index_in_face(xc, mu, dims, half_lattice);
                    const int face_sites = sites_in_face(mu, dims, half_lattice);
                    const Float* buf = info->recv[NDim + mu];
                    const Float coef = -kappa * info->bc[NDim + mu];
                    #pragma unroll
                    for (int half_row = 0; half_row < 2; ++half_row) {
                        Float t_r[NColor], t_i[NColor];
                        #pragma unroll
                        for (int c = 0; c < NColor; ++c) {
                            t_r[c] = buf[face_buffer_index(vector, s_slice, Ls, half_row, c, 0, face_site, face_sites)];
                            t_i[c] = buf[face_buffer_index(vector, s_slice, Ls, half_row, c, 1, face_site, face_sites)];
                        }
                        spin_reconstruct_add<Float>(site_out, t_r, t_i, mu, half_row, !dagger, coef);
                    }
                } else {
                    Float spinor[NSpin][NColor][NComplex];
                    a_plus_y_Y<Float>(spinor, d_in, s_slice, Ls, field_site_backward, mass, b5, -c5, false);
                    Float u_r[NColor][NColor], u_i[NColor][NColor];
                    load_link<Float>(u_r, u_i, d_gauge, mu, site_backward, link_rows);
                    const Float bc_backward = at_backward_edge ? bc[mu] : static_cast<Float>(1.0);
                    hop_neighbor<Float>(site_out, spinor, u_r, u_i, true, mu, !dagger, -kappa * bc_backward);
                }
            }
        }
    } else {
        #pragma unroll
        for (int mu = 0; mu < NDim; ++mu) {
            int xc_forward[NDim] = {xc[0], xc[1], xc[2], xc[3]};
            int xc_backward[NDim] = {xc[0], xc[1], xc[2], xc[3]};
            const bool at_forward_edge = (xc[mu] + 1 == dims[mu]);
            const bool at_backward_edge = (xc[mu] == 0);
            xc_forward[mu] = at_forward_edge ? 0 : xc[mu] + 1;
            xc_backward[mu] = at_backward_edge ? dims[mu] - 1 : xc[mu] - 1;
            const int site_backward = coords_to_site(xc_backward, dims);
            // Where the neighbors are in d_in.
            const int field_site_forward = coords_to_field_site(xc_forward, dims, half_lattice);
            const int field_site_backward = coords_to_field_site(xc_backward, dims, half_lattice);
            const Float bc_forward = at_forward_edge ? bc[mu] : static_cast<Float>(1.0);
            const Float bc_backward = at_backward_edge ? bc[mu] : static_cast<Float>(1.0);

            if constexpr (sizeof(Float) == 8) {
                // In double precision the two neighbor terms one after the other: the spinor and the link of
                // one neighbor term live at a time, not those of both (what lets hop_gemm_kernel<double> keep
                // to 168 registers, three blocks an SM). The sums into site_out are in the same order.
                if (neighbors & (1 << mu)) {
                    Float spinor[NSpin][NColor][NComplex];
                    a_plus_y_Y<Float>(spinor, d_in, s_slice, Ls, field_site_forward, mass, b5, -c5, false);
                    Float u_r[NColor][NColor], u_i[NColor][NColor];
                    load_link<Float>(u_r, u_i, d_gauge, mu, site, link_rows);
                    hop_neighbor<Float>(site_out, spinor, u_r, u_i, false, mu, dagger, -kappa * bc_forward);
                }
                if (neighbors & (1 << (NDim + mu))) {
                    Float spinor[NSpin][NColor][NComplex];
                    a_plus_y_Y<Float>(spinor, d_in, s_slice, Ls, field_site_backward, mass, b5, -c5, false);
                    Float u_r[NColor][NColor], u_i[NColor][NColor];
                    load_link<Float>(u_r, u_i, d_gauge, mu, site_backward, link_rows);
                    hop_neighbor<Float>(site_out, spinor, u_r, u_i, true, mu, !dagger, -kappa * bc_backward);
                }
            } else {
                Float spinor_forward[NSpin][NColor][NComplex], spinor_backward[NSpin][NColor][NComplex];
                a_plus_y_Y<Float>(spinor_forward, d_in, s_slice, Ls, field_site_forward, mass, b5, -c5, false);
                a_plus_y_Y<Float>(spinor_backward, d_in, s_slice, Ls, field_site_backward, mass, b5, -c5, false);
                Float u_forward_r[NColor][NColor], u_forward_i[NColor][NColor], u_backward_r[NColor][NColor], u_backward_i[NColor][NColor];
                load_link<Float>(u_forward_r, u_forward_i, d_gauge, mu, site, link_rows);
                load_link<Float>(u_backward_r, u_backward_i, d_gauge, mu, site_backward, link_rows);
                // `neighbors`: bit mu for the forward hop in direction mu, bit NDim + mu for the backward one.
                if (neighbors & (1 << mu)) hop_neighbor<Float>(site_out, spinor_forward, u_forward_r, u_forward_i, false, mu, dagger, -kappa * bc_forward);
                if (neighbors & (1 << (NDim + mu))) hop_neighbor<Float>(site_out, spinor_backward, u_backward_r, u_backward_i, true, mu, !dagger, -kappa * bc_backward);
            }
        }
    }
}

// -------------------------------------------------------------------------
// The clover term T = 1 - kappa c_SW sigma F (clover.cuh): it commutes with gamma_5 and is kept
// as RutticeQCD keeps it, 72 reals per site, the block on gamma_5 = +1 and then the one on
// gamma_5 = -1, each a packed Hermitian 6 x 6 matrix (index color + 3 spin): the six real
// diagonal entries, then the upper triangle row by row as (re, im). In the Dirac representation
// gamma_5 = [[0, 1], [1, 0]], with eigenvectors (e_a +- e_(a+2)) / sqrt(2). Here because the
// hops of the clover operator start from it (hop_kernel with Clover).
// -------------------------------------------------------------------------
// y = M x for the packed Hermitian 6 x 6 matrix `which` (0 or 1) of `site`.
template <typename Float>
__device__ __forceinline__ void hermitian6_mul(
    Float y[NCloverBlockRows][NComplex],
    const Float* __restrict__ d_clover,
    int which, int site,
    const Float x[NCloverBlockRows][NComplex])
{
    const int base = (NClover / 2) * which;
    #pragma unroll
    for (int r = 0; r < NCloverBlockRows; ++r) {
        const Float d = d_clover[aosoa_idx(base + r, site, NClover)];
        y[r][0] = mul_rn(d, x[r][0]);
        y[r][1] = mul_rn(d, x[r][1]);
    }
    int k = NCloverBlockRows;
    #pragma unroll
    for (int r = 0; r < NCloverBlockRows; ++r) {
        #pragma unroll
        for (int c = r + 1; c < NCloverBlockRows; ++c) {
            const Float zr = d_clover[aosoa_idx(base + k, site, NClover)];
            const Float zi = d_clover[aosoa_idx(base + k + 1, site, NClover)];
            // y_r += z x_c,  y_c += conj(z) x_r, fused in a fixed order (su3.cuh, mul_rn)
            c_macc(y[r][0], y[r][1], zr, zi, x[c][0], x[c][1]);
            c_conj_macc(y[c][0], y[c][1], zr, zi, x[r][0], x[r][1]);
            k += NComplex;
        }
    }
}

// out = T psi: psi at `at` of d_in, T that of the site `site` of the lattice.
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
    for (int s = 0; s < NSpinHalf; ++s) {
        #pragma unroll
        for (int c = 0; c < NColor; ++c) {
            #pragma unroll
            for (int ri = 0; ri < NComplex; ++ri) {
                const Float upper = d_in[aosoa_spinor_idx(c, s, ri, at)];
                const Float lower = d_in[aosoa_spinor_idx(c, s + NSpinHalf, ri, at)];
                plus[c + NColor * s][ri]  = upper + lower;
                minus[c + NColor * s][ri] = upper - lower;
            }
        }
    }
    Float p[NCloverBlockRows][NComplex], m[NCloverBlockRows][NComplex];
    hermitian6_mul<Float>(p, d_clover, 0, site, plus);
    hermitian6_mul<Float>(m, d_clover, 1, site, minus);
    // Back to spin components; the two 1/sqrt(2) make 1/2.
    #pragma unroll
    for (int s = 0; s < NSpinHalf; ++s) {
        #pragma unroll
        for (int c = 0; c < NColor; ++c) {
            #pragma unroll
            for (int ri = 0; ri < NComplex; ++ri) {
                const int k = c + NColor * s;
                out[s][c][ri]     = static_cast<Float>(0.5) * (p[k][ri] + m[k][ri]);
                out[s + NSpinHalf][c][ri] = static_cast<Float>(0.5) * (p[k][ri] - m[k][ri]);
            }
        }
    }
}

// The blocks of the Schwarz smoother (multigrid/sap.cuh): with extent[0] > 0 the hops keep only
// the neighbor terms inside a block of extent[mu] sites in direction mu, and the output is zero outside the
// blocks of color `color`. The color of a block is whether the sum of its block coordinates is even or odd on the
// whole lattice; `shift` that of the block coordinates of the process's origin.
struct SAPBlockCut {
    int extent[NDim];
    int color;
    int shift;
};

// The extent of a multigrid aggregate in each direction (hop_faces_kernel).
struct AggregateBlock {
    int extent[NDim];
};

// -------------------------------------------------------------------------
// out = H (b - c Y) in, or H^dag (`dagger`): on the whole lattice (`Index` Lexical), or
// (EvenOdd) out on the even or the odd sites (lattice.out_even_odd) and in on the others.
// With d_from not null, out = d_from - that (a field on the sites of out; it may be out).
// The spinors of a site: every s of every vector.
// `MultiRHS`: whether the fields may hold more than one vector. These kernels have no register to
// spare, and where the vector of a thread begins costs a launch with one vector a sixth of
// its time: it is launched without.
// -------------------------------------------------------------------------
// For multiGPU enviroment (`ComputedSites`, see CommInfo): the bulk, the sites of the output none of whose
// neighbor terms comes from another process (the others are left as they are), or the boundary, the
// sites info.boundary lists.
// `Clover` (Ls = 1): out = T d_from + H in, T the blocks d_clover of the site: the sum starts
// from T d_from and the neighbor terms are added to it, in every part the same order, so the clover
// operator D = T + H is one pass on any number of processes.
// `FourD`: a four-dimensional operator, Ls = 1, b = 1, c = 0 known when compiling, so the
// fifth dimension leaves no trace in the code (with them only at run time the Wilson operator
// took half as long again).
// `SAPBlock` (with `cut`, SAPBlockCut): the operator restricted to the blocks of one color, the block
// operator of the Schwarz smoother. A template parameter, so that the other instances keep all
// eight neighbor terms as a constant: with the neighbor terms known only at run time the Wilson operator in single
// precision took 40% longer.
template <typename Float, bool MultiRHS, int ComputedSites = AllSites, bool Clover = false, bool FourD = false,
          bool SAPBlock = false, SiteIndex Index = SiteIndex::Lexical>
__global__ void hop_kernel(
    Float* d_out,
    const Float* __restrict__ d_in,
    const Float* __restrict__ d_gauge, int link_rows,
    const Float* d_from,
    HopLattice<Float> lattice, HopCoefficients<Float> coefficients, int vectors,
    CommInfo<Float> info,
    const Float* __restrict__ d_clover,
    SAPBlockCut sap_blocks)
{
    if constexpr (FourD) {
        lattice.Ls = 1;
        coefficients.mass = 0;
        coefficients.b5 = 1;
        coefficients.c5 = 0;
    }
    const int Ls = lattice.Ls;
    // A copy in registers: a pointer into lattice would put it in local memory.
    const int dims[NDim] = {lattice.dims[0], lattice.dims[1], lattice.dims[2], lattice.dims[3]};
    constexpr bool half_lattice = (Index == SiteIndex::EvenOdd);
    const int sites = (half_lattice ? dims[0] / 2 : dims[0]) * dims[1] * dims[2] * dims[3];
    const int thread = blockIdx.x * blockDim.x + threadIdx.x;
    const int site_spinor = blockIdx.y * blockDim.y + threadIdx.y;
    if (thread >= (ComputedSites == BoundarySites ? info.boundary_sites : sites) || site_spinor >= Ls * vectors) return;
    const int site = (ComputedSites == BoundarySites) ? info.boundary[thread] : thread;
    const int s_slice = MultiRHS ? site_spinor % Ls : site_spinor;
    const size_t floats_before_vector = MultiRHS ? (site_spinor / Ls) * floats_per_vector(sites, Ls) : 0;
    d_out += floats_before_vector;
    d_in += floats_before_vector;
    if (d_from != nullptr) d_from += floats_before_vector;

    int xc[NDim];
    if constexpr (half_lattice) {
        half_site_to_coords(site, lattice.out_even_odd, xc, dims);
    } else {
        site_to_coords(site, xc, dims);
    }
    if (ComputedSites == BulkSites && on_boundary(info, xc, dims)) return;

    int neighbors = 0xFF;
    if constexpr (SAPBlock) {
        int color = sap_blocks.shift;
        #pragma unroll
        for (int mu = 0; mu < NDim; ++mu) {
            const int e = sap_blocks.extent[mu], within = xc[mu] % e;
            color += xc[mu] / e;
            if (within == e - 1) neighbors &= ~(1 << mu);
            if (within == 0) neighbors &= ~(1 << (NDim + mu));
        }
        if ((color & 1) != sap_blocks.color) {
            #pragma unroll
            for (int s = 0; s < NSpin; ++s)
                #pragma unroll
                for (int c = 0; c < NColor; ++c)
                    #pragma unroll
                    for (int ri = 0; ri < NComplex; ++ri)
                        d_out[aosoa_5d_spinor_idx(c, s, ri, s_slice, Ls, site)] = 0;
            return;
        }
    }

    Float site_out[NSpin][NColor][NComplex] = {0};
    if constexpr (Clover) {
        const int full = half_lattice ? coords_to_site(xc, dims) : site;
        clover_site<Float>(site_out, d_from, d_clover, site, full);
    }
    if constexpr (ComputedSites == BoundarySites) {
        hops<Float, true, Index>(site_out, d_in, d_gauge, link_rows, xc, s_slice, lattice, coefficients, neighbors,
                                 &info, MultiRHS ? site_spinor / Ls : 0);
    } else {
        hops<Float, false, Index>(site_out, d_in, d_gauge, link_rows, xc, s_slice, lattice, coefficients, neighbors);
    }
    // d_from may be d_out: all of it is read before anything is written, so the loads need not
    // wait for the stores one by one.
    if constexpr (!Clover) {
        if (d_from != nullptr) {
            #pragma unroll
            for (int s = 0; s < NSpin; ++s)
                #pragma unroll
                for (int c = 0; c < NColor; ++c)
                    #pragma unroll
                    for (int ri = 0; ri < NComplex; ++ri)
                        site_out[s][c][ri] = d_from[aosoa_5d_spinor_idx(c, s, ri, s_slice, Ls, site)] - site_out[s][c][ri];
        }
    }
    #pragma unroll
    for (int s = 0; s < NSpin; ++s) {
        #pragma unroll
        for (int c = 0; c < NColor; ++c) {
            #pragma unroll
            for (int ri = 0; ri < NComplex; ++ri) {
                d_out[aosoa_5d_spinor_idx(c, s, ri, s_slice, Ls, site)] = site_out[s][c][ri];
            }
        }
    }
}

// -------------------------------------------------------------------------
// The buffer of face `face` (see CommInfo) out of the field d_in on the whole lattice (in_sites
// < 0) or on the even or the odd sites (in_sites): for every site of the face and every spinor of it, the
// half spinor the neighbor on the other side takes for its neighbor term, w = (b - c Y) psi of d_in at
// the site: (1 - sign gamma_mu) w for a face backward (the neighbor's forward neighbor term), and
// U_mu^dag (1 + sign gamma_mu) w for a face forward (its backward neighbor term, on the link of this
// site). The same arithmetic as hops, so the neighbor sums what one process would.
// -------------------------------------------------------------------------
template <typename Float>
__global__ void hop_pack_kernel(
    Float* __restrict__ d_send,
    const Float* __restrict__ d_in,
    const Float* __restrict__ d_gauge, int link_rows,
    int nx, int ny, int nz, int nt,
    int Ls, int vectors,
    int in_sites, int face,
    Float sign,
    Float mass, Float b5, Float c5)
{
    const bool half_lattice = (in_sites != WholeLattice);
    const int dims[NDim] = {nx, ny, nz, nt};
    const int mu = face % 4;
    const bool forward = (face < 4);
    const int face_sites = sites_in_face(mu, dims, half_lattice);
    const int face_site = blockIdx.x * blockDim.x + threadIdx.x;
    const int site_spinor = blockIdx.y * blockDim.y + threadIdx.y;
    if (face_site >= face_sites || site_spinor >= Ls * vectors) return;
    const int s_slice = site_spinor % Ls, vector = site_spinor / Ls;
    const int field_sites = (half_lattice ? nx / 2 : nx) * ny * nz * nt;
    d_in += vector * floats_per_vector(field_sites, Ls);

    // The coordinates of face_site: the inverse of index_in_face, x_mu on the face.
    int face_axes[3], n = 0;
    #pragma unroll
    for (int nu = 0; nu < 4; ++nu) if (nu != mu) face_axes[n++] = nu;
    const int a0 = face_axes[0], a1 = face_axes[1], a2 = face_axes[2];
    int xc[NDim];
    xc[mu] = forward ? dims[mu] - 1 : 0;
    const int d0 = half_lattice ? dims[a0] / 2 : dims[a0];
    xc[a0] = face_site % d0;
    xc[a1] = (face_site / d0) % dims[a1];
    xc[a2] = (face_site / d0) / dims[a1];
    if (half_lattice) xc[a0] = 2 * xc[a0] + ((in_sites + xc[mu] + xc[a1] + xc[a2]) & 1);
    const int site = coords_to_site(xc, dims);
    const int in = coords_to_field_site(xc, dims, half_lattice);

    Float spinor[NSpin][NColor][NComplex];
    a_plus_y_Y<Float>(spinor, d_in, s_slice, Ls, in, mass, b5, -c5, false);
    Float half_re[2][NColor], half_im[2][NColor];
    // A face backward carries (1 - sign gamma_mu) w, a face forward (1 + sign gamma_mu) w.
    const bool plus_gamma = forward ? sign > static_cast<Float>(0.0) : sign < static_cast<Float>(0.0);
    spin_project<Float>(half_re, half_im, spinor, mu, plus_gamma);
    Float u_r[NColor][NColor], u_i[NColor][NColor];
    if (forward) load_link<Float>(u_r, u_i, d_gauge, mu, site, link_rows);
    #pragma unroll
    for (int half_row = 0; half_row < 2; ++half_row) {
        Float t_r[NColor], t_i[NColor];
        if (forward) {
            su3_dagger_mult_vec(t_r, t_i, u_r, u_i, half_re[half_row], half_im[half_row]);
        } else {
            #pragma unroll
            for (int c = 0; c < NColor; ++c) { t_r[c] = half_re[half_row][c]; t_i[c] = half_im[half_row][c]; }
        }
        #pragma unroll
        for (int c = 0; c < NColor; ++c) {
            d_send[face_buffer_index(vector, s_slice, Ls, half_row, c, 0, face_site, face_sites)] = t_r[c];
            d_send[face_buffer_index(vector, s_slice, Ls, half_row, c, 1, face_site, face_sites)] = t_i[c];
        }
    }
}

// -------------------------------------------------------------------------
// The faces of the aggregates of a multigrid (blocks of `block` sites): the face of neighbor term `neighbor`
// of the hops (mu = neighbor % NDim; forward for neighbor < NDim, backward otherwise) is the set of sites whose
// neighbor term comes from another aggregate, x_mu % block_mu = block_mu - 1 forward and 0 backward. Its
// sites form a lattice with extent dims_mu / block_mu in direction mu, x_mu / block_mu the
// coordinate there, numbered x fastest like the lattice: a field on it holds a neighbor term of the hops
// only where the neighbor term is not zero (hop_faces_kernel, fold_restrict_kernel).
// -------------------------------------------------------------------------
__host__ __device__ __forceinline__ bool on_aggregate_face(const int xc[NDim], int neighbor, const int block[NDim])
{
    const int mu = neighbor % NDim, within = xc[mu] % block[mu];
    return (neighbor < NDim) ? (within == block[mu] - 1) : (within == 0);
}

__host__ __device__ __forceinline__ int sites_in_aggregate_face(int neighbor, const int dims[NDim], const int block[NDim])
{
    return dims[0] * dims[1] * dims[2] * dims[3] / block[neighbor % NDim];
}

__host__ __device__ __forceinline__ int index_in_aggregate_face(const int xc[NDim], int neighbor, const int dims[NDim], const int block[NDim])
{
    const int mu = neighbor % NDim;
    int face_xc[NDim] = {xc[0], xc[1], xc[2], xc[3]};
    int face_dims[NDim] = {dims[0], dims[1], dims[2], dims[3]};
    face_xc[mu] /= block[mu];
    face_dims[mu] /= block[mu];
    return coords_to_site(face_xc, face_dims);
}

// -------------------------------------------------------------------------
// H (b - c Y) in on the whole lattice, neighbor term by neighbor term, sorted by whether the neighbor term comes from another
// aggregate (blocks of `block` sites): inside += the neighbor terms that do not, one after the other in
// the order of the neighbor terms (forward mu = 0 to 3, then backward), and each neighbor term that does into its
// face (index_in_aggregate_face; d_faces holds the faces of the 8 neighbor terms one after the other).
// For the coarse operator: in one pass, where one launch a neighbor term read and
// wrote `inside` 8 times and wrote 8 fields that were zero on 3/4 of the sites (block 4).
// The spinors of a site as in hop_kernel. `sum` is added with add_rn so that it rounds as the
// sums one launch a neighbor term made through memory did. The block is FacesSites x FacesSiteSpinors
// (launch with faces_block). `sum` lives in shared memory, 24 reals a thread at a stride of the
// block (no bank conflicts), since it lasts across the neighbor terms, and each neighbor term calls hops with its
// mask known at compile time (the switch). In registers, in single precision, the sum spilled
// 448 bytes a thread at 128 registers, and one block of 256 an SM was latency bound (57 ms for
// two vectors on 24^3x48); with the neighbor term known only at run time hops spilled 384 bytes.
// With `Comm` (several processes), a neighbor term across a cut comes from the buffers of `info`; a
// block never spans two processes, so such a neighbor term always crosses.
// -------------------------------------------------------------------------
// The block of threads of hop_faces_kernel: a warp of sites and 4 spinors of each, 128 threads; in
// single precision four blocks an SM, 128 registers a thread, no spill.
constexpr int FacesSites = WarpSize, FacesSiteSpinors = 4, FacesThreads = FacesSites * FacesSiteSpinors;

__device__ __forceinline__ float add_rn(float a, float b) { return __fadd_rn(a, b); }
__device__ __forceinline__ double add_rn(double a, double b) { return __dadd_rn(a, b); }

template <typename Float, bool Comm = false>
__global__ void __launch_bounds__(FacesThreads, sizeof(Float) == 4 ? 4 : 2) hop_faces_kernel(
    Float* __restrict__ d_faces,
    Float* __restrict__ d_inside,
    const Float* __restrict__ d_in,
    const Float* __restrict__ d_gauge, int link_rows,
    HopLattice<Float> lattice, HopCoefficients<Float> coefficients, int vectors,
    AggregateBlock aggregate,
    CommInfo<Float> info = {})
{
    // Copies in registers: a pointer into the parameters would put them in local memory.
    const int dims[NDim] = {lattice.dims[0], lattice.dims[1], lattice.dims[2], lattice.dims[3]};
    const int block[NDim] = {aggregate.extent[0], aggregate.extent[1], aggregate.extent[2], aggregate.extent[3]};
    const int Ls = lattice.Ls;
    const int sites = dims[0] * dims[1] * dims[2] * dims[3];
    const int site  = blockIdx.x * blockDim.x + threadIdx.x;
    const int site_spinor = blockIdx.y * blockDim.y + threadIdx.y;
    if (site >= sites || site_spinor >= Ls * vectors) return;
    const int s_slice = site_spinor % Ls, vector = site_spinor / Ls;
    // H, not H^dag, as a constant: the compiler then drops the branches of the dagger in hops.
    coefficients.dagger = false;
    const size_t floats_before_vector = vector * floats_per_vector(sites, Ls);

    int xc[NDim];
    site_to_coords(site, xc, dims);
    __shared__ Float sum_shared[NSpin * NColor * NComplex * FacesThreads];
    const int tid = threadIdx.y * FacesSites + threadIdx.x, stride = FacesThreads;
    // Real r of this thread's sum.
    auto sum = [&](int s, int c, int ri) -> Float& {
        return sum_shared[((s * NColor + c) * NComplex + ri) * stride + tid];
    };
    #pragma unroll
    for (int s = 0; s < NSpin; ++s) {
        #pragma unroll
        for (int c = 0; c < NColor; ++c) {
            #pragma unroll
            for (int ri = 0; ri < NComplex; ++ri) {
                sum(s, c, ri) = d_inside[floats_before_vector + aosoa_5d_spinor_idx(c, s, ri, s_slice, Ls, site)];
            }
        }
    }
    size_t face_first = 0;
    #pragma unroll 1
    for (int neighbor = 0; neighbor < 2 * NDim; ++neighbor) {
        const int face_sites = sites_in_aggregate_face(neighbor, dims, block);
        Float site_out[NSpin][NColor][NComplex] = {0};
        // hops of one neighbor term known at compile time: with the neighbor term known only at run time it keeps
        // the code of all eight and spills.
        auto neighbor_of = [&](auto known) {
            hops<Float, Comm>(site_out, d_in + floats_before_vector, d_gauge, link_rows, xc, s_slice, lattice, coefficients,
                              1 << decltype(known)::value, &info, vector);
        };
        switch (neighbor) {
            case 0: neighbor_of(std::integral_constant<int, 0>{}); break;
            case 1: neighbor_of(std::integral_constant<int, 1>{}); break;
            case 2: neighbor_of(std::integral_constant<int, 2>{}); break;
            case 3: neighbor_of(std::integral_constant<int, 3>{}); break;
            case 4: neighbor_of(std::integral_constant<int, 4>{}); break;
            case 5: neighbor_of(std::integral_constant<int, 5>{}); break;
            case 6: neighbor_of(std::integral_constant<int, 6>{}); break;
            default: neighbor_of(std::integral_constant<int, 7>{}); break;
        }
        if (on_aggregate_face(xc, neighbor, block)) {
            Float* face = d_faces + face_first + vector * floats_per_vector(face_sites, Ls);
            const int face_site = index_in_aggregate_face(xc, neighbor, dims, block);
            #pragma unroll
            for (int s = 0; s < NSpin; ++s) {
                #pragma unroll
                for (int c = 0; c < NColor; ++c) {
                    #pragma unroll
                    for (int ri = 0; ri < NComplex; ++ri) {
                        face[aosoa_5d_spinor_idx(c, s, ri, s_slice, Ls, face_site)] = site_out[s][c][ri];
                    }
                }
            }
        } else {
            #pragma unroll
            for (int s = 0; s < NSpin; ++s) {
                #pragma unroll
                for (int c = 0; c < NColor; ++c) {
                    #pragma unroll
                    for (int ri = 0; ri < NComplex; ++ri) {
                        sum(s, c, ri) = add_rn(sum(s, c, ri), site_out[s][c][ri]);
                    }
                }
            }
        }
        face_first += vectors * floats_per_vector(face_sites, Ls);
    }
    #pragma unroll
    for (int s = 0; s < NSpin; ++s) {
        #pragma unroll
        for (int c = 0; c < NColor; ++c) {
            #pragma unroll
            for (int ri = 0; ri < NComplex; ++ri) {
                d_inside[floats_before_vector + aosoa_5d_spinor_idx(c, s, ri, s_slice, Ls, site)] = sum(s, c, ri);
            }
        }
    }
}

// -------------------------------------------------------------------------
// A field on the even or the odd sites out of the field on the whole lattice (to_half), or into it; the
// other sites are left as they are. The spinors of a site: its vectors.
// -------------------------------------------------------------------------
template <typename Float>
__global__ void even_odd_copy_kernel(
    Float* __restrict__ d_half,
    Float* __restrict__ d_full,
    int nx, int ny, int nz, int nt,
    int Ls,
    int even_odd,
    int to_half,
    int vectors)
{
    const int sites = (nx / 2) * ny * nz * nt;
    const int half_site = blockIdx.x * blockDim.x + threadIdx.x;
    const int v = blockIdx.y * blockDim.y + threadIdx.y;
    if (half_site >= sites || v >= vectors) return;
    Float* __restrict__ h = d_half + v * floats_per_vector(sites, Ls);
    Float* __restrict__ f = d_full + v * floats_per_vector(2 * sites, Ls);
    int xc[NDim];
    const int dims[NDim] = {nx, ny, nz, nt};
    half_site_to_coords(half_site, even_odd, xc, dims);
    const int site = coords_to_site(xc, dims);
    for (int s_slice = 0; s_slice < Ls; ++s_slice) {
        #pragma unroll
        for (int j = 0; j < NSpin * NColor * NComplex; ++j) {
            const int sp = j / (NColor * NComplex), c = (j / NComplex) % NColor, ri = j % NComplex;
            const int at_half = aosoa_5d_spinor_idx(c, sp, ri, s_slice, Ls, half_site);
            const int at_full = aosoa_5d_spinor_idx(c, sp, ri, s_slice, Ls, site);
            if (to_half) {
                h[at_half] = f[at_full];
            } else {
                f[at_full] = h[at_half];
            }
        }
    }
}

} // namespace bridge_cuda

#endif // BRIDGE_CUDA_FERMION_HOPS_CUH
