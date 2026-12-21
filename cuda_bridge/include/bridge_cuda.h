#ifndef BRIDGE_CUDA_H
#define BRIDGE_CUDA_H

#include "base/types.h"
#include <cuda_runtime.h>

#ifdef __cplusplus
extern "C" {
#endif

// How to call these functions.
//
// Pointers named d_... are device memory, h_... host memory. The structures (geom, params,
// info, cut, fold, dims) and the arrays without a prefix (rho, block, ...) are host memory
// read during the call. A field is laid out in blocks of 32 sites (base/field_layout.cuh);
// several vectors of a field follow one another, each padded to whole blocks.
//
// The library needs a GPU of compute capability 8.0 or above (the TF32 tensor cores of
// fifth_gemm and hop_gemm) and links cuSOLVER and cuBLAS (the dense_* functions). One process
// uses one device; call cudaSetDevice before the first call.
//
// The functions are queued on `stream` and return before the device has finished, except
// the BLAS reductions (bridge_cuda_blas_*) and bridge_cuda_dense_inverse and
// _dense_abs_inverse, which synchronize `stream` and return their results on the host.
// Kept between calls, for each host thread and device: the scratch of the BLAS reductions
// (pinned host and device memory) and the handles of cuSOLVER and cuBLAS. Other scratch is
// taken from the stream-ordered pool (cudaMallocAsync) and given back on the same stream.
//
// A field on one parity numbers its sites by x/2, so the functions on one parity need an even
// Lx. bridge_cuda_hop_gemm* and fifth_gemm_tf32 take Ls <= 32; hop_gemm also needs the spinors
// of a block of threads to fit in shared memory, which bridge_cuda_hop_gemm_fits tells.
//
// What they return:
//   void                     errors of a launch show in cudaGetLastError afterwards;
//   bridge_cuda_blas_* (int) a cudaError_t, cudaSuccess when the results are in h_...;
//   bridge_cuda_hop_gemm*    1 when done, 0 when the shape does not fit and nothing was done;
//   bridge_cuda_dense_*      0, the info of cuSOLVER (> 0: singular), or a negative status.

// =========================================================================
// Clover Operator
// =========================================================================

// out = T in: d_clover holds the blocks of T, or of its inverse (fermion/clover.cuh); on the
// whole lattice (even_odd < 0) or on the even or the odd sites.
void bridge_cuda_clover_term_f32(
    float* d_out, const float* d_in, const float* d_clover,
    const BridgeCudaGeometry* geom, int even_odd, int vectors, cudaStream_t stream
);

// out = T in: d_clover holds the blocks of T, or of its inverse (fermion/clover.cuh); on the
// whole lattice (even_odd < 0) or on the even or the odd sites.
void bridge_cuda_clover_term_f64(
    double* d_out, const double* d_in, const double* d_clover,
    const BridgeCudaGeometry* geom, int even_odd, int vectors, cudaStream_t stream
);

// =========================================================================
// Mobius Domain Wall Fermion (MDWF) and hops
// =========================================================================

// out = D in = d+ in + d- Y in + H (b - c Y) in on the whole lattice, in one pass
// (fermion/mdwf.cuh, mdwf_dslash_kernel). The plain operator, Neff's alpha = 1. For
// D^(alpha) = D Q apply Q first (bridge_cuda_fifth_gemm), then this.
void bridge_cuda_mdwf_dslash_f32(
    float* d_out, const float* d_in, const float* d_gauge,
    const BridgeCudaGeometry* geom, const BridgeCudaMdwfParams* params,
    int vectors, cudaStream_t stream
);

void bridge_cuda_mdwf_dslash_f64(
    double* d_out, const double* d_in, const double* d_gauge,
    const BridgeCudaGeometry* geom, const BridgeCudaMdwfParams* params,
    int vectors, cudaStream_t stream
);

// The parts of the MDWF operator (fermion/mdwf.cuh): the plain operator, Dirac representation.

// The hops (fermion/hops.cuh), with H^dag in place of H for dagger, in one of three forms:
//   d_from == NULL:                     out = H (b - c Y) in
//   d_from != NULL, d_clover == NULL:   out = d_from - H (b - c Y) in
//   d_from != NULL, d_clover != NULL:   out = T d_from + H in   (Ls = 1, T the blocks of d_clover)
// The last is the clover operator D = T + H (kappa); the Wilson operator is the second with
// d_from = in and kappa -> -kappa. On the whole lattice (out_even_odd < 0), or out on the even or
// the odd sites (out_even_odd) and in on the others. The hop between the parities of the Wilson
// and clover operators (Ls = 1, b = 1, c = 0) and of the domain-wall operator (kappa = 1/2, its b
// and c).
void bridge_cuda_hop_f32(
    float* d_out, const float* d_in, const float* d_gauge, const float* d_from, const float* d_clover,
    const BridgeCudaGeometry* geom, double kappa, double mass, double b5, double c5,
    int dagger, int out_even_odd, int vectors, cudaStream_t stream
);

// bridge_cuda_hop_f32 in double precision.
void bridge_cuda_hop_f64(
    double* d_out, const double* d_in, const double* d_gauge, const double* d_from, const double* d_clover,
    const BridgeCudaGeometry* geom, double kappa, double mass, double b5, double c5,
    int dagger, int out_even_odd, int vectors, cudaStream_t stream);

// out = (a1 + y1 Y) x + (a2 + y2 Y) z, or with Y^dag; d_z may be null.
void bridge_cuda_mdwf_fifth_f32(
    float* d_out, const float* d_x, double a1, double y1, const float* d_z, double a2, double y2,
    int sites, int Ls, double mass, int dagger, cudaStream_t stream);
void bridge_cuda_mdwf_fifth_f64(
    double* d_out, const double* d_x, double a1, double y1, const double* d_z, double a2, double y2,
    int sites, int Ls, double mass, int dagger, cudaStream_t stream);

// Neff's operator on the whole lattice, one process: out = D^(alpha) in = D Q in, or for dagger
// out = D^(alpha)^dag in = Q D^dag in (Q is real, diagonal in s and commutes with gamma_5, so
// Q^dag = Q). d_q is Q on the device (bridge_cuda_neff_q), or NULL for alpha = 1. d_scratch holds
// fields of the shape of in, read and written: D Q takes one (none for d_q NULL), Q D^dag two
// (one for d_q NULL). D^dag = C^dag + (b - c Y)^dag H^dag, with H^dag by bridge_cuda_hop (b = 1,
// c = 0) and the rest by bridge_cuda_mdwf_fifth.
void bridge_cuda_mdwf_dslash_alpha_f32(
    float* d_out, const float* d_in, const float* d_gauge,
    const BridgeCudaGeometry* geom, const BridgeCudaMdwfParams* params,
    const float* d_q, float* d_scratch, int dagger, int vectors, cudaStream_t stream);
void bridge_cuda_mdwf_dslash_alpha_f64(
    double* d_out, const double* d_in, const double* d_gauge,
    const BridgeCudaGeometry* geom, const BridgeCudaMdwfParams* params,
    const double* d_q, double* d_scratch, int dagger, int vectors, cudaStream_t stream);

// out = gamma_5 in, with `reflect` also s -> Ls - 1 - s (the Gamma_5 of domain-wall fermions).
void bridge_cuda_gamma5_f32(float* d_out, const float* d_in, int sites, int Ls, int reflect, cudaStream_t stream);
void bridge_cuda_gamma5_f64(double* d_out, const double* d_in, int sites, int Ls, int reflect, cudaStream_t stream);

// The even or the odd sites (even_odd) copied out of a whole-lattice field (to_half) or into it.
void bridge_cuda_even_odd_copy_f32(
    float* d_half, float* d_full, const BridgeCudaGeometry* geom, int even_odd, int to_half, int vectors,
    cudaStream_t stream);
void bridge_cuda_even_odd_copy_f64(
    double* d_half, double* d_full, const BridgeCudaGeometry* geom, int even_odd, int to_half, int vectors,
    cudaStream_t stream);

// out = M in, or d_from - M in, for M a real 2 Ls x 2 Ls matrix on the fifth dimension and the
// chirality.
void bridge_cuda_fifth_gemm_f32(
    float* d_out, const float* d_in, const float* d_from, const float* d_m, int sites, int Ls, cudaStream_t stream);
void bridge_cuda_fifth_gemm_f64(
    double* d_out, const double* d_in, const double* d_from, const double* d_m, int sites, int Ls,
    cudaStream_t stream);

// Between a field of one spinor per site and the walls of one of Ls (fermion/mdwf.cuh,
// mdwf_walls_kernel), every vector: to_4d, out = P- in_(s_minus) + P+ in_(s_plus); otherwise
// out_(s_minus) = P- in and out_(s_plus) = P+ in, the other s of out left as they are.
void bridge_cuda_mdwf_walls_f32(
    float* d_out, const float* d_in, int sites, int Ls, int s_minus, int s_plus, int to_4d,
    int vectors, cudaStream_t stream
);
void bridge_cuda_mdwf_walls_f64(
    double* d_out, const double* d_in, int sites, int Ls, int s_minus, int s_plus, int to_4d,
    int vectors, cudaStream_t stream
);

// The matrices bridge_cuda_fifth_gemm takes, made on the host. M = sum_ss' (A_ss' P+ + B_ss' P-)
// acts on the 2 Ls rows 2 s + h of a site, h = 0 the upper spin components (0, 1) and h = 1 the
// lower (2, 3); in the Dirac representation P+- = (1 +- gamma_5)/2 give (A + B)/2 between rows of
// the same h and (A - B)/2 between the others. The rows are padded to a multiple of 8 and the
// columns to a multiple of 4, with zeros: h_m holds bridge_cuda_fifth_matrix_reals(Ls) reals,
// row after row, to be copied to the device by the caller. Entries are computed in double
// precision and rounded once for _f32.
int bridge_cuda_fifth_matrix_reals(int Ls);
// From A (h_plus) and B (h_minus), Ls x Ls, row after row.
void bridge_cuda_fifth_matrix_f32(float* h_m, const double* h_plus, const double* h_minus, int Ls);
void bridge_cuda_fifth_matrix_f64(double* h_m, const double* h_plus, const double* h_minus, int Ls);
// From the 2 Ls x 2 Ls matrix itself, column after column: entry (2 s + h, 2 s' + k) at
// h_dense[(2 s + h) + 2 Ls (2 s' + k)].
void bridge_cuda_fifth_matrix_dense_f32(float* h_m, const double* h_dense, int Ls);
void bridge_cuda_fifth_matrix_dense_f64(double* h_m, const double* h_dense, int Ls);
// Neff's Q (Ls at least 2): Q_0 = P- + alpha P+, Q_s = alpha for 0 < s < Ls - 1,
// Q_(Ls-1) = P+ + alpha P-, diagonal in s. D^(alpha) = D Q.
void bridge_cuda_neff_q_f32(float* h_m, int Ls, double alpha);
void bridge_cuda_neff_q_f64(double* h_m, int Ls, double alpha);

// bridge_cuda_fifth_gemm_f32 on the tensor cores, in TF32: M and the input rounded to ten bits
// of mantissa. Ls at most 32.
void bridge_cuda_fifth_gemm_tf32_f32(
    float* d_out, const float* d_in, const float* d_from, const float* d_m,
    int sites, int Ls, cudaStream_t stream
);

// The hops and the product in one pass (fermion/fifth_gemm.cuh, hop_gemm_kernel):
// out = M H (b - c Y) in, or d_from - that. Returns 0, having done nothing, if the spinors of
// a block do not fit in the shared memory for this Ls (bridge_cuda_hop_gemm_fits): then
// bridge_cuda_hop and bridge_cuda_fifth_gemm one after the other do the same.
int bridge_cuda_hop_gemm_fits_f32(int Ls);
int bridge_cuda_hop_gemm_fits_f64(int Ls);
int bridge_cuda_hop_gemm_f32(
    float* d_out, const float* d_in, const float* d_gauge, const float* d_from, const float* d_m,
    const BridgeCudaGeometry* geom, double mass, double b5, double c5,
    int dagger, int out_even_odd, int vectors, cudaStream_t stream
);
int bridge_cuda_hop_gemm_f64(
    double* d_out, const double* d_in, const double* d_gauge, const double* d_from, const double* d_m,
    const BridgeCudaGeometry* geom, double mass, double b5, double c5,
    int dagger, int out_even_odd, int vectors, cudaStream_t stream
);

// Several processes (fermion/hops.cuh, CommInfo). The hops of bridge_cuda_hop and D of
// bridge_cuda_mdwf_dslash on the bulk of the output (BRIDGE_CUDA_BULK_SITES) or on its boundary
// (BRIDGE_CUDA_BOUNDARY_SITES, the neighbor terms from other processes from the buffers of `info`); and the buffer of one
// face out of the input field (on the whole lattice for in_even_odd < 0).
void bridge_cuda_hop_comm_f32(
    float* d_out, const float* d_in, const float* d_gauge, const float* d_from, const float* d_clover,
    const BridgeCudaGeometry* geom, double kappa, double mass, double b5, double c5,
    int dagger, int out_even_odd, int vectors, const BridgeCudaCommInfo* info, int computed_sites,
    cudaStream_t stream);
void bridge_cuda_hop_comm_f64(
    double* d_out, const double* d_in, const double* d_gauge, const double* d_from, const double* d_clover,
    const BridgeCudaGeometry* geom, double kappa, double mass, double b5, double c5,
    int dagger, int out_even_odd, int vectors, const BridgeCudaCommInfo* info, int computed_sites,
    cudaStream_t stream);
void bridge_cuda_mdwf_dslash_comm_f32(
    float* d_out, const float* d_in, const float* d_gauge,
    const BridgeCudaGeometry* geom, const BridgeCudaMdwfParams* params,
    int vectors, const BridgeCudaCommInfo* info, int computed_sites, cudaStream_t stream);
void bridge_cuda_mdwf_dslash_comm_f64(
    double* d_out, const double* d_in, const double* d_gauge,
    const BridgeCudaGeometry* geom, const BridgeCudaMdwfParams* params,
    int vectors, const BridgeCudaCommInfo* info, int computed_sites, cudaStream_t stream);

// The half spinors of face `face` that the neighbor across it needs (fermion/hops.cuh).
void bridge_cuda_hop_pack_f32(
    float* d_send, const float* d_in, const float* d_gauge, const BridgeCudaGeometry* geom,
    double mass, double b5, double c5, int dagger, int in_even_odd, int face, int vectors, cudaStream_t stream);
void bridge_cuda_hop_pack_f64(
    double* d_send, const double* d_in, const double* d_gauge, const BridgeCudaGeometry* geom,
    double mass, double b5, double c5, int dagger, int in_even_odd, int face, int vectors, cudaStream_t stream);
// The same on the bulk (BRIDGE_CUDA_BULK_SITES) or the boundary (BRIDGE_CUDA_BOUNDARY_SITES) of the output on several
// processes, as bridge_cuda_hop_comm: the neighbor terms across a cut from the buffers of `info`.
int bridge_cuda_hop_gemm_comm_f32(
    float* d_out, const float* d_in, const float* d_gauge, const float* d_from, const float* d_m,
    const BridgeCudaGeometry* geom, double mass, double b5, double c5,
    int dagger, int out_even_odd, int vectors, const BridgeCudaCommInfo* info, int computed_sites,
    cudaStream_t stream
);
int bridge_cuda_hop_gemm_comm_f64(
    double* d_out, const double* d_in, const double* d_gauge, const double* d_from, const double* d_m,
    const BridgeCudaGeometry* geom, double mass, double b5, double c5,
    int dagger, int out_even_odd, int vectors, const BridgeCudaCommInfo* info, int computed_sites,
    cudaStream_t stream
);

// =========================================================================
// Linear Algebra (BLAS, Cast)
// =========================================================================

// The coefficients are complex, (re, im) pairs, unless a comment says real. The names follow
// BLAS: scal scales, caxpy and caypx are complex axpy and aypx, dotc is the inner product
// conjugating its first argument.

// Complex y += a x and y = a y + x on fields of n reals (blocks of 32 real parts, then 32
// imaginary parts).
// x_v *= a_v (a[v], real), y_v += a_v x_v and y_v = a_v y_v + x_v (a[2 v], a[2 v + 1] the real
// and the imaginary part) for `vectors` vectors of n reals one after the other.
void bridge_cuda_blas_scal_f32(float* d_x, const double* h_a, int n, int vectors, cudaStream_t stream);
void bridge_cuda_blas_caxpy_f32(float* d_y, const float* d_x, const double* h_a, int n, int vectors, cudaStream_t stream);
void bridge_cuda_blas_caypx_f32(float* d_y, const float* d_x, const double* h_a, int n, int vectors, cudaStream_t stream);
void bridge_cuda_blas_scal_f64(double* d_x, const double* h_a, int n, int vectors, cudaStream_t stream);
void bridge_cuda_blas_caxpy_f64(double* d_y, const double* d_x, const double* h_a, int n, int vectors, cudaStream_t stream);
void bridge_cuda_blas_caypx_f64(double* d_y, const double* d_x, const double* h_a, int n, int vectors, cudaStream_t stream);

// x_j <- sum_i x_i c[i vectors + j] for the vectors of a set of n reals each, in place; c on the
// device, (re, im), row-major. At most 32 vectors.
void bridge_cuda_blas_rotate_f32(float* d_x, const double* d_c, int n, int vectors, cudaStream_t stream);
void bridge_cuda_blas_rotate_f64(double* d_x, const double* d_c, int n, int vectors, cudaStream_t stream);
// out_j = sum_i x_i c[i n_out + j] for the n_in vectors of x and the n_out of out (another set),
// any number of them; c on the device as in rotate.
void bridge_cuda_blas_combine_f32(float* d_out, const float* d_x, const double* d_c, int n, int n_in, int n_out, cudaStream_t stream);
void bridge_cuda_blas_combine_f64(double* d_out, const double* d_x, const double* d_c, int n, int n_in, int n_out, cudaStream_t stream);

// Reductions over `vectors` vectors of n reals one after the other, in one pass over the
// fields: |x_v|^2; <x_v|y_v> = sum conj(x_v) y_v; y_v += a_v x_v then |y_v|^2; s_v = x_v + a_v y_v
// then |s_v|^2 and <z_v|s_v>; <s_v|x_v>, |s_v|^2 and |x_v|^2. Summed on the device in two
// stages in a fixed order (deterministic); only the results come to the host (out, re, im and
// the norms: host memory, `vectors` doubles each), one wait for the stream. Return a
// cudaError_t (0: success).
int bridge_cuda_blas_norm2_f32(double* h_out, const float* d_x, int n, int vectors, cudaStream_t stream);
int bridge_cuda_blas_dotc_f32(double* h_re, double* h_im, const float* d_x, const float* d_y, int n, int vectors, cudaStream_t stream);
int bridge_cuda_blas_axpy_norm2_f32(float* d_y, const float* d_x, const double* h_a, double* h_norm, int n, int vectors, cudaStream_t stream);
int bridge_cuda_blas_xpay_norm2_dot_f32(float* d_s, const float* d_x, const double* h_a, const float* d_y, const float* d_z, double* h_norm, double* h_re, double* h_im, int n, int vectors, cudaStream_t stream);
int bridge_cuda_blas_dot_norms_f32(const float* d_s, const float* d_x, double* h_re, double* h_im, double* h_norm_s, double* h_norm_x, int n, int vectors, cudaStream_t stream);
int bridge_cuda_blas_norm2_f64(double* h_out, const double* d_x, int n, int vectors, cudaStream_t stream);
int bridge_cuda_blas_dotc_f64(double* h_re, double* h_im, const double* d_x, const double* d_y, int n, int vectors, cudaStream_t stream);
int bridge_cuda_blas_axpy_norm2_f64(double* d_y, const double* d_x, const double* h_a, double* h_norm, int n, int vectors, cudaStream_t stream);
int bridge_cuda_blas_xpay_norm2_dot_f64(double* d_s, const double* d_x, const double* h_a, const double* d_y, const double* d_z, double* h_norm, double* h_re, double* h_im, int n, int vectors, cudaStream_t stream);
int bridge_cuda_blas_dot_norms_f64(const double* d_s, const double* d_x, double* h_re, double* h_im, double* h_norm_s, double* h_norm_x, int n, int vectors, cudaStream_t stream);
// <x_i|y_j> for the nx vectors of x and the ny of y (sets of their own, vectors of n reals):
// re[i ny + j], im[i ny + j], host memory. Every vector read once for every few of the other
// set (linalg/blas.cuh, blas_gram_kernel). As the reductions above.
int bridge_cuda_blas_gram_f32(double* h_re, double* h_im, const float* d_x, const float* d_y, int n, int nx, int ny, cudaStream_t stream);
int bridge_cuda_blas_gram_f64(double* h_re, double* h_im, const double* d_x, const double* d_y, int n, int nx, int ny, cudaStream_t stream);
// s_v = c_v s_v + a_v x_v + b_v y_v, then |s_v|^2 (a step of a Chebyshev recurrence); c real
// (one double for each vector), a and b complex (re, im). As the reductions above.
int bridge_cuda_blas_scale_axpy2_norm2_f32(float* d_s, const double* h_c, const double* h_a, const float* d_x, const double* h_b, const float* d_y, double* h_norm, int n, int vectors, cudaStream_t stream);
int bridge_cuda_blas_scale_axpy2_norm2_f64(double* d_s, const double* h_c, const double* h_a, const double* d_x, const double* h_b, const double* d_y, double* h_norm, int n, int vectors, cudaStream_t stream);

// In one pass: s_v = x_v + a_v y_v; s_v += a_v x_v + b_v y_v; s_v = y_v + b_v (s_v + a_v x_v).
// Coefficients complex, (re, im) for each vector, on the host.
void bridge_cuda_blas_xpay_f32(float* d_s, const float* d_x, const double* h_a, const float* d_y, int n, int vectors, cudaStream_t stream);
void bridge_cuda_blas_axpy2_f32(float* d_s, const double* h_a, const float* d_x, const double* h_b, const float* d_y, int n, int vectors, cudaStream_t stream);
void bridge_cuda_blas_axpy_aypx_f32(float* d_s, const double* h_a, const float* d_x, const double* h_b, const float* d_y, int n, int vectors, cudaStream_t stream);
void bridge_cuda_blas_xpay_f64(double* d_s, const double* d_x, const double* h_a, const double* d_y, int n, int vectors, cudaStream_t stream);
void bridge_cuda_blas_axpy2_f64(double* d_s, const double* h_a, const double* d_x, const double* h_b, const double* d_y, int n, int vectors, cudaStream_t stream);
void bridge_cuda_blas_axpy_aypx_f64(double* d_s, const double* h_a, const double* d_x, const double* h_b, const double* d_y, int n, int vectors, cudaStream_t stream);

// A step of Chebyshev iteration in one pass: out_v += d_v, r_v -= ad_v, d_v = c_v d_v + a_v r_v;
// c real (one for each vector), a complex (re, im), on the host.
void bridge_cuda_blas_chebyshev_step_f32(float* d_out, float* d_d, float* d_r, const float* d_ad, const double* h_c, const double* h_a, int n, int vectors, cudaStream_t stream);
void bridge_cuda_blas_chebyshev_step_f64(double* d_out, double* d_d, double* d_r, const double* d_ad, const double* h_c, const double* h_a, int n, int vectors, cudaStream_t stream);

void bridge_cuda_cast_f64_to_f32(float* d_dst, const double* d_src, size_t total_elements, cudaStream_t stream);
void bridge_cuda_cast_f32_to_f64(double* d_dst, const float* d_src, size_t total_elements, cudaStream_t stream);

// =========================================================================
// Multigrid: Schwarz smoother (multigrid/sap.cuh)
// =========================================================================

// The four-dimensional operator on the blocks of one checkerboard (fermion/hops.cuh, SAPBlockCut;
// cut: extent[NDim], checkerboard, shift): out = d_from - H in at kappa, or with the clover blocks d_clover
// T d_from + H in, on those blocks with the neighbor terms that stay inside them; zero elsewhere. The
// block operator of the Schwarz smoother (multigrid/sap.cuh).
void bridge_cuda_hop_sap_blocks_f32(
    float* d_out, const float* d_in, const float* d_gauge, const float* d_from, const float* d_clover,
    const BridgeCudaGeometry* geom, double kappa, int dagger, int vectors, const BridgeCudaSapBlockCut* cut,
    cudaStream_t stream);
void bridge_cuda_hop_sap_blocks_f64(
    double* d_out, const double* d_in, const double* d_gauge, const double* d_from, const double* d_clover,
    const BridgeCudaGeometry* geom, double kappa, int dagger, int vectors, const BridgeCudaSapBlockCut* cut,
    cudaStream_t stream);

// The Schwarz smoother (multigrid/sap.cuh), four-dimensional fields of `vectors` vectors on
// `sites` sites: v = 0 outside the blocks of `checkerboard`; alpha = <p, r> / <p, p> of every
// block of it and vector (0 for the others), in double precision; e += alpha r, r -= alpha p.
// checkerboard_of_block: (X_0 + X_1 + X_2 + X_3) mod 2 of the block coordinates; block_sites: the block_volume sites of every block;
// block_of: the block of every site.
void bridge_cuda_sap_keep_checkerboard_f32(float* d_v, const unsigned* d_checkerboard_of_block, const unsigned* d_block_of,
                                           int sites, int vectors, int checkerboard, cudaStream_t stream);
void bridge_cuda_sap_keep_checkerboard_f64(double* d_v, const unsigned* d_checkerboard_of_block, const unsigned* d_block_of,
                                           int sites, int vectors, int checkerboard, cudaStream_t stream);
void bridge_cuda_sap_alpha_f32(double* d_alpha, const float* d_p, const float* d_r, const unsigned* d_checkerboard_of_block,
                               const unsigned* d_block_sites, int n_blocks, int block_volume, int sites,
                               int vectors, int checkerboard, cudaStream_t stream);
void bridge_cuda_sap_alpha_f64(double* d_alpha, const double* d_p, const double* d_r, const unsigned* d_checkerboard_of_block,
                               const unsigned* d_block_sites, int n_blocks, int block_volume, int sites,
                               int vectors, int checkerboard, cudaStream_t stream);
void bridge_cuda_sap_update_f32(float* d_e, float* d_r, const float* d_p, const double* d_alpha,
                                const unsigned* d_block_of, int sites, int vectors, cudaStream_t stream);
void bridge_cuda_sap_update_f64(double* d_e, double* d_r, const double* d_p, const double* d_alpha,
                                const unsigned* d_block_of, int sites, int vectors, cudaStream_t stream);

// =========================================================================
// Multigrid: interpolation P (multigrid/interpolation.cuh)
// =========================================================================

// P keeps the chirality parts of the test vectors on half of the fifth dimension; `fold` holds
// the columns and signs of gamma_5, then whether P is in half precision.

// coarse = P^dag fine; with neighbor >= 0, fine is the face of that neighbor term.
void bridge_cuda_fold_restrict_f32(
    float* d_coarse, const float* d_fine, const void* d_p, const unsigned* d_sites,
    int n_coarse, int block_volume, int test_vectors, const int* dims, int Ls, int even_odd, const BridgeCudaFoldSpec* fold,
    int neighbor, const int* block, int vectors, cudaStream_t stream);
void bridge_cuda_fold_restrict_f64(
    double* d_coarse, const double* d_fine, const void* d_p, const unsigned* d_sites,
    int n_coarse, int block_volume, int test_vectors, const int* dims, int Ls, int even_odd, const BridgeCudaFoldSpec* fold,
    int neighbor, const int* block, int vectors, cudaStream_t stream);

// fine = P coarse.
void bridge_cuda_fold_prolong_f32(
    float* d_fine, const float* d_coarse, const void* d_p, const unsigned* d_coarse_of,
    int n_coarse, int test_vectors, const int* dims, int Ls, int even_odd, const BridgeCudaFoldSpec* fold, int vectors,
    cudaStream_t stream);
void bridge_cuda_fold_prolong_f64(
    double* d_fine, const double* d_coarse, const void* d_p, const unsigned* d_coarse_of,
    int n_coarse, int test_vectors, const int* dims, int Ls, int even_odd, const BridgeCudaFoldSpec* fold, int vectors,
    cudaStream_t stream);

// P from test vectors first .. first + vectors, as their chirality parts (1 +- Gamma_5) v / 2.
void bridge_cuda_fold_fill_f32(
    void* d_p, const float* d_fine, int test_vectors, int first, const int* dims, int Ls, const BridgeCudaFoldSpec* fold, int vectors,
    cudaStream_t stream);
void bridge_cuda_fold_fill_f64(
    void* d_p, const double* d_fine, int test_vectors, int first, const int* dims, int Ls, const BridgeCudaFoldSpec* fold, int vectors,
    cudaStream_t stream);

// The columns of P made orthonormal on `count` coarse sites, by modified Gram-Schmidt or by CholeskyQR2.
void bridge_cuda_fold_orthonormalize(
    void* d_p, int half, double* d_w, const unsigned* d_sites, unsigned* d_fail,
    int first_site, int count, int block_volume, int test_vectors, int kept_reals, double scale, cudaStream_t stream);
void bridge_cuda_fold_orthonormalize_cholesky(
    void* d_p, int half, double* d_w, const unsigned* d_sites, unsigned* d_fail,
    int first_site, int count, int block_volume, int test_vectors, int kept_reals, double scale, cudaStream_t stream);

// =========================================================================
// Multigrid: coarse operator (multigrid/coarse_op.cuh)
// =========================================================================

// For the coarse operator, the hops H (b - c Y) in on the whole lattice, sorted by whether a
// neighbor term comes from another aggregate, a block of `block` sites (fermion/hops.cuh,
// hop_aggregate_faces_kernel): inside += the neighbor terms where it does not, in the order of the
// neighbor terms; each neighbor term where it does into its face of the aggregate in d_faces (the
// faces of the 8 neighbor terms one after the other). Neighbor term mu: forward in direction mu,
// 4 + mu: backward. The faces are those of the aggregates, not those cut between processes.
void bridge_cuda_hop_aggregate_faces_f32(
    float* d_faces, float* d_inside, const float* d_in, const float* d_gauge,
    const BridgeCudaGeometry* geom, double kappa, double mass, double b5, double c5,
    const int* block, int vectors, cudaStream_t stream
);
void bridge_cuda_hop_aggregate_faces_f64(
    double* d_faces, double* d_inside, const double* d_in, const double* d_gauge,
    const BridgeCudaGeometry* geom, double kappa, double mass, double b5, double c5,
    const int* block, int vectors, cudaStream_t stream
);
// bridge_cuda_hop_aggregate_faces with the neighbor terms across a cut from the buffers of `info`.
void bridge_cuda_hop_aggregate_faces_comm_f32(
    float* d_faces, float* d_inside, const float* d_in, const float* d_gauge,
    const BridgeCudaGeometry* geom, double kappa, double mass, double b5, double c5,
    const int* block, int vectors, const BridgeCudaCommInfo* info, cudaStream_t stream);
void bridge_cuda_hop_aggregate_faces_comm_f64(
    double* d_faces, double* d_inside, const double* d_in, const double* d_gauge,
    const BridgeCudaGeometry* geom, double kappa, double mass, double b5, double c5,
    const int* block, int vectors, const BridgeCudaCommInfo* info, cudaStream_t stream);

// A function that builds a stored matrix is named _assemble, one that multiplies by it _apply,
// where both exist for the same operator.

// out(X) = M(X) [base(X) + A(X) d(X) +- sum_dir B_dir(X) h(N[dir][X])], every term optional.
void bridge_cuda_coarse_apply_f32(
    float* d_out, const float* d_base, const float* d_diag_of, const float* d_hops_of,
    const float* d_diag, const float* d_links, const float* d_inverse,
    const unsigned* d_neighbor_sites, const unsigned* d_odd,
    int n_coarse, int dim, int even_odd, int minus, int gamma5, int vectors, cudaStream_t stream);
void bridge_cuda_coarse_apply_f64(
    double* d_out, const double* d_base, const double* d_diag_of, const double* d_hops_of,
    const double* d_diag, const double* d_links, const double* d_inverse,
    const unsigned* d_neighbor_sites, const unsigned* d_odd,
    int n_coarse, int dim, int even_odd, int minus, int gamma5, int vectors, cudaStream_t stream);

// The same on several processes, with the neighbors beyond n_coarse read from d_neighbor_copies,
// on the sites d_sites[0 .. n_sites) when d_hops_of is given (all n_coarse sites when d_sites
// is null or d_hops_of is; nothing is launched for n_sites = 0). The sites of the other parity of an even-odd pass in the list are
// set to zero. Sites whose hops read no neighbor copy may be computed before the copies arrive,
// with d_neighbor_copies null.
void bridge_cuda_coarse_apply_comm_f32(
    float* d_out, const float* d_base, const float* d_diag_of, const float* d_hops_of,
    const float* d_diag, const float* d_links, const float* d_inverse,
    const unsigned* d_neighbor_sites, const unsigned* d_odd,
    int n_coarse, int dim, int even_odd, int minus, int gamma5, int vectors,
    const float* d_neighbor_copies, int n_neighbor_copies, const unsigned* d_sites, int n_sites,
    cudaStream_t stream);
void bridge_cuda_coarse_apply_comm_f64(
    double* d_out, const double* d_base, const double* d_diag_of, const double* d_hops_of,
    const double* d_diag, const double* d_links, const double* d_inverse,
    const unsigned* d_neighbor_sites, const unsigned* d_odd,
    int n_coarse, int dim, int even_odd, int minus, int gamma5, int vectors,
    const double* d_neighbor_copies, int n_neighbor_copies, const unsigned* d_sites, int n_sites,
    cudaStream_t stream);

// A face of a coarse field into a buffer (gather), and a received buffer into the neighbor copies (place).
void bridge_cuda_coarse_gather_f32(
    float* d_buf, const float* d_field, const unsigned* d_sites, int n, int n_coarse, int dim, int vectors,
    cudaStream_t stream);
void bridge_cuda_coarse_gather_f64(
    double* d_buf, const double* d_field, const unsigned* d_sites, int n, int n_coarse, int dim, int vectors,
    cudaStream_t stream);
void bridge_cuda_coarse_place_f32(
    float* d_neighbor_copies, const float* d_buf, int first, int n, int n_neighbor_copies, int dim, int vectors, cudaStream_t stream);
void bridge_cuda_coarse_place_f64(
    double* d_neighbor_copies, const double* d_buf, int first, int n, int n_neighbor_copies, int dim, int vectors,
    cudaStream_t stream);

// v = Gamma_5 v on the coarse lattice.
void bridge_cuda_coarse_gamma5_f32(float* d_v, int n_coarse, int dim, int vectors, cudaStream_t stream);
void bridge_cuda_coarse_gamma5_f64(double* d_v, int n_coarse, int dim, int vectors, cudaStream_t stream);

// Probing the coarse operator with unit vectors (units), the responses stored as matrix columns
// (columns).
void bridge_cuda_coarse_unit_vectors_f32(float* d_v, int n_coarse, int dim, int first, int vectors, cudaStream_t stream);
void bridge_cuda_coarse_unit_vectors_f64(double* d_v, int n_coarse, int dim, int first, int vectors, cudaStream_t stream);
void bridge_cuda_coarse_store_columns_f32(
    void* d_target, int target_single, const float* d_c, int n_coarse, int dim, int first, int vectors,
    cudaStream_t stream);
void bridge_cuda_coarse_store_columns_f64(
    void* d_target, int target_single, const double* d_c, int n_coarse, int dim, int first, int vectors,
    cudaStream_t stream);

// out = A^dag v from the blocks of A, without assembling A^dag.
void bridge_cuda_coarse_adjoint_apply_f32(
    float* d_out, const float* d_v, const float* d_diag, const float* d_links, const unsigned* d_from,
    int n_coarse, int dim, int vectors, cudaStream_t stream);
void bridge_cuda_coarse_adjoint_apply_f64(
    double* d_out, const double* d_v, const double* d_diag, const double* d_links, const unsigned* d_from,
    int n_coarse, int dim, int vectors, cudaStream_t stream);

// The blocks of A^dag, out[d][X] = m[d][Y]^dag with Y = d_from[d n + X].
void bridge_cuda_coarse_adjoint_assemble_f32(
    float* d_out, const float* d_m, const unsigned* d_from, int dirs, int n_coarse, int dim, cudaStream_t stream);
void bridge_cuda_coarse_adjoint_assemble_f64(
    double* d_out, const double* d_m, const unsigned* d_from, int dirs, int n_coarse, int dim, cudaStream_t stream);

// =========================================================================
// Multigrid: block linear algebra (multigrid/block_linalg.cuh)
// =========================================================================

// The inverse of the matrix of every coarse site, and |H|^-1 for the Hermitian part H of A Gamma_5 or of A.
// d_fail[site] (n_sites unsigned) is 1 where a pivot of that site is zero, else 0.
void bridge_cuda_blocks_inverse(
    double* d_out, const double* d_a, double* d_scratch, unsigned* d_fail, int n_sites, int dim, cudaStream_t stream);
void bridge_cuda_blocks_abs_inverse_gamma5(
    double* d_out, const double* d_a, double* d_scratch, int n_sites, int dim, cudaStream_t stream);
void bridge_cuda_blocks_abs_inverse(
    double* d_out, const double* d_a, double* d_scratch, int n_sites, int dim, double cutoff, cudaStream_t stream);

// =========================================================================
// Multigrid: levels below the coarse lattice (multigrid/levels.cuh)
// =========================================================================

// Restriction and prolongation by the local basis Q of the super-blocks, and Q from the test vectors.
void bridge_cuda_level_restrict_f32(
    float* d_out, const float* d_v, const float* d_q, const unsigned* d_members,
    int n_blocks, int level_dim, int block_volume, int n_parent, int parent_dim, int vectors, cudaStream_t stream);
void bridge_cuda_level_restrict_f64(
    double* d_out, const double* d_v, const double* d_q, const unsigned* d_members,
    int n_blocks, int level_dim, int block_volume, int n_parent, int parent_dim, int vectors, cudaStream_t stream);
void bridge_cuda_level_prolong_f32(
    float* d_out, const float* d_y, const float* d_q, const unsigned* d_owner,
    int n_blocks, int level_dim, int block_volume, int n_parent, int parent_dim, int add, int vectors, cudaStream_t stream);
void bridge_cuda_level_prolong_f64(
    double* d_out, const double* d_y, const double* d_q, const unsigned* d_owner,
    int n_blocks, int level_dim, int block_volume, int n_parent, int parent_dim, int add, int vectors, cudaStream_t stream);
void bridge_cuda_level_basis_f32(
    double* d_q, const float* d_tests, const unsigned* d_members,
    int n_blocks, int test_vectors, int block_volume, int n_parent, int parent_dim, cudaStream_t stream);
void bridge_cuda_level_basis_f64(
    double* d_q, const double* d_tests, const unsigned* d_members,
    int n_blocks, int test_vectors, int block_volume, int n_parent, int parent_dim, cudaStream_t stream);

// The sources of one color of the graph coloring of the sites (d_graph_color, not the SU(3)
// color) and the blocks read off their responses, to probe a level's operator.
void bridge_cuda_level_sources_f32(
    float* d_e, const unsigned* d_graph_color, unsigned graph_color, int n_sites, int level_dim, cudaStream_t stream);
void bridge_cuda_level_sources_f64(
    double* d_e, const unsigned* d_graph_color, unsigned graph_color, int n_sites, int level_dim, cudaStream_t stream);
void bridge_cuda_level_probe_f32(
    double* d_diag, double* d_links, const float* d_r, const unsigned* d_graph_color,
    const unsigned* d_neighbor_sites, unsigned graph_color, unsigned used, int n_sites, int level_dim, cudaStream_t stream);
void bridge_cuda_level_probe_f64(
    double* d_diag, double* d_links, const double* d_r, const unsigned* d_graph_color,
    const unsigned* d_neighbor_sites, unsigned graph_color, unsigned used, int n_sites, int level_dim, cudaStream_t stream);

// The last level's operator as one dense matrix, n = n_sites level_dim, and out = M r with it.
void bridge_cuda_dense_assemble(
    double* d_dense, const double* d_diag, const double* d_links, const unsigned* d_neighbor_sites,
    unsigned used, int n_sites, int level_dim, cudaStream_t stream);
void bridge_cuda_dense_apply_f32(float* d_out, const float* d_r, const float* d_m, int n, int vectors, cudaStream_t stream);
void bridge_cuda_dense_apply_f64(double* d_out, const double* d_r, const double* d_m, int n, int vectors, cudaStream_t stream);
// The dense matrix of the last level below the coarse lattice (multigrid/dense.cu), n x n
// complex, row-major (re, im), double precision: its inverse by LU, or |H|^+ of its Hermitian
// part H, eigenvalues below cutoff times the largest dropped. Queued on `stream`, which they
// wait for once, at the end; 0, the info of cuSOLVER (> 0: singular), or a negative status.
int bridge_cuda_dense_inverse(double* d_inverse, const double* d_a, int n, cudaStream_t stream);
int bridge_cuda_dense_abs_inverse(double* d_out, const double* d_a, int n, double cutoff, cudaStream_t stream);

// =========================================================================
// Gauge field: stout smearing, links, gauge force (gauge/stout.cuh, gauge/links.cuh; launchers in
// gauge/stout.cu, gauge/links.cu)
// =========================================================================

// Links in double precision, a 3 x 3 complex matrix each; `dims` the local extents and the
// depths of the extension (BridgeCudaGaugeLinkDims).

// v = exp(iQ) U for every link.
void bridge_cuda_stout_step(double* d_v, const double* d_u, const BridgeCudaGaugeLinkDims* dims, const double* rho, cudaStream_t stream);
// A step of the chain rule of stout smearing, the local terms and then those from the staples.
void bridge_cuda_stout_chain_local(
    double* d_sigma, double* d_itheta, const double* d_sigma_prime, const double* d_u,
    const BridgeCudaGaugeLinkDims* dims, const double* rho, cudaStream_t stream);
void bridge_cuda_stout_chain_staples(
    double* d_sigma, const double* d_u, const double* d_itheta, const BridgeCudaGaugeLinkDims* dims, const double* rho,
    cudaStream_t stream);

// The local links into the extended field, and its layers to or from a buffer.
void bridge_cuda_links_extend(double* d_ext, const double* d_local, const BridgeCudaGaugeLinkDims* dims, cudaStream_t stream);
void bridge_cuda_links_comm_layers(
    double* d_buf, double* d_ext, int mu, int first, int pack, const BridgeCudaGaugeLinkDims* dims, cudaStream_t stream);

// y += a x, U <- exp(eps iP) U, out = s TA(m), out = a b or a^dag b, and the sum of squares per site.
void bridge_cuda_links_axpy(double* d_y, double a, const double* d_x, size_t n, cudaStream_t stream);
void bridge_cuda_links_exp_update(double* d_u, const double* d_p, double eps, int order, int vol, cudaStream_t stream);
void bridge_cuda_links_traceless_antihermitian(double* d_out, const double* d_m, double coef, int vol, cudaStream_t stream);
void bridge_cuda_links_mul(
    double* d_out, const double* d_a, const double* d_b, int adjoint_a, int vol, cudaStream_t stream);
void bridge_cuda_links_norm2(double* d_out, const double* d_m, int vol, cudaStream_t stream);

// The gauge force of the plaquette and rectangle action, and the per-site traces of its loops.
void bridge_cuda_gauge_force(
    double* d_f, const double* d_u, double beta, double c_plaq, double c_rect, const BridgeCudaGaugeLinkDims* dims,
    cudaStream_t stream);
void bridge_cuda_gauge_traces(
    double* d_plaq, double* d_rect, const double* d_u, int with_rect, const BridgeCudaGaugeLinkDims* dims, cudaStream_t stream);

// =========================================================================
// HMC fermion forces (fermion/force.cuh, fermion/clover_links.cuh; launchers in fermion/force.cu,
// fermion/clover_links.cu)
// =========================================================================

// The derivative of a fermion action by the links through the hops.
void bridge_cuda_hop_force(
    double* d_m, const double* d_zeta, const double* d_eta, const double* d_g5zeta, const double* d_g5eta,
    const double* d_gauge, const BridgeCudaGeometry* geom, double coef,
    const BridgeCudaCommInfo* comm_eta, const BridgeCudaCommInfo* comm_g5zeta, cudaStream_t stream);

// The clover blocks T, T^-1 and ln |det| from the links, the insertions B of the force, and the force from B.
// d_singular (one double, zero before the call) is set to 1 + a site whose block is singular.
void bridge_cuda_clover_blocks(
    double* d_t, double* d_t_inv, double* d_ln_det, double* d_singular, const double* d_u, double kappa_csw,
    const BridgeCudaGaugeLinkDims* dims, cudaStream_t stream);
void bridge_cuda_clover_insertion(
    double* d_b_lo, double* d_b_hi, const double* d_zeta, const double* d_eta, double coef, int vol,
    cudaStream_t stream);
void bridge_cuda_clover_log_det_insertion(
    double* d_b_lo, double* d_b_hi, const double* d_t_inv, double coef, int even_odd, const BridgeCudaGaugeLinkDims* dims,
    cudaStream_t stream);
void bridge_cuda_clover_leaves(
    double* d_m, const double* d_u, const double* d_b_lo, const double* d_b_hi, const BridgeCudaGaugeLinkDims* dims,
    cudaStream_t stream);

#ifdef __cplusplus
}
#endif

#endif // BRIDGE_CUDA_H
