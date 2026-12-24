#ifndef BRIDGE_CUDA_H
#define BRIDGE_CUDA_H

#include "base/types.h"
#include <cuda_runtime.h>

#ifdef __cplusplus
extern "C" {
#endif

// Usage conventions.
//
// Pointers named d_* live in device memory, and h_* live in host memory.
// Parameter structs and unprefixed arrays (rho, block) live in host memory and are read
// during the call.
// Fields use blocks of 32 sites (base/field_layout.cuh).
// Multiple vectors follow one another, each padded to full 32-site blocks.
//
// This library requires a GPU of compute capability 8.0 or above for f64 and TF32 tensor
// cores (fifth_gemm, hop_gemm).
// It links cuSOLVER and cuBLAS for the dense_* functions.
// Each process uses one device. Call cudaSetDevice before the first call.
//
// The caller creates and owns `stream` (pass 0 / NULL for the default stream).
// Functions enqueue work on `stream` and return asynchronously.
// The exceptions are BLAS reductions (bridge_cuda_blas_* returning int),
// bridge_cuda_dense_inverse*, and bridge_cuda_dense_abs_inverse*.
// Those functions synchronize `stream` before returning results to the host.
// BLAS reduction scratch and cuSOLVER/cuBLAS handles persist per host thread and device.
// Other temporary buffers use cudaMallocAsync and cudaFreeAsync on `stream`.
//
// Fields on the even or the odd sites index them by x / 2, so calls on such fields require even Lx.
// bridge_cuda_hop_gemm* and bridge_cuda_fifth_gemm_tf32_f32 require Ls <= 32.
// In single precision bridge_cuda_hop_gemm* takes every Ls from 2 to 32.
// In double precision it takes Ls = 2-6, 8, 10, 12, 16, 20, 24.
// bridge_cuda_fifth_gemm_f32 and _f64 take Ls up to 64.
// Any other Ls prints an error and ends the program. bridge_cuda_hop_gemm_fits_* tells beforehand.
//
// The functions that apply a hop to d_in also end the program with an error
// when d_out is d_in or when geom->link_rows is neither 2 nor 3.
// geom->bc = 0 is an open boundary. A structure filled with zeros has open boundaries.
//
// Return values:
//   void                     check cudaGetLastError after launch.
//   bridge_cuda_blas_* (int) cudaError_t; cudaSuccess means h_* outputs are ready.
//   bridge_cuda_hop_gemm*    1 (an Ls that does not fit ends the program).
//   bridge_cuda_dense_*      0 on success, > 0 for singular cuSOLVER info, or < 0 on error.
//   bridge_cuda_device_info  cudaError_t.

// The name of `device` (cut to `length` bytes with its end), its compute capability (80 for 8.0)
// and its memory in bytes.
int bridge_cuda_device_info(
    int device, char* h_name, int length, int* h_compute_capability, size_t* h_memory
);

// =========================================================================
// Mobius Domain Wall Fermion (MDWF) and hops
// =========================================================================

// out = D in = d+ in + d- Y in + H (b - c Y) in,
// with d+ = 1 + b (4 - M5) and d- = 1 - c (4 - M5) in the Dirac representation (fermion/mdwf.cuh).
// Applies the plain operator (Neff alpha = 1) in lexical coordinates in one pass.
// For D^(alpha) = D Q, apply Q via bridge_cuda_fifth_gemm first or call bridge_cuda_mdwf_dslash_alpha.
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

// Replace H by H^dag when dagger != 0 (fermion/hops.cuh):
//   d_from == NULL:                   out = H (b - c Y) in
//   d_from != NULL, d_clover == NULL: out = d_from - H (b - c Y) in
//   d_from != NULL, d_clover != NULL: out = T d_from + H in   (Ls = 1)
// For Wilson D, pass d_from = d_in, d_clover = NULL, Ls = 1, b5 = 1, c5 = 0, and -kappa.
// For Clover D = T + H, pass d_from = d_in, d_clover = T, Ls = 1, b5 = 1, c5 = 0, and +kappa.
// For MDWF hops, pass kappa = 0.5 with b5 and c5.
// out_even_odd < 0 acts in lexical coordinates.
// out_even_odd = 0 writes the even sites from the odd sites of d_in, and 1 the odd sites from the even.
void bridge_cuda_hop_f32(
    float* d_out, const float* d_in, const float* d_gauge, const float* d_from, const float* d_clover,
    const BridgeCudaGeometry* geom, double kappa, double mass, double b5, double c5,
    int dagger, int out_even_odd, int vectors, cudaStream_t stream
);

void bridge_cuda_hop_f64(
    double* d_out, const double* d_in, const double* d_gauge, const double* d_from, const double* d_clover,
    const BridgeCudaGeometry* geom, double kappa, double mass, double b5, double c5,
    int dagger, int out_even_odd, int vectors, cudaStream_t stream);

// out = (a1 + y1 Y) x + (a2 + y2 Y) z, or with Y^dag when dagger != 0.
// Pass d_z = NULL to omit the second term. d_out must not alias d_x or d_z.
void bridge_cuda_mdwf_fifth_f32(
    float* d_out, const float* d_x, double a1, double y1, const float* d_z, double a2, double y2,
    int sites, int Ls, double mass, int dagger, cudaStream_t stream);
void bridge_cuda_mdwf_fifth_f64(
    double* d_out, const double* d_x, double a1, double y1, const double* d_z, double a2, double y2,
    int sites, int Ls, double mass, int dagger, cudaStream_t stream);

// out = D^(alpha) in = D Q in, or out = D^(alpha)^dag in = Q D^dag in (dagger != 0).
// Runs in lexical coordinates for one process.
// d_q holds Q on the device (from bridge_cuda_neff_q), or NULL for alpha = 1.
// d_scratch holds temporary lexical-coordinate fields matching d_in:
//   dagger == 0: 1 buffer if d_q != NULL, 0 if d_q == NULL.
//   dagger != 0: 2 buffers if d_q != NULL, 1 if d_q == NULL.
void bridge_cuda_mdwf_dslash_alpha_f32(
    float* d_out, const float* d_in, const float* d_gauge,
    const BridgeCudaGeometry* geom, const BridgeCudaMdwfParams* params,
    const float* d_q, float* d_scratch, int dagger, int vectors, cudaStream_t stream);
void bridge_cuda_mdwf_dslash_alpha_f64(
    double* d_out, const double* d_in, const double* d_gauge,
    const BridgeCudaGeometry* geom, const BridgeCudaMdwfParams* params,
    const double* d_q, double* d_scratch, int dagger, int vectors, cudaStream_t stream);

// out = gamma_5 in (reflect == 0), or out = Gamma_5 in with s -> Ls - 1 - s (reflect != 0).
void bridge_cuda_gamma5_f32(float* d_out, const float* d_in, int sites, int Ls, int reflect, cudaStream_t stream);
void bridge_cuda_gamma5_f64(double* d_out, const double* d_in, int sites, int Ls, int reflect, cudaStream_t stream);

// Copies the even (even_odd = 0) or odd (1) sites between a lexical-coordinate field and an even-odd half field.
// to_half != 0 copies d_full to d_half. to_half == 0 copies d_half to d_full.
void bridge_cuda_even_odd_copy_f32(
    float* d_half, float* d_full, const BridgeCudaGeometry* geom, int even_odd, int to_half, int vectors,
    cudaStream_t stream);
void bridge_cuda_even_odd_copy_f64(
    double* d_half, double* d_full, const BridgeCudaGeometry* geom, int even_odd, int to_half, int vectors,
    cudaStream_t stream);

// out = M in (d_from == NULL), or out = d_from - M in (d_from != NULL).
// M is a real (2 Ls) x (2 Ls) matrix on fifth dimension and chirality.
// Build M on the host via bridge_cuda_fifth_matrix* and copy it to d_m.
void bridge_cuda_fifth_gemm_f32(
    float* d_out, const float* d_in, const float* d_from, const float* d_m, int sites, int Ls, cudaStream_t stream);
void bridge_cuda_fifth_gemm_f64(
    double* d_out, const double* d_in, const double* d_from, const double* d_m, int sites, int Ls,
    cudaStream_t stream);

// Maps between a 4D field and the walls of a 5D field of extent Ls (per vector):
//   to_4d != 0: out = P- in(s_minus) + P+ in(s_plus)
//   to_4d == 0: out(s_minus) = P- in, out(s_plus) = P+ in (other s slices are left unchanged)
void bridge_cuda_mdwf_walls_f32(
    float* d_out, const float* d_in, int sites, int Ls, int s_minus, int s_plus, int to_4d,
    int vectors, cudaStream_t stream
);
void bridge_cuda_mdwf_walls_f64(
    double* d_out, const double* d_in, int sites, int Ls, int s_minus, int s_plus, int to_4d,
    int vectors, cudaStream_t stream
);

// Host builders for the padded (2 Ls) x (2 Ls) matrix M used by bridge_cuda_fifth_gemm*.
// M = sum_{s, s'} (A_{s,s'} P+ + B_{s,s'} P-) on rows 2 s + h (h = 0 upper spin, h = 1 lower).
// Rows are zero-padded to a multiple of 8 and columns to a multiple of 4.
// Allocate bridge_cuda_fifth_matrix_reals(Ls) elements for h_m, then copy h_m to the device.
int bridge_cuda_fifth_matrix_reals(int Ls);
// Builds M from Ls x Ls row-major matrices A (h_plus) and B (h_minus).
void bridge_cuda_fifth_matrix_f32(float* h_m, const double* h_plus, const double* h_minus, int Ls);
void bridge_cuda_fifth_matrix_f64(double* h_m, const double* h_plus, const double* h_minus, int Ls);
// Builds M from a column-major (2 Ls) x (2 Ls) matrix h_dense[row + 2 Ls * col].
void bridge_cuda_fifth_matrix_dense_f32(float* h_m, const double* h_dense, int Ls);
void bridge_cuda_fifth_matrix_dense_f64(double* h_m, const double* h_dense, int Ls);
// Builds Neff's Q (requires Ls >= 2) for D^(alpha) = D Q:
//   Q_0 = P- + alpha P+,   Q_s = alpha (0 < s < Ls - 1),   Q_{Ls-1} = P+ + alpha P-.
void bridge_cuda_neff_q_f32(float* h_m, int Ls, double alpha);
void bridge_cuda_neff_q_f64(double* h_m, int Ls, double alpha);

// Same as bridge_cuda_fifth_gemm_f32, using TF32 tensor cores (10-bit mantissa).
// A larger Ls than 32 prints an error and ends the program.
void bridge_cuda_fifth_gemm_tf32_f32(
    float* d_out, const float* d_in, const float* d_from, const float* d_m,
    int sites, int Ls, cudaStream_t stream
);

// out = M H (b - c Y) in (d_from == NULL), or out = d_from - M H (b - c Y) in (d_from != NULL).
// Fuses hops and fifth_gemm in one pass.
// An Ls that does not fit prints an error and ends the program. Check with bridge_cuda_hop_gemm_fits_*,
// and where it is 0 call bridge_cuda_hop and then bridge_cuda_fifth_gemm.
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

// Multi-process versions of bridge_cuda_hop and bridge_cuda_mdwf_dslash (fermion/hops.cuh).
// computed_sites selects BRIDGE_CUDA_ALL_SITES, BULK_SITES, or BOUNDARY_SITES.
// Boundary sites read cross-process neighbor half-spinors from info->d_recv.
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

// Packs half-spinors on `face` (0..3 forward, 4..7 backward) into d_send for the neighbor process.
// in_even_odd < 0 reads from a lexical-coordinate field. 0 reads the even sites, 1 the odd sites.
void bridge_cuda_hop_pack_f32(
    float* d_send, const float* d_in, const float* d_gauge, const BridgeCudaGeometry* geom,
    double mass, double b5, double c5, int dagger, int in_even_odd, int face, int vectors, cudaStream_t stream);
void bridge_cuda_hop_pack_f64(
    double* d_send, const double* d_in, const double* d_gauge, const BridgeCudaGeometry* geom,
    double mass, double b5, double c5, int dagger, int in_even_odd, int face, int vectors, cudaStream_t stream);
// Multi-process version of bridge_cuda_hop_gemm, using info->d_recv on boundary sites.
// computed_sites selects BRIDGE_CUDA_ALL_SITES, BULK_SITES, or BOUNDARY_SITES.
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
// Multigrid: interpolation P (multigrid/interpolation.cuh)
// =========================================================================

// Folded interpolation P stores chirality halves of test vectors on half the fifth dimension.
// `fold` supplies gamma_5 index/sign tables and selects half (1) or single (0) storage for d_p.

// d_coarse = P^dag d_fine.
// When neighbor >= 0, d_fine is an aggregate face from bridge_cuda_hop_aggregate_faces*.
void bridge_cuda_fold_restrict_f32(
    float* d_coarse, const float* d_fine, const void* d_p, const unsigned* d_sites,
    int n_coarse, int block_volume, int test_vectors, const int* dims, int Ls, int even_odd, const BridgeCudaFoldSpec* fold,
    int neighbor, const int* block, int vectors, cudaStream_t stream);
void bridge_cuda_fold_restrict_f64(
    double* d_coarse, const double* d_fine, const void* d_p, const unsigned* d_sites,
    int n_coarse, int block_volume, int test_vectors, const int* dims, int Ls, int even_odd, const BridgeCudaFoldSpec* fold,
    int neighbor, const int* block, int vectors, cudaStream_t stream);

// d_fine = P d_coarse.
void bridge_cuda_fold_prolong_f32(
    float* d_fine, const float* d_coarse, const void* d_p, const unsigned* d_coarse_of,
    int n_coarse, int test_vectors, const int* dims, int Ls, int even_odd, const BridgeCudaFoldSpec* fold, int vectors,
    cudaStream_t stream);
void bridge_cuda_fold_prolong_f64(
    double* d_fine, const double* d_coarse, const void* d_p, const unsigned* d_coarse_of,
    int n_coarse, int test_vectors, const int* dims, int Ls, int even_odd, const BridgeCudaFoldSpec* fold, int vectors,
    cudaStream_t stream);

// Fills columns first .. first + vectors - 1 of d_p with chiral projections (1 +- Gamma_5) v / 2.
void bridge_cuda_fold_fill_f32(
    void* d_p, const float* d_fine, int test_vectors, int first, const int* dims, int Ls, const BridgeCudaFoldSpec* fold, int vectors,
    cudaStream_t stream);
void bridge_cuda_fold_fill_f64(
    void* d_p, const double* d_fine, int test_vectors, int first, const int* dims, int Ls, const BridgeCudaFoldSpec* fold, int vectors,
    cudaStream_t stream);

// Orthonormalizes columns of d_p on coarse sites first_site .. first_site + count - 1.
// Uses modified Gram-Schmidt or CholeskyQR2, scaled by `scale`.
// Writes nonzero to d_fail[2 * offset + chirality] on failure (e.g., Cholesky fallback).
void bridge_cuda_fold_orthonormalize(
    void* d_p, int half, double* d_w, const unsigned* d_sites, unsigned* d_fail,
    int first_site, int count, int block_volume, int test_vectors, int kept_reals, double scale, cudaStream_t stream);
void bridge_cuda_fold_orthonormalize_cholesky(
    void* d_p, int half, double* d_w, const unsigned* d_sites, unsigned* d_fail,
    int first_site, int count, int block_volume, int test_vectors, int kept_reals, double scale, cudaStream_t stream);

// =========================================================================
// Multigrid: coarse operator (multigrid/coarse_op.cuh)
// =========================================================================

// Splits H (b - c Y) in by aggregate boundaries (block[4] sites per aggregate) in lexical coordinates.
// Terms from the same aggregate accumulate into d_inside.
// Terms from another aggregate are written to d_faces for each of the 8 directions (0..3 forward, 4..7 backward).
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
// Multi-process version of bridge_cuda_hop_aggregate_faces, reading cross-process neighbors from info->d_recv.
void bridge_cuda_hop_aggregate_faces_comm_f32(
    float* d_faces, float* d_inside, const float* d_in, const float* d_gauge,
    const BridgeCudaGeometry* geom, double kappa, double mass, double b5, double c5,
    const int* block, int vectors, const BridgeCudaCommInfo* info, cudaStream_t stream);
void bridge_cuda_hop_aggregate_faces_comm_f64(
    double* d_faces, double* d_inside, const double* d_in, const double* d_gauge,
    const BridgeCudaGeometry* geom, double kappa, double mass, double b5, double c5,
    const int* block, int vectors, const BridgeCudaCommInfo* info, cudaStream_t stream);

// Naming: _assemble builds a stored matrix, and _apply multiplies by it.

// out(X) = M(X) [base(X) + A(X) d(X) +- sum_dir B_dir(X) h(N[dir][X])].
// Pass NULL for d_inverse (M), d_base, d_diag_of (d), or d_hops_of (h) to omit that term.
// `minus` selects the sign of the hop sum, and `gamma5` applies Gamma_5 on both sides.
// even_odd selects all sites (< 0), even (0), or odd (1) sites, and sets the others to zero.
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

// Multi-process version of bridge_cuda_coarse_apply.
// Neighbors with index >= n_coarse are read from d_neighbor_copies.
// When d_hops_of != NULL and d_sites != NULL, runs only on d_sites[0 .. n_sites) (no-op if n_sites == 0).
// Sites in d_sites that even_odd does not select are set to zero.
// Pass d_neighbor_copies = NULL for interior sites that need no neighbor copy.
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

// The coarse operator with its matrices in half precision (IEEE binary16) and fields in single precision.
// The matrices are the stored numbers times scales[0] (d_diag), scales[1] (d_links) and scales[2] (d_inverse).
// dim must be a multiple of 4. The arguments from d_neighbor_copies on are those of
// bridge_cuda_coarse_apply_comm, NULL and 0 on one process.
void bridge_cuda_coarse_apply_half_f32(
    float* d_out, const float* d_base, const float* d_diag_of, const float* d_hops_of,
    const void* d_diag, const void* d_links, const void* d_inverse, const float* scales,
    const unsigned* d_neighbor_sites, const unsigned* d_odd,
    int n_coarse, int dim, int even_odd, int minus, int gamma5, int vectors,
    const float* d_neighbor_copies, int n_neighbor_copies, const unsigned* d_sites, int n_sites,
    cudaStream_t stream);

// bridge_cuda_coarse_adjoint_apply with the matrices of bridge_cuda_coarse_apply_half.
void bridge_cuda_coarse_adjoint_apply_half_f32(
    float* d_out, const float* d_v, const void* d_diag, const void* d_links, const float* scales,
    const unsigned* d_from, int n_coarse, int dim, int vectors, cudaStream_t stream);

// *d_largest = the bits of the largest |d_x[i]|.
void bridge_cuda_coarse_largest_f32(unsigned* d_largest, const float* d_x, size_t n, cudaStream_t stream);

// d_out = scale d_x, into half precision (to_half) or from it (from_half).
void bridge_cuda_coarse_to_half_f32(void* d_out, const float* d_x, float scale, size_t n, cudaStream_t stream);
void bridge_cuda_coarse_from_half_f32(float* d_out, const void* d_x, float scale, size_t n, cudaStream_t stream);

// Copies `n` sites listed in d_sites from d_field to d_buf (gather),
// or copies `n` received sites from d_buf into d_neighbor_copies starting at `first` (place).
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

// v = Gamma_5 v in place on the coarse lattice.
void bridge_cuda_coarse_gamma5_f32(float* d_v, int n_coarse, int dim, int vectors, cudaStream_t stream);
void bridge_cuda_coarse_gamma5_f64(double* d_v, int n_coarse, int dim, int vectors, cudaStream_t stream);

// Sets d_v to coarse unit vectors for columns first .. first + vectors - 1 (unit_vectors),
// and stores their responses d_c into matrix columns of d_target (store_columns).
void bridge_cuda_coarse_unit_vectors_f32(
    float* d_v, int n_coarse, int dim, int first, int vectors, cudaStream_t stream);
void bridge_cuda_coarse_unit_vectors_f64(
    double* d_v, int n_coarse, int dim, int first, int vectors, cudaStream_t stream);
void bridge_cuda_coarse_store_columns_f32(
    void* d_target, int target_single, const float* d_c, int n_coarse, int dim, int first, int vectors,
    cudaStream_t stream);
void bridge_cuda_coarse_store_columns_f64(
    void* d_target, int target_single, const double* d_c, int n_coarse, int dim, int first, int vectors,
    cudaStream_t stream);

// out = A^dag v applied directly from the blocks of A without assembling A^dag.
void bridge_cuda_coarse_adjoint_apply_f32(
    float* d_out, const float* d_v, const float* d_diag, const float* d_links, const unsigned* d_from,
    int n_coarse, int dim, int vectors, cudaStream_t stream);
void bridge_cuda_coarse_adjoint_apply_f64(
    double* d_out, const double* d_v, const double* d_diag, const double* d_links, const unsigned* d_from,
    int n_coarse, int dim, int vectors, cudaStream_t stream);

// out[d][X] = m[d][Y]^dag with Y = d_from[d * n_coarse + X].
void bridge_cuda_coarse_adjoint_assemble_f32(
    float* d_out, const float* d_m, const unsigned* d_from, int dirs, int n_coarse, int dim, cudaStream_t stream);
void bridge_cuda_coarse_adjoint_assemble_f64(
    double* d_out, const double* d_m, const unsigned* d_from, int dirs, int n_coarse, int dim, cudaStream_t stream);

// =========================================================================
// Multigrid: block linear algebra (multigrid/block_linalg.cuh)
// =========================================================================

// Per coarse site, dim x dim complex row-major in double precision:
//   blocks_inverse:            out = A^-1
//   blocks_abs_inverse_gamma5: out = |H|^-1 for H = (A Gamma_5 + (A Gamma_5)^dag) / 2
//   blocks_abs_inverse:        out = |H|^+ for H = (A + A^dag) / 2, dropping eigenvalues < cutoff * lambda_max
// blocks_inverse sets d_fail[site] = 1 if a pivot is zero, else 0.
void bridge_cuda_blocks_inverse(
    double* d_out, const double* d_a, double* d_scratch, unsigned* d_fail, int n_sites, int dim, cudaStream_t stream);
void bridge_cuda_blocks_abs_inverse_gamma5(
    double* d_out, const double* d_a, double* d_scratch, int n_sites, int dim, cudaStream_t stream);
void bridge_cuda_blocks_abs_inverse(
    double* d_out, const double* d_a, double* d_scratch, int n_sites, int dim, double cutoff, cudaStream_t stream);

// =========================================================================
// Multigrid: levels below the coarse lattice (multigrid/levels.cuh)
// =========================================================================

// Super-block transfer with local basis Q (multigrid/levels.cuh):
//   level_restrict: out = Q^dag v
//   level_prolong:  out = Q y (add == 0), or out += Q y (add != 0)
//   level_basis:    builds orthonormal basis Q on each super-block from d_tests.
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

// Builds probing sources for one graph color (d_graph_color, not SU(3) color) in d_e (level_sources),
// and extracts diagonal/link blocks into d_diag and d_links from the response d_r (level_probe).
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

// Assembles the bottom-level operator into an n x n dense matrix (n = n_sites * level_dim),
// and computes out = M r (dense_apply).
void bridge_cuda_dense_assemble(
    double* d_dense, const double* d_diag, const double* d_links, const unsigned* d_neighbor_sites,
    unsigned used, int n_sites, int level_dim, cudaStream_t stream);
void bridge_cuda_dense_apply_f32(
    float* d_out, const float* d_r, const float* d_m, int n, int vectors, cudaStream_t stream);
void bridge_cuda_dense_apply_f64(
    double* d_out, const double* d_r, const double* d_m, int n, int vectors, cudaStream_t stream);
// The same for `rows` rows of M: d_m is rows x n, d_out has `rows` complex numbers, d_r has n.
void bridge_cuda_dense_apply_rows_f32(
    float* d_out, const float* d_r, const float* d_m, int rows, int n, int vectors, cudaStream_t stream);
void bridge_cuda_dense_apply_rows_f64(
    double* d_out, const double* d_r, const double* d_m, int rows, int n, int vectors, cudaStream_t stream);
// n x n complex row-major double matrix (multigrid/dense.cu):
//   dense_inverse:     d_inverse = A^-1 by LU factorization.
//   dense_abs_inverse: d_out = |H|^+ for H = (A + A^dag) / 2, dropping eigenvalues < cutoff * lambda_max.
// Synchronizes `stream` before returning 0, cuSOLVER singular info (> 0), or a negative error code.
int bridge_cuda_dense_inverse(double* d_inverse, const double* d_a, int n, cudaStream_t stream);
int bridge_cuda_dense_abs_inverse(double* d_out, const double* d_a, int n, double cutoff, cudaStream_t stream);
// The rows d_rows[0 .. rows - 1] of the same matrices, as a row-major rows x n matrix. A null d_rows
// means rows 0 .. rows - 1. These overwrite d_a, so they need less memory.
int bridge_cuda_dense_inverse_rows(
    double* d_inverse, double* d_a, const unsigned* d_rows, int rows, int n, cudaStream_t stream);
int bridge_cuda_dense_abs_inverse_rows(
    double* d_out, double* d_a, const unsigned* d_rows, int rows, int n, double cutoff, cudaStream_t stream);

// =========================================================================
// Multigrid: Schwarz smoother (multigrid/sap.cuh)
// =========================================================================

// On blocks matching cut->checkerboard (zero elsewhere; cross-block hops are dropped):
//   d_clover == NULL: out = d_from - H in
//   d_clover != NULL: out = T d_from + H in
// Acts on 4D fields (Ls = 1) with kappa and cut (extent, checkerboard, shift).
void bridge_cuda_hop_sap_blocks_f32(
    float* d_out, const float* d_in, const float* d_gauge, const float* d_from, const float* d_clover,
    const BridgeCudaGeometry* geom, double kappa, int dagger, int vectors, const BridgeCudaSapBlockCut* cut,
    cudaStream_t stream);
void bridge_cuda_hop_sap_blocks_f64(
    double* d_out, const double* d_in, const double* d_gauge, const double* d_from, const double* d_clover,
    const BridgeCudaGeometry* geom, double kappa, int dagger, int vectors, const BridgeCudaSapBlockCut* cut,
    cudaStream_t stream);

// Block-wise Schwarz smoother steps on 4D fields (multigrid/sap.cuh):
//   keep_checkerboard: sets v = 0 outside blocks matching `checkerboard`.
//   alpha:             d_alpha = <p, r> / <p, p> per block and vector on `checkerboard` (0 elsewhere).
//   update:            e += alpha r and r -= alpha p per site using its block's alpha.
// d_checkerboard_of_block[b] holds (X_0 + X_1 + X_2 + X_3) mod 2.
// d_block_sites lists the block_volume sites of each block, and d_block_of[site] maps site to block.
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
// Linear Algebra (BLAS, Cast)
// =========================================================================

// Complex coefficients are interleaved (re, im) pairs per vector unless noted as real.
// Each call acts on `vectors` contiguous fields of `n` reals (32 real parts, then 32 imaginary).

// For each vector v:
//   scal:  x_v *= a_v            (h_a real, 1 double per vector)
//   caxpy: y_v += a_v x_v        (h_a complex)
//   caypx: y_v = a_v y_v + x_v   (h_a complex)
void bridge_cuda_blas_scal_f32(float* d_x, const double* h_a, int n, int vectors, cudaStream_t stream);
void bridge_cuda_blas_caxpy_f32(
    float* d_y, const float* d_x, const double* h_a, int n, int vectors, cudaStream_t stream);
void bridge_cuda_blas_caypx_f32(
    float* d_y, const float* d_x, const double* h_a, int n, int vectors, cudaStream_t stream);
void bridge_cuda_blas_scal_f64(double* d_x, const double* h_a, int n, int vectors, cudaStream_t stream);
void bridge_cuda_blas_caxpy_f64(
    double* d_y, const double* d_x, const double* h_a, int n, int vectors, cudaStream_t stream);
void bridge_cuda_blas_caypx_f64(
    double* d_y, const double* d_x, const double* h_a, int n, int vectors, cudaStream_t stream);

// x_j <- sum_i x_i c[i * vectors + j] in place.
// d_c is complex row-major on the device. Requires vectors <= 32.
void bridge_cuda_blas_rotate_f32(float* d_x, const double* d_c, int n, int vectors, cudaStream_t stream);
void bridge_cuda_blas_rotate_f64(double* d_x, const double* d_c, int n, int vectors, cudaStream_t stream);
// out_j = sum_i x_i c[i * n_out + j] from n_in input vectors to n_out output vectors.
// d_c is complex row-major on the device.
void bridge_cuda_blas_combine_f32(
    float* d_out, const float* d_x, const double* d_c, int n, int n_in, int n_out, cudaStream_t stream);
void bridge_cuda_blas_combine_f64(
    double* d_out, const double* d_x, const double* d_c, int n, int n_in, int n_out, cudaStream_t stream);

// Fused reductions for each vector v (deterministic two-stage device sum):
//   norm2:          h_out[v] = |x_v|^2
//   dotc:           (h_re[v], h_im[v]) = <x_v|y_v> = sum conj(x_v) y_v
//   axpy_norm2:     y_v += a_v x_v, then h_norm[v] = |y_v|^2
//   xpay_norm2_dot: s_v = x_v + a_v y_v, then h_norm[v] = |s_v|^2 and (h_re[v], h_im[v]) = <z_v|s_v>
//   dot_norms:      (h_re[v], h_im[v]) = <s_v|x_v>, h_norm_s[v] = |s_v|^2, h_norm_x[v] = |x_v|^2
// Synchronizes `stream`, writes `vectors` doubles to each h_* output, and returns cudaError_t.
int bridge_cuda_blas_norm2_f32(double* h_out, const float* d_x, int n, int vectors, cudaStream_t stream);
int bridge_cuda_blas_dotc_f32(
    double* h_re, double* h_im, const float* d_x, const float* d_y, int n, int vectors, cudaStream_t stream);
int bridge_cuda_blas_axpy_norm2_f32(
    float* d_y, const float* d_x, const double* h_a, double* h_norm, int n, int vectors, cudaStream_t stream);
int bridge_cuda_blas_xpay_norm2_dot_f32(
    float* d_s, const float* d_x, const double* h_a, const float* d_y, const float* d_z, double* h_norm,
    double* h_re, double* h_im, int n, int vectors, cudaStream_t stream);
int bridge_cuda_blas_dot_norms_f32(
    const float* d_s, const float* d_x, double* h_re, double* h_im, double* h_norm_s, double* h_norm_x, int n,
    int vectors, cudaStream_t stream);
int bridge_cuda_blas_norm2_f64(double* h_out, const double* d_x, int n, int vectors, cudaStream_t stream);
int bridge_cuda_blas_dotc_f64(
    double* h_re, double* h_im, const double* d_x, const double* d_y, int n, int vectors,
    cudaStream_t stream);
int bridge_cuda_blas_axpy_norm2_f64(
    double* d_y, const double* d_x, const double* h_a, double* h_norm, int n, int vectors,
    cudaStream_t stream);
int bridge_cuda_blas_xpay_norm2_dot_f64(
    double* d_s, const double* d_x, const double* h_a, const double* d_y, const double* d_z, double* h_norm,
    double* h_re, double* h_im, int n, int vectors, cudaStream_t stream);
int bridge_cuda_blas_dot_norms_f64(
    const double* d_s, const double* d_x, double* h_re, double* h_im, double* h_norm_s, double* h_norm_x,
    int n, int vectors, cudaStream_t stream);
// (h_re[i * ny + j], h_im[i * ny + j]) = <x_i|y_j> for i < nx and j < ny.
// Synchronizes `stream` and returns cudaError_t.
int bridge_cuda_blas_gram_f32(
    double* h_re, double* h_im, const float* d_x, const float* d_y, int n, int nx, int ny,
    cudaStream_t stream);
int bridge_cuda_blas_gram_f64(
    double* h_re, double* h_im, const double* d_x, const double* d_y, int n, int nx, int ny,
    cudaStream_t stream);
// s_v = c_v s_v + a_v x_v + b_v y_v, then h_norm[v] = |s_v|^2.
// h_c is real (1 double per vector), while h_a and h_b are complex.
// Synchronizes `stream` and returns cudaError_t.
int bridge_cuda_blas_scale_axpy2_norm2_f32(
    float* d_s, const double* h_c, const double* h_a, const float* d_x, const double* h_b, const float* d_y,
    double* h_norm, int n, int vectors, cudaStream_t stream);
int bridge_cuda_blas_scale_axpy2_norm2_f64(
    double* d_s, const double* h_c, const double* h_a, const double* d_x, const double* h_b,
    const double* d_y, double* h_norm, int n, int vectors, cudaStream_t stream);

// For each vector v, with complex h_a and h_b on host:
//   xpay:      s_v = x_v + a_v y_v
//   axpy2:     s_v += a_v x_v + b_v y_v
//   axpy_aypx: s_v = y_v + b_v (s_v + a_v x_v)
void bridge_cuda_blas_xpay_f32(
    float* d_s, const float* d_x, const double* h_a, const float* d_y, int n, int vectors,
    cudaStream_t stream);
void bridge_cuda_blas_axpy2_f32(
    float* d_s, const double* h_a, const float* d_x, const double* h_b, const float* d_y, int n, int vectors,
    cudaStream_t stream);
void bridge_cuda_blas_axpy_aypx_f32(
    float* d_s, const double* h_a, const float* d_x, const double* h_b, const float* d_y, int n, int vectors,
    cudaStream_t stream);
void bridge_cuda_blas_xpay_f64(
    double* d_s, const double* d_x, const double* h_a, const double* d_y, int n, int vectors,
    cudaStream_t stream);
void bridge_cuda_blas_axpy2_f64(
    double* d_s, const double* h_a, const double* d_x, const double* h_b, const double* d_y, int n,
    int vectors, cudaStream_t stream);
void bridge_cuda_blas_axpy_aypx_f64(
    double* d_s, const double* h_a, const double* d_x, const double* h_b, const double* d_y, int n,
    int vectors, cudaStream_t stream);

// out_v += d_v, r_v -= ad_v, and d_v = c_v d_v + a_v r_v.
// h_c is real (1 double per vector), and h_a is complex.
void bridge_cuda_blas_chebyshev_step_f32(
    float* d_out, float* d_d, float* d_r, const float* d_ad, const double* h_c, const double* h_a, int n,
    int vectors, cudaStream_t stream);
void bridge_cuda_blas_chebyshev_step_f64(
    double* d_out, double* d_d, double* d_r, const double* d_ad, const double* h_c, const double* h_a, int n,
    int vectors, cudaStream_t stream);

// Converts total_elements reals between double and single precision on the device.
void bridge_cuda_cast_f64_to_f32(float* d_dst, const double* d_src, size_t total_elements, cudaStream_t stream);
void bridge_cuda_cast_f32_to_f64(double* d_dst, const float* d_src, size_t total_elements, cudaStream_t stream);

// =========================================================================
// Clover Operator
// =========================================================================

// out = T in.
// d_clover holds the chiral blocks of T or T^-1 (fermion/clover.cuh).
// even_odd selects lexical coordinates (BRIDGE_CUDA_WHOLE_LATTICE < 0), EVEN_SITES (0), or ODD_SITES (1).
void bridge_cuda_clover_term_f32(
    float* d_out, const float* d_in, const float* d_clover,
    const BridgeCudaGeometry* geom, int even_odd, int vectors, cudaStream_t stream
);

void bridge_cuda_clover_term_f64(
    double* d_out, const double* d_in, const double* d_clover,
    const BridgeCudaGeometry* geom, int even_odd, int vectors, cudaStream_t stream
);

// =========================================================================
// Gauge field: stout smearing, links, gauge force (gauge/stout.cuh, gauge/links.cuh; launchers in
// gauge/stout.cu, gauge/links.cu)
// =========================================================================

// Double-precision SU(3) link fields (3 x 3 complex per link).
// `dims` specifies local lattice extents and extension depths (BridgeCudaGaugeLinkDims).

// V_mu(x) = exp(i Q_mu(x)) U_mu(x) for stout smearing with weights `rho`.
void bridge_cuda_stout_step(
    double* d_v, const double* d_u, const BridgeCudaGaugeLinkDims* dims, const double* rho,
    cudaStream_t stream);
// Stout force chain rule in two steps: local derivative (chain_local), then staple terms (chain_staples).
// Pass the extended d_itheta from chain_local into chain_staples.
void bridge_cuda_stout_chain_local(
    double* d_sigma, double* d_itheta, const double* d_sigma_prime, const double* d_u,
    const BridgeCudaGaugeLinkDims* dims, const double* rho, cudaStream_t stream);
void bridge_cuda_stout_chain_staples(
    double* d_sigma, const double* d_u, const double* d_itheta, const BridgeCudaGaugeLinkDims* dims, const double* rho,
    cudaStream_t stream);

// Copies the links of a Bridge++ AField on the device into the layout the operators read.
// bridge_layout selects BRIDGE_CUDA_BRIDGE_LEXICAL or BRIDGE_CUDA_BRIDGE_EVEN_ODD.
// ieo_origin says whether the local origin is an even (0) or odd (1) site (AIndex_eo::ieo_origin), used by EVEN_ODD only.
// link_rows is 2 (links in SU(3) only) or 3. Set BridgeCudaGeometry.link_rows to the same value.
// dims->depth is not used. EVEN_ODD requires a local volume that is a multiple of 64.
// d_links holds 24 * link_rows reals per site, with sites padded to whole 32-site blocks.
// Copies no padding.
void bridge_cuda_gauge_from_bridge_f32(
    float* d_links, const float* d_bridge, const BridgeCudaGaugeLinkDims* dims,
    int bridge_layout, int ieo_origin, int link_rows, cudaStream_t stream);
void bridge_cuda_gauge_from_bridge_f64(
    double* d_links, const double* d_bridge, const BridgeCudaGaugeLinkDims* dims,
    int bridge_layout, int ieo_origin, int link_rows, cudaStream_t stream);

// Copies local links into the interior of an extended field (links_extend),
// and packs (pack != 0) or unpacks (pack == 0) depth[mu] boundary layers from `first` along `mu`.
void bridge_cuda_links_extend(
    double* d_ext, const double* d_local, const BridgeCudaGaugeLinkDims* dims, cudaStream_t stream);
void bridge_cuda_links_comm_layers(
    double* d_buf, double* d_ext, int mu, int first, int pack, const BridgeCudaGaugeLinkDims* dims, cudaStream_t stream);

// Link-by-link double-precision operations:
//   links_axpy:                    y += a x (over n reals)
//   links_exp_update:              U <- exp(eps i P) U (Taylor to `order`, then reunitarized)
//   links_traceless_antihermitian: out = coef * TA(m)
//   links_mul:                     out = a b (adjoint_a == 0), or out = a^dag b (adjoint_a != 0)
//   links_norm2:                   out[x] = sum of squared real/imag entries of the 4 links at site x
void bridge_cuda_links_axpy(double* d_y, double a, const double* d_x, size_t n, cudaStream_t stream);
void bridge_cuda_links_exp_update(double* d_u, const double* d_p, double eps, int order, int vol, cudaStream_t stream);
void bridge_cuda_links_traceless_antihermitian(
    double* d_out, const double* d_m, double coef, int vol, cudaStream_t stream);
void bridge_cuda_links_mul(
    double* d_out, const double* d_a, const double* d_b, int adjoint_a, int vol, cudaStream_t stream);
void bridge_cuda_links_norm2(double* d_out, const double* d_m, int vol, cudaStream_t stream);

// Whether the links d_u are in SU(3), i.e. |(U U^dag - 1)_ab| and |det U - 1| are at most `tolerance`.
// The link in direction mu at site x has the number mu * vol + x. d_link and d_deviation have
// bridge_cuda_links_su3_check_blocks(vol) entries. An entry of d_link is the number of a failing
// link, or -1, and the smallest one that is not -1 is the first failing link of the field.
// d_deviation has the deviation of the same link, NaN if the link has a NaN.
int bridge_cuda_links_su3_check_blocks(int vol);
void bridge_cuda_links_su3_check(
    double* d_deviation, double* d_link, const double* d_u, double tolerance, int vol, cudaStream_t stream);

// The first two rows of the links d_u, as the operators read them with link_rows = 2
// (48 reals per site, the sites padded to whole blocks of 32).
void bridge_cuda_links_two_rows_f32(float* d_out, const double* d_u, int vol, cudaStream_t stream);
void bridge_cuda_links_two_rows_f64(double* d_out, const double* d_u, int vol, cudaStream_t stream);

// On extended gauge field d_u:
//   gauge_force:  F_mu(x) = -(beta / 3) TA[U_mu(x) Sigma_mu(x)^dag] (plaquette c_plaq, rectangle c_rect)
//   gauge_traces: d_plaq[x] = sum_{mu<nu} Re tr P_{mu,nu}(x), d_rect[x] = sum Re tr R_{mu,nu}(x) (if with_rect != 0)
void bridge_cuda_gauge_force(
    double* d_f, const double* d_u, double beta, double c_plaq, double c_rect, const BridgeCudaGaugeLinkDims* dims,
    cudaStream_t stream);
void bridge_cuda_gauge_traces(
    double* d_plaq, double* d_rect, const double* d_u, int with_rect, const BridgeCudaGaugeLinkDims* dims, cudaStream_t stream);

// =========================================================================
// HMC fermion forces (fermion/force.cuh, fermion/clover_links.cuh; launchers in fermion/force.cu,
// fermion/clover_links.cu)
// =========================================================================

// Link force for dS = Re tr X M with dU = X U (fermion/force.cuh):
//   M_mu(x) = -2 coef sum_{s,spin} [U_mu(x) (1 - gamma_mu) eta(x + mu, s)] zeta(x, s)^dag
//           +  2 coef sum_{s,spin} [gamma_5 eta(x, s)] [U_mu(x) (1 - gamma_mu) gamma_5 zeta(x + mu, s)]^dag.
// Pass comm_eta and comm_g5zeta = NULL on a single process.
void bridge_cuda_hop_force(
    double* d_m, const double* d_zeta, const double* d_eta, const double* d_g5zeta, const double* d_g5eta,
    const double* d_gauge, const BridgeCudaGeometry* geom, double coef,
    const BridgeCudaCommInfo* comm_eta, const BridgeCudaCommInfo* comm_g5zeta, cudaStream_t stream);

// Clover term blocks and link derivatives (fermion/clover_links.cuh):
//   clover_blocks:            builds T, T^-1, and ln |det T| from extended links d_u with kappa_csw.
//                             Sets *d_singular = 1 + site (init to 0 before call) if a block is singular.
//   clover_insertion:         accumulates B += coef (A - A^dag) on all 6 planes for (zeta, eta).
//   clover_log_det_insertion: accumulates the -2 ln |det T| insertion on the local even (`even_odd` = 0) or odd (1) sites.
//   clover_leaves:            accumulates link force d_m from extended B (d_b_lo, d_b_hi) and d_u.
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
