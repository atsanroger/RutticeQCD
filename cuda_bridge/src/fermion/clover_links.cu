#include "fermion/clover_links.cuh"
#include "bridge_cuda.h"

namespace {
    constexpr int BLOCK_SIZE = 128;
}

extern "C" {

void bridge_cuda_clover_blocks(
    double* d_t, double* d_t_inv, double* d_ln_det, double* d_singular, const double* d_u,
    double kappa_csw, const BridgeCudaGaugeLinkDims* dims, cudaStream_t stream)
{
    const auto g = bridge_cuda::gauge::geometry(dims);
    bridge_cuda::clover_links::clover_blocks_kernel<<<bridge_cuda::grid_size_for(bridge_cuda::clover_links::Chiralities * static_cast<size_t>(g.vol), BLOCK_SIZE), BLOCK_SIZE, 0, stream>>>(
        d_t, d_t_inv, d_ln_det, d_singular, d_u, kappa_csw, g);
}

void bridge_cuda_clover_insertion(
    double* d_b_lo, double* d_b_hi, const double* d_zeta, const double* d_eta, double coef, int vol,
    cudaStream_t stream)
{
    bridge_cuda::clover_links::clover_insertion_kernel<<<bridge_cuda::grid_size_for(static_cast<size_t>(vol), BLOCK_SIZE), BLOCK_SIZE, 0, stream>>>(
        d_b_lo, d_b_hi, d_zeta, d_eta, coef, vol);
}

void bridge_cuda_clover_log_det_insertion(
    double* d_b_lo, double* d_b_hi, const double* d_t_inv, double coef, int even_odd, const BridgeCudaGaugeLinkDims* dims,
    cudaStream_t stream)
{
    const auto g = bridge_cuda::gauge::geometry(dims);
    bridge_cuda::clover_links::clover_log_det_insertion_kernel<<<bridge_cuda::grid_size_for(static_cast<size_t>(g.vol), BLOCK_SIZE), BLOCK_SIZE, 0, stream>>>(
        d_b_lo, d_b_hi, d_t_inv, coef, even_odd, g);
}

void bridge_cuda_clover_leaves(
    double* d_m, const double* d_u, const double* d_b_lo, const double* d_b_hi, const BridgeCudaGaugeLinkDims* dims,
    cudaStream_t stream)
{
    const auto g = bridge_cuda::gauge::geometry(dims);
    bridge_cuda::clover_links::clover_leaves_kernel<<<bridge_cuda::grid_size_for(4 * static_cast<size_t>(g.vol), BLOCK_SIZE), BLOCK_SIZE, 0, stream>>>(
        d_m, d_u, d_b_lo, d_b_hi, g);
}

} // extern "C"
