#include "gauge/stout.cuh"
#include "bridge_cuda.h"

namespace {
    constexpr int BLOCK_SIZE = 128;
}

extern "C" {

void bridge_cuda_stout_step(double* d_v, const double* d_u, const BridgeCudaGaugeLinkDims* dims, const double* rho, cudaStream_t stream)
{
    const auto g = bridge_cuda::gauge::geometry(dims, rho);
    bridge_cuda::gauge::stout_step_kernel<<<bridge_cuda::grid_size_for(4 * static_cast<size_t>(g.vol), BLOCK_SIZE), BLOCK_SIZE, 0, stream>>>(d_v, d_u, g);
}

void bridge_cuda_stout_chain_local(
    double* d_sigma, double* d_itheta, const double* d_sigma_prime, const double* d_u,
    const BridgeCudaGaugeLinkDims* dims, const double* rho, cudaStream_t stream)
{
    const auto g = bridge_cuda::gauge::geometry(dims, rho);
    const int blocks = bridge_cuda::grid_size_for(4 * static_cast<size_t>(g.vol), BLOCK_SIZE);
    bridge_cuda::gauge::stout_chain_local_kernel<<<blocks, BLOCK_SIZE, 0, stream>>>(d_sigma, d_itheta, d_sigma_prime, d_u, g);
}

void bridge_cuda_stout_chain_staples(
    double* d_sigma, const double* d_u, const double* d_itheta,
    const BridgeCudaGaugeLinkDims* dims, const double* rho, cudaStream_t stream)
{
    const auto g = bridge_cuda::gauge::geometry(dims, rho);
    const int blocks = bridge_cuda::grid_size_for(4 * static_cast<size_t>(g.vol), BLOCK_SIZE);
    bridge_cuda::gauge::stout_chain_staples_kernel<<<blocks, BLOCK_SIZE, 0, stream>>>(d_sigma, d_u, d_itheta, g);
}

} // extern "C"
