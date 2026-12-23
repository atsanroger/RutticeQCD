#include "gauge/links.cuh"
#include "bridge_cuda.h"

namespace {
    constexpr int BLOCK_SIZE = 128;
}

extern "C" {

void bridge_cuda_links_extend(double* d_ext, const double* d_local, const BridgeCudaGaugeLinkDims* dims, cudaStream_t stream)
{
    const auto g = bridge_cuda::gauge::geometry(dims);
    bridge_cuda::gauge::links_extend_kernel<<<bridge_cuda::grid_size_for(static_cast<size_t>(g.vol), BLOCK_SIZE), BLOCK_SIZE, 0, stream>>>(d_ext, d_local, g);
}

void bridge_cuda_links_comm_layers(double* d_buf, double* d_ext, int mu, int first, int pack, const BridgeCudaGaugeLinkDims* dims, cudaStream_t stream)
{
    const auto g = bridge_cuda::gauge::geometry(dims);
    size_t sites = static_cast<size_t>(g.depth[mu]);
    for (int nu = 0; nu < bridge_cuda::NDim; ++nu) if (nu != mu) sites *= g.dims[nu];
    bridge_cuda::gauge::links_comm_layers_kernel<<<bridge_cuda::grid_size_for(sites, BLOCK_SIZE), BLOCK_SIZE, 0, stream>>>(d_buf, d_ext, mu, first, pack, g);
}

void bridge_cuda_links_axpy(double* d_y, double a, const double* d_x, size_t n, cudaStream_t stream)
{
    bridge_cuda::gauge::links_axpy_kernel<<<bridge_cuda::grid_size_for(n, BLOCK_SIZE), BLOCK_SIZE, 0, stream>>>(d_y, a, d_x, n);
}

void bridge_cuda_links_exp_update(double* d_u, const double* d_p, double eps, int order, int vol, cudaStream_t stream)
{
    bridge_cuda::gauge::links_exp_update_kernel<<<bridge_cuda::grid_size_for(4 * static_cast<size_t>(vol), BLOCK_SIZE), BLOCK_SIZE, 0, stream>>>(d_u, d_p, eps, order, vol);
}

void bridge_cuda_links_traceless_antihermitian(double* d_out, const double* d_m, double coef, int vol, cudaStream_t stream)
{
    bridge_cuda::gauge::links_traceless_antihermitian_kernel<<<bridge_cuda::grid_size_for(4 * static_cast<size_t>(vol), BLOCK_SIZE), BLOCK_SIZE, 0, stream>>>(d_out, d_m, coef, vol);
}

void bridge_cuda_links_mul(double* d_out, const double* d_a, const double* d_b, int adjoint_a, int vol, cudaStream_t stream)
{
    bridge_cuda::gauge::links_mul_kernel<<<bridge_cuda::grid_size_for(4 * static_cast<size_t>(vol), BLOCK_SIZE), BLOCK_SIZE, 0, stream>>>(d_out, d_a, d_b, adjoint_a, vol);
}

void bridge_cuda_gauge_force(double* d_f, const double* d_u, double beta, double c_plaq, double c_rect, const BridgeCudaGaugeLinkDims* dims, cudaStream_t stream)
{
    const auto g = bridge_cuda::gauge::geometry(dims);
    bridge_cuda::gauge::gauge_force_kernel<<<bridge_cuda::grid_size_for(4 * static_cast<size_t>(g.vol), BLOCK_SIZE), BLOCK_SIZE, 0, stream>>>(d_f, d_u, beta, c_plaq, c_rect, g);
}

void bridge_cuda_gauge_traces(double* d_plaq, double* d_rect, const double* d_u, int with_rect, const BridgeCudaGaugeLinkDims* dims, cudaStream_t stream)
{
    const auto g = bridge_cuda::gauge::geometry(dims);
    bridge_cuda::gauge::gauge_traces_kernel<<<bridge_cuda::grid_size_for(static_cast<size_t>(g.vol), BLOCK_SIZE), BLOCK_SIZE, 0, stream>>>(d_plaq, d_rect, d_u, with_rect, g);
}

void bridge_cuda_links_norm2(double* d_out, const double* d_m, int vol, cudaStream_t stream)
{
    bridge_cuda::gauge::links_norm2_kernel<<<bridge_cuda::grid_size_for(static_cast<size_t>(vol), BLOCK_SIZE), BLOCK_SIZE, 0, stream>>>(d_out, d_m, vol);
}

int bridge_cuda_links_su3_check_blocks(int vol)
{
    return bridge_cuda::grid_size_for(4 * static_cast<size_t>(vol), bridge_cuda::gauge::SU3CheckThreads);
}

void bridge_cuda_links_su3_check(double* d_deviation, double* d_link, const double* d_u, double tolerance, int vol, cudaStream_t stream)
{
    bridge_cuda::gauge::links_su3_check_kernel<<<bridge_cuda_links_su3_check_blocks(vol), bridge_cuda::gauge::SU3CheckThreads, 0, stream>>>(d_deviation, d_link, d_u, tolerance, vol);
}

void bridge_cuda_links_two_rows_f32(float* d_out, const double* d_u, int vol, cudaStream_t stream)
{
    bridge_cuda::gauge::links_two_rows_kernel<float><<<bridge_cuda::grid_size_for(static_cast<size_t>(vol), BLOCK_SIZE), BLOCK_SIZE, 0, stream>>>(d_out, d_u, vol);
}

void bridge_cuda_links_two_rows_f64(double* d_out, const double* d_u, int vol, cudaStream_t stream)
{
    bridge_cuda::gauge::links_two_rows_kernel<double><<<bridge_cuda::grid_size_for(static_cast<size_t>(vol), BLOCK_SIZE), BLOCK_SIZE, 0, stream>>>(d_out, d_u, vol);
}

} // extern "C"
