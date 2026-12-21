#include "multigrid/coarse_op.cuh"
#include "bridge_cuda.h"
#include "base/alloc.cuh"

namespace {
    constexpr int BLOCK_SIZE = 256;

    // One pass of the coarse operator (coarse_apply_kernel, with or without the hops), its shared
    // memory allowed above the default 48 kB where dim asks for it.
    template <typename Float, bool Hops>
    void coarse_apply_launch_as(Float* d_out, const Float* d_base, const Float* d_diag_of, const Float* d_hops_of,
                               const Float* d_diag, const Float* d_links, const Float* d_inverse,
                               const unsigned* d_neighbor_sites, const unsigned* d_odd,
                               int n_coarse, int dim, int even_odd, int minus, int gamma5, int vectors,
                               const Float* d_neighbor_copies, int n_neighbor_copies,
                               const unsigned* d_sites, int n_sites, cudaStream_t stream)
    {
        // A list of no sites launches nothing (a grid of no blocks is an error). Only the pass
        // with the hops reads the list.
        const int blocks = (Hops && d_sites != nullptr) ? n_sites : n_coarse;
        if (blocks == 0) return;
        const size_t shared = bridge_cuda::coarse_apply_shared<Float>(dim, Hops);
        static bridge_cuda::Allowed allowed;
        bridge_cuda::allow_shared(bridge_cuda::coarse_apply_kernel<Float, Hops>, shared, allowed);
        dim3 grid(blocks, vectors);
        const int threads = bridge_cuda::WarpSize * bridge_cuda::coarse_apply_warps(dim);
        bridge_cuda::coarse_apply_kernel<Float, Hops><<<grid, threads, shared, stream>>>(
            d_out, d_base, d_diag_of, d_hops_of, d_diag, d_links, d_inverse, d_neighbor_sites, d_odd,
            n_coarse, dim, even_odd, minus ? -1 : 1, gamma5, d_neighbor_copies, n_neighbor_copies, d_sites);
    }

    // The exact adjoint of a coarse operator applied from its own blocks (coarse_adjoint_apply_kernel),
    // its shared memory allowed above the default 48 kB where dim asks for it.
    template <typename Float>
    void coarse_adjoint_apply_launch(Float* d_out, const Float* d_v, const Float* d_diag, const Float* d_links,
                                    const unsigned* d_from, int n_coarse, int dim, int vectors,
                                    cudaStream_t stream)
    {
        const size_t shared = bridge_cuda::coarse_adjoint_apply_shared<Float>(dim);
        static bridge_cuda::Allowed allowed;
        bridge_cuda::allow_shared(bridge_cuda::coarse_adjoint_apply_kernel<Float>, shared, allowed);
        dim3 grid(n_coarse, vectors);
        const int threads = bridge_cuda::WarpSize * bridge_cuda::coarse_apply_warps(dim);
        bridge_cuda::coarse_adjoint_apply_kernel<Float><<<grid, threads, shared, stream>>>(
            d_out, d_v, d_diag, d_links, d_from, n_coarse, dim);
    }

    template <typename Float>
    void coarse_apply_launch(Float* d_out, const Float* d_base, const Float* d_diag_of, const Float* d_hops_of,
                            const Float* d_diag, const Float* d_links, const Float* d_inverse,
                            const unsigned* d_neighbor_sites, const unsigned* d_odd,
                            int n_coarse, int dim, int even_odd, int minus, int gamma5, int vectors,
                            cudaStream_t stream, const Float* d_neighbor_copies = nullptr, int n_neighbor_copies = 0,
                            const unsigned* d_sites = nullptr, int n_sites = 0)
    {
        if (d_hops_of != nullptr) {
            coarse_apply_launch_as<Float, true>(d_out, d_base, d_diag_of, d_hops_of, d_diag, d_links, d_inverse,
                                               d_neighbor_sites, d_odd, n_coarse, dim, even_odd, minus, gamma5, vectors,
                                               d_neighbor_copies, n_neighbor_copies, d_sites, n_sites, stream);
        } else {
            coarse_apply_launch_as<Float, false>(d_out, d_base, d_diag_of, d_hops_of, d_diag, d_links, d_inverse,
                                                d_neighbor_sites, d_odd, n_coarse, dim, even_odd, minus, gamma5, vectors,
                                                d_neighbor_copies, n_neighbor_copies, d_sites, n_sites, stream);
        }
    }
}

extern "C" {

void bridge_cuda_coarse_apply_f32(
    float* d_out, const float* d_base, const float* d_diag_of, const float* d_hops_of,
    const float* d_diag, const float* d_links, const float* d_inverse,
    const unsigned* d_neighbor_sites, const unsigned* d_odd,
    int n_coarse, int dim, int even_odd, int minus, int gamma5, int vectors, cudaStream_t stream)
{
    coarse_apply_launch<float>(d_out, d_base, d_diag_of, d_hops_of, d_diag, d_links, d_inverse,
                              d_neighbor_sites, d_odd, n_coarse, dim, even_odd, minus, gamma5, vectors, stream);
}

void bridge_cuda_coarse_apply_comm_f32(
    float* d_out, const float* d_base, const float* d_diag_of, const float* d_hops_of,
    const float* d_diag, const float* d_links, const float* d_inverse,
    const unsigned* d_neighbor_sites, const unsigned* d_odd,
    int n_coarse, int dim, int even_odd, int minus, int gamma5, int vectors,
    const float* d_neighbor_copies, int n_neighbor_copies, const unsigned* d_sites, int n_sites,
    cudaStream_t stream)
{
    coarse_apply_launch<float>(d_out, d_base, d_diag_of, d_hops_of, d_diag, d_links, d_inverse,
                              d_neighbor_sites, d_odd, n_coarse, dim, even_odd, minus, gamma5, vectors, stream,
                              d_neighbor_copies, n_neighbor_copies, d_sites, n_sites);
}

void bridge_cuda_coarse_gather_f32(float* d_buf, const float* d_field, const unsigned* d_sites, int n, int n_coarse,
                                  int dim, int vectors, cudaStream_t stream)
{
    if (n == 0) return;
    dim3 grid(bridge_cuda::grid_size_for(static_cast<size_t>(n) * dim, BLOCK_SIZE), vectors);
    bridge_cuda::coarse_gather_kernel<float><<<grid, BLOCK_SIZE, 0, stream>>>(d_buf, d_field, d_sites, n, n_coarse, dim);
}

void bridge_cuda_coarse_place_f32(float* d_neighbor_copies, const float* d_buf, int first, int n, int n_neighbor_copies, int dim, int vectors,
                                 cudaStream_t stream)
{
    if (n == 0) return;
    dim3 grid(bridge_cuda::grid_size_for(static_cast<size_t>(n) * dim, BLOCK_SIZE), vectors);
    bridge_cuda::coarse_place_kernel<float><<<grid, BLOCK_SIZE, 0, stream>>>(d_neighbor_copies, d_buf, first, n, n_neighbor_copies, dim);
}

void bridge_cuda_coarse_gamma5_f32(float* d_v, int n_coarse, int dim, int vectors, cudaStream_t stream)
{
    dim3 grid(bridge_cuda::grid_size_for(static_cast<size_t>(n_coarse) * dim, BLOCK_SIZE), vectors);
    bridge_cuda::coarse_gamma5_kernel<float><<<grid, BLOCK_SIZE, 0, stream>>>(d_v, n_coarse, dim);
}

void bridge_cuda_coarse_apply_f64(
    double* d_out, const double* d_base, const double* d_diag_of, const double* d_hops_of,
    const double* d_diag, const double* d_links, const double* d_inverse,
    const unsigned* d_neighbor_sites, const unsigned* d_odd,
    int n_coarse, int dim, int even_odd, int minus, int gamma5, int vectors, cudaStream_t stream)
{
    coarse_apply_launch<double>(d_out, d_base, d_diag_of, d_hops_of, d_diag, d_links, d_inverse,
                               d_neighbor_sites, d_odd, n_coarse, dim, even_odd, minus, gamma5, vectors, stream);
}

void bridge_cuda_coarse_apply_comm_f64(
    double* d_out, const double* d_base, const double* d_diag_of, const double* d_hops_of,
    const double* d_diag, const double* d_links, const double* d_inverse,
    const unsigned* d_neighbor_sites, const unsigned* d_odd,
    int n_coarse, int dim, int even_odd, int minus, int gamma5, int vectors,
    const double* d_neighbor_copies, int n_neighbor_copies, const unsigned* d_sites, int n_sites,
    cudaStream_t stream)
{
    coarse_apply_launch<double>(d_out, d_base, d_diag_of, d_hops_of, d_diag, d_links, d_inverse,
                              d_neighbor_sites, d_odd, n_coarse, dim, even_odd, minus, gamma5, vectors, stream,
                              d_neighbor_copies, n_neighbor_copies, d_sites, n_sites);
}

void bridge_cuda_coarse_gather_f64(double* d_buf, const double* d_field, const unsigned* d_sites, int n, int n_coarse,
                                  int dim, int vectors, cudaStream_t stream)
{
    if (n == 0) return;
    dim3 grid(bridge_cuda::grid_size_for(static_cast<size_t>(n) * dim, BLOCK_SIZE), vectors);
    bridge_cuda::coarse_gather_kernel<double><<<grid, BLOCK_SIZE, 0, stream>>>(d_buf, d_field, d_sites, n, n_coarse, dim);
}

void bridge_cuda_coarse_place_f64(double* d_neighbor_copies, const double* d_buf, int first, int n, int n_neighbor_copies, int dim, int vectors,
                                 cudaStream_t stream)
{
    if (n == 0) return;
    dim3 grid(bridge_cuda::grid_size_for(static_cast<size_t>(n) * dim, BLOCK_SIZE), vectors);
    bridge_cuda::coarse_place_kernel<double><<<grid, BLOCK_SIZE, 0, stream>>>(d_neighbor_copies, d_buf, first, n, n_neighbor_copies, dim);
}

void bridge_cuda_coarse_gamma5_f64(double* d_v, int n_coarse, int dim, int vectors, cudaStream_t stream)
{
    dim3 grid(bridge_cuda::grid_size_for(static_cast<size_t>(n_coarse) * dim, BLOCK_SIZE), vectors);
    bridge_cuda::coarse_gamma5_kernel<double><<<grid, BLOCK_SIZE, 0, stream>>>(d_v, n_coarse, dim);
}

void bridge_cuda_coarse_unit_vectors_f32(float* d_v, int n_coarse, int dim, int first, int vectors, cudaStream_t stream)
{
    dim3 grid(bridge_cuda::grid_size_for(static_cast<size_t>(n_coarse) * dim, BLOCK_SIZE), vectors);
    bridge_cuda::coarse_unit_vectors_kernel<float><<<grid, BLOCK_SIZE, 0, stream>>>(d_v, n_coarse, dim, first);
}

void bridge_cuda_coarse_unit_vectors_f64(double* d_v, int n_coarse, int dim, int first, int vectors, cudaStream_t stream)
{
    dim3 grid(bridge_cuda::grid_size_for(static_cast<size_t>(n_coarse) * dim, BLOCK_SIZE), vectors);
    bridge_cuda::coarse_unit_vectors_kernel<double><<<grid, BLOCK_SIZE, 0, stream>>>(d_v, n_coarse, dim, first);
}

void bridge_cuda_coarse_store_columns_f32(void* d_target, int target_single, const float* d_c, int n_coarse, int dim, int first, int vectors, cudaStream_t stream)
{
    dim3 grid(bridge_cuda::grid_size_for(static_cast<size_t>(n_coarse) * dim, BLOCK_SIZE), vectors);
    if (target_single)
        bridge_cuda::coarse_store_columns_kernel<float, float><<<grid, BLOCK_SIZE, 0, stream>>>(static_cast<float*>(d_target), d_c, n_coarse, dim, first);
    else
        bridge_cuda::coarse_store_columns_kernel<float, double><<<grid, BLOCK_SIZE, 0, stream>>>(static_cast<double*>(d_target), d_c, n_coarse, dim, first);
}

void bridge_cuda_coarse_store_columns_f64(void* d_target, int target_single, const double* d_c, int n_coarse, int dim, int first, int vectors, cudaStream_t stream)
{
    dim3 grid(bridge_cuda::grid_size_for(static_cast<size_t>(n_coarse) * dim, BLOCK_SIZE), vectors);
    if (target_single)
        bridge_cuda::coarse_store_columns_kernel<double, float><<<grid, BLOCK_SIZE, 0, stream>>>(static_cast<float*>(d_target), d_c, n_coarse, dim, first);
    else
        bridge_cuda::coarse_store_columns_kernel<double, double><<<grid, BLOCK_SIZE, 0, stream>>>(static_cast<double*>(d_target), d_c, n_coarse, dim, first);
}

void bridge_cuda_coarse_adjoint_apply_f32(float* d_out, const float* d_v, const float* d_diag, const float* d_links,
                                         const unsigned* d_from, int n_coarse, int dim, int vectors, cudaStream_t stream)
{
    coarse_adjoint_apply_launch<float>(d_out, d_v, d_diag, d_links, d_from, n_coarse, dim, vectors, stream);
}

void bridge_cuda_coarse_adjoint_apply_f64(double* d_out, const double* d_v, const double* d_diag, const double* d_links,
                                         const unsigned* d_from, int n_coarse, int dim, int vectors, cudaStream_t stream)
{
    coarse_adjoint_apply_launch<double>(d_out, d_v, d_diag, d_links, d_from, n_coarse, dim, vectors, stream);
}

void bridge_cuda_coarse_adjoint_assemble_f32(float* d_out, const float* d_m, const unsigned* d_from, int dirs, int n_coarse, int dim, cudaStream_t stream)
{
    const size_t entries = static_cast<size_t>(dim) * dim * n_coarse * dirs;
    bridge_cuda::coarse_adjoint_assemble_kernel<float><<<bridge_cuda::grid_size_for(entries, BLOCK_SIZE), BLOCK_SIZE, 0, stream>>>(d_out, d_m, d_from, dirs, n_coarse, dim);
}

void bridge_cuda_coarse_adjoint_assemble_f64(double* d_out, const double* d_m, const unsigned* d_from, int dirs, int n_coarse, int dim, cudaStream_t stream)
{
    const size_t entries = static_cast<size_t>(dim) * dim * n_coarse * dirs;
    bridge_cuda::coarse_adjoint_assemble_kernel<double><<<bridge_cuda::grid_size_for(entries, BLOCK_SIZE), BLOCK_SIZE, 0, stream>>>(d_out, d_m, d_from, dirs, n_coarse, dim);
}

} // extern "C"
