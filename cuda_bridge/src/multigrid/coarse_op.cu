#include "multigrid/coarse_op.cuh"
#include "bridge_cuda.h"
#include "base/alloc.cuh"

namespace {
    constexpr int BLOCK_SIZE = 256;

    // The most shared memory of a block that takes a group of vectors: two such blocks fit on a
    // multiprocessor of 164 kB.
    constexpr size_t MAX_GROUP_SHARED = 80 * 1024;

    // One pass of the coarse operator (coarse_apply_kernel, with or without the hops) on
    // `groups` groups of Vectors vectors, its shared memory allowed above the default 48 kB
    // where dim asks for it.
    template <typename Float, bool Hops, int Vectors, typename Stored>
    void coarse_apply_groups(Float* d_out, const Float* d_base, const Float* d_diag_of, const Float* d_hops_of,
                             const Stored* d_diag, const Stored* d_links, const Stored* d_inverse,
                             const unsigned* d_neighbor_sites, const unsigned* d_odd,
                             int n_coarse, int dim, int even_odd, int minus, int gamma5, int groups,
                             const Float* d_neighbor_copies, int n_neighbor_copies,
                             const unsigned* d_sites, int n_sites, bridge_cuda::CoarseScales scales, cudaStream_t stream)
    {
        // A list of no sites launches nothing (a grid of no blocks is an error). Only the pass
        // with the hops reads the list.
        const int blocks = (Hops && d_sites != nullptr) ? n_sites : n_coarse;
        if (blocks == 0 || groups == 0) return;
        const size_t shared = bridge_cuda::coarse_apply_shared<Float>(dim, Hops, Vectors);
        static bridge_cuda::Allowed allowed;
        bridge_cuda::allow_shared(bridge_cuda::coarse_apply_kernel<Float, Hops, Vectors, Stored>, shared, allowed);
        dim3 grid(blocks, groups);
        const int threads = bridge_cuda::WarpSize * bridge_cuda::coarse_apply_warps(dim);
        bridge_cuda::coarse_apply_kernel<Float, Hops, Vectors, Stored><<<grid, threads, shared, stream>>>(
            d_out, d_base, d_diag_of, d_hops_of, d_diag, d_links, d_inverse, d_neighbor_sites, d_odd,
            n_coarse, dim, even_odd, minus ? -1 : 1, gamma5, d_neighbor_copies, n_neighbor_copies, d_sites, scales);
    }

    // The pass on all vectors: as many as fill groups of CoarseApplyVectors, which read the
    // matrices once a group, and the others one by one.
    template <typename Float, bool Hops, typename Stored>
    void coarse_apply_launch_as(Float* d_out, const Float* d_base, const Float* d_diag_of, const Float* d_hops_of,
                               const Stored* d_diag, const Stored* d_links, const Stored* d_inverse,
                               const unsigned* d_neighbor_sites, const unsigned* d_odd,
                               int n_coarse, int dim, int even_odd, int minus, int gamma5, int vectors,
                               const Float* d_neighbor_copies, int n_neighbor_copies,
                               const unsigned* d_sites, int n_sites, bridge_cuda::CoarseScales scales, cudaStream_t stream)
    {
        constexpr int Group = bridge_cuda::CoarseApplyVectors;
        const bool fits = bridge_cuda::coarse_apply_shared<Float>(dim, Hops, Group) <= MAX_GROUP_SHARED;
        const int groups = fits ? vectors / Group : 0;
        coarse_apply_groups<Float, Hops, Group, Stored>(
            d_out, d_base, d_diag_of, d_hops_of, d_diag, d_links, d_inverse, d_neighbor_sites, d_odd,
            n_coarse, dim, even_odd, minus, gamma5, groups, d_neighbor_copies, n_neighbor_copies, d_sites, n_sites, scales, stream);

        // The fields from the first vector that is left on.
        const size_t done = static_cast<size_t>(groups) * Group;
        const size_t skip = done * bridge_cuda::complex_field_reals(n_coarse, dim);
        const size_t skip_copies = done * bridge_cuda::complex_field_reals(n_neighbor_copies, dim);
        auto rest = [](const Float* d_field, size_t reals) { return d_field ? d_field + reals : nullptr; };
        coarse_apply_groups<Float, Hops, 1, Stored>(
            d_out + skip, rest(d_base, skip), rest(d_diag_of, skip), rest(d_hops_of, skip),
            d_diag, d_links, d_inverse, d_neighbor_sites, d_odd,
            n_coarse, dim, even_odd, minus, gamma5, vectors - static_cast<int>(done),
            rest(d_neighbor_copies, skip_copies), n_neighbor_copies, d_sites, n_sites, scales, stream);
    }

    // The exact adjoint of a coarse operator applied from its own blocks (coarse_adjoint_apply_kernel),
    // its shared memory allowed above the default 48 kB where dim asks for it.
    template <typename Float, typename Stored>
    void coarse_adjoint_apply_launch(Float* d_out, const Float* d_v, const Stored* d_diag, const Stored* d_links,
                                    const unsigned* d_from, int n_coarse, int dim, int vectors,
                                    cudaStream_t stream, bridge_cuda::CoarseScales scales = {})
    {
        const size_t shared = bridge_cuda::coarse_adjoint_apply_shared<Float, Stored>(dim);
        static bridge_cuda::Allowed allowed;
        bridge_cuda::allow_shared(bridge_cuda::coarse_adjoint_apply_kernel<Float, Stored>, shared, allowed);
        dim3 grid(n_coarse, vectors);
        const int threads = bridge_cuda::WarpSize * bridge_cuda::coarse_apply_warps(dim);
        bridge_cuda::coarse_adjoint_apply_kernel<Float, Stored><<<grid, threads, shared, stream>>>(
            d_out, d_v, d_diag, d_links, d_from, n_coarse, dim, scales);
    }

    template <typename Float, typename Stored>
    void coarse_apply_launch(Float* d_out, const Float* d_base, const Float* d_diag_of, const Float* d_hops_of,
                            const Stored* d_diag, const Stored* d_links, const Stored* d_inverse,
                            const unsigned* d_neighbor_sites, const unsigned* d_odd,
                            int n_coarse, int dim, int even_odd, int minus, int gamma5, int vectors,
                            cudaStream_t stream, const Float* d_neighbor_copies = nullptr, int n_neighbor_copies = 0,
                            const unsigned* d_sites = nullptr, int n_sites = 0,
                            bridge_cuda::CoarseScales scales = {})
    {
        if (d_hops_of != nullptr) {
            coarse_apply_launch_as<Float, true, Stored>(d_out, d_base, d_diag_of, d_hops_of, d_diag, d_links, d_inverse,
                                               d_neighbor_sites, d_odd, n_coarse, dim, even_odd, minus, gamma5, vectors,
                                               d_neighbor_copies, n_neighbor_copies, d_sites, n_sites, scales, stream);
        } else {
            coarse_apply_launch_as<Float, false, Stored>(d_out, d_base, d_diag_of, d_hops_of, d_diag, d_links, d_inverse,
                                                d_neighbor_sites, d_odd, n_coarse, dim, even_odd, minus, gamma5, vectors,
                                                d_neighbor_copies, n_neighbor_copies, d_sites, n_sites, scales, stream);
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
    coarse_apply_launch<float, float>(d_out, d_base, d_diag_of, d_hops_of, d_diag, d_links, d_inverse,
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
    coarse_apply_launch<float, float>(d_out, d_base, d_diag_of, d_hops_of, d_diag, d_links, d_inverse,
                              d_neighbor_sites, d_odd, n_coarse, dim, even_odd, minus, gamma5, vectors, stream,
                              d_neighbor_copies, n_neighbor_copies, d_sites, n_sites);
}

void bridge_cuda_coarse_apply_half_f32(
    float* d_out, const float* d_base, const float* d_diag_of, const float* d_hops_of,
    const void* d_diag, const void* d_links, const void* d_inverse, const float* scales,
    const unsigned* d_neighbor_sites, const unsigned* d_odd,
    int n_coarse, int dim, int even_odd, int minus, int gamma5, int vectors,
    const float* d_neighbor_copies, int n_neighbor_copies, const unsigned* d_sites, int n_sites,
    cudaStream_t stream)
{
    const bridge_cuda::CoarseScales by{scales[0], scales[1], scales[2]};
    coarse_apply_launch<float, __half>(
        d_out, d_base, d_diag_of, d_hops_of,
        static_cast<const __half*>(d_diag), static_cast<const __half*>(d_links), static_cast<const __half*>(d_inverse),
        d_neighbor_sites, d_odd, n_coarse, dim, even_odd, minus, gamma5, vectors, stream,
        d_neighbor_copies, n_neighbor_copies, d_sites, n_sites, by);
}

void bridge_cuda_coarse_adjoint_apply_half_f32(
    float* d_out, const float* d_v, const void* d_diag, const void* d_links, const float* scales,
    const unsigned* d_from, int n_coarse, int dim, int vectors, cudaStream_t stream)
{
    const bridge_cuda::CoarseScales by{scales[0], scales[1], scales[2]};
    coarse_adjoint_apply_launch<float, __half>(
        d_out, d_v, static_cast<const __half*>(d_diag), static_cast<const __half*>(d_links),
        d_from, n_coarse, dim, vectors, stream, by);
}

void bridge_cuda_coarse_largest_f32(unsigned* d_largest, const float* d_x, size_t n, cudaStream_t stream)
{
    cudaMemsetAsync(d_largest, 0, sizeof(unsigned), stream);
    if (n == 0) return;
    bridge_cuda::coarse_largest_kernel<<<bridge_cuda::grid_size_for(n, BLOCK_SIZE), BLOCK_SIZE, 0, stream>>>(d_largest, d_x, n);
}

void bridge_cuda_coarse_to_half_f32(void* d_out, const float* d_x, float scale, size_t n, cudaStream_t stream)
{
    if (n == 0) return;
    bridge_cuda::coarse_to_half_kernel<<<bridge_cuda::grid_size_for(n, BLOCK_SIZE), BLOCK_SIZE, 0, stream>>>(
        static_cast<__half*>(d_out), d_x, scale, n);
}

void bridge_cuda_coarse_from_half_f32(float* d_out, const void* d_x, float scale, size_t n, cudaStream_t stream)
{
    if (n == 0) return;
    bridge_cuda::coarse_from_half_kernel<<<bridge_cuda::grid_size_for(n, BLOCK_SIZE), BLOCK_SIZE, 0, stream>>>(
        d_out, static_cast<const __half*>(d_x), scale, n);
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
    coarse_apply_launch<double, double>(d_out, d_base, d_diag_of, d_hops_of, d_diag, d_links, d_inverse,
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
    coarse_apply_launch<double, double>(d_out, d_base, d_diag_of, d_hops_of, d_diag, d_links, d_inverse,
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
    coarse_adjoint_apply_launch<float, float>(d_out, d_v, d_diag, d_links, d_from, n_coarse, dim, vectors, stream);
}

void bridge_cuda_coarse_adjoint_apply_f64(double* d_out, const double* d_v, const double* d_diag, const double* d_links,
                                         const unsigned* d_from, int n_coarse, int dim, int vectors, cudaStream_t stream)
{
    coarse_adjoint_apply_launch<double, double>(d_out, d_v, d_diag, d_links, d_from, n_coarse, dim, vectors, stream);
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
