#include "multigrid/levels.cuh"
#include "bridge_cuda.h"
#include <algorithm>

namespace {
    constexpr int BLOCK_SIZE = 256;

    inline int blocks_for(int n) { return (n + BLOCK_SIZE - 1) / BLOCK_SIZE; }
    // The blocks of a launch over n elements by GridStride, capped (a thread may take several).
    inline int get_grid_size(size_t n) { return static_cast<int>(std::min<size_t>((n + BLOCK_SIZE - 1) / BLOCK_SIZE, 1024)); }

    template <typename Float>
    void restrict_any(Float* d_out, const Float* d_v, const Float* d_q, const unsigned* d_members,
                      int n_blocks, int nq, int block_volume, int n_parent, int pd, int vectors, cudaStream_t stream)
    {
        dim3 grid(blocks_for(n_blocks * nq * bridge_cuda::WarpSize), vectors);
        bridge_cuda::level_restrict_kernel<Float><<<grid, BLOCK_SIZE, 0, stream>>>(
            d_out, d_v, d_q, d_members, n_blocks, nq, block_volume, n_parent, pd);
    }

    template <typename Float>
    void prolong_any(Float* d_out, const Float* d_y, const Float* d_q, const unsigned* d_owner,
                     int n_blocks, int nq, int block_volume, int n_parent, int pd, int add, int vectors,
                     cudaStream_t stream)
    {
        dim3 grid(blocks_for(n_parent * pd), vectors);
        bridge_cuda::level_prolong_kernel<Float><<<grid, BLOCK_SIZE, 0, stream>>>(
            d_out, d_y, d_q, d_owner, n_blocks, nq, block_volume, n_parent, pd, add);
    }

    template <typename Float>
    void basis_any(double* d_q, const Float* d_tests, const unsigned* d_members,
                   int n_blocks, int test_vectors, int block_volume, int n_parent, int pd, cudaStream_t stream)
    {
        bridge_cuda::level_basis_kernel<Float><<<2 * n_blocks, bridge_cuda::LevelThreads, 0, stream>>>(
            d_q, d_tests, d_members, test_vectors, block_volume, n_parent, pd);
    }

    template <typename Float>
    void sources_any(Float* d_e, const unsigned* d_color, unsigned color, int n_sites, int nq,
                     cudaStream_t stream)
    {
        dim3 grid(blocks_for(n_sites * nq), nq);
        bridge_cuda::level_sources_kernel<Float><<<grid, BLOCK_SIZE, 0, stream>>>(
            d_e, d_color, color, n_sites, nq);
    }

    template <typename Float>
    void probe_any(double* d_diag, double* d_links, const Float* d_r, const unsigned* d_color,
                   const unsigned* d_neighbor_sites, unsigned color, unsigned used, int n_sites, int nq,
                   cudaStream_t stream)
    {
        dim3 grid(blocks_for(n_sites * nq), nq);
        bridge_cuda::level_probe_kernel<Float><<<grid, BLOCK_SIZE, 0, stream>>>(
            d_diag, d_links, d_r, d_color, d_neighbor_sites, color, used, n_sites, nq);
    }
}

extern "C" {

#define LEVEL_FUNCTIONS(SUFFIX, Float)                                                          \
void bridge_cuda_level_restrict_##SUFFIX(                                                        \
    Float* d_out, const Float* d_v, const Float* d_q, const unsigned* d_members,                \
    int n_blocks, int nq, int block_volume, int n_parent, int pd, int vectors, cudaStream_t stream)       \
{                                                                                               \
    restrict_any<Float>(d_out, d_v, d_q, d_members, n_blocks, nq, block_volume, n_parent, pd, vectors, stream); \
}                                                                                               \
void bridge_cuda_level_prolong_##SUFFIX(                                                         \
    Float* d_out, const Float* d_y, const Float* d_q, const unsigned* d_owner,                  \
    int n_blocks, int nq, int block_volume, int n_parent, int pd, int add, int vectors, cudaStream_t stream) \
{                                                                                               \
    prolong_any<Float>(d_out, d_y, d_q, d_owner, n_blocks, nq, block_volume, n_parent, pd, add, vectors, stream); \
}                                                                                               \
void bridge_cuda_level_basis_##SUFFIX(                                                           \
    double* d_q, const Float* d_tests, const unsigned* d_members,                               \
    int n_blocks, int test_vectors, int block_volume, int n_parent, int pd, cudaStream_t stream)                   \
{                                                                                               \
    basis_any<Float>(d_q, d_tests, d_members, n_blocks, test_vectors, block_volume, n_parent, pd, stream);         \
}                                                                                               \
void bridge_cuda_level_sources_##SUFFIX(                                                         \
    Float* d_e, const unsigned* d_color, unsigned color, int n_sites, int nq, cudaStream_t stream) \
{                                                                                               \
    sources_any<Float>(d_e, d_color, color, n_sites, nq, stream);                             \
}                                                                                               \
void bridge_cuda_level_probe_##SUFFIX(                                                           \
    double* d_diag, double* d_links, const Float* d_r, const unsigned* d_color,                \
    const unsigned* d_neighbor_sites, unsigned color, unsigned used, int n_sites, int nq,          \
    cudaStream_t stream)                                                                        \
{                                                                                               \
    probe_any<Float>(d_diag, d_links, d_r, d_color, d_neighbor_sites, color, used, n_sites, nq, stream); \
}

LEVEL_FUNCTIONS(f32, float)
LEVEL_FUNCTIONS(f64, double)

void bridge_cuda_dense_apply_f32(float* d_out, const float* d_r, const float* d_m, int n, int vectors, cudaStream_t stream)
{
    dim3 grid(blocks_for(n), vectors);
    bridge_cuda::dense_apply_kernel<float><<<grid, BLOCK_SIZE, 0, stream>>>(d_out, d_r, d_m, n);
}

void bridge_cuda_dense_apply_f64(double* d_out, const double* d_r, const double* d_m, int n, int vectors, cudaStream_t stream)
{
    dim3 grid(blocks_for(n), vectors);
    bridge_cuda::dense_apply_kernel<double><<<grid, BLOCK_SIZE, 0, stream>>>(d_out, d_r, d_m, n);
}

void bridge_cuda_coarse_adjoint_f32(float* d_out, const float* d_m, const unsigned* d_from, int dirs, int n_coarse, int dim, cudaStream_t stream)
{
    const size_t entries = static_cast<size_t>(dim) * dim * n_coarse * dirs;
    bridge_cuda::coarse_adjoint_kernel<float><<<get_grid_size(entries), BLOCK_SIZE, 0, stream>>>(d_out, d_m, d_from, dirs, n_coarse, dim);
}

void bridge_cuda_coarse_adjoint_f64(double* d_out, const double* d_m, const unsigned* d_from, int dirs, int n_coarse, int dim, cudaStream_t stream)
{
    const size_t entries = static_cast<size_t>(dim) * dim * n_coarse * dirs;
    bridge_cuda::coarse_adjoint_kernel<double><<<get_grid_size(entries), BLOCK_SIZE, 0, stream>>>(d_out, d_m, d_from, dirs, n_coarse, dim);
}

void bridge_cuda_level_dense(
    double* d_dense, const double* d_diag, const double* d_links, const unsigned* d_neighbor_sites,
    unsigned used, int n_sites, int nq, cudaStream_t stream)
{
    bridge_cuda::level_dense_kernel<<<get_grid_size(static_cast<size_t>(n_sites) * nq), BLOCK_SIZE, 0, stream>>>(
        d_dense, d_diag, d_links, d_neighbor_sites, used, n_sites, nq);
}

} // extern "C"
