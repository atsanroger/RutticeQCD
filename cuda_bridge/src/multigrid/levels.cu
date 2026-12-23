#include "multigrid/levels.cuh"
#include "bridge_cuda.h"

namespace {
    constexpr int BLOCK_SIZE = 256;

    inline int blocks_for(int n) { return (n + BLOCK_SIZE - 1) / BLOCK_SIZE; }

    template <typename Float>
    void restrict_any(Float* d_out, const Float* d_v, const Float* d_q, const unsigned* d_members,
                      int n_blocks, int level_dim, int block_volume, int n_parent, int parent_dim, int vectors, cudaStream_t stream)
    {
        dim3 grid(blocks_for(n_blocks * level_dim * bridge_cuda::WarpSize), vectors);
        bridge_cuda::level_restrict_kernel<Float><<<grid, BLOCK_SIZE, 0, stream>>>(
            d_out, d_v, d_q, d_members, n_blocks, level_dim, block_volume, n_parent, parent_dim);
    }

    template <typename Float>
    void prolong_any(Float* d_out, const Float* d_y, const Float* d_q, const unsigned* d_owner,
                     int n_blocks, int level_dim, int block_volume, int n_parent, int parent_dim, int add, int vectors,
                     cudaStream_t stream)
    {
        dim3 grid(bridge_cuda::grid_size_for(static_cast<size_t>(n_parent) * parent_dim, BLOCK_SIZE), vectors);
        bridge_cuda::level_prolong_kernel<Float><<<grid, BLOCK_SIZE, 0, stream>>>(
            d_out, d_y, d_q, d_owner, n_blocks, level_dim, block_volume, n_parent, parent_dim, add);
    }

    template <typename Float>
    void basis_any(double* d_q, const Float* d_tests, const unsigned* d_members,
                   int n_blocks, int test_vectors, int block_volume, int n_parent, int parent_dim, cudaStream_t stream)
    {
        bridge_cuda::level_basis_kernel<Float><<<2 * n_blocks, bridge_cuda::LevelThreads, 0, stream>>>(
            d_q, d_tests, d_members, test_vectors, block_volume, n_parent, parent_dim);
    }

    template <typename Float>
    void sources_any(Float* d_e, const unsigned* d_graph_color, unsigned graph_color, int n_sites, int level_dim,
                     cudaStream_t stream)
    {
        dim3 grid(bridge_cuda::grid_size_for(static_cast<size_t>(n_sites) * level_dim, BLOCK_SIZE), level_dim);
        bridge_cuda::level_sources_kernel<Float><<<grid, BLOCK_SIZE, 0, stream>>>(
            d_e, d_graph_color, graph_color, n_sites, level_dim);
    }

    template <typename Float>
    void probe_any(double* d_diag, double* d_links, const Float* d_r, const unsigned* d_graph_color,
                   const unsigned* d_neighbor_sites, unsigned graph_color, unsigned used, int n_sites, int level_dim,
                   cudaStream_t stream)
    {
        dim3 grid(bridge_cuda::grid_size_for(static_cast<size_t>(n_sites) * level_dim, BLOCK_SIZE), level_dim);
        bridge_cuda::level_probe_kernel<Float><<<grid, BLOCK_SIZE, 0, stream>>>(
            d_diag, d_links, d_r, d_graph_color, d_neighbor_sites, graph_color, used, n_sites, level_dim);
    }
}

extern "C" {

#define LEVEL_FUNCTIONS(SUFFIX, Float)                                                          \
void bridge_cuda_level_restrict_##SUFFIX(                                                        \
    Float* d_out, const Float* d_v, const Float* d_q, const unsigned* d_members,                \
    int n_blocks, int level_dim, int block_volume, int n_parent, int parent_dim, int vectors, cudaStream_t stream)       \
{                                                                                               \
    restrict_any<Float>(d_out, d_v, d_q, d_members, n_blocks, level_dim, block_volume, n_parent, parent_dim, vectors, stream); \
}                                                                                               \
void bridge_cuda_level_prolong_##SUFFIX(                                                         \
    Float* d_out, const Float* d_y, const Float* d_q, const unsigned* d_owner,                  \
    int n_blocks, int level_dim, int block_volume, int n_parent, int parent_dim, int add, int vectors, cudaStream_t stream) \
{                                                                                               \
    prolong_any<Float>(d_out, d_y, d_q, d_owner, n_blocks, level_dim, block_volume, n_parent, parent_dim, add, vectors, stream); \
}                                                                                               \
void bridge_cuda_level_basis_##SUFFIX(                                                           \
    double* d_q, const Float* d_tests, const unsigned* d_members,                               \
    int n_blocks, int test_vectors, int block_volume, int n_parent, int parent_dim, cudaStream_t stream)                   \
{                                                                                               \
    basis_any<Float>(d_q, d_tests, d_members, n_blocks, test_vectors, block_volume, n_parent, parent_dim, stream);         \
}                                                                                               \
void bridge_cuda_level_sources_##SUFFIX(                                                         \
    Float* d_e, const unsigned* d_graph_color, unsigned graph_color, int n_sites, int level_dim, cudaStream_t stream) \
{                                                                                               \
    sources_any<Float>(d_e, d_graph_color, graph_color, n_sites, level_dim, stream);                             \
}                                                                                               \
void bridge_cuda_level_probe_##SUFFIX(                                                           \
    double* d_diag, double* d_links, const Float* d_r, const unsigned* d_graph_color,                \
    const unsigned* d_neighbor_sites, unsigned graph_color, unsigned used, int n_sites, int level_dim,          \
    cudaStream_t stream)                                                                        \
{                                                                                               \
    probe_any<Float>(d_diag, d_links, d_r, d_graph_color, d_neighbor_sites, graph_color, used, n_sites, level_dim, stream); \
}

LEVEL_FUNCTIONS(f32, float)
LEVEL_FUNCTIONS(f64, double)

void bridge_cuda_dense_apply_rows_f32(
    float* d_out, const float* d_r, const float* d_m, int rows, int n, int vectors, cudaStream_t stream)
{
    dim3 grid(bridge_cuda::grid_size_for(rows, BLOCK_SIZE), vectors);
    bridge_cuda::dense_apply_kernel<float><<<grid, BLOCK_SIZE, 0, stream>>>(d_out, d_r, d_m, rows, n);
}

void bridge_cuda_dense_apply_f32(float* d_out, const float* d_r, const float* d_m, int n, int vectors, cudaStream_t stream)
{
    bridge_cuda_dense_apply_rows_f32(d_out, d_r, d_m, n, n, vectors, stream);
}

void bridge_cuda_dense_apply_rows_f64(
    double* d_out, const double* d_r, const double* d_m, int rows, int n, int vectors, cudaStream_t stream)
{
    dim3 grid(bridge_cuda::grid_size_for(rows, BLOCK_SIZE), vectors);
    bridge_cuda::dense_apply_kernel<double><<<grid, BLOCK_SIZE, 0, stream>>>(d_out, d_r, d_m, rows, n);
}

void bridge_cuda_dense_apply_f64(double* d_out, const double* d_r, const double* d_m, int n, int vectors, cudaStream_t stream)
{
    bridge_cuda_dense_apply_rows_f64(d_out, d_r, d_m, n, n, vectors, stream);
}

void bridge_cuda_dense_assemble(
    double* d_dense, const double* d_diag, const double* d_links, const unsigned* d_neighbor_sites,
    unsigned used, int n_sites, int level_dim, cudaStream_t stream)
{
    bridge_cuda::dense_assemble_kernel<<<bridge_cuda::grid_size_for(static_cast<size_t>(n_sites) * level_dim, BLOCK_SIZE), BLOCK_SIZE, 0, stream>>>(
        d_dense, d_diag, d_links, d_neighbor_sites, used, n_sites, level_dim);
}

} // extern "C"
