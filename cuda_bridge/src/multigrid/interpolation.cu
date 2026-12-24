#include "multigrid/interpolation.cuh"
#include "bridge_cuda.h"
#include "base/alloc.cuh"
#include <type_traits>

namespace {
    constexpr int BLOCK_SIZE = 256;
    // The most threads a block of the restriction takes: above, the rows of P are split.
    constexpr int MaxThreads = 256;

    // The groups of vectors the kernels of P take.
    inline int groups(int vectors) {
        return (vectors + bridge_cuda::FoldVectors - 1) / bridge_cuda::FoldVectors;
    }

    // dims: the extents of the fine lattice; fold: col[NSpin] and sign[NSpin] of gamma_5, then whether P
    // is in half precision.
    inline bridge_cuda::FoldGeometry geometry(
        const int* dims, int Ls, int even_odd, const BridgeCudaFoldSpec* fold, int neighbor = -1, const int* block = nullptr)
    {
        bridge_cuda::FoldGeometry g;
        g.neighbor = neighbor;
        for (int mu = 0; mu < 4; ++mu) g.block[mu] = (block != nullptr) ? block[mu] : 1;
        g.nx = dims[0]; 
        g.ny = dims[1]; 
        g.nz = dims[2]; 
        g.nt = dims[3];
        g.Ls = Ls;
        g.even_odd = even_odd;
        for (int a = 0; a < 4; ++a) {
            g.col[a] = fold->gamma5_col[a];
            g.sign[a] = fold->gamma5_sign[a];
        }
        return g;
    }

    // fold_restrict_mma_kernel, which takes 4 VectorTiles vectors at a time.
    template <int VectorTiles>
    void restrict_mma_launch(float* d_coarse, const float* d_fine, const __half* d_p, const unsigned* d_sites,
                             int n_coarse, int block_volume, int test_vectors, int vectors,
                             const bridge_cuda::FoldGeometry& g, size_t shared, cudaStream_t stream)
    {
        constexpr int Vectors = VectorTiles * bridge_cuda::FoldMmaVectors;
        const int threads = bridge_cuda::WarpSize * 2 * (bridge_cuda::fold_mma_rows(test_vectors) / 16);
        dim3 grid(n_coarse, (vectors + Vectors - 1) / Vectors);
        static bridge_cuda::Allowed allowed;
        bridge_cuda::allow_shared(bridge_cuda::fold_restrict_mma_kernel<VectorTiles>, shared, allowed);
        bridge_cuda::fold_restrict_mma_kernel<VectorTiles><<<grid, threads, shared, stream>>>(
            d_coarse, d_fine, d_p, d_sites, n_coarse, block_volume, test_vectors, vectors, g);
    }

    // coarse = P^dag fine: in single precision with P in half precision fold_restrict_mma_kernel,
    // where it can be used. Else fold_restrict_tiled_kernel, a block for each coarse site with about
    // 128 threads (dim of them for each of its sites at a time); where dim is above MaxThreads
    // (more than 128 test vectors) the rows of P split into chunks of at most MaxThreads, a
    // block for each (coarse site, chunk), one site at a time. A chunk is even, so that it starts
    // a row of P on a 16-byte boundary. fold_restrict_kernel where the shared memory would not
    // fit.
    template <typename Float, typename Stored>
    void restrict_launch(Float* d_coarse, const Float* d_fine, const Stored* d_p, const unsigned* d_sites,
                         int n_coarse, int block_volume, int test_vectors, int vectors,
                         const bridge_cuda::FoldGeometry& g, cudaStream_t stream)
    {
        const int dim = 2 * test_vectors, kept_reals = bridge_cuda::NHalfColorSpinorReals * g.Ls;
        const int chunks = (dim + MaxThreads - 1) / MaxThreads;
        const int chunk = chunks == 1 ? dim : ((dim + chunks - 1) / chunks + 1) / 2 * 2;
        const int sites_at_once = chunk < 128 ? 128 / chunk : 1;
        const int threads = sites_at_once * chunk;
        const int per_site = vectors < bridge_cuda::FoldVectors ? vectors : bridge_cuda::FoldVectors;

        if constexpr (std::is_same_v<Float, float> && std::is_same_v<Stored, __half>) {
            const int tiles = vectors <= bridge_cuda::FoldMmaVectors ? 1 : 2;
            const size_t mma_shared = bridge_cuda::fold_mma_shared(test_vectors, kept_reals, tiles, block_volume);
            if (g.Ls % 2 == 0 && test_vectors <= 64 && mma_shared <= bridge_cuda::shared_optin()) {
                auto launch = (tiles == 1) ? restrict_mma_launch<1> : restrict_mma_launch<2>;
                launch(d_coarse, d_fine, d_p, d_sites, n_coarse, block_volume, test_vectors, vectors, g, mma_shared, stream);
                return;
            }
        }

        const size_t shared =
            bridge_cuda::fold_restrict_shared<Float, Stored>(sites_at_once, chunk, kept_reals, per_site, block_volume);
        // The tiled kernel copies 16 bytes of a row of P at once, which a row of 24 bytes does not hold.
        const bool whole_words = kept_reals * sizeof(Stored) % 16 == 0;
        if (!whole_words || shared > bridge_cuda::shared_optin()) {
            dim3 grid(bridge_cuda::grid_size_for(static_cast<size_t>(n_coarse) * dim, BLOCK_SIZE), groups(vectors));
            bridge_cuda::fold_restrict_kernel<Float, Stored><<<grid, BLOCK_SIZE, 0, stream>>>(
                d_coarse, d_fine, d_p, d_sites, n_coarse, block_volume, test_vectors, vectors, g);
            return;
        }

        dim3 grid(n_coarse, groups(vectors), chunks);
        if (chunks == 1) {
            static bridge_cuda::Allowed allowed;
            bridge_cuda::allow_shared(bridge_cuda::fold_restrict_tiled_kernel<Float, Stored, false>, shared, allowed);
            bridge_cuda::fold_restrict_tiled_kernel<Float, Stored, false><<<grid, threads, shared, stream>>>(
                d_coarse, d_fine, d_p, d_sites, n_coarse, block_volume, test_vectors, vectors, per_site, chunk, g);
        } else {
            static bridge_cuda::Allowed allowed;
            bridge_cuda::allow_shared(bridge_cuda::fold_restrict_tiled_kernel<Float, Stored, true>, shared, allowed);
            bridge_cuda::fold_restrict_tiled_kernel<Float, Stored, true><<<grid, threads, shared, stream>>>(
                d_coarse, d_fine, d_p, d_sites, n_coarse, block_volume, test_vectors, vectors, per_site, chunk, g);
        }
    }

    // fine = P coarse: fold_prolong_tiled_kernel for one vector where its entries split evenly
    // and its tile fits the default shared memory, else fold_prolong_kernel.
    template <typename Float, typename Stored>
    void prolong_launch(Float* d_fine, const Float* d_coarse, const Stored* d_p, const unsigned* d_coarse_of,
                        int n_coarse, int test_vectors, int vectors, const bridge_cuda::FoldGeometry& g, cudaStream_t stream)
    {
        const size_t sites = static_cast<size_t>(g.even_odd != bridge_cuda::WholeLattice ? g.nx / 2 : g.nx) * g.ny * g.nz * g.nt;
        const int Ls = g.Ls;
        const size_t tile = static_cast<size_t>(bridge_cuda::NColorSpinorReals) * Ls * bridge_cuda::WarpSize * sizeof(Float);
        if (vectors == 1 && (6 * Ls) % bridge_cuda::FoldPerThread == 0 && tile <= 48 * 1024) {
            const int threads = bridge_cuda::WarpSize * (6 * Ls / bridge_cuda::FoldPerThread);
            const unsigned blocks = static_cast<unsigned>((sites + bridge_cuda::WarpSize - 1) / bridge_cuda::WarpSize);
            bridge_cuda::fold_prolong_tiled_kernel<Float, Stored><<<blocks, threads, tile, stream>>>(
                d_fine, d_coarse, d_p, d_coarse_of, n_coarse, test_vectors, g);
            return;
        }
        dim3 grid(bridge_cuda::grid_size_for(static_cast<size_t>(sites) * 6 * Ls, BLOCK_SIZE), groups(vectors));
        bridge_cuda::fold_prolong_kernel<Float, Stored><<<grid, BLOCK_SIZE, 0, stream>>>(
            d_fine, d_coarse, d_p, d_coarse_of, n_coarse, test_vectors, vectors, g);
    }
}

extern "C" {

void bridge_cuda_fold_restrict_f32(
    float* d_coarse, const float* d_fine, const void* d_p, const unsigned* d_sites,
    int n_coarse, int block_volume, int test_vectors, const int* dims, int Ls, int even_odd, const BridgeCudaFoldSpec* fold,
    int neighbor, const int* block, int vectors, cudaStream_t stream)
{
    const auto g = geometry(dims, Ls, even_odd, fold, neighbor, block);
    if (fold->half_precision) {
        restrict_launch(d_coarse, d_fine, static_cast<const __half*>(d_p), d_sites, n_coarse, block_volume, test_vectors, vectors, g, stream);
    } else {
        restrict_launch(d_coarse, d_fine, static_cast<const float*>(d_p), d_sites, n_coarse, block_volume, test_vectors, vectors, g, stream);
    }
}

void bridge_cuda_fold_prolong_f32(
    float* d_fine, const float* d_coarse, const void* d_p, const unsigned* d_coarse_of,
    int n_coarse, int test_vectors, const int* dims, int Ls, int even_odd, const BridgeCudaFoldSpec* fold,
    int vectors, cudaStream_t stream)
{
    const auto g = geometry(dims, Ls, even_odd, fold);
    if (fold->half_precision) {
        prolong_launch(d_fine, d_coarse, static_cast<const __half*>(d_p), d_coarse_of, n_coarse, test_vectors, vectors, g, stream);
    } else {
        prolong_launch(d_fine, d_coarse, static_cast<const float*>(d_p), d_coarse_of, n_coarse, test_vectors, vectors, g, stream);
    }
}

void bridge_cuda_fold_fill_f32(
    void* d_p, const float* d_fine, int test_vectors, int first, const int* dims, int Ls, const BridgeCudaFoldSpec* fold,
    int vectors, cudaStream_t stream)
{
    const size_t sites = static_cast<size_t>(dims[0]) * dims[1] * dims[2] * dims[3];
    dim3 grid(bridge_cuda::grid_size_for(static_cast<size_t>(sites) * 6 * Ls, BLOCK_SIZE), vectors);
    const auto g = geometry(dims, Ls, -1, fold);
    if (fold->half_precision) {
        bridge_cuda::fold_fill_kernel<float, __half><<<grid, BLOCK_SIZE, 0, stream>>>(
            static_cast<__half*>(d_p), d_fine, test_vectors, first, g);
    } else {
        bridge_cuda::fold_fill_kernel<float, float><<<grid, BLOCK_SIZE, 0, stream>>>(
            static_cast<float*>(d_p), d_fine, test_vectors, first, g);
    }
}

void bridge_cuda_fold_restrict_f64(
    double* d_coarse, const double* d_fine, const void* d_p, const unsigned* d_sites,
    int n_coarse, int block_volume, int test_vectors, const int* dims, int Ls, int even_odd, const BridgeCudaFoldSpec* fold,
    int neighbor, const int* block, int vectors, cudaStream_t stream)
{
    const auto g = geometry(dims, Ls, even_odd, fold, neighbor, block);
    if (fold->half_precision) {
        restrict_launch(d_coarse, d_fine, static_cast<const __half*>(d_p), d_sites, n_coarse, block_volume, test_vectors, vectors, g, stream);
    } else {
        restrict_launch(d_coarse, d_fine, static_cast<const float*>(d_p), d_sites, n_coarse, block_volume, test_vectors, vectors, g, stream);
    }
}

void bridge_cuda_fold_prolong_f64(
    double* d_fine, const double* d_coarse, const void* d_p, const unsigned* d_coarse_of,
    int n_coarse, int test_vectors, const int* dims, int Ls, int even_odd, const BridgeCudaFoldSpec* fold,
    int vectors, cudaStream_t stream)
{
    const auto g = geometry(dims, Ls, even_odd, fold);
    if (fold->half_precision) {
        prolong_launch(d_fine, d_coarse, static_cast<const __half*>(d_p), d_coarse_of, n_coarse, test_vectors, vectors, g, stream);
    } else {
        prolong_launch(d_fine, d_coarse, static_cast<const float*>(d_p), d_coarse_of, n_coarse, test_vectors, vectors, g, stream);
    }
}

void bridge_cuda_fold_fill_f64(
    void* d_p, const double* d_fine, int test_vectors, int first, const int* dims, int Ls, const BridgeCudaFoldSpec* fold,
    int vectors, cudaStream_t stream)
{
    const size_t sites = static_cast<size_t>(dims[0]) * dims[1] * dims[2] * dims[3];
    dim3 grid(bridge_cuda::grid_size_for(static_cast<size_t>(sites) * 6 * Ls, BLOCK_SIZE), vectors);
    const auto g = geometry(dims, Ls, -1, fold);
    if (fold->half_precision) {
        bridge_cuda::fold_fill_kernel<double, __half><<<grid, BLOCK_SIZE, 0, stream>>>(
            static_cast<__half*>(d_p), d_fine, test_vectors, first, g);
    } else {
        bridge_cuda::fold_fill_kernel<double, float><<<grid, BLOCK_SIZE, 0, stream>>>(
            static_cast<float*>(d_p), d_fine, test_vectors, first, g);
    }
}

void bridge_cuda_fold_orthonormalize(
    void* d_p, int half, double* d_w, const unsigned* d_sites, unsigned* d_fail,
    int first_site, int count, int block_volume, int test_vectors, int kept_reals, double scale,
    cudaStream_t stream)
{
    if (half) {
        bridge_cuda::fold_orthonormalize_kernel<__half><<<2 * count, bridge_cuda::FoldThreads, 0, stream>>>(
            static_cast<__half*>(d_p), d_w, d_sites, d_fail, first_site, block_volume, test_vectors, kept_reals, scale);
    } else {
        bridge_cuda::fold_orthonormalize_kernel<float><<<2 * count, bridge_cuda::FoldThreads, 0, stream>>>(
            static_cast<float*>(d_p), d_w, d_sites, d_fail, first_site, block_volume, test_vectors, kept_reals, scale);
    }
}

void bridge_cuda_fold_orthonormalize_cholesky(
    void* d_p, int half, double* d_w, const unsigned* d_sites, unsigned* d_fail,
    int first_site, int count, int block_volume, int test_vectors, int kept_reals, double scale,
    cudaStream_t stream)
{
    const size_t shared = bridge_cuda::fold_cholesky_shared(test_vectors);
    if (half) {
        static bridge_cuda::Allowed allowed;
        bridge_cuda::allow_shared(bridge_cuda::fold_orthonormalize_cholesky_kernel<__half>, shared, allowed);
        bridge_cuda::fold_orthonormalize_cholesky_kernel<__half><<<2 * count, bridge_cuda::FoldThreads, shared, stream>>>(
            static_cast<__half*>(d_p), d_w, d_sites, d_fail, first_site, block_volume, test_vectors, kept_reals, scale);
    } else {
        static bridge_cuda::Allowed allowed;
        bridge_cuda::allow_shared(bridge_cuda::fold_orthonormalize_cholesky_kernel<float>, shared, allowed);
        bridge_cuda::fold_orthonormalize_cholesky_kernel<float><<<2 * count, bridge_cuda::FoldThreads, shared, stream>>>(
            static_cast<float*>(d_p), d_w, d_sites, d_fail, first_site, block_volume, test_vectors, kept_reals, scale);
    }
}

} // extern "C"
