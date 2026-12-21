#include "multigrid/block_linalg.cuh"
#include "bridge_cuda.h"
#include "base/alloc.cuh"

namespace {
    // The most threads a block of the block inverses takes: above, a thread takes several rows.
    constexpr int MaxThreads = 256;

    // The threads of a block for the block inverses: a thread for each row up to MaxThreads.
    inline int block_threads(int dim) { return dim < MaxThreads ? dim : MaxThreads; }

    // |H|^-1 of the blocks: the kernel of the rounds of disjoint pairs with H and V in shared
    // memory, or H alone, where that fits; else the one of the pairs one at a time.
    template <bool VShared, bool OneRow>
    void abs_inverse_rounds_as(double* d_out, const double* d_a, double* d_scratch, int n_sites, int dim,
                               int gamma5, double cutoff, size_t shared, cudaStream_t stream)
    {
        static bridge_cuda::Allowed allowed;
        bridge_cuda::allow_shared(bridge_cuda::blocks_abs_inverse_rounds_kernel<VShared, OneRow>, shared, allowed);
        bridge_cuda::blocks_abs_inverse_rounds_kernel<VShared, OneRow><<<n_sites, block_threads(dim), shared, stream>>>(
            d_out, d_a, d_scratch, dim, gamma5, cutoff);
    }

    template <bool VShared>
    void abs_inverse_rounds(double* d_out, const double* d_a, double* d_scratch, int n_sites, int dim,
                            int gamma5, double cutoff, size_t shared, cudaStream_t stream)
    {
        if (dim <= MaxThreads)
            abs_inverse_rounds_as<VShared, true>(d_out, d_a, d_scratch, n_sites, dim, gamma5, cutoff, shared, stream);
        else
            abs_inverse_rounds_as<VShared, false>(d_out, d_a, d_scratch, n_sites, dim, gamma5, cutoff, shared, stream);
    }

    void abs_inverse_launch(double* d_out, const double* d_a, double* d_scratch, int n_sites, int dim,
                            int gamma5, double cutoff, cudaStream_t stream)
    {
        const size_t most = bridge_cuda::shared_optin();
        const size_t both = bridge_cuda::abs_inverse_shared(dim, true);
        const size_t h_only = bridge_cuda::abs_inverse_shared(dim, false);
        if (dim <= bridge_cuda::BlockLinalgMaxDim && both <= most) {
            abs_inverse_rounds<true>(d_out, d_a, d_scratch, n_sites, dim, gamma5, cutoff, both, stream);
        } else if (dim <= bridge_cuda::BlockLinalgMaxDim && h_only <= most) {
            abs_inverse_rounds<false>(d_out, d_a, d_scratch, n_sites, dim, gamma5, cutoff, h_only, stream);
        } else {
            if (dim <= MaxThreads)
                bridge_cuda::blocks_abs_inverse_kernel<true><<<n_sites, block_threads(dim), 0, stream>>>(d_out, d_a, d_scratch, dim, gamma5, cutoff);
            else
                bridge_cuda::blocks_abs_inverse_kernel<false><<<n_sites, block_threads(dim), 0, stream>>>(d_out, d_a, d_scratch, dim, gamma5, cutoff);
        }
    }
}

extern "C" {

void bridge_cuda_blocks_inverse(
    double* d_out, const double* d_a, double* d_scratch, unsigned* d_fail,
    int n_sites, int dim, cudaStream_t stream)
{
    if (dim <= MaxThreads)
        bridge_cuda::blocks_inverse_kernel<true><<<n_sites, block_threads(dim), 0, stream>>>(d_out, d_a, d_scratch, d_fail, dim);
    else
        bridge_cuda::blocks_inverse_kernel<false><<<n_sites, block_threads(dim), 0, stream>>>(d_out, d_a, d_scratch, d_fail, dim);
}

void bridge_cuda_blocks_abs_inverse_gamma5(
    double* d_out, const double* d_a, double* d_scratch, int n_sites, int dim, cudaStream_t stream)
{
    abs_inverse_launch(d_out, d_a, d_scratch, n_sites, dim, 1, 0.0, stream);
}

void bridge_cuda_blocks_abs_inverse(
    double* d_out, const double* d_a, double* d_scratch, int n_sites, int dim, double cutoff,
    cudaStream_t stream)
{
    abs_inverse_launch(d_out, d_a, d_scratch, n_sites, dim, 0, cutoff, stream);
}

} // extern "C"
