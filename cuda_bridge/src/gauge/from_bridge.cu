#include "gauge/from_bridge.cuh"
#include "bridge_cuda.h"

namespace {
    constexpr int BLOCK_SIZE = 128;

    template <typename Float>
    void gauge_from_bridge(
        Float* d_links, const Float* d_bridge, const BridgeCudaGaugeLinkDims* dims,
        int bridge_layout, int ieo_origin, int link_rows, cudaStream_t stream)
    {
        size_t reals = static_cast<size_t>(bridge_cuda::NDim) * bridge_cuda::NColorVector * link_rows;
        for (int mu = 0; mu < bridge_cuda::NDim; ++mu) reals *= dims->local[mu];
        bridge_cuda::gauge::gauge_from_bridge_kernel<Float>
            <<<bridge_cuda::grid_size_for(reals, BLOCK_SIZE), BLOCK_SIZE, 0, stream>>>(
                d_links, d_bridge, *dims, bridge_layout, ieo_origin, link_rows);
    }
}

extern "C" {

void bridge_cuda_gauge_from_bridge_f32(
    float* d_links, const float* d_bridge, const BridgeCudaGaugeLinkDims* dims,
    int bridge_layout, int ieo_origin, int link_rows, cudaStream_t stream)
{
    gauge_from_bridge(d_links, d_bridge, dims, bridge_layout, ieo_origin, link_rows, stream);
}

void bridge_cuda_gauge_from_bridge_f64(
    double* d_links, const double* d_bridge, const BridgeCudaGaugeLinkDims* dims,
    int bridge_layout, int ieo_origin, int link_rows, cudaStream_t stream)
{
    gauge_from_bridge(d_links, d_bridge, dims, bridge_layout, ieo_origin, link_rows, stream);
}

} // extern "C"
