#include "fermion/mdwf.cuh"
#include "fermion/launch.cuh"
#include "bridge_cuda.h"

namespace {
    constexpr int BLOCK_SIZE = 256;

    using bridge_cuda::site_block;
    using bridge_cuda::site_grid;
    using bridge_cuda::volume;

    // D in one pass (mdwf_dslash_kernel) on the bulk or the boundary.
    template <typename Float>
    void dslash_comm(
        Float* d_out, const Float* d_in, const Float* d_gauge,
        const BridgeCudaGeometry* geom, const BridgeCudaMdwfParams* params,
        int vectors, const BridgeCudaCommInfo* h, int computed_sites, cudaStream_t stream)
    {
        using namespace bridge_cuda;
        const int threads = (computed_sites == BoundarySites) ? h->boundary_sites : volume(geom);
        if (threads == 0) return;
        auto kernel = (computed_sites == BoundarySites)
            ? ((vectors == 1) ? mdwf_dslash_kernel<Float, false, BoundarySites> : mdwf_dslash_kernel<Float, true, BoundarySites>)
            : ((vectors == 1) ? mdwf_dslash_kernel<Float, false, BulkSites> : mdwf_dslash_kernel<Float, true, BulkSites>);
        kernel<<<site_grid(threads, geom->Ls, vectors), site_block(geom->Ls, vectors), 0, stream>>>(
            d_out, d_in, d_gauge, geom->link_rows,
            hop_lattice<Float>(geom),
            // kappa 1/2, the hop coefficient of the domain-wall operator.
            HopCoefficients<Float>{false, static_cast<Float>(0.5), static_cast<Float>(params->mass),
                                   static_cast<Float>(params->b5), static_cast<Float>(params->c5)},
            vectors, static_cast<Float>(params->M5),
            comm_info_of<Float>(h));
    }
}

extern "C" {

void bridge_cuda_mdwf_dslash_comm_f32(
    float* d_out, const float* d_in, const float* d_gauge,
    const BridgeCudaGeometry* geom, const BridgeCudaMdwfParams* params,
    int vectors, const BridgeCudaCommInfo* info, int computed_sites, cudaStream_t stream)
{
    dslash_comm<float>(d_out, d_in, d_gauge, geom, params, vectors, info, computed_sites, stream);
}

void bridge_cuda_mdwf_dslash_comm_f64(
    double* d_out, const double* d_in, const double* d_gauge,
    const BridgeCudaGeometry* geom, const BridgeCudaMdwfParams* params,
    int vectors, const BridgeCudaCommInfo* info, int computed_sites, cudaStream_t stream)
{
    dslash_comm<double>(d_out, d_in, d_gauge, geom, params, vectors, info, computed_sites, stream);
}

void bridge_cuda_mdwf_dslash_f32(
    float* d_out, const float* d_in, const float* d_gauge,
    const BridgeCudaGeometry* geom, const BridgeCudaMdwfParams* params,
    int vectors, cudaStream_t stream)
{
    auto kernel = (vectors == 1) ? bridge_cuda::mdwf_dslash_kernel<float, false> : bridge_cuda::mdwf_dslash_kernel<float, true>;
    kernel<<<site_grid(volume(geom), geom->Ls, vectors), site_block(geom->Ls, vectors), 0, stream>>>(
        d_out, d_in, d_gauge, geom->link_rows,
        bridge_cuda::hop_lattice<float>(geom),
        // kappa 1/2, the hop coefficient of the domain-wall operator.
        bridge_cuda::HopCoefficients<float>{false, static_cast<float>(0.5), static_cast<float>(params->mass),
                                          static_cast<float>(params->b5), static_cast<float>(params->c5)},
        vectors, static_cast<float>(params->M5),
        bridge_cuda::CommInfo<float>{}
    );
}

void bridge_cuda_mdwf_fifth_f32(
    float* d_out, const float* d_x, double a1, double y1,
    const float* d_z, double a2, double y2,
    int sites, int Ls, double mass, int dagger, cudaStream_t stream)
{
    bridge_cuda::mdwf_fifth_kernel<float><<<bridge_cuda::grid_size_for(sites, BLOCK_SIZE), BLOCK_SIZE, 0, stream>>>(
        d_out, d_x, d_z, sites, Ls, static_cast<float>(mass),
        static_cast<float>(a1), static_cast<float>(y1), static_cast<float>(a2), static_cast<float>(y2), dagger
    );
}

void bridge_cuda_gamma5_f32(
    float* d_out, const float* d_in, int sites, int Ls, int reflect, cudaStream_t stream)
{
    bridge_cuda::gamma5_kernel<float><<<bridge_cuda::grid_size_for(sites, BLOCK_SIZE), BLOCK_SIZE, 0, stream>>>(
        d_out, d_in, sites, Ls, reflect
    );
}

void bridge_cuda_mdwf_dslash_f64(
    double* d_out, const double* d_in, const double* d_gauge,
    const BridgeCudaGeometry* geom, const BridgeCudaMdwfParams* params,
    int vectors, cudaStream_t stream)
{
    auto kernel = (vectors == 1) ? bridge_cuda::mdwf_dslash_kernel<double, false> : bridge_cuda::mdwf_dslash_kernel<double, true>;
    kernel<<<site_grid(volume(geom), geom->Ls, vectors), site_block(geom->Ls, vectors), 0, stream>>>(
        d_out, d_in, d_gauge, geom->link_rows,
        bridge_cuda::hop_lattice<double>(geom),
        // kappa 1/2, the hop coefficient of the domain-wall operator.
        bridge_cuda::HopCoefficients<double>{false, static_cast<double>(0.5), static_cast<double>(params->mass),
                                          static_cast<double>(params->b5), static_cast<double>(params->c5)},
        vectors, static_cast<double>(params->M5),
        bridge_cuda::CommInfo<double>{}
    );
}

void bridge_cuda_mdwf_fifth_f64(
    double* d_out, const double* d_x, double a1, double y1,
    const double* d_z, double a2, double y2,
    int sites, int Ls, double mass, int dagger, cudaStream_t stream)
{
    bridge_cuda::mdwf_fifth_kernel<double><<<bridge_cuda::grid_size_for(sites, BLOCK_SIZE), BLOCK_SIZE, 0, stream>>>(
        d_out, d_x, d_z, sites, Ls, static_cast<double>(mass),
        static_cast<double>(a1), static_cast<double>(y1), static_cast<double>(a2), static_cast<double>(y2), dagger
    );
}

void bridge_cuda_gamma5_f64(
    double* d_out, const double* d_in, int sites, int Ls, int reflect, cudaStream_t stream)
{
    bridge_cuda::gamma5_kernel<double><<<bridge_cuda::grid_size_for(sites, BLOCK_SIZE), BLOCK_SIZE, 0, stream>>>(
        d_out, d_in, sites, Ls, reflect
    );
}

void bridge_cuda_mdwf_walls_f32(
    float* d_out, const float* d_in, int sites, int Ls, int s_minus, int s_plus, int to_4d,
    int vectors, cudaStream_t stream)
{
    bridge_cuda::mdwf_walls_kernel<float><<<site_grid(sites, 1, vectors), site_block(1, vectors), 0, stream>>>(
        d_out, d_in, sites, Ls, s_minus, s_plus, to_4d, vectors
    );
}

void bridge_cuda_mdwf_walls_f64(
    double* d_out, const double* d_in, int sites, int Ls, int s_minus, int s_plus, int to_4d,
    int vectors, cudaStream_t stream)
{
    bridge_cuda::mdwf_walls_kernel<double><<<site_grid(sites, 1, vectors), site_block(1, vectors), 0, stream>>>(
        d_out, d_in, sites, Ls, s_minus, s_plus, to_4d, vectors
    );
}

} // extern "C"
