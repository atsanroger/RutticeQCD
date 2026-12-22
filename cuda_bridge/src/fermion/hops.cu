#include "fermion/hops.cuh"
#include "fermion/launch.cuh"
#include "bridge_cuda.h"
#include <algorithm>
#include <type_traits>

namespace {
    using bridge_cuda::comm_info_of;
    using bridge_cuda::site_block;
    using bridge_cuda::site_grid;
    using bridge_cuda::volume;

    // The hops (hop_kernel) on the bulk (BulkSites) or the boundary (BoundarySites) of the output.
    // The instance of hop_kernel for part P of the output: one vector or several; the clover
    // operator, another four-dimensional one (Ls 1, b 1, c 0), or a five-dimensional one.
    template <typename Float, int ComputedSites, bridge_cuda::SiteIndex Index>
    auto hop_instance(int vectors, bool clover, bool four_d)
    {
        using namespace bridge_cuda;
        if (clover) return (vectors == 1) ? hop_kernel<Float, false, ComputedSites, true, true, false, Index> : hop_kernel<Float, true, ComputedSites, true, true, false, Index>;
        if (four_d) return (vectors == 1) ? hop_kernel<Float, false, ComputedSites, false, true, false, Index> : hop_kernel<Float, true, ComputedSites, false, true, false, Index>;
        return (vectors == 1) ? hop_kernel<Float, false, ComputedSites, false, false, false, Index> : hop_kernel<Float, true, ComputedSites, false, false, false, Index>;
    }

    // hop_instance for the sites computed and the numbering of the fields.
    template <typename Float, bridge_cuda::SiteIndex Index>
    auto hop_instance(int computed_sites, int vectors, bool clover, bool four_d)
    {
        using namespace bridge_cuda;
        return (computed_sites == BoundarySites) ? hop_instance<Float, BoundarySites, Index>(vectors, clover, four_d)
            : (computed_sites == BulkSites) ? hop_instance<Float, BulkSites, Index>(vectors, clover, four_d)
            : hop_instance<Float, AllSites, Index>(vectors, clover, four_d);
    }

    // The hops (hop_kernel) on the whole output (AllSites, h null), its bulk (BulkSites) or its
    // boundary (BoundarySites); with the blocks d_clover, the clover operator T d_from + H d_in.
    template <typename Float>
    void hop_comm(
        Float* d_out, const Float* d_in, const Float* d_gauge, const Float* d_from,
        const Float* d_clover, const BridgeCudaGeometry* geom, double kappa, double mass,
        double b5, double c5, int dagger, int out_even_odd, int vectors,
        const BridgeCudaCommInfo* h, int computed_sites, cudaStream_t stream)
    {
        using namespace bridge_cuda;
        check_hop("bridge_cuda_hop", geom, d_out, d_in);
        const int sites = (out_even_odd != bridge_cuda::WholeLattice) ? volume(geom) / 2 : volume(geom);
        const int threads = (computed_sites == BoundarySites) ? h->boundary_sites : sites;
        if (threads == 0) return;
        const bool clover = d_clover != nullptr;
        const bool four_d = geom->Ls == 1 && b5 == 1.0 && c5 == 0.0;
        // out_even_odd WholeLattice: fields of all sites; EvenSites or OddSites: fields of half of them.
        auto kernel = (out_even_odd == WholeLattice)
            ? hop_instance<Float, SiteIndex::Lexical>(computed_sites, vectors, clover, four_d)
            : hop_instance<Float, SiteIndex::EvenOdd>(computed_sites, vectors, clover, four_d);
        kernel<<<site_grid(threads, geom->Ls, vectors), site_block(geom->Ls, vectors), 0, stream>>>(
            d_out, d_in, d_gauge, geom->link_rows, d_from,
            hop_lattice<Float>(geom, (out_even_odd == WholeLattice) ? EvenSites : out_even_odd),
            HopCoefficients<Float>{dagger != 0, static_cast<Float>(kappa),
                                   static_cast<Float>(mass), static_cast<Float>(b5), static_cast<Float>(c5)},
            vectors,
            (h != nullptr) ? comm_info_of<Float>(h) : CommInfo<Float>{}, d_clover, SAPBlockCut{});
    }

    // The four-dimensional operator restricted to the blocks of one checkerboard (hop_kernel with
    // a SAPBlockCut): out = from - H in, or T from + H in
    // with the clover blocks, on the blocks of that checkerboard, zero elsewhere. The block operator of the
    // Schwarz smoother.
    template <typename Float>
    void hop_sap_blocks(
        Float* d_out, const Float* d_in, const Float* d_gauge, const Float* d_from,
        const Float* d_clover, const BridgeCudaGeometry* geom, double kappa, int dagger,
        int vectors, const BridgeCudaSapBlockCut* cut, cudaStream_t stream)
    {
        using namespace bridge_cuda;
        check_hop("bridge_cuda_hop_sap_blocks", geom, d_out, d_in);
        const SAPBlockCut blocks{{cut->extent[0], cut->extent[1], cut->extent[2], cut->extent[3]}, cut->checkerboard, cut->shift};
        auto kernel = (d_clover != nullptr)
            ? ((vectors == 1) ? hop_kernel<Float, false, AllSites, true, true, true> : hop_kernel<Float, true, AllSites, true, true, true>)
            : ((vectors == 1) ? hop_kernel<Float, false, AllSites, false, true, true> : hop_kernel<Float, true, AllSites, false, true, true>);
        kernel<<<site_grid(volume(geom), 1, vectors), site_block(1, vectors), 0, stream>>>(
            d_out, d_in, d_gauge, geom->link_rows, d_from,
            hop_lattice<Float>(geom),
            HopCoefficients<Float>{dagger != 0, static_cast<Float>(kappa),
                                   static_cast<Float>(0), static_cast<Float>(1), static_cast<Float>(0)},
            vectors,
            CommInfo<Float>{}, d_clover, blocks);
    }

    // The buffer of one face (hop_pack_kernel).
    template <typename Float>
    void hop_pack(
        Float* d_send, const Float* d_in, const Float* d_gauge,
        const BridgeCudaGeometry* geom, double mass, double b5, double c5,
        int dagger, int in_even_odd, int face, int vectors, cudaStream_t stream)
    {
        using namespace bridge_cuda;
        check_link_rows("bridge_cuda_hop_pack", geom);
        const int sites = sites_in_face(face % 4, geom->dims, in_even_odd != bridge_cuda::WholeLattice);
        const int site_spinors = geom->Ls * vectors;
        // At most 8 spinors of a site per block, fewer when a site has fewer (no idle warps).
        const dim3 block(WarpSize, std::min(8, site_spinors));
        const dim3 grid((sites + block.x - 1) / block.x, (site_spinors + block.y - 1) / block.y);
        hop_pack_kernel<Float><<<grid, block, 0, stream>>>(
            d_send, d_in, d_gauge, geom->link_rows,
            geom->dims[0], geom->dims[1], geom->dims[2], geom->dims[3],
            geom->Ls, vectors, in_even_odd, face,
            static_cast<Float>(dagger ? -1 : 1),
            static_cast<Float>(mass), static_cast<Float>(b5), static_cast<Float>(c5));
    }
}

extern "C" {

void bridge_cuda_hop_sap_blocks_f32(
    float* d_out, const float* d_in, const float* d_gauge, const float* d_from, const float* d_clover,
    const BridgeCudaGeometry* geom, double kappa, int dagger, int vectors, const BridgeCudaSapBlockCut* cut,
    cudaStream_t stream)
{
    hop_sap_blocks<float>(d_out, d_in, d_gauge, d_from, d_clover, geom, kappa, dagger, vectors, cut, stream);
}

void bridge_cuda_hop_sap_blocks_f64(
    double* d_out, const double* d_in, const double* d_gauge, const double* d_from, const double* d_clover,
    const BridgeCudaGeometry* geom, double kappa, int dagger, int vectors, const BridgeCudaSapBlockCut* cut,
    cudaStream_t stream)
{
    hop_sap_blocks<double>(d_out, d_in, d_gauge, d_from, d_clover, geom, kappa, dagger, vectors, cut, stream);
}

void bridge_cuda_hop_comm_f32(
    float* d_out, const float* d_in, const float* d_gauge, const float* d_from, const float* d_clover,
    const BridgeCudaGeometry* geom, double kappa, double mass, double b5, double c5,
    int dagger, int out_even_odd, int vectors, const BridgeCudaCommInfo* info, int computed_sites,
    cudaStream_t stream)
{
    hop_comm<float>(d_out, d_in, d_gauge, d_from, d_clover, geom, kappa, mass, b5, c5, dagger,
                    out_even_odd, vectors, info, computed_sites, stream);
}

void bridge_cuda_hop_comm_f64(
    double* d_out, const double* d_in, const double* d_gauge, const double* d_from, const double* d_clover,
    const BridgeCudaGeometry* geom, double kappa, double mass, double b5, double c5,
    int dagger, int out_even_odd, int vectors, const BridgeCudaCommInfo* info, int computed_sites,
    cudaStream_t stream)
{
    hop_comm<double>(d_out, d_in, d_gauge, d_from, d_clover, geom, kappa, mass, b5, c5, dagger,
                     out_even_odd, vectors, info, computed_sites, stream);
}

void bridge_cuda_hop_pack_f32(
    float* d_send, const float* d_in, const float* d_gauge,
    const BridgeCudaGeometry* geom, double mass, double b5, double c5,
    int dagger, int in_even_odd, int face, int vectors, cudaStream_t stream)
{
    hop_pack<float>(d_send, d_in, d_gauge, geom, mass, b5, c5, dagger, in_even_odd, face, vectors, stream);
}

void bridge_cuda_hop_pack_f64(
    double* d_send, const double* d_in, const double* d_gauge,
    const BridgeCudaGeometry* geom, double mass, double b5, double c5,
    int dagger, int in_even_odd, int face, int vectors, cudaStream_t stream)
{
    hop_pack<double>(d_send, d_in, d_gauge, geom, mass, b5, c5, dagger, in_even_odd, face, vectors, stream);
}

void bridge_cuda_hop_f32(
    float* d_out, const float* d_in, const float* d_gauge, const float* d_from, const float* d_clover,
    const BridgeCudaGeometry* geom, double kappa, double mass, double b5, double c5,
    int dagger, int out_even_odd, int vectors, cudaStream_t stream)
{
    hop_comm<float>(d_out, d_in, d_gauge, d_from, d_clover, geom, kappa, mass, b5, c5, dagger,
                  out_even_odd, vectors, nullptr, bridge_cuda::AllSites, stream);
}

void bridge_cuda_even_odd_copy_f32(
    float* d_half, float* d_full, const BridgeCudaGeometry* geom, int even_odd, int to_half,
    int vectors, cudaStream_t stream)
{
    bridge_cuda::even_odd_copy_kernel<float><<<site_grid(volume(geom) / 2, 1, vectors), site_block(1, vectors), 0, stream>>>(
        d_half, d_full,
        geom->dims[0], geom->dims[1], geom->dims[2], geom->dims[3],
        geom->Ls, even_odd, to_half, vectors
    );
}

void bridge_cuda_hop_f64(
    double* d_out, const double* d_in, const double* d_gauge, const double* d_from, const double* d_clover,
    const BridgeCudaGeometry* geom, double kappa, double mass, double b5, double c5,
    int dagger, int out_even_odd, int vectors, cudaStream_t stream)
{
    hop_comm<double>(d_out, d_in, d_gauge, d_from, d_clover, geom, kappa, mass, b5, c5, dagger,
                  out_even_odd, vectors, nullptr, bridge_cuda::AllSites, stream);
}

void bridge_cuda_even_odd_copy_f64(
    double* d_half, double* d_full, const BridgeCudaGeometry* geom, int even_odd, int to_half,
    int vectors, cudaStream_t stream)
{
    bridge_cuda::even_odd_copy_kernel<double><<<site_grid(volume(geom) / 2, 1, vectors), site_block(1, vectors), 0, stream>>>(
        d_half, d_full,
        geom->dims[0], geom->dims[1], geom->dims[2], geom->dims[3],
        geom->Ls, even_odd, to_half, vectors
    );
}

namespace {
    // The threads of hop_aggregate_faces_kernel (fermion/hops.cuh): AggregateFacesSites sites and AggregateFacesSiteSpinors
    // spinors of each per block.
    dim3 aggregate_faces_block() { return dim3(bridge_cuda::AggregateFacesSites, bridge_cuda::AggregateFacesSiteSpinors); }
    dim3 aggregate_faces_grid(int sites, int Ls, int vectors) {
        return dim3((sites + bridge_cuda::AggregateFacesSites - 1) / bridge_cuda::AggregateFacesSites,
                    (Ls * vectors + bridge_cuda::AggregateFacesSiteSpinors - 1) / bridge_cuda::AggregateFacesSiteSpinors);
    }
}

void bridge_cuda_hop_aggregate_faces_comm_f32(
    float* d_faces, float* d_inside, const float* d_in, const float* d_gauge,
    const BridgeCudaGeometry* geom, double kappa, double mass, double b5, double c5,
    const int* block, int vectors, const BridgeCudaCommInfo* info, cudaStream_t stream)
{
    bridge_cuda::hop_aggregate_faces_kernel<float, true><<<aggregate_faces_grid(volume(geom), geom->Ls, vectors), aggregate_faces_block(), 0, stream>>>(
        d_faces, d_inside, d_in, d_gauge, geom->link_rows,
        bridge_cuda::hop_lattice<float>(geom),
        bridge_cuda::HopCoefficients<float>{false, static_cast<float>(kappa), static_cast<float>(mass),
                                          static_cast<float>(b5), static_cast<float>(c5)},
        vectors, bridge_cuda::AggregateBlock{{block[0], block[1], block[2], block[3]}},
        comm_info_of<float>(info)
    );
}

void bridge_cuda_hop_aggregate_faces_comm_f64(
    double* d_faces, double* d_inside, const double* d_in, const double* d_gauge,
    const BridgeCudaGeometry* geom, double kappa, double mass, double b5, double c5,
    const int* block, int vectors, const BridgeCudaCommInfo* info, cudaStream_t stream)
{
    bridge_cuda::hop_aggregate_faces_kernel<double, true><<<aggregate_faces_grid(volume(geom), geom->Ls, vectors), aggregate_faces_block(), 0, stream>>>(
        d_faces, d_inside, d_in, d_gauge, geom->link_rows,
        bridge_cuda::hop_lattice<double>(geom),
        bridge_cuda::HopCoefficients<double>{false, static_cast<double>(kappa), static_cast<double>(mass),
                                          static_cast<double>(b5), static_cast<double>(c5)},
        vectors, bridge_cuda::AggregateBlock{{block[0], block[1], block[2], block[3]}},
        comm_info_of<double>(info)
    );
}

void bridge_cuda_hop_aggregate_faces_f32(
    float* d_faces, float* d_inside, const float* d_in, const float* d_gauge,
    const BridgeCudaGeometry* geom, double kappa, double mass, double b5, double c5,
    const int* block, int vectors, cudaStream_t stream)
{
    bridge_cuda::hop_aggregate_faces_kernel<float><<<aggregate_faces_grid(volume(geom), geom->Ls, vectors), aggregate_faces_block(), 0, stream>>>(
        d_faces, d_inside, d_in, d_gauge, geom->link_rows,
        bridge_cuda::hop_lattice<float>(geom),
        bridge_cuda::HopCoefficients<float>{false, static_cast<float>(kappa), static_cast<float>(mass),
                                          static_cast<float>(b5), static_cast<float>(c5)},
        vectors, bridge_cuda::AggregateBlock{{block[0], block[1], block[2], block[3]}}
    );
}

void bridge_cuda_hop_aggregate_faces_f64(
    double* d_faces, double* d_inside, const double* d_in, const double* d_gauge,
    const BridgeCudaGeometry* geom, double kappa, double mass, double b5, double c5,
    const int* block, int vectors, cudaStream_t stream)
{
    bridge_cuda::hop_aggregate_faces_kernel<double><<<aggregate_faces_grid(volume(geom), geom->Ls, vectors), aggregate_faces_block(), 0, stream>>>(
        d_faces, d_inside, d_in, d_gauge, geom->link_rows,
        bridge_cuda::hop_lattice<double>(geom),
        bridge_cuda::HopCoefficients<double>{false, static_cast<double>(kappa), static_cast<double>(mass),
                                          static_cast<double>(b5), static_cast<double>(c5)},
        vectors, bridge_cuda::AggregateBlock{{block[0], block[1], block[2], block[3]}}
    );
}

} // extern "C"
