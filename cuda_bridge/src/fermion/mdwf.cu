#include "fermion/mdwf.cuh"
#include "fermion/fifth_gemm.cuh"
#include "bridge_cuda.h"
#include <type_traits>

namespace {
    constexpr int BLOCK_SIZE = 256;

    inline int volume(const BridgeCudaGeometry* geom) {
        return geom->dims[0] * geom->dims[1] * geom->dims[2] * geom->dims[3];
    }

    // The limits of a block of threads: its threads (hops.cuh) and its shared memory.
    constexpr int MAX_THREADS = bridge_cuda::MaxThreads;
    constexpr size_t MAX_SHARED = 48 * 1024;

    using bridge_cuda::site_block;
    using bridge_cuda::site_grid;

    template <typename Float>
    bridge_cuda::CommInfo<Float> comm_info_of(const BridgeCudaCommInfo* h) {
        bridge_cuda::CommInfo<Float> info{};
        for (int f = 0; f < 2 * bridge_cuda::NDim; ++f) {
            info.recv[f] = static_cast<const Float*>(h->recv[f]);
            info.bc[f] = static_cast<Float>(h->bc[f]);
        }
        for (int mu = 0; mu < bridge_cuda::NDim; ++mu) info.do_comm[mu] = h->do_comm[mu];
        info.boundary = h->boundary;
        info.boundary_sites = h->boundary_sites;
        return info;
    }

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
    // a SAPBlockCut; cut: extent[NDim], checkerboard, shift): out = from - H in, or T from + H in
    // with the clover blocks, on the blocks of that checkerboard, zero elsewhere. The block operator of the
    // Schwarz smoother.
    template <typename Float>
    void hop_sap_blocks(
        Float* d_out, const Float* d_in, const Float* d_gauge, const Float* d_from,
        const Float* d_clover, const BridgeCudaGeometry* geom, double kappa, int dagger,
        int vectors, const int* cut, cudaStream_t stream)
    {
        using namespace bridge_cuda;
        const SAPBlockCut blocks{{cut[0], cut[1], cut[2], cut[3]}, cut[NDim], cut[5]};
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

    // D in one pass (mdwf_dslash_1pass_kernel) on the bulk or the boundary.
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
            ? ((vectors == 1) ? mdwf_dslash_1pass_kernel<Float, false, BoundarySites> : mdwf_dslash_1pass_kernel<Float, true, BoundarySites>)
            : ((vectors == 1) ? mdwf_dslash_1pass_kernel<Float, false, BulkSites> : mdwf_dslash_1pass_kernel<Float, true, BulkSites>);
        kernel<<<site_grid(threads, geom->Ls, vectors), site_block(geom->Ls, vectors), 0, stream>>>(
            d_out, d_in, d_gauge, geom->link_rows,
            hop_lattice<Float>(geom),
            // kappa 1/2, the hop coefficient of the domain-wall operator.
            HopCoefficients<Float>{false, static_cast<Float>(0.5), static_cast<Float>(params->mass),
                                   static_cast<Float>(params->b5), static_cast<Float>(params->c5)},
            vectors, static_cast<Float>(params->M5),
            comm_info_of<Float>(h));
    }

    // The buffer of one face (hop_pack_kernel).
    template <typename Float>
    void hop_pack(
        Float* d_send, const Float* d_in, const Float* d_gauge,
        const BridgeCudaGeometry* geom, double mass, double b5, double c5,
        int dagger, int in_even_odd, int face, int vectors, cudaStream_t stream)
    {
        using namespace bridge_cuda;
        const int sites = sites_in_face(face % 4, geom->dims, in_even_odd != bridge_cuda::WholeLattice);
        const int site_spinors = geom->Ls * vectors;
        const dim3 block(32, 8);
        const dim3 grid((sites + block.x - 1) / block.x, (site_spinors + block.y - 1) / block.y);
        hop_pack_kernel<Float><<<grid, block, 0, stream>>>(
            d_send, d_in, d_gauge, geom->link_rows,
            geom->dims[0], geom->dims[1], geom->dims[2], geom->dims[3],
            geom->Ls, vectors, in_even_odd, face,
            static_cast<Float>(dagger ? -1 : 1),
            static_cast<Float>(mass), static_cast<Float>(b5), static_cast<Float>(c5));
    }

    // hop_gemm_kernel for EightRowTiles = eight_row_tiles (1 to 8, checked by the caller), the numbering of
    // the fields, SitesInBlock (block.x if it is fixed at compile time, 0 if not) and the sites
    // computed.
    template <typename Float, bridge_cuda::SiteIndex Index, int SitesInBlock, int ComputedSites, typename... Args>
    void hop_gemm_launch_sites(int eight_row_tiles, dim3 grid, dim3 block, size_t shared, cudaStream_t stream, Args... args)
    {
        using namespace bridge_cuda;
        switch (eight_row_tiles) {
            case 1: hop_gemm_kernel<Float, 1, Index, SitesInBlock, ComputedSites><<<grid, block, shared, stream>>>(args...); break;
            case 2: hop_gemm_kernel<Float, 2, Index, SitesInBlock, ComputedSites><<<grid, block, shared, stream>>>(args...); break;
            case 3: hop_gemm_kernel<Float, 3, Index, SitesInBlock, ComputedSites><<<grid, block, shared, stream>>>(args...); break;
            case 4: hop_gemm_kernel<Float, 4, Index, SitesInBlock, ComputedSites><<<grid, block, shared, stream>>>(args...); break;
            case 5: hop_gemm_kernel<Float, 5, Index, SitesInBlock, ComputedSites><<<grid, block, shared, stream>>>(args...); break;
            case 6: hop_gemm_kernel<Float, 6, Index, SitesInBlock, ComputedSites><<<grid, block, shared, stream>>>(args...); break;
            case 7: hop_gemm_kernel<Float, 7, Index, SitesInBlock, ComputedSites><<<grid, block, shared, stream>>>(args...); break;
            case 8: hop_gemm_kernel<Float, 8, Index, SitesInBlock, ComputedSites><<<grid, block, shared, stream>>>(args...); break;
            default: break;
        }
    }

    // In single precision the common block of 32 sites (Ls <= 8) has its own instance, so that
    // the indices of the tile and of the fields are computed at compile time.
    template <typename Float, bridge_cuda::SiteIndex Index, int ComputedSites, typename... Args>
    void hop_gemm_launch(int eight_row_tiles, dim3 grid, dim3 block, size_t shared, cudaStream_t stream, Args... args)
    {
        if (sizeof(Float) == 4 && block.x == bridge_cuda::WarpSize) {
            hop_gemm_launch_sites<Float, Index, bridge_cuda::WarpSize, ComputedSites>(eight_row_tiles, grid, block, shared, stream, args...);
        } else {
            hop_gemm_launch_sites<Float, Index, 0, ComputedSites>(eight_row_tiles, grid, block, shared, stream, args...);
        }
    }

    // The sites of a block of threads of hop_gemm_kernel: as many as its threads and its shared
    // memory hold (with a part of the sites, the site list too), with whole warps where the
    // tensor cores are used (double precision); 0 where fewer than 4 fit or eight_row_tiles is above 8.
    template <typename Float>
    int hop_gemm_sites_in_block(int Ls)
    {
        const int eight_row_tiles = (2 * Ls + 7) / 8;
        const int most_threads = (sizeof(Float) == 8) ? bridge_cuda::HopGemmThreadsDouble : MAX_THREADS;
        for (int sites_in_block = bridge_cuda::WarpSize; sites_in_block >= 4; sites_in_block /= 2) {
            const bool whole_warps = sizeof(Float) == 4 || (sites_in_block * Ls) % 32 == 0;
            if (sites_in_block * Ls <= most_threads && whole_warps &&
                bridge_cuda::hop_gemm_shared<Float>(Ls, sites_in_block, bridge_cuda::BoundarySites) <= MAX_SHARED)
                return eight_row_tiles <= 8 ? sites_in_block : 0;
        }
        return 0;
    }

    // out = [from -] M H (b - c Y) in (hop_gemm_kernel) on all sites (h null, AllSites), the bulk
    // or the boundary of the output. 0 where the shape does not fit (hop_gemm_sites_in_block).
    template <typename Float>
    int hop_gemm(
        Float* d_out, const Float* d_in, const Float* d_gauge, const Float* d_from, const Float* d_m,
        const BridgeCudaGeometry* geom, double mass, double b5, double c5,
        int dagger, int out_even_odd, int vectors, const BridgeCudaCommInfo* h, int computed_sites,
        cudaStream_t stream)
    {
        using namespace bridge_cuda;
        const int Ls = geom->Ls, eight_row_tiles = (2 * Ls + 7) / 8;
        const int sites_in_block = hop_gemm_sites_in_block<Float>(Ls);
        if (sites_in_block == 0) return 0;
        const int sites = (out_even_odd != WholeLattice) ? volume(geom) / 2 : volume(geom);
        const int computed = (computed_sites == BoundarySites) ? h->boundary_sites : sites;
        if (computed == 0) return 1;
        const size_t shared = hop_gemm_shared<Float>(Ls, sites_in_block, computed_sites);
        dim3 block(sites_in_block, Ls);
        dim3 grid((computed + sites_in_block - 1) / sites_in_block, vectors);
        const auto lattice = hop_lattice<Float>(geom, (out_even_odd == WholeLattice) ? EvenSites : out_even_odd);

        // kappa 1/2, the hop coefficient of the domain-wall operator; the rest is in the matrix.
        const HopCoefficients<Float> coefficients{dagger != 0, static_cast<Float>(0.5),
                                                  static_cast<Float>(mass), static_cast<Float>(b5), static_cast<Float>(c5)};
        const CommInfo<Float> info = (h != nullptr) ? comm_info_of<Float>(h) : CommInfo<Float>{};
        auto launch = [&](auto index, auto part) {
            hop_gemm_launch<Float, decltype(index)::value, decltype(part)::value>(
                eight_row_tiles, grid, block, shared, stream, d_out, d_in, d_gauge, geom->link_rows, d_from, d_m, lattice,
                coefficients, info);
        };
        auto launch_part = [&](auto index) {
            if (computed_sites == BoundarySites) launch(index, std::integral_constant<int, BoundarySites>{});
            else if (computed_sites == BulkSites) launch(index, std::integral_constant<int, BulkSites>{});
            else launch(index, std::integral_constant<int, AllSites>{});
        };
        if (out_even_odd == WholeLattice) {
            launch_part(std::integral_constant<SiteIndex, SiteIndex::Lexical>{});
        } else {
            launch_part(std::integral_constant<SiteIndex, SiteIndex::EvenOdd>{});
        }
        return 1;
    }
}

extern "C" {

void bridge_cuda_hop_sap_blocks_f32(
    float* d_out, const float* d_in, const float* d_gauge, const float* d_from, const float* d_clover,
    const BridgeCudaGeometry* geom, double kappa, int dagger, int vectors, const int* cut,
    cudaStream_t stream)
{
    hop_sap_blocks<float>(d_out, d_in, d_gauge, d_from, d_clover, geom, kappa, dagger, vectors, cut, stream);
}

void bridge_cuda_hop_sap_blocks_f64(
    double* d_out, const double* d_in, const double* d_gauge, const double* d_from, const double* d_clover,
    const BridgeCudaGeometry* geom, double kappa, int dagger, int vectors, const int* cut,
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

void bridge_cuda_mdwf_dslash_1pass_f32(
    float* d_out, const float* d_in, const float* d_gauge,
    const BridgeCudaGeometry* geom, const BridgeCudaMdwfParams* params,
    int vectors, cudaStream_t stream)
{
    auto kernel = (vectors == 1) ? bridge_cuda::mdwf_dslash_1pass_kernel<float, false> : bridge_cuda::mdwf_dslash_1pass_kernel<float, true>;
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

void bridge_cuda_hop_f32(
    float* d_out, const float* d_in, const float* d_gauge, const float* d_from, const float* d_clover,
    const BridgeCudaGeometry* geom, double kappa, double mass, double b5, double c5,
    int dagger, int out_even_odd, int vectors, cudaStream_t stream)
{
    hop_comm<float>(d_out, d_in, d_gauge, d_from, d_clover, geom, kappa, mass, b5, c5, dagger,
                  out_even_odd, vectors, nullptr, bridge_cuda::AllSites, stream);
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

void bridge_cuda_gamma5_f32(
    float* d_out, const float* d_in, int sites, int Ls, int reflect, cudaStream_t stream)
{
    bridge_cuda::gamma5_kernel<float><<<bridge_cuda::grid_size_for(sites, BLOCK_SIZE), BLOCK_SIZE, 0, stream>>>(
        d_out, d_in, sites, Ls, reflect
    );
}

void bridge_cuda_mdwf_dslash_1pass_f64(
    double* d_out, const double* d_in, const double* d_gauge,
    const BridgeCudaGeometry* geom, const BridgeCudaMdwfParams* params,
    int vectors, cudaStream_t stream)
{
    auto kernel = (vectors == 1) ? bridge_cuda::mdwf_dslash_1pass_kernel<double, false> : bridge_cuda::mdwf_dslash_1pass_kernel<double, true>;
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

void bridge_cuda_hop_f64(
    double* d_out, const double* d_in, const double* d_gauge, const double* d_from, const double* d_clover,
    const BridgeCudaGeometry* geom, double kappa, double mass, double b5, double c5,
    int dagger, int out_even_odd, int vectors, cudaStream_t stream)
{
    hop_comm<double>(d_out, d_in, d_gauge, d_from, d_clover, geom, kappa, mass, b5, c5, dagger,
                  out_even_odd, vectors, nullptr, bridge_cuda::AllSites, stream);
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

void bridge_cuda_gamma5_f64(
    double* d_out, const double* d_in, int sites, int Ls, int reflect, cudaStream_t stream)
{
    bridge_cuda::gamma5_kernel<double><<<bridge_cuda::grid_size_for(sites, BLOCK_SIZE), BLOCK_SIZE, 0, stream>>>(
        d_out, d_in, sites, Ls, reflect
    );
}

void bridge_cuda_fifth_gemm_f32(
    float* d_out, const float* d_in, const float* d_from, const float* d_m,
    int sites, int Ls, cudaStream_t stream)
{
    int blocks = (sites + bridge_cuda::WarpSize - 1) / bridge_cuda::WarpSize;
    int grid = bridge_cuda::grid_size_for(blocks * bridge_cuda::FifthColumns, BLOCK_SIZE);
    // The padded matrix: 8 EightRowTiles rows of m_row_stride reals.
    int eight_row_tiles = (2 * Ls + 7) / 8, m_row_stride = (2 * Ls + 3) / 4 * 4;
    size_t shared = static_cast<size_t>(8 * eight_row_tiles * m_row_stride) * sizeof(float);
    switch (eight_row_tiles) {
        case 1: bridge_cuda::fifth_gemm_columns_kernel<float, 1><<<grid, BLOCK_SIZE, shared, stream>>>(d_out, d_in, d_from, d_m, blocks, Ls); break;
        case 2: bridge_cuda::fifth_gemm_columns_kernel<float, 2><<<grid, BLOCK_SIZE, shared, stream>>>(d_out, d_in, d_from, d_m, blocks, Ls); break;
        case 3: bridge_cuda::fifth_gemm_columns_kernel<float, 3><<<grid, BLOCK_SIZE, shared, stream>>>(d_out, d_in, d_from, d_m, blocks, Ls); break;
        case 4: bridge_cuda::fifth_gemm_columns_kernel<float, 4><<<grid, BLOCK_SIZE, shared, stream>>>(d_out, d_in, d_from, d_m, blocks, Ls); break;
        case 5: bridge_cuda::fifth_gemm_columns_kernel<float, 5><<<grid, BLOCK_SIZE, shared, stream>>>(d_out, d_in, d_from, d_m, blocks, Ls); break;
        case 6: bridge_cuda::fifth_gemm_columns_kernel<float, 6><<<grid, BLOCK_SIZE, shared, stream>>>(d_out, d_in, d_from, d_m, blocks, Ls); break;
        case 7: bridge_cuda::fifth_gemm_columns_kernel<float, 7><<<grid, BLOCK_SIZE, shared, stream>>>(d_out, d_in, d_from, d_m, blocks, Ls); break;
        case 8: bridge_cuda::fifth_gemm_columns_kernel<float, 8><<<grid, BLOCK_SIZE, shared, stream>>>(d_out, d_in, d_from, d_m, blocks, Ls); break;
        case 9: bridge_cuda::fifth_gemm_columns_kernel<float, 9><<<grid, BLOCK_SIZE, shared, stream>>>(d_out, d_in, d_from, d_m, blocks, Ls); break;
        case 10: bridge_cuda::fifth_gemm_columns_kernel<float, 10><<<grid, BLOCK_SIZE, shared, stream>>>(d_out, d_in, d_from, d_m, blocks, Ls); break;
        case 11: bridge_cuda::fifth_gemm_columns_kernel<float, 11><<<grid, BLOCK_SIZE, shared, stream>>>(d_out, d_in, d_from, d_m, blocks, Ls); break;
        case 12: bridge_cuda::fifth_gemm_columns_kernel<float, 12><<<grid, BLOCK_SIZE, shared, stream>>>(d_out, d_in, d_from, d_m, blocks, Ls); break;
        case 13: bridge_cuda::fifth_gemm_columns_kernel<float, 13><<<grid, BLOCK_SIZE, shared, stream>>>(d_out, d_in, d_from, d_m, blocks, Ls); break;
        case 14: bridge_cuda::fifth_gemm_columns_kernel<float, 14><<<grid, BLOCK_SIZE, shared, stream>>>(d_out, d_in, d_from, d_m, blocks, Ls); break;
        case 15: bridge_cuda::fifth_gemm_columns_kernel<float, 15><<<grid, BLOCK_SIZE, shared, stream>>>(d_out, d_in, d_from, d_m, blocks, Ls); break;
        case 16: bridge_cuda::fifth_gemm_columns_kernel<float, 16><<<grid, BLOCK_SIZE, shared, stream>>>(d_out, d_in, d_from, d_m, blocks, Ls); break;
        default: break;  // Ls is at most 64
    }
}

void bridge_cuda_fifth_gemm_f64(
    double* d_out, const double* d_in, const double* d_from, const double* d_m,
    int sites, int Ls, cudaStream_t stream)
{
    int blocks = (sites + bridge_cuda::WarpSize - 1) / bridge_cuda::WarpSize;
    // A warp for every strip of 8 columns of every block, 8 warps to a block of threads.
    int grid = (blocks * bridge_cuda::FifthStrips + 7) / 8;
    // The copy of the matrix in the shared memory: 8 EightRowTiles rows of m_shared_row_stride reals.
    int eight_row_tiles = (2 * Ls + 7) / 8, m_shared_row_stride = (2 * Ls + 15) / 16 * 16;
    size_t shared = static_cast<size_t>(8 * eight_row_tiles * m_shared_row_stride) * sizeof(double);
    switch (eight_row_tiles) {
        case 1: bridge_cuda::fifth_gemm_mma_kernel<1><<<grid, 256, shared, stream>>>(d_out, d_in, d_from, d_m, blocks, Ls); break;
        case 2: bridge_cuda::fifth_gemm_mma_kernel<2><<<grid, 256, shared, stream>>>(d_out, d_in, d_from, d_m, blocks, Ls); break;
        case 3: bridge_cuda::fifth_gemm_mma_kernel<3><<<grid, 256, shared, stream>>>(d_out, d_in, d_from, d_m, blocks, Ls); break;
        case 4: bridge_cuda::fifth_gemm_mma_kernel<4><<<grid, 256, shared, stream>>>(d_out, d_in, d_from, d_m, blocks, Ls); break;
        case 5: bridge_cuda::fifth_gemm_mma_kernel<5><<<grid, 256, shared, stream>>>(d_out, d_in, d_from, d_m, blocks, Ls); break;
        case 6: bridge_cuda::fifth_gemm_mma_kernel<6><<<grid, 256, shared, stream>>>(d_out, d_in, d_from, d_m, blocks, Ls); break;
        case 7: bridge_cuda::fifth_gemm_mma_kernel<7><<<grid, 256, shared, stream>>>(d_out, d_in, d_from, d_m, blocks, Ls); break;
        case 8: bridge_cuda::fifth_gemm_mma_kernel<8><<<grid, 256, shared, stream>>>(d_out, d_in, d_from, d_m, blocks, Ls); break;
        case 9: bridge_cuda::fifth_gemm_mma_kernel<9><<<grid, 256, shared, stream>>>(d_out, d_in, d_from, d_m, blocks, Ls); break;
        case 10: bridge_cuda::fifth_gemm_mma_kernel<10><<<grid, 256, shared, stream>>>(d_out, d_in, d_from, d_m, blocks, Ls); break;
        case 11: bridge_cuda::fifth_gemm_mma_kernel<11><<<grid, 256, shared, stream>>>(d_out, d_in, d_from, d_m, blocks, Ls); break;
        case 12: bridge_cuda::fifth_gemm_mma_kernel<12><<<grid, 256, shared, stream>>>(d_out, d_in, d_from, d_m, blocks, Ls); break;
        case 13: bridge_cuda::fifth_gemm_mma_kernel<13><<<grid, 256, shared, stream>>>(d_out, d_in, d_from, d_m, blocks, Ls); break;
        case 14: bridge_cuda::fifth_gemm_mma_kernel<14><<<grid, 256, shared, stream>>>(d_out, d_in, d_from, d_m, blocks, Ls); break;
        case 15: bridge_cuda::fifth_gemm_mma_kernel<15><<<grid, 256, shared, stream>>>(d_out, d_in, d_from, d_m, blocks, Ls); break;
        case 16: bridge_cuda::fifth_gemm_mma_kernel<16><<<grid, 256, shared, stream>>>(d_out, d_in, d_from, d_m, blocks, Ls); break;
        default: break;  // Ls is at most 64
    }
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

void bridge_cuda_fifth_gemm_tf32_f32(
    float* d_out, const float* d_in, const float* d_from, const float* d_m,
    int sites, int Ls, cudaStream_t stream)
{
    int blocks = (sites + bridge_cuda::WarpSize - 1) / bridge_cuda::WarpSize;
    // A warp for every strip of 8 columns of every block, 8 warps to a block of threads.
    int grid = (blocks * bridge_cuda::FifthStrips + 7) / 8;
    int sixteen_row_tiles = (2 * Ls + 15) / 16, m_shared_row_stride = (2 * Ls + 31) / 32 * 32;
    size_t shared = static_cast<size_t>(16 * sixteen_row_tiles * m_shared_row_stride) * sizeof(float);
    switch (sixteen_row_tiles) {
        case 1: bridge_cuda::fifth_gemm_tf32_kernel<1><<<grid, 256, shared, stream>>>(d_out, d_in, d_from, d_m, blocks, Ls); break;
        case 2: bridge_cuda::fifth_gemm_tf32_kernel<2><<<grid, 256, shared, stream>>>(d_out, d_in, d_from, d_m, blocks, Ls); break;
        case 3: bridge_cuda::fifth_gemm_tf32_kernel<3><<<grid, 256, shared, stream>>>(d_out, d_in, d_from, d_m, blocks, Ls); break;
        case 4: bridge_cuda::fifth_gemm_tf32_kernel<4><<<grid, 256, shared, stream>>>(d_out, d_in, d_from, d_m, blocks, Ls); break;
        default: break;  // Ls is at most 32
    }
}

int bridge_cuda_hop_gemm_fits_f32(int Ls) { return hop_gemm_sites_in_block<float>(Ls) > 0; }

int bridge_cuda_hop_gemm_fits_f64(int Ls) { return hop_gemm_sites_in_block<double>(Ls) > 0; }

int bridge_cuda_hop_gemm_f32(
    float* d_out, const float* d_in, const float* d_gauge, const float* d_from, const float* d_m,
    const BridgeCudaGeometry* geom, double mass, double b5, double c5,
    int dagger, int out_even_odd, int vectors, cudaStream_t stream)
{
    return hop_gemm<float>(d_out, d_in, d_gauge, d_from, d_m, geom, mass, b5, c5, dagger, out_even_odd, vectors,
                           nullptr, bridge_cuda::AllSites, stream);
}

int bridge_cuda_hop_gemm_f64(
    double* d_out, const double* d_in, const double* d_gauge, const double* d_from, const double* d_m,
    const BridgeCudaGeometry* geom, double mass, double b5, double c5,
    int dagger, int out_even_odd, int vectors, cudaStream_t stream)
{
    return hop_gemm<double>(d_out, d_in, d_gauge, d_from, d_m, geom, mass, b5, c5, dagger, out_even_odd, vectors,
                            nullptr, bridge_cuda::AllSites, stream);
}

int bridge_cuda_hop_gemm_comm_f32(
    float* d_out, const float* d_in, const float* d_gauge, const float* d_from, const float* d_m,
    const BridgeCudaGeometry* geom, double mass, double b5, double c5,
    int dagger, int out_even_odd, int vectors, const BridgeCudaCommInfo* info, int computed_sites,
    cudaStream_t stream)
{
    return hop_gemm<float>(d_out, d_in, d_gauge, d_from, d_m, geom, mass, b5, c5, dagger, out_even_odd, vectors,
                           info, computed_sites, stream);
}

int bridge_cuda_hop_gemm_comm_f64(
    double* d_out, const double* d_in, const double* d_gauge, const double* d_from, const double* d_m,
    const BridgeCudaGeometry* geom, double mass, double b5, double c5,
    int dagger, int out_even_odd, int vectors, const BridgeCudaCommInfo* info, int computed_sites,
    cudaStream_t stream)
{
    return hop_gemm<double>(d_out, d_in, d_gauge, d_from, d_m, geom, mass, b5, c5, dagger, out_even_odd, vectors,
                            info, computed_sites, stream);
}

} // extern "C"
