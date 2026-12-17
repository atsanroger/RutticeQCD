#include "fermion/mdwf.cuh"
#include "fermion/fifth_gemm.cuh"
#include "bridge_cuda.h"
#include <algorithm>

namespace {
    constexpr int BLOCK_SIZE = 256;

    inline int get_grid_size(int total_elems) {
        int grid = (total_elems + BLOCK_SIZE - 1) / BLOCK_SIZE;
        return std::min(grid, 1024);
    }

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
        for (int f = 0; f < 8; ++f) {
            info.recv[f] = static_cast<const Float*>(h->recv[f]);
            info.bc[f] = static_cast<Float>(h->bc[f]);
        }
        for (int mu = 0; mu < 4; ++mu) info.do_comm[mu] = h->do_comm[mu];
        info.boundary = h->boundary;
        info.boundary_sites = h->boundary_sites;
        return info;
    }

    // The hops (hop_kernel) on the bulk (BulkSites) or the boundary (BoundarySites) of the output.
    // The instance of hop_kernel for part P of the output: one vector or several; the clover
    // operator, another four-dimensional one (Ls 1, b 1, c 0), or a five-dimensional one.
    template <typename Float, int ComputedSites>
    auto hop_instance(int vectors, bool clover, bool four_d)
    {
        using namespace bridge_cuda;
        if (clover) return (vectors == 1) ? hop_kernel<Float, false, ComputedSites, true, true> : hop_kernel<Float, true, ComputedSites, true, true>;
        if (four_d) return (vectors == 1) ? hop_kernel<Float, false, ComputedSites, false, true> : hop_kernel<Float, true, ComputedSites, false, true>;
        return (vectors == 1) ? hop_kernel<Float, false, ComputedSites> : hop_kernel<Float, true, ComputedSites>;
    }

    // The hops (hop_kernel) on the whole output (AllSites, h null), its bulk (BulkSites) or its
    // boundary (BoundarySites); with the blocks d_clover, the clover operator T d_from + H d_in.
    template <typename Float>
    void hop_part(
        Float* d_out, const Float* d_in, const Float* d_gauge, const Float* d_from,
        const Float* d_clover, const BridgeCudaGeometry* geom, double kappa, double mass,
        double b5, double c5, int dagger, int target_parity, int vectors,
        const BridgeCudaCommInfo* h, int computed_sites, cudaStream_t stream)
    {
        using namespace bridge_cuda;
        const int sites = (target_parity >= 0) ? volume(geom) / 2 : volume(geom);
        const int threads = (computed_sites == BoundarySites) ? h->boundary_sites : sites;
        if (threads == 0) return;
        const bool clover = d_clover != nullptr;
        const bool four_d = geom->Ls == 1 && b5 == 1.0 && c5 == 0.0;
        auto kernel = (computed_sites == BoundarySites) ? hop_instance<Float, BoundarySites>(vectors, clover, four_d)
            : (computed_sites == BulkSites) ? hop_instance<Float, BulkSites>(vectors, clover, four_d)
            : hop_instance<Float, AllSites>(vectors, clover, four_d);
        kernel<<<site_grid(threads, geom->Ls, vectors), site_block(geom->Ls, vectors), 0, stream>>>(
            d_out, d_in, d_gauge, geom->link_rows, d_from,
            geom->dims[0], geom->dims[1], geom->dims[2], geom->dims[3],
            static_cast<Float>(geom->bc[0]), static_cast<Float>(geom->bc[1]),
            static_cast<Float>(geom->bc[2]), static_cast<Float>(geom->bc[3]),
            geom->Ls, vectors, target_parity,
            static_cast<Float>(dagger ? -1 : 1), static_cast<Float>(kappa),
            static_cast<Float>(mass), static_cast<Float>(b5), static_cast<Float>(c5),
            (h != nullptr) ? comm_info_of<Float>(h) : CommInfo<Float>{}, d_clover, SAPBlockCut{});
    }

    // The four-dimensional operator restricted to the blocks of one color (hop_kernel with a
    // SAPBlockCut; cut: extent[NDim], color, shift): out = from - H in, or T from + H in with the
    // clover blocks, on the blocks of that color, zero elsewhere. The block operator of the
    // Schwarz smoother.
    template <typename Float>
    void hop_block(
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
            geom->dims[0], geom->dims[1], geom->dims[2], geom->dims[3],
            static_cast<Float>(geom->bc[0]), static_cast<Float>(geom->bc[1]),
            static_cast<Float>(geom->bc[2]), static_cast<Float>(geom->bc[3]),
            1, vectors, -1,
            static_cast<Float>(dagger ? -1 : 1), static_cast<Float>(kappa),
            static_cast<Float>(0), static_cast<Float>(1), static_cast<Float>(0),
            CommInfo<Float>{}, d_clover, blocks);
    }

    // D in one pass (mdwf_dslash_1pass_kernel) on the bulk or the boundary.
    template <typename Float>
    void dslash_part(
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
            geom->dims[0], geom->dims[1], geom->dims[2], geom->dims[3],
            static_cast<Float>(geom->bc[0]), static_cast<Float>(geom->bc[1]),
            static_cast<Float>(geom->bc[2]), static_cast<Float>(geom->bc[3]),
            geom->Ls, vectors,
            static_cast<Float>(params->M5), static_cast<Float>(params->mass),
            static_cast<Float>(params->b5), static_cast<Float>(params->c5),
            comm_info_of<Float>(h));
    }

    // The buffer of one face (hop_pack_kernel).
    template <typename Float>
    void hop_pack(
        Float* d_send, const Float* d_in, const Float* d_gauge,
        const BridgeCudaGeometry* geom, double mass, double b5, double c5,
        int dagger, int in_parity, int face, int vectors, cudaStream_t stream)
    {
        using namespace bridge_cuda;
        const int sites = sites_in_face(face % 4, geom->dims, in_parity >= 0);
        const int site_spinors = geom->Ls * vectors;
        const dim3 block(32, 8);
        const dim3 grid((sites + block.x - 1) / block.x, (site_spinors + block.y - 1) / block.y);
        hop_pack_kernel<Float><<<grid, block, 0, stream>>>(
            d_send, d_in, d_gauge, geom->link_rows,
            geom->dims[0], geom->dims[1], geom->dims[2], geom->dims[3],
            geom->Ls, vectors, in_parity, face,
            static_cast<Float>(dagger ? -1 : 1),
            static_cast<Float>(mass), static_cast<Float>(b5), static_cast<Float>(c5));
    }
}

extern "C" {

void bridge_cuda_hop_block_f32(
    float* d_out, const float* d_in, const float* d_gauge, const float* d_from, const float* d_clover,
    const BridgeCudaGeometry* geom, double kappa, int dagger, int vectors, const int* cut,
    cudaStream_t stream)
{
    hop_block<float>(d_out, d_in, d_gauge, d_from, d_clover, geom, kappa, dagger, vectors, cut, stream);
}

void bridge_cuda_hop_block_f64(
    double* d_out, const double* d_in, const double* d_gauge, const double* d_from, const double* d_clover,
    const BridgeCudaGeometry* geom, double kappa, int dagger, int vectors, const int* cut,
    cudaStream_t stream)
{
    hop_block<double>(d_out, d_in, d_gauge, d_from, d_clover, geom, kappa, dagger, vectors, cut, stream);
}

void bridge_cuda_hop_part_f32(
    float* d_out, const float* d_in, const float* d_gauge, const float* d_from, const float* d_clover,
    const BridgeCudaGeometry* geom, double kappa, double mass, double b5, double c5,
    int dagger, int target_parity, int vectors, const BridgeCudaCommInfo* info, int computed_sites,
    cudaStream_t stream)
{
    hop_part<float>(d_out, d_in, d_gauge, d_from, d_clover, geom, kappa, mass, b5, c5, dagger,
                    target_parity, vectors, info, computed_sites, stream);
}

void bridge_cuda_hop_part_f64(
    double* d_out, const double* d_in, const double* d_gauge, const double* d_from, const double* d_clover,
    const BridgeCudaGeometry* geom, double kappa, double mass, double b5, double c5,
    int dagger, int target_parity, int vectors, const BridgeCudaCommInfo* info, int computed_sites,
    cudaStream_t stream)
{
    hop_part<double>(d_out, d_in, d_gauge, d_from, d_clover, geom, kappa, mass, b5, c5, dagger,
                     target_parity, vectors, info, computed_sites, stream);
}

void bridge_cuda_mdwf_dslash_part_f32(
    float* d_out, const float* d_in, const float* d_gauge,
    const BridgeCudaGeometry* geom, const BridgeCudaMdwfParams* params,
    int vectors, const BridgeCudaCommInfo* info, int computed_sites, cudaStream_t stream)
{
    dslash_part<float>(d_out, d_in, d_gauge, geom, params, vectors, info, computed_sites, stream);
}

void bridge_cuda_mdwf_dslash_part_f64(
    double* d_out, const double* d_in, const double* d_gauge,
    const BridgeCudaGeometry* geom, const BridgeCudaMdwfParams* params,
    int vectors, const BridgeCudaCommInfo* info, int computed_sites, cudaStream_t stream)
{
    dslash_part<double>(d_out, d_in, d_gauge, geom, params, vectors, info, computed_sites, stream);
}

void bridge_cuda_hop_pack_f32(
    float* d_send, const float* d_in, const float* d_gauge,
    const BridgeCudaGeometry* geom, double mass, double b5, double c5,
    int dagger, int in_parity, int face, int vectors, cudaStream_t stream)
{
    hop_pack<float>(d_send, d_in, d_gauge, geom, mass, b5, c5, dagger, in_parity, face, vectors, stream);
}

void bridge_cuda_hop_pack_f64(
    double* d_send, const double* d_in, const double* d_gauge,
    const BridgeCudaGeometry* geom, double mass, double b5, double c5,
    int dagger, int in_parity, int face, int vectors, cudaStream_t stream)
{
    hop_pack<double>(d_send, d_in, d_gauge, geom, mass, b5, c5, dagger, in_parity, face, vectors, stream);
}

void bridge_cuda_mdwf_dslash_1pass_f32(
    float* d_out, const float* d_in, const float* d_gauge,
    const BridgeCudaGeometry* geom, const BridgeCudaMdwfParams* params,
    int vectors, cudaStream_t stream)
{
    auto kernel = (vectors == 1) ? bridge_cuda::mdwf_dslash_1pass_kernel<float, false> : bridge_cuda::mdwf_dslash_1pass_kernel<float, true>;
    kernel<<<site_grid(volume(geom), geom->Ls, vectors), site_block(geom->Ls, vectors), 0, stream>>>(
        d_out, d_in, d_gauge, geom->link_rows,
        geom->dims[0], geom->dims[1], geom->dims[2], geom->dims[3],
        static_cast<float>(geom->bc[0]), static_cast<float>(geom->bc[1]),
        static_cast<float>(geom->bc[2]), static_cast<float>(geom->bc[3]),
        geom->Ls, vectors,
        static_cast<float>(params->M5), static_cast<float>(params->mass), static_cast<float>(params->b5), static_cast<float>(params->c5),
        bridge_cuda::CommInfo<float>{}
    );
}

void bridge_cuda_hop_f32(
    float* d_out, const float* d_in, const float* d_gauge, const float* d_from, const float* d_clover,
    const BridgeCudaGeometry* geom, double kappa, double mass, double b5, double c5,
    int dagger, int target_parity, int vectors, cudaStream_t stream)
{
    hop_part<float>(d_out, d_in, d_gauge, d_from, d_clover, geom, kappa, mass, b5, c5, dagger,
                  target_parity, vectors, nullptr, bridge_cuda::AllSites, stream);
}

void bridge_cuda_mdwf_fifth_f32(
    float* d_out, const float* d_x, double a1, double y1,
    const float* d_z, double a2, double y2,
    int sites, int Ls, double mass, int dagger, cudaStream_t stream)
{
    bridge_cuda::mdwf_fifth_kernel<float><<<get_grid_size(sites), BLOCK_SIZE, 0, stream>>>(
        d_out, d_x, d_z, sites, Ls, static_cast<float>(mass),
        static_cast<float>(a1), static_cast<float>(y1), static_cast<float>(a2), static_cast<float>(y2), dagger
    );
}

void bridge_cuda_parity_copy_f32(
    float* d_half, float* d_full, const BridgeCudaGeometry* geom, int parity, int to_half,
    int vectors, cudaStream_t stream)
{
    bridge_cuda::parity_copy_kernel<float><<<site_grid(volume(geom) / 2, 1, vectors), site_block(1, vectors), 0, stream>>>(
        d_half, d_full,
        geom->dims[0], geom->dims[1], geom->dims[2], geom->dims[3],
        geom->Ls, parity, to_half, vectors
    );
}

void bridge_cuda_gamma5_f32(
    float* d_out, const float* d_in, int sites, int Ls, int reflect, cudaStream_t stream)
{
    bridge_cuda::gamma5_kernel<float><<<get_grid_size(sites), BLOCK_SIZE, 0, stream>>>(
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
        geom->dims[0], geom->dims[1], geom->dims[2], geom->dims[3],
        static_cast<double>(geom->bc[0]), static_cast<double>(geom->bc[1]),
        static_cast<double>(geom->bc[2]), static_cast<double>(geom->bc[3]),
        geom->Ls, vectors,
        static_cast<double>(params->M5), static_cast<double>(params->mass), static_cast<double>(params->b5), static_cast<double>(params->c5),
        bridge_cuda::CommInfo<double>{}
    );
}

void bridge_cuda_hop_f64(
    double* d_out, const double* d_in, const double* d_gauge, const double* d_from, const double* d_clover,
    const BridgeCudaGeometry* geom, double kappa, double mass, double b5, double c5,
    int dagger, int target_parity, int vectors, cudaStream_t stream)
{
    hop_part<double>(d_out, d_in, d_gauge, d_from, d_clover, geom, kappa, mass, b5, c5, dagger,
                  target_parity, vectors, nullptr, bridge_cuda::AllSites, stream);
}

void bridge_cuda_mdwf_fifth_f64(
    double* d_out, const double* d_x, double a1, double y1,
    const double* d_z, double a2, double y2,
    int sites, int Ls, double mass, int dagger, cudaStream_t stream)
{
    bridge_cuda::mdwf_fifth_kernel<double><<<get_grid_size(sites), BLOCK_SIZE, 0, stream>>>(
        d_out, d_x, d_z, sites, Ls, static_cast<double>(mass),
        static_cast<double>(a1), static_cast<double>(y1), static_cast<double>(a2), static_cast<double>(y2), dagger
    );
}

void bridge_cuda_parity_copy_f64(
    double* d_half, double* d_full, const BridgeCudaGeometry* geom, int parity, int to_half,
    int vectors, cudaStream_t stream)
{
    bridge_cuda::parity_copy_kernel<double><<<site_grid(volume(geom) / 2, 1, vectors), site_block(1, vectors), 0, stream>>>(
        d_half, d_full,
        geom->dims[0], geom->dims[1], geom->dims[2], geom->dims[3],
        geom->Ls, parity, to_half, vectors
    );
}

void bridge_cuda_gamma5_f64(
    double* d_out, const double* d_in, int sites, int Ls, int reflect, cudaStream_t stream)
{
    bridge_cuda::gamma5_kernel<double><<<get_grid_size(sites), BLOCK_SIZE, 0, stream>>>(
        d_out, d_in, sites, Ls, reflect
    );
}

void bridge_cuda_fifth_gemm_f32(
    float* d_out, const float* d_in, const float* d_from, const float* d_m,
    int sites, int Ls, cudaStream_t stream)
{
    int blocks = (sites + bridge_cuda::WarpSize - 1) / bridge_cuda::WarpSize;
    int grid = get_grid_size(blocks * bridge_cuda::FifthColumns);
    // The padded matrix: 8 EightRowTiles rows of K4 reals.
    int nt = (2 * Ls + 7) / 8, k4 = (2 * Ls + 3) / 4 * 4;
    size_t shared = static_cast<size_t>(8 * nt * k4) * sizeof(float);
    switch (nt) {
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
    // The copy of the matrix in the shared memory: 8 EightRowTiles rows of K16 reals.
    int nt = (2 * Ls + 7) / 8, k16 = (2 * Ls + 15) / 16 * 16;
    size_t shared = static_cast<size_t>(8 * nt * k16) * sizeof(double);
    switch (nt) {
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
    // The threads of hop_faces_kernel (fermion/hops.cuh): FacesSites sites and FacesSiteSpinors
    // spinors of each per block.
    dim3 faces_block() { return dim3(bridge_cuda::FacesSites, bridge_cuda::FacesSiteSpinors); }
    dim3 faces_grid(int sites, int Ls, int vectors) {
        return dim3((sites + bridge_cuda::FacesSites - 1) / bridge_cuda::FacesSites,
                    (Ls * vectors + bridge_cuda::FacesSiteSpinors - 1) / bridge_cuda::FacesSiteSpinors);
    }
}

void bridge_cuda_hop_faces_comm_f32(
    float* d_faces, float* d_inside, const float* d_in, const float* d_gauge,
    const BridgeCudaGeometry* geom, double kappa, double mass, double b5, double c5,
    const int* block, int vectors, const BridgeCudaCommInfo* info, cudaStream_t stream)
{
    bridge_cuda::hop_faces_kernel<float, true><<<faces_grid(volume(geom), geom->Ls, vectors), faces_block(), 0, stream>>>(
        d_faces, d_inside, d_in, d_gauge, geom->link_rows,
        geom->dims[0], geom->dims[1], geom->dims[2], geom->dims[3],
        static_cast<float>(geom->bc[0]), static_cast<float>(geom->bc[1]),
        static_cast<float>(geom->bc[2]), static_cast<float>(geom->bc[3]),
        geom->Ls, vectors, block[0], block[1], block[2], block[3],
        static_cast<float>(kappa), static_cast<float>(mass), static_cast<float>(b5), static_cast<float>(c5),
        comm_info_of<float>(info)
    );
}

void bridge_cuda_hop_faces_comm_f64(
    double* d_faces, double* d_inside, const double* d_in, const double* d_gauge,
    const BridgeCudaGeometry* geom, double kappa, double mass, double b5, double c5,
    const int* block, int vectors, const BridgeCudaCommInfo* info, cudaStream_t stream)
{
    bridge_cuda::hop_faces_kernel<double, true><<<faces_grid(volume(geom), geom->Ls, vectors), faces_block(), 0, stream>>>(
        d_faces, d_inside, d_in, d_gauge, geom->link_rows,
        geom->dims[0], geom->dims[1], geom->dims[2], geom->dims[3],
        static_cast<double>(geom->bc[0]), static_cast<double>(geom->bc[1]),
        static_cast<double>(geom->bc[2]), static_cast<double>(geom->bc[3]),
        geom->Ls, vectors, block[0], block[1], block[2], block[3],
        static_cast<double>(kappa), static_cast<double>(mass), static_cast<double>(b5), static_cast<double>(c5),
        comm_info_of<double>(info)
    );
}

void bridge_cuda_hop_faces_f32(
    float* d_faces, float* d_inside, const float* d_in, const float* d_gauge,
    const BridgeCudaGeometry* geom, double kappa, double mass, double b5, double c5,
    const int* block, int vectors, cudaStream_t stream)
{
    bridge_cuda::hop_faces_kernel<float><<<faces_grid(volume(geom), geom->Ls, vectors), faces_block(), 0, stream>>>(
        d_faces, d_inside, d_in, d_gauge, geom->link_rows,
        geom->dims[0], geom->dims[1], geom->dims[2], geom->dims[3],
        static_cast<float>(geom->bc[0]), static_cast<float>(geom->bc[1]),
        static_cast<float>(geom->bc[2]), static_cast<float>(geom->bc[3]),
        geom->Ls, vectors, block[0], block[1], block[2], block[3],
        static_cast<float>(kappa), static_cast<float>(mass), static_cast<float>(b5), static_cast<float>(c5)
    );
}

void bridge_cuda_hop_faces_f64(
    double* d_faces, double* d_inside, const double* d_in, const double* d_gauge,
    const BridgeCudaGeometry* geom, double kappa, double mass, double b5, double c5,
    const int* block, int vectors, cudaStream_t stream)
{
    bridge_cuda::hop_faces_kernel<double><<<faces_grid(volume(geom), geom->Ls, vectors), faces_block(), 0, stream>>>(
        d_faces, d_inside, d_in, d_gauge, geom->link_rows,
        geom->dims[0], geom->dims[1], geom->dims[2], geom->dims[3],
        static_cast<double>(geom->bc[0]), static_cast<double>(geom->bc[1]),
        static_cast<double>(geom->bc[2]), static_cast<double>(geom->bc[3]),
        geom->Ls, vectors, block[0], block[1], block[2], block[3],
        static_cast<double>(kappa), static_cast<double>(mass), static_cast<double>(b5), static_cast<double>(c5)
    );
}

void bridge_cuda_walls_f32(
    float* d_out, const float* d_in, int sites, int Ls, int s_minus, int s_plus, int to_4d,
    int vectors, cudaStream_t stream)
{
    bridge_cuda::walls_kernel<float><<<site_grid(sites, 1, vectors), site_block(1, vectors), 0, stream>>>(
        d_out, d_in, sites, Ls, s_minus, s_plus, to_4d, vectors
    );
}

void bridge_cuda_walls_f64(
    double* d_out, const double* d_in, int sites, int Ls, int s_minus, int s_plus, int to_4d,
    int vectors, cudaStream_t stream)
{
    bridge_cuda::walls_kernel<double><<<site_grid(sites, 1, vectors), site_block(1, vectors), 0, stream>>>(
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
    int nt = (2 * Ls + 15) / 16, k32 = (2 * Ls + 31) / 32 * 32;
    size_t shared = static_cast<size_t>(16 * nt * k32) * sizeof(float);
    switch (nt) {
        case 1: bridge_cuda::fifth_gemm_tf32_kernel<1><<<grid, 256, shared, stream>>>(d_out, d_in, d_from, d_m, blocks, Ls); break;
        case 2: bridge_cuda::fifth_gemm_tf32_kernel<2><<<grid, 256, shared, stream>>>(d_out, d_in, d_from, d_m, blocks, Ls); break;
        case 3: bridge_cuda::fifth_gemm_tf32_kernel<3><<<grid, 256, shared, stream>>>(d_out, d_in, d_from, d_m, blocks, Ls); break;
        case 4: bridge_cuda::fifth_gemm_tf32_kernel<4><<<grid, 256, shared, stream>>>(d_out, d_in, d_from, d_m, blocks, Ls); break;
        default: break;  // Ls is at most 32
    }
}

int bridge_cuda_hop_gemm_f32(
    float* d_out, const float* d_in, const float* d_gauge, const float* d_from, const float* d_m,
    const BridgeCudaGeometry* geom, double mass, double b5, double c5,
    int dagger, int target_parity, int vectors, cudaStream_t stream)
{
    int sites = (target_parity >= 0) ? volume(geom) / 2 : volume(geom);
    int Ls = geom->Ls, nt = (2 * Ls + 7) / 8;
    // The sites of a block of threads: as many as its threads and its shared memory hold,
    // with whole warps where the tensor cores are used.
    const size_t matrix = static_cast<size_t>(8 * nt * ((2 * Ls + 3) / 4 * 4)) * sizeof(float);
    int lanes = bridge_cuda::WarpSize;
    for (; lanes >= 4; lanes /= 2) {
        const size_t tile = static_cast<size_t>(2 * Ls) * 12 * lanes * sizeof(float);
        if (lanes * Ls <= MAX_THREADS && tile + matrix <= MAX_SHARED && (!false || (lanes * Ls) % 32 == 0)) break;
    }
    if (lanes < 4 || nt > 8) return 0;
    const size_t shared = static_cast<size_t>(2 * Ls) * 12 * lanes * sizeof(float) + matrix;
    dim3 block(lanes, Ls);
    dim3 grid((sites + lanes - 1) / lanes, vectors);
    const float bc[bridge_cuda::NDim] = {static_cast<float>(geom->bc[0]), static_cast<float>(geom->bc[1]),
                        static_cast<float>(geom->bc[2]), static_cast<float>(geom->bc[3])};
    const float sign = dagger ? -1 : 1;
    switch (nt) {
        case 1: bridge_cuda::hop_gemm_kernel<float, 1><<<grid, block, shared, stream>>>(d_out, d_in, d_gauge, geom->link_rows, d_from, d_m, geom->dims[0], geom->dims[1], geom->dims[2], geom->dims[3], bc[0], bc[1], bc[2], bc[3], Ls, target_parity, sign, static_cast<float>(mass), static_cast<float>(b5), static_cast<float>(c5)); break;
        case 2: bridge_cuda::hop_gemm_kernel<float, 2><<<grid, block, shared, stream>>>(d_out, d_in, d_gauge, geom->link_rows, d_from, d_m, geom->dims[0], geom->dims[1], geom->dims[2], geom->dims[3], bc[0], bc[1], bc[2], bc[3], Ls, target_parity, sign, static_cast<float>(mass), static_cast<float>(b5), static_cast<float>(c5)); break;
        case 3: bridge_cuda::hop_gemm_kernel<float, 3><<<grid, block, shared, stream>>>(d_out, d_in, d_gauge, geom->link_rows, d_from, d_m, geom->dims[0], geom->dims[1], geom->dims[2], geom->dims[3], bc[0], bc[1], bc[2], bc[3], Ls, target_parity, sign, static_cast<float>(mass), static_cast<float>(b5), static_cast<float>(c5)); break;
        case 4: bridge_cuda::hop_gemm_kernel<float, 4><<<grid, block, shared, stream>>>(d_out, d_in, d_gauge, geom->link_rows, d_from, d_m, geom->dims[0], geom->dims[1], geom->dims[2], geom->dims[3], bc[0], bc[1], bc[2], bc[3], Ls, target_parity, sign, static_cast<float>(mass), static_cast<float>(b5), static_cast<float>(c5)); break;
        case 5: bridge_cuda::hop_gemm_kernel<float, 5><<<grid, block, shared, stream>>>(d_out, d_in, d_gauge, geom->link_rows, d_from, d_m, geom->dims[0], geom->dims[1], geom->dims[2], geom->dims[3], bc[0], bc[1], bc[2], bc[3], Ls, target_parity, sign, static_cast<float>(mass), static_cast<float>(b5), static_cast<float>(c5)); break;
        case 6: bridge_cuda::hop_gemm_kernel<float, 6><<<grid, block, shared, stream>>>(d_out, d_in, d_gauge, geom->link_rows, d_from, d_m, geom->dims[0], geom->dims[1], geom->dims[2], geom->dims[3], bc[0], bc[1], bc[2], bc[3], Ls, target_parity, sign, static_cast<float>(mass), static_cast<float>(b5), static_cast<float>(c5)); break;
        case 7: bridge_cuda::hop_gemm_kernel<float, 7><<<grid, block, shared, stream>>>(d_out, d_in, d_gauge, geom->link_rows, d_from, d_m, geom->dims[0], geom->dims[1], geom->dims[2], geom->dims[3], bc[0], bc[1], bc[2], bc[3], Ls, target_parity, sign, static_cast<float>(mass), static_cast<float>(b5), static_cast<float>(c5)); break;
        case 8: bridge_cuda::hop_gemm_kernel<float, 8><<<grid, block, shared, stream>>>(d_out, d_in, d_gauge, geom->link_rows, d_from, d_m, geom->dims[0], geom->dims[1], geom->dims[2], geom->dims[3], bc[0], bc[1], bc[2], bc[3], Ls, target_parity, sign, static_cast<float>(mass), static_cast<float>(b5), static_cast<float>(c5)); break;
        default: return 0;
    }
    return 1;
}

int bridge_cuda_hop_gemm_f64(
    double* d_out, const double* d_in, const double* d_gauge, const double* d_from, const double* d_m,
    const BridgeCudaGeometry* geom, double mass, double b5, double c5,
    int dagger, int target_parity, int vectors, cudaStream_t stream)
{
    int sites = (target_parity >= 0) ? volume(geom) / 2 : volume(geom);
    int Ls = geom->Ls, nt = (2 * Ls + 7) / 8;
    // The sites of a block of threads: as many as its threads and its shared memory hold,
    // with whole warps where the tensor cores are used.
    const size_t matrix = static_cast<size_t>(8 * nt * ((2 * Ls + 15) / 16 * 16)) * sizeof(double);
    int lanes = bridge_cuda::WarpSize;
    for (; lanes >= 4; lanes /= 2) {
        const size_t tile = static_cast<size_t>(2 * Ls) * 12 * lanes * sizeof(double);
        if (lanes * Ls <= bridge_cuda::HopGemmThreadsDouble && tile + matrix <= MAX_SHARED && (!true || (lanes * Ls) % 32 == 0)) break;
    }
    if (lanes < 4 || nt > 8) return 0;
    const size_t shared = static_cast<size_t>(2 * Ls) * 12 * lanes * sizeof(double) + matrix;
    dim3 block(lanes, Ls);
    dim3 grid((sites + lanes - 1) / lanes, vectors);
    const double bc[bridge_cuda::NDim] = {static_cast<double>(geom->bc[0]), static_cast<double>(geom->bc[1]),
                        static_cast<double>(geom->bc[2]), static_cast<double>(geom->bc[3])};
    const double sign = dagger ? -1 : 1;
    switch (nt) {
        case 1: bridge_cuda::hop_gemm_kernel<double, 1><<<grid, block, shared, stream>>>(d_out, d_in, d_gauge, geom->link_rows, d_from, d_m, geom->dims[0], geom->dims[1], geom->dims[2], geom->dims[3], bc[0], bc[1], bc[2], bc[3], Ls, target_parity, sign, static_cast<double>(mass), static_cast<double>(b5), static_cast<double>(c5)); break;
        case 2: bridge_cuda::hop_gemm_kernel<double, 2><<<grid, block, shared, stream>>>(d_out, d_in, d_gauge, geom->link_rows, d_from, d_m, geom->dims[0], geom->dims[1], geom->dims[2], geom->dims[3], bc[0], bc[1], bc[2], bc[3], Ls, target_parity, sign, static_cast<double>(mass), static_cast<double>(b5), static_cast<double>(c5)); break;
        case 3: bridge_cuda::hop_gemm_kernel<double, 3><<<grid, block, shared, stream>>>(d_out, d_in, d_gauge, geom->link_rows, d_from, d_m, geom->dims[0], geom->dims[1], geom->dims[2], geom->dims[3], bc[0], bc[1], bc[2], bc[3], Ls, target_parity, sign, static_cast<double>(mass), static_cast<double>(b5), static_cast<double>(c5)); break;
        case 4: bridge_cuda::hop_gemm_kernel<double, 4><<<grid, block, shared, stream>>>(d_out, d_in, d_gauge, geom->link_rows, d_from, d_m, geom->dims[0], geom->dims[1], geom->dims[2], geom->dims[3], bc[0], bc[1], bc[2], bc[3], Ls, target_parity, sign, static_cast<double>(mass), static_cast<double>(b5), static_cast<double>(c5)); break;
        case 5: bridge_cuda::hop_gemm_kernel<double, 5><<<grid, block, shared, stream>>>(d_out, d_in, d_gauge, geom->link_rows, d_from, d_m, geom->dims[0], geom->dims[1], geom->dims[2], geom->dims[3], bc[0], bc[1], bc[2], bc[3], Ls, target_parity, sign, static_cast<double>(mass), static_cast<double>(b5), static_cast<double>(c5)); break;
        case 6: bridge_cuda::hop_gemm_kernel<double, 6><<<grid, block, shared, stream>>>(d_out, d_in, d_gauge, geom->link_rows, d_from, d_m, geom->dims[0], geom->dims[1], geom->dims[2], geom->dims[3], bc[0], bc[1], bc[2], bc[3], Ls, target_parity, sign, static_cast<double>(mass), static_cast<double>(b5), static_cast<double>(c5)); break;
        case 7: bridge_cuda::hop_gemm_kernel<double, 7><<<grid, block, shared, stream>>>(d_out, d_in, d_gauge, geom->link_rows, d_from, d_m, geom->dims[0], geom->dims[1], geom->dims[2], geom->dims[3], bc[0], bc[1], bc[2], bc[3], Ls, target_parity, sign, static_cast<double>(mass), static_cast<double>(b5), static_cast<double>(c5)); break;
        case 8: bridge_cuda::hop_gemm_kernel<double, 8><<<grid, block, shared, stream>>>(d_out, d_in, d_gauge, geom->link_rows, d_from, d_m, geom->dims[0], geom->dims[1], geom->dims[2], geom->dims[3], bc[0], bc[1], bc[2], bc[3], Ls, target_parity, sign, static_cast<double>(mass), static_cast<double>(b5), static_cast<double>(c5)); break;
        default: return 0;
    }
    return 1;
}

} // extern "C"
