#include "fermion/fifth_gemm.cuh"
#include "fermion/launch.cuh"
#include "bridge_cuda.h"
#include <string>
#include <type_traits>
#include <vector>

namespace {
    constexpr int BLOCK_SIZE = 256;

    using bridge_cuda::volume;

    // The matrix of fifth_gemm: 2 Ls rows padded to a multiple of 8, 2 Ls columns to a multiple
    // of 4 (the tiles of fifth_gemm.cuh).
    int fifth_matrix_rows(int Ls) { return (2 * Ls + 7) / 8 * 8; }
    int fifth_matrix_columns(int Ls) { return (2 * Ls + 3) / 4 * 4; }

    // h_m[r * columns + c] = entry(r, c) for r, c < 2 Ls, zero in the padding.
    template <typename Float, typename Entry>
    void fifth_matrix_of(Float* h_m, int Ls, Entry entry) {
        const int rows = fifth_matrix_rows(Ls), columns = fifth_matrix_columns(Ls);
        for (int r = 0; r < rows; ++r)
            for (int c = 0; c < columns; ++c)
                h_m[r * columns + c] = (r < 2 * Ls && c < 2 * Ls) ? static_cast<Float>(entry(r, c)) : Float(0);
    }

    // Entry (2 s + h, 2 s' + k) of A P+ + B P-: (A + B)/2 for h = k, (A - B)/2 otherwise.
    inline auto chiral_entry(const double* h_plus, const double* h_minus, int Ls) {
        return [=](int r, int c) {
            const double p = h_plus[(r / 2) * Ls + c / 2], q = h_minus[(r / 2) * Ls + c / 2];
            return 0.5 * ((r % 2 == c % 2) ? p + q : p - q);
        };
    }

    // Neff's Q, A and B diagonal: A_ss = 1 at s = Ls - 1 and alpha elsewhere, B_ss = 1 at s = 0.
    template <typename Float>
    void neff_q(Float* h_m, int Ls, double alpha) {
        std::vector<double> plus(Ls * Ls, 0.0), minus(Ls * Ls, 0.0);
        for (int s_5th = 0; s_5th < Ls; ++s_5th) {
            plus[s_5th * Ls + s_5th] = (s_5th == Ls - 1) ? 1.0 : alpha;
            minus[s_5th * Ls + s_5th] = (s_5th == 0) ? 1.0 : alpha;
        }
        fifth_matrix_of(h_m, Ls, chiral_entry(plus.data(), minus.data(), Ls));
    }

    // The limits of a block of threads: its threads (hops.cuh) and its shared memory.
    constexpr int MAX_THREADS = bridge_cuda::MaxThreads;
    constexpr size_t MAX_SHARED = 48 * 1024;

    // hop_gemm_kernel for EightRowTiles = eight_row_tiles (1 to 8, checked by the caller), the numbering of
    // the fields, SitesInBlock (block.x if it is fixed at compile time, 0 if not) and the sites
    // computed.
    template <typename Float, bridge_cuda::SiteIndex Index, int SitesInBlock, int ComputedSites, typename... Args>
    void hop_gemm_launch_sites(int eight_row_tiles, dim3 grid, dim3 block, size_t shared, cudaStream_t stream,
                               [[maybe_unused]] Args... args)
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
    void hop_gemm_launch(int eight_row_tiles, dim3 grid, dim3 block, size_t shared, cudaStream_t stream,
                         [[maybe_unused]] Args... args)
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
            const bool whole_warps = sizeof(Float) == 4 || (sites_in_block * Ls) % bridge_cuda::WarpSize == 0;
            if (sites_in_block * Ls <= most_threads && whole_warps &&
                bridge_cuda::hop_gemm_shared<Float>(Ls, sites_in_block, bridge_cuda::BoundarySites) <= MAX_SHARED)
                return eight_row_tiles <= 8 ? sites_in_block : 0;
        }
        return 0;
    }

    // The largest Ls of hop_gemm_kernel and fifth_gemm_tf32_kernel.
    constexpr int MAX_LS = 32;

    [[noreturn]] void refuse_ls(const char* function, int Ls, const char* reason) {
        bridge_cuda::refuse(function, ("Ls = " + std::to_string(Ls) + " is not supported. " + reason).c_str());
    }

    // out = [from -] M H (b - c Y) in (hop_gemm_kernel) on all sites (h null, AllSites), the bulk
    // or the boundary of the output. Ends the program where the shape does not fit
    // (hop_gemm_sites_in_block).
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
        check_hop("bridge_cuda_hop_gemm", geom, d_out, d_in);
        if (Ls > MAX_LS) refuse_ls("bridge_cuda_hop_gemm", Ls, "The largest Ls is 32.");
        if (sites_in_block == 0)
            refuse_ls("bridge_cuda_hop_gemm", Ls,
                      "It does not fit in this precision (bridge_cuda_hop_gemm_fits_*). "
                      "Call bridge_cuda_hop and then bridge_cuda_fifth_gemm.");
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
        default: refuse_ls("bridge_cuda_fifth_gemm_f32", Ls, "The largest Ls is 64.");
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
        default: refuse_ls("bridge_cuda_fifth_gemm_f64", Ls, "The largest Ls is 64.");
    }
}

void bridge_cuda_fifth_gemm_tf32_f32(
    float* d_out, const float* d_in, const float* d_from, const float* d_m,
    int sites, int Ls, cudaStream_t stream)
{
    int blocks = (sites + bridge_cuda::WarpSize - 1) / bridge_cuda::WarpSize;
    // A warp for every strip of 8 columns of every block, 8 warps to a block of threads.
    int grid = (blocks * bridge_cuda::FifthStrips + 7) / 8;
    int sixteen_row_tiles = (2 * Ls + 15) / 16, m_shared_row_stride = (2 * Ls + bridge_cuda::WarpSize - 1) / bridge_cuda::WarpSize * bridge_cuda::WarpSize;
    size_t shared = static_cast<size_t>(16 * sixteen_row_tiles * m_shared_row_stride) * sizeof(float);
    switch (sixteen_row_tiles) {
        case 1: bridge_cuda::fifth_gemm_tf32_kernel<1><<<grid, 256, shared, stream>>>(d_out, d_in, d_from, d_m, blocks, Ls); break;
        case 2: bridge_cuda::fifth_gemm_tf32_kernel<2><<<grid, 256, shared, stream>>>(d_out, d_in, d_from, d_m, blocks, Ls); break;
        case 3: bridge_cuda::fifth_gemm_tf32_kernel<3><<<grid, 256, shared, stream>>>(d_out, d_in, d_from, d_m, blocks, Ls); break;
        case 4: bridge_cuda::fifth_gemm_tf32_kernel<4><<<grid, 256, shared, stream>>>(d_out, d_in, d_from, d_m, blocks, Ls); break;
        default: refuse_ls("bridge_cuda_fifth_gemm_tf32_f32", Ls, "The largest Ls is 32.");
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

int bridge_cuda_fifth_matrix_reals(int Ls) {
    return fifth_matrix_rows(Ls) * fifth_matrix_columns(Ls);
}

void bridge_cuda_fifth_matrix_f32(float* h_m, const double* h_plus, const double* h_minus, int Ls) {
    fifth_matrix_of(h_m, Ls, chiral_entry(h_plus, h_minus, Ls));
}

void bridge_cuda_fifth_matrix_f64(double* h_m, const double* h_plus, const double* h_minus, int Ls) {
    fifth_matrix_of(h_m, Ls, chiral_entry(h_plus, h_minus, Ls));
}

void bridge_cuda_fifth_matrix_dense_f32(float* h_m, const double* h_dense, int Ls) {
    fifth_matrix_of(h_m, Ls, [=](int r, int c) { return h_dense[r + 2 * Ls * c]; });
}

void bridge_cuda_fifth_matrix_dense_f64(double* h_m, const double* h_dense, int Ls) {
    fifth_matrix_of(h_m, Ls, [=](int r, int c) { return h_dense[r + 2 * Ls * c]; });
}

void bridge_cuda_neff_q_f32(float* h_m, int Ls, double alpha) {
    neff_q(h_m, Ls, alpha);
}

void bridge_cuda_neff_q_f64(double* h_m, int Ls, double alpha) {
    neff_q(h_m, Ls, alpha);
}

} // extern "C"
