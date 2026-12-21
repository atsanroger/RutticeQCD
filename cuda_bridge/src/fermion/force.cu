#include "fermion/force.cuh"
#include "fermion/launch.cuh"
#include "bridge_cuda.h"
#include <algorithm>

extern "C" {

void bridge_cuda_hop_force(
    double* d_m, const double* d_zeta, const double* d_eta, const double* d_g5zeta, const double* d_g5eta,
    const double* d_gauge, int link_rows, const int* dims, const int* bc, int Ls, double coef,
    const BridgeCudaCommInfo* comm_eta, const BridgeCudaCommInfo* comm_g5zeta, cudaStream_t stream)
{
    const int sites = dims[0] * dims[1] * dims[2] * dims[3];
    bridge_cuda::HopLattice<double> lattice{};
    for (int mu = 0; mu < bridge_cuda::NDim; ++mu) {
        lattice.dims[mu] = dims[mu];
        lattice.bc[mu] = bc[mu];
    }
    lattice.Ls = Ls;
    constexpr int BLOCK_SIZE = 64;
    // hop_force_kernel walks the sites by GridStride: the grid is capped at 2^18 threads, the
    // cap of the other GridStride launches (1024 blocks of 256).
    const int blocks = std::min((sites + BLOCK_SIZE - 1) / BLOCK_SIZE, (1 << 18) / BLOCK_SIZE);
    if (comm_eta == nullptr) {
        bridge_cuda::hop_force_kernel<false><<<blocks, BLOCK_SIZE, 0, stream>>>(
            d_m, d_zeta, d_eta, d_g5zeta, d_g5eta, d_gauge, link_rows,
            lattice, coef);
    } else {
        bridge_cuda::hop_force_kernel<true><<<blocks, BLOCK_SIZE, 0, stream>>>(
            d_m, d_zeta, d_eta, d_g5zeta, d_g5eta, d_gauge, link_rows,
            lattice, coef,
            bridge_cuda::comm_info_of<double>(comm_eta), bridge_cuda::comm_info_of<double>(comm_g5zeta));
    }
}

} // extern "C"
