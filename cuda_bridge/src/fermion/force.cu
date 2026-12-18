#include "fermion/force.cuh"
#include "bridge_cuda.h"
#include <algorithm>

namespace {
    bridge_cuda::CommInfo<double> comm_info_of(const BridgeCudaCommInfo* h) {
        bridge_cuda::CommInfo<double> info{};
        for (int f = 0; f < 2 * bridge_cuda::NDim; ++f) {
            info.recv[f] = static_cast<const double*>(h->recv[f]);
            info.bc[f] = h->bc[f];
        }
        for (int mu = 0; mu < bridge_cuda::NDim; ++mu) info.do_comm[mu] = h->do_comm[mu];
        return info;
    }
}

extern "C" {

void bridge_cuda_hop_force(
    double* d_m, const double* d_zeta, const double* d_eta, const double* d_g5zeta, const double* d_g5eta,
    const double* d_gauge, int link_rows, const int* dims, const int* bc, int Ls, double coef,
    const BridgeCudaCommInfo* h_eta, const BridgeCudaCommInfo* h_g5zeta, cudaStream_t stream)
{
    const int sites = dims[0] * dims[1] * dims[2] * dims[3];
    bridge_cuda::HopLattice<double> lattice{};
    for (int mu = 0; mu < bridge_cuda::NDim; ++mu) {
        lattice.dims[mu] = dims[mu];
        lattice.bc[mu] = bc[mu];
    }
    lattice.Ls = Ls;
    lattice.out_sites = bridge_cuda::WholeLattice;
    constexpr int threads = 64;
    // hop_force_kernel walks the sites by GridStride: the grid is capped at 2^18 threads, the
    // cap of the other GridStride launches (1024 blocks of 256).
    const int blocks = std::min((sites + threads - 1) / threads, (1 << 18) / threads);
    if (h_eta == nullptr) {
        bridge_cuda::hop_force_kernel<false><<<blocks, threads, 0, stream>>>(
            d_m, d_zeta, d_eta, d_g5zeta, d_g5eta, d_gauge, link_rows,
            lattice, coef);
    } else {
        bridge_cuda::hop_force_kernel<true><<<blocks, threads, 0, stream>>>(
            d_m, d_zeta, d_eta, d_g5zeta, d_g5eta, d_gauge, link_rows,
            lattice, coef,
            comm_info_of(h_eta), comm_info_of(h_g5zeta));
    }
}

} // extern "C"
