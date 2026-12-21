#ifndef BRIDGE_CUDA_FERMION_LAUNCH_CUH
#define BRIDGE_CUDA_FERMION_LAUNCH_CUH

#include "../base/types.h"
#include "hops.cuh"

// What the launchers of the fermion kernels (hops.cu, mdwf.cu, fifth_gemm.cu, force.cu) share on
// the host. Host functions only, so any number of .cu files may include it.

namespace bridge_cuda {

// The sites of the local four-dimensional lattice.
inline int volume(const BridgeCudaGeometry* geom) {
    return geom->dims[0] * geom->dims[1] * geom->dims[2] * geom->dims[3];
}

// The buffers and boundary of several processes in the precision of the fields.
template <typename Float>
CommInfo<Float> comm_info_of(const BridgeCudaCommInfo* h) {
    CommInfo<Float> info{};
    for (int f = 0; f < 2 * NDim; ++f) {
        info.recv[f] = static_cast<const Float*>(h->d_recv[f]);
        info.bc[f] = static_cast<Float>(h->bc[f]);
    }
    for (int mu = 0; mu < NDim; ++mu) info.do_comm[mu] = h->do_comm[mu];
    info.boundary = h->d_boundary;
    info.boundary_sites = h->boundary_sites;
    return info;
}

} // namespace bridge_cuda

#endif
