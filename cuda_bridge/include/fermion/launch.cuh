#ifndef BRIDGE_CUDA_FERMION_LAUNCH_CUH
#define BRIDGE_CUDA_FERMION_LAUNCH_CUH

#include "../base/types.h"
#include "hops.cuh"
#include <cstdio>
#include <cstdlib>

// What the launchers of the fermion kernels (hops.cu, mdwf.cu, fifth_gemm.cu, force.cu) share on
// the host. Host functions only, so any number of .cu files may include it.

namespace bridge_cuda {

// The sites of the local four-dimensional lattice.
inline int volume(const BridgeCudaGeometry* geom) {
    return geom->dims[0] * geom->dims[1] * geom->dims[2] * geom->dims[3];
}

// Ends the program with a message. Returning would leave the old values in the output.
[[noreturn]] inline void refuse(const char* function, const char* reason) {
    std::fprintf(stderr, "ERROR: %s: %s\n", function, reason);
    std::exit(EXIT_FAILURE);
}

// Refuses links stored in a way the kernels do not read.
inline void check_link_rows(const char* function, const BridgeCudaGeometry* geom) {
    if (geom->link_rows != 2 && geom->link_rows != 3)
        refuse(function, "BridgeCudaGeometry.link_rows must be 2 or 3, as the links are stored.");
}

// Refuses what a hop cannot run with. It reads neighbors of d_in after it has written d_out.
inline void check_hop(const char* function, const BridgeCudaGeometry* geom, const void* d_out, const void* d_in) {
    check_link_rows(function, geom);
    if (d_out == d_in) refuse(function, "d_out must not be d_in.");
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
