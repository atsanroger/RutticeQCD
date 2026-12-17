#ifndef BRIDGE_CUDA_BASE_TYPES_H
#define BRIDGE_CUDA_BASE_TYPES_H

#include <stdint.h>
#include <stdbool.h>
#include "constant.h"

#ifdef __cplusplus
extern "C" {
#endif

// Gamma matrix representation - aligned with Ruttice GammaRepre
// Chirla represtation not supported yet(wlchen, 2026,Dec17th)
typedef enum {
    BRIDGE_CUDA_GAMMA_DIRAC  = 0,  // Standard Dirac-Pauli basis
    BRIDGE_CUDA_GAMMA_CHIRAL = 1   // Chiral / Weyl basis
} BridgeCudaGammaRep;

// 4D / 5D Lattice geometry descriptor - aligned with Ruttice dims: [usize; 4]
typedef struct {
    int32_t dims[bridge_cuda::NDim];  // [nx, ny, nz, nt]
    int32_t Ls;       // 5th dimension size for Mobius Domain Wall (1 for 4D Wilson/Clover)
    int32_t bc[bridge_cuda::NDim];    // Boundary conditions: +1 for periodic, -1 for anti-periodic, 0 for open
    int32_t vol;      // Local 4D volume = dims[0] * dims[1] * dims[2] * dims[3]
    int32_t vol5d;    // Local 5D volume = vol * Ls
    int32_t vol_pad;  // Volume padded to multiple of BRIDGE_CUDA_WARP_SIZE (W=32)
    int32_t gamma_rep;// BridgeCudaGammaRep (Dirac or Chiral)
    int32_t link_rows;// Rows of a link the operators read: 2 (the third rebuilt, links in SU(3)), else all 3
} BridgeCudaGeometry;

// For communication between distributed system(MPI and multiGPU though MPI), 
// mu: face mu, backward: 4 + mu, of the precision of the fields; the boundary factor of each
// face; the directions cut between processes; the sites of the boundary of the output.
typedef struct {
    const void* recv[8];
    double bc[8];
    int32_t do_comm[bridge_cuda::NDim];
    const int32_t* boundary;
    int32_t boundary_sites;
} BridgeCudaCommInfo;

// Mobius Domain Wall (MDWF) operator parameters - aligned with Ruttice / MDWF standards
typedef struct {
    double M5;        // Domain wall height (typically 1.0)
    double mass;      // Bare quark mass mq
    double alpha;     // 5D bulk-vs-boundary scaling factor (Neff alpha)
    double b5;        // Mobius b parameter
    double c5;        // Mobius c parameter
} BridgeCudaMdwfParams;

#ifdef __cplusplus
}
#endif

#endif // BRIDGE_CUDA_BASE_TYPES_H
