#ifndef BRIDGE_CUDA_BASE_TYPES_H
#define BRIDGE_CUDA_BASE_TYPES_H

#include <stdint.h>
#include <stdbool.h>
#include "constant.h"

#ifdef __cplusplus
extern "C" {
#endif

// The number of dimensions as a C constant, for the arrays of the structures below; the C++
// code has bridge_cuda::NDim (base/constant.h), checked equal at the end of this file.
#define BRIDGE_CUDA_NDIM 4

// Gamma matrix representation - aligned with Ruttice GammaRepre. The kernels take the Dirac
// representation only. Chiral representation not supported yet (wlchen, 2026, Dec 17th).
typedef enum {
    BRIDGE_CUDA_GAMMA_DIRAC  = 0,  // Standard Dirac-Pauli basis
    BRIDGE_CUDA_GAMMA_CHIRAL = 1   // Chiral / Weyl basis
} BridgeCudaGammaRep;

// The sites an operator writes, the values of its argument even_odd: the even or the odd sites
// of the lattice (numbered by x/2, base/field_layout.cuh), or all of them.
typedef enum {
    BRIDGE_CUDA_EVEN_SITES    = 0,
    BRIDGE_CUDA_ODD_SITES     = 1,
    BRIDGE_CUDA_WHOLE_LATTICE = -1
} BridgeCudaEvenOdd;

// The sites of the output a kernel of several processes computes, the values of its argument
// computed_sites: all of them, the bulk (none of whose neighbors is on another process), or
// the boundary (the sites BridgeCudaCommInfo.d_boundary lists).
typedef enum {
    BRIDGE_CUDA_ALL_SITES      = 0,
    BRIDGE_CUDA_BULK_SITES     = 1,
    BRIDGE_CUDA_BOUNDARY_SITES = 2
} BridgeCudaSites;

// 4D / 5D Lattice geometry descriptor - aligned with Ruttice dims: [usize; 4]
typedef struct {
    int32_t dims[BRIDGE_CUDA_NDIM];  // [nx, ny, nz, nt]
    int32_t Ls;       // 5th dimension size for Mobius Domain Wall (1 for 4D Wilson/Clover)
    int32_t bc[BRIDGE_CUDA_NDIM];    // Boundary conditions: +1 for periodic, -1 for anti-periodic, 0 for open
    int32_t vol;      // Local 4D volume = dims[0] * dims[1] * dims[2] * dims[3]
    int32_t link_rows;// Rows of a link the operators read: 2 (the third rebuilt, links in SU(3)), else all 3
} BridgeCudaGeometry;

// For communication between distributed system(MPI and multiGPU through MPI), 
// mu: face mu, backward: 4 + mu, of the precision of the fields; the boundary factor of each
// face; the directions cut between processes; the sites of the boundary of the output.
typedef struct {
    const void* d_recv[2 * BRIDGE_CUDA_NDIM];
    double bc[2 * BRIDGE_CUDA_NDIM];
    int32_t do_comm[BRIDGE_CUDA_NDIM];
    const int32_t* d_boundary;
    int32_t boundary_sites;
} BridgeCudaCommInfo;

// Mobius Domain Wall (MDWF) operator parameters - aligned with Ruttice / MDWF standards.
// The kernels compute the plain operator, Neff's alpha = 1, with b5 and c5 the same at every s.
typedef struct {
    double M5;        // Domain wall height (typically 1.0)
    double mass;      // Bare quark mass mq
    double b5;        // Mobius b parameter
    double c5;        // Mobius c parameter
} BridgeCudaMdwfParams;

// The blocks of the Schwarz smoother (bridge_cuda_hop_sap_blocks): their extent in each
// direction, the checkerboard of blocks acted on (0 or 1), and the shift of the blocks.
typedef struct {
    int32_t extent[BRIDGE_CUDA_NDIM];
    int32_t checkerboard;
    int32_t shift;
} BridgeCudaSapBlockCut;

// gamma_5 as the folded P of the multigrid uses it (multigrid/interpolation.cuh): spin a of
// gamma_5 psi is gamma5_sign[a] times spin
// gamma5_col[a] of psi; half_precision: P stored in half precision (1) or single (0).
typedef struct {
    int32_t gamma5_col[4];
    int32_t gamma5_sign[4];
    int32_t half_precision;
} BridgeCudaFoldSpec;

// The extents of the kernels on links (gauge/, fermion/clover_links): the local lattice and,
// in each direction, the depth of the copies of the neighbors' links around it (0 where the
// direction is not cut between processes).
typedef struct {
    int32_t local[BRIDGE_CUDA_NDIM];
    int32_t depth[BRIDGE_CUDA_NDIM];
} BridgeCudaGaugeLinkDims;

// How the AField of Bridge++ (lib_alt_Accel) that bridge_cuda_gauge_from_bridge reads numbers its
// sites (gauge/from_bridge.cuh).
typedef enum {
    BRIDGE_CUDA_BRIDGE_LEXICAL  = 0,  // AIndex_lex, as AFopr_Wilson and AFopr_Domainwall_5din
    BRIDGE_CUDA_BRIDGE_EVEN_ODD = 1   // AIndex_eo, as AFopr_Domainwall_5din_eo
} BridgeCudaBridgeLayout;

#ifdef __cplusplus
}

static_assert(BRIDGE_CUDA_NDIM == bridge_cuda::NDim, "BRIDGE_CUDA_NDIM is NDim");
#endif

#endif // BRIDGE_CUDA_BASE_TYPES_H
