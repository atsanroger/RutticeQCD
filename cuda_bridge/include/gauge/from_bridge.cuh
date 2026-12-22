#ifndef BRIDGE_CUDA_GAUGE_FROM_BRIDGE_CUH
#define BRIDGE_CUDA_GAUGE_FROM_BRIDGE_CUH

#include "../base/types.h"
#include "../base/field_layout.cuh"
#include <cuda_runtime.h>

// The links of a Bridge++ AField (lib_alt_Accel), already on the device, in the layout the
// kernels of this library read.
//
// Both store real k of the link U_mu(x) in the order of Bridge++'s Field_G, element (a, b) at
// k = 2 (3 a + b) + (0: real, 1: imaginary), in blocks of WarpSize sites. They number the sites
// differently.
//
//   Here:                 one block holds the four links of its 32 sites,
//                           (x % 32) + 32 (6 rows mu + k + 24 rows floor(x / 32)),
//                         x lexical, `rows` = 2 or 3 the rows kept of a link.
//   AIndex_lex (LEXICAL): a direction after the other, each padded to whole blocks,
//                           (n % 32) + 32 (k + 18 floor(n / 32)),   n = x + pad(V) mu.
//   AIndex_eo (EVEN_ODD): for each direction the even sites, then the odd ones,
//                           the same with n = floor(x / 2) + (ieo + 2 mu) V / 2,
//                         ieo the parity of the site on the whole lattice, that is of its local
//                         coordinates plus `ieo_origin` of the process. V / 2 is a multiple of
//                         32, or the parities of Bridge++'s index would overlap.

namespace bridge_cuda {
namespace gauge {

// Where Bridge++ holds real `k` of the link in direction mu at the local site `site`.
__host__ __device__ __forceinline__ size_t bridge_link_at(
    int k, int mu, int site, const int dims[NDim], int vol, int bridge_layout, int ieo_origin)
{
    size_t n;
    if (bridge_layout == BRIDGE_CUDA_BRIDGE_EVEN_ODD) {
        int xc[NDim];
        site_to_coords(site, xc, dims);
        const int ieo = (xc[0] + xc[1] + xc[2] + xc[3] + ieo_origin) & 1;
        n = static_cast<size_t>(site / 2) + static_cast<size_t>(ieo + 2 * mu) * (vol / 2);
    } else {
        const size_t padded = static_cast<size_t>((vol + WarpSize - 1) / WarpSize) * WarpSize;
        n = site + padded * mu;
    }
    return n % WarpSize + WarpSize * (k + NLinkMatrixReals * (n / WarpSize));
}

// One element is one real of the output. Consecutive threads take consecutive sites, so a warp
// writes one block row, and reads one in the lexical layout.
template <typename Float>
__global__ void gauge_from_bridge_kernel(
    Float* __restrict__ d_links, const Float* __restrict__ d_bridge,
    BridgeCudaGaugeLinkDims lattice, int bridge_layout, int ieo_origin, int link_rows)
{
    const int vol = lattice.local[0] * lattice.local[1] * lattice.local[2] * lattice.local[3];
    const int kept = link_rows * NColorReals;

    for (const size_t i : GridStride(static_cast<size_t>(vol) * NDim * kept)) {
        const int site = static_cast<int>(i % vol);
        const int float_in_site = static_cast<int>(i / vol);
        const int mu = float_in_site / kept;
        const int k = float_in_site % kept;

        d_links[aosoa_idx(float_in_site, site, NDim * kept)]
            = d_bridge[bridge_link_at(k, mu, site, lattice.local, vol, bridge_layout, ieo_origin)];
    }
}

} // namespace gauge
} // namespace bridge_cuda

#endif // BRIDGE_CUDA_GAUGE_FROM_BRIDGE_CUH
