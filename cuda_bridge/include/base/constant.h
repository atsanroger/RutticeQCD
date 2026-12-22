#ifndef BRIDGE_CUDA_BASE_CONSTANT_H
#define BRIDGE_CUDA_BASE_CONSTANT_H

#ifdef __cplusplus
namespace bridge_cuda {
    // Fundamental Lattice QCD physical degrees of freedom
    constexpr int NColor   = 3; // Number of colors SU(3)
    constexpr int NSpin    = 4; // Number of Dirac spin components (4-spinor)
    constexpr int NDim     = 4; // Spacetime dimensions (4D Euclidean spacetime)
    constexpr int NComplex = 2; // Real & Imaginary components (2)

    // Derived physical component counts
    constexpr int NSpinHalf        = 2;                      // Spin components of a projected half color-spinor: (1 -+ gamma_mu) psi
    constexpr int NCloverBlockRows = NColor * NSpinHalf;     // 6: Rows of each 6x6 chiral block of the clover term
    constexpr int NFieldStrength   = NDim * (NDim - 1) / 2;  // 6: Independent planes of F_mu,nu (mu < nu)

    // Real-element storage counts
    constexpr int NColorReals           = NComplex * NColor;                       // 6 : Real elements per color vector (NColor complex)
    constexpr int NColorSpinorReals     = NComplex * NColor * NSpin;               // 24: Real elements per color-spinor (NColor x NSpin complex)
    constexpr int NHalfColorSpinorReals = NSpinHalf * NColorReals;                 // 12: Real elements per projected half color-spinor
    constexpr int NLinkMatrixReals      = NComplex * NColor * NColor;              // 18: Real elements per SU(3) gauge link matrix
    constexpr int NCloverReals          = 2 * NCloverBlockRows * NCloverBlockRows; // 72: Real elements of the two 6x6 Hermitian clover blocks

    // Architecture & Memory Layout constants
    // WarpSize is equal to NWP in Bridge++
    // Most of the calculations are not bottlenecked by GPU utilization, blocksize is not the biggest issue
    constexpr int WarpSize = 32;           // AoSoA lane width for coalesced GPU access, 64 for AMD(not implemented yet)
    constexpr int DefaultBlockSize = 256;  // GPU thread per block size

    // The numbers the kernels were written with, checked: a wrong derived constant does not compile.
    // For SU(N) simulation, here should change
    static_assert(NColor == 3 && NSpin == 4 && NDim == 4);
    static_assert(NColorReals == 6 && NColorSpinorReals == 24 && NLinkMatrixReals == 18 && NCloverReals == 72);
    static_assert(NHalfColorSpinorReals == 12 && NCloverBlockRows == 6 && NFieldStrength == 6 && NDim * NLinkMatrixReals == 72);
    static_assert(NCloverReals == 2 * (NCloverBlockRows + 2 * (NCloverBlockRows * (NCloverBlockRows - 1) / 2)) && NCloverReals / 2 == 36);
}
#endif

#endif // BRIDGE_CUDA_BASE_CONSTANT_H
