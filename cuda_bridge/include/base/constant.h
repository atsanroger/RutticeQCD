#ifndef BRIDGE_CUDA_BASE_CONSTANT_H
#define BRIDGE_CUDA_BASE_CONSTANT_H

#ifdef __cplusplus
namespace bridge_cuda {
    // Fundamental Lattice QCD physical degrees of freedom
    constexpr int NColor   = 3; // Number of colors SU(3)
    constexpr int NSpin    = 4; // Number of Dirac spin components (4-spinor)
    constexpr int NDim     = 4; // Spacetime dimensions (4D Euclidean spacetime)
    constexpr int NComplex = 2; // Real & Imaginary components (2)

    // Derived degrees of freedom
    constexpr int NSpinHalf        = 2;                              // Spin components of a half spinor: (1 -+ gamma_mu) psi, the chiral blocks of clover
    constexpr int NColorVector     = NComplex * NColor;              // 6: Real elements per color vector
    constexpr int NSpinor          = NComplex * NColor * NSpin;      // 24: Real elements per Dirac 4-spinor
    constexpr int NLinkMatrix      = NComplex * NColor * NColor;     // 18: Real elements per SU(3) gauge matrix
    constexpr int NClover          = 2 * (NColor * NSpin / 2) * (NColor * NSpin / 2); // 72: Real elements for clover hermitian blocks
    constexpr int NSpinorHalf      = NSpinHalf * NColorVector;       // 12: Real elements of a half spinor (a neighbor term that travels)
    constexpr int NCloverBlockRows = NColor * NSpinHalf;             // 6: Rows of a chiral block of the clover term
    constexpr int NFieldStrength   = NDim * (NDim - 1) / 2;          // 6: Independent components of F_mu,nu (mu < nu)

    // Architecture & Memory Layout constants
    constexpr int WarpSize = 32;                          // AoSoA lane width for coalesced GPU access, 64 for AMD
    constexpr int DefaultBlockSize = 256;                 // Standard CUDA thread block size

    // The numbers the kernels were written with, checked: a wrong derived constant does not compile.
    static_assert(NColor == 3 && NSpin == 4 && NDim == 4);
    static_assert(NColorVector == 6 && NSpinor == 24 && NLinkMatrix == 18 && NClover == 72);
    static_assert(NSpinorHalf == 12 && NCloverBlockRows == 6 && NFieldStrength == 6 && NDim * NLinkMatrix == 72);
    static_assert(NClover == 2 * (NCloverBlockRows + 2 * (NCloverBlockRows * (NCloverBlockRows - 1) / 2)) && NClover / 2 == 36);
}
#endif

#endif // BRIDGE_CUDA_BASE_CONSTANT_H
