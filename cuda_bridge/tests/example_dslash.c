// The Möbius domain-wall operator from a C program, and a check of it against the exact result.
//
// All links are 1 and the source psi_s is the same at every site x. Each of the 8 neighbor terms
// of H is then -(1/2) (1 -+ gamma_mu) psi_s, and their sum is H psi = -4 psi. With
//   D = d+ + d- Y + H (b - c Y),   d+ = 1 + b (4 - M5),   d- = 1 - c (4 - M5),
// the terms 4 b and 4 c cancel and
//   (D psi)_s = (1 - b M5) psi_s + (1 + c M5) (Y psi)_s,
//   (Y psi)_s = -P- psi_(s+1) - P+ psi_(s-1),   +m in place of -1 across the walls.
// In the Dirac representation gamma_5 exchanges spins 0, 1 with 2, 3, and P+- = (1 +- gamma_5)/2.
#include <cuda_runtime.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#include "bridge_cuda.h"

enum { LS = 8, SPINOR = 24, LINKS = 72, BLOCK = 32 };

// Where real k of the spinor at s_5th of a site is, k = re/im + 2 (color + 3 spin).
static size_t spinor_at(int k, int s_5th, int site) {
    return (size_t)((site / BLOCK * LS + s_5th) * SPINOR + k) * BLOCK + site % BLOCK;
}

// Where real k of the link in direction mu is, k = re/im + 2 (3 row + column).
static size_t link_at(int k, int mu, int site) {
    return (size_t)(site / BLOCK * LINKS + 18 * mu + k) * BLOCK + site % BLOCK;
}

static double source(int k, int s_5th) { return sin(1.0 + k + 0.7 * s_5th); }

// Real k of P+ psi_s (sign = 1) or P- psi_s (sign = -1).
static double projected(int k, int s_5th, int sign) {
    return 0.5 * (source(k, s_5th) + sign * source((k + 12) % SPINOR, s_5th));
}

int main(void) {
    const BridgeCudaMdwfParams params = {.M5 = 1.0, .mass = 0.01, .b5 = 1.5, .c5 = 0.5};
    const BridgeCudaGeometry geom = {
        .dims = {4, 4, 4, 8}, .Ls = LS, .bc = {1, 1, 1, 1}, .vol = 512, .link_rows = 3};
    const size_t spinor_bytes = (size_t)geom.vol * LS * SPINOR * sizeof(double);
    const size_t link_bytes = (size_t)geom.vol * LINKS * sizeof(double);

    // The fields on the host. The volume is a multiple of 32, so no padding is needed.
    double* h_psi = malloc(spinor_bytes);
    double* h_links = calloc(1, link_bytes);
    for (int site = 0; site < geom.vol; ++site) {
        for (int s_5th = 0; s_5th < LS; ++s_5th)
            for (int k = 0; k < SPINOR; ++k) h_psi[spinor_at(k, s_5th, site)] = source(k, s_5th);
        for (int mu = 0; mu < 4; ++mu)
            for (int a = 0; a < 3; ++a) h_links[link_at(2 * (3 * a + a), mu, site)] = 1.0;
    }

    double *d_in, *d_out, *d_links;
    cudaMalloc((void**)&d_in, spinor_bytes);
    cudaMalloc((void**)&d_out, spinor_bytes);
    cudaMalloc((void**)&d_links, link_bytes);
    cudaMemcpy(d_in, h_psi, spinor_bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_links, h_links, link_bytes, cudaMemcpyHostToDevice);

    cudaStream_t stream;
    cudaStreamCreate(&stream);
    bridge_cuda_mdwf_dslash_f64(d_out, d_in, d_links, &geom, &params, 1, stream);
    cudaStreamSynchronize(stream);
    cudaMemcpy(h_psi, d_out, spinor_bytes, cudaMemcpyDeviceToHost);
    const cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess) {
        fprintf(stderr, "CUDA: %s\n", cudaGetErrorString(error));
        return EXIT_FAILURE;
    }

    double worst = 0.0;
    for (int site = 0; site < geom.vol; ++site)
        for (int s_5th = 0; s_5th < LS; ++s_5th)
            for (int k = 0; k < SPINOR; ++k) {
                const double above = s_5th == LS - 1 ? params.mass : -1.0;
                const double below = s_5th == 0 ? params.mass : -1.0;
                const double hop = above * projected(k, (s_5th + 1) % LS, -1)
                                 + below * projected(k, (s_5th + LS - 1) % LS, 1);
                const double exact = (1.0 - params.b5 * params.M5) * source(k, s_5th)
                                   + (1.0 + params.c5 * params.M5) * hop;
                worst = fmax(worst, fabs(h_psi[spinor_at(k, s_5th, site)] - exact));
            }
    printf("largest |D psi - exact| = %.1e\n", worst);

    cudaStreamDestroy(stream);
    cudaFree(d_in);
    cudaFree(d_out);
    cudaFree(d_links);
    free(h_psi);
    free(h_links);
    return worst < 1e-13 ? EXIT_SUCCESS : EXIT_FAILURE;
}
