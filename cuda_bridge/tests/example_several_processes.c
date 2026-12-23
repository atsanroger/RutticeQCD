// The hop and stout smearing on several processes as README.md gives them ("On several
// processes"), checked on one GPU without MPI: the process is its own neighbor in all four
// directions. The result must be bit for bit that of the kernels on an uncut lattice.
//
// To move to several processes, replace the copies in exchange_faces and extend_links by
// messages. Each also has a mode that makes the mistake the README warns of, to show that this
// check finds it.
#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "bridge_cuda.h"

enum { LS = 8, VECTORS = 2, VOLUME = 512, HALF = VOLUME / 2, SPINOR = 24, LINKS = 72, BLOCK = 32 };
static const int LOCAL[4] = {4, 4, 4, 8};

// A field of n reals on the device, random or zero.
static double* device_field(size_t n, int random) {
    double* h = calloc(n, sizeof(double));
    double* d = NULL;
    if (random)
        for (size_t i = 0; i < n; ++i) h[i] = 2.0 * rand() / RAND_MAX - 1.0;
    if (cudaMalloc((void**)&d, n * sizeof(double)) != cudaSuccess) exit(2);
    cudaMemcpy(d, h, n * sizeof(double), cudaMemcpyHostToDevice);
    free(h);
    return d;
}

// Whether two fields on the device have the same bits.
static int same_bits(const double* d_a, const double* d_b, size_t n, cudaStream_t stream) {
    double* h_a = malloc(n * sizeof(double));
    double* h_b = malloc(n * sizeof(double));
    cudaStreamSynchronize(stream);
    cudaMemcpy(h_a, d_a, n * sizeof(double), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_b, d_b, n * sizeof(double), cudaMemcpyDeviceToHost);
    const int same = memcmp(h_a, h_b, n * sizeof(double)) == 0;
    free(h_a);
    free(h_b);
    return same;
}

// The face sent across f arrives at the neighbor as its face (f + 4) % 8. The mistake keeps f.
static void exchange_faces(double* d_recv[8], double* d_send[8], const size_t reals[8], int mistake, cudaStream_t stream) {
    for (int f = 0; f < 8; ++f)
        cudaMemcpyAsync(d_recv[mistake ? f : (f + 4) % 8], d_send[f], reals[f] * sizeof(double),
                        cudaMemcpyDeviceToDevice, stream);
}

// The sites of one parity on the surface of the local lattice, numbered as in a field on it.
static int boundary_sites(int* h_sites, int even_odd) {
    int n = 0;
    for (int site = 0; site < VOLUME; ++site) {
        int parity = 0;
        int surface = 0;
        for (int mu = 0, rest = site; mu < 4; ++mu) {
            const int x = rest % LOCAL[mu];
            rest /= LOCAL[mu];
            parity += x;
            surface |= x == 0 || x == LOCAL[mu] - 1;
        }
        if (parity % 2 == even_odd && surface) h_sites[n++] = site / 2;
    }
    return n;
}

static int check_hop(const double* d_links, int mistake, cudaStream_t stream) {
    const double mass = 0.1, b5 = 1.5, c5 = 0.5;
    const BridgeCudaGeometry geom = {
        .dims = {4, 4, 4, 8}, .Ls = LS, .bc = {1, 1, 1, -1}, .vol = VOLUME, .link_rows = 3};
    const size_t n = (size_t)HALF * LS * SPINOR * VECTORS;
    double* d_in = device_field(n, 1);
    double* d_from = device_field(n, 1);
    double* d_uncut = device_field(n, 0);
    double* d_out = device_field(n, 0);
    int* d_boundary = NULL;
    cudaMalloc((void**)&d_boundary, HALF * sizeof(int));

    BridgeCudaCommInfo info;
    memset(&info, 0, sizeof info);
    double* d_send[8];
    double* d_recv[8];
    size_t reals[8];
    for (int f = 0; f < 8; ++f) {
        const int face_sites = VOLUME / LOCAL[f % 4] / 2;
        reals[f] = (size_t)12 * LS * VECTORS * face_sites;
        d_send[f] = device_field(reals[f], 0);
        d_recv[f] = device_field(reals[f], 0);
        info.d_recv[f] = d_recv[f];
        info.do_comm[f % 4] = 1;
        info.bc[f] = geom.bc[f % 4];
    }
    info.d_boundary = d_boundary;

    int good = 1;
    for (int out_even_odd = 0; out_even_odd < 2; ++out_even_odd)
        for (int dagger = 0; dagger < 2; ++dagger) {
            const int in_even_odd = 1 - out_even_odd;
            int h_boundary[HALF];
            info.boundary_sites = boundary_sites(h_boundary, out_even_odd);
            cudaMemcpy(d_boundary, h_boundary, info.boundary_sites * sizeof(int), cudaMemcpyHostToDevice);
            bridge_cuda_hop_f64(d_uncut, d_in, d_links, d_from, NULL, &geom, 0.5, mass, b5, c5, dagger,
                                out_even_odd, VECTORS, stream);

            for (int f = 0; f < 8; ++f)
                bridge_cuda_hop_pack_f64(d_send[f], d_in, d_links, &geom, mass, b5, c5, dagger,
                                         in_even_odd, f, VECTORS, stream);
            cudaStreamSynchronize(stream);
            exchange_faces(d_recv, d_send, reals, mistake, stream);
            bridge_cuda_hop_comm_f64(d_out, d_in, d_links, d_from, NULL, &geom, 0.5, mass, b5, c5, dagger,
                                     out_even_odd, VECTORS, &info, BRIDGE_CUDA_BULK_SITES, stream);
            bridge_cuda_hop_comm_f64(d_out, d_in, d_links, d_from, NULL, &geom, 0.5, mass, b5, c5, dagger,
                                     out_even_odd, VECTORS, &info, BRIDGE_CUDA_BOUNDARY_SITES, stream);
            good &= same_bits(d_out, d_uncut, n, stream) != mistake;
        }

    for (int f = 0; f < 8; ++f) {
        cudaFree(d_send[f]);
        cudaFree(d_recv[f]);
    }
    cudaFree(d_boundary);
    cudaFree(d_out);
    cudaFree(d_uncut);
    cudaFree(d_from);
    cudaFree(d_in);
    return good;
}

// The layers of direction mu to both neighbors (`pack`), or those received into d_ext.
static void layers(double* d_back, double* d_ahead, double* d_ext, int mu, int pack,
                   const BridgeCudaGaugeLinkDims* dims, cudaStream_t stream) {
    const int length = dims->local[mu];
    if (pack) {
        bridge_cuda_links_comm_layers(d_back, d_ext, mu, 1, 1, dims, stream);
        bridge_cuda_links_comm_layers(d_ahead, d_ext, mu, length, 1, dims, stream);
    } else {
        // The layer sent back is the one ahead of the neighbor, and the other way round.
        bridge_cuda_links_comm_layers(d_back, d_ext, mu, length + 1, 0, dims, stream);
        bridge_cuda_links_comm_layers(d_ahead, d_ext, mu, 0, 0, dims, stream);
    }
}

// One direction after the other. The mistake sends all directions at once.
static void extend_links(double* d_ext, const double* d_links, double* d_back[4], double* d_ahead[4],
                         const BridgeCudaGaugeLinkDims* dims, int mistake, cudaStream_t stream) {
    bridge_cuda_links_extend(d_ext, d_links, dims, stream);
    if (mistake)
        for (int mu = 0; mu < 4; ++mu) layers(d_back[mu], d_ahead[mu], d_ext, mu, 1, dims, stream);
    for (int mu = 0; mu < 4; ++mu) {
        if (!mistake) layers(d_back[mu], d_ahead[mu], d_ext, mu, 1, dims, stream);
        // With several processes: synchronize, send both buffers, wait for both.
        layers(d_back[mu], d_ahead[mu], d_ext, mu, 0, dims, stream);
    }
}

static int check_stout(const double* d_links, int mistake, cudaStream_t stream) {
    const BridgeCudaGaugeLinkDims uncut = {.local = {4, 4, 4, 8}, .depth = {0, 0, 0, 0}};
    const BridgeCudaGaugeLinkDims cut = {.local = {4, 4, 4, 8}, .depth = {1, 1, 1, 1}};
    double rho[16];
    for (int i = 0; i < 16; ++i) rho[i] = i % 5 == 0 ? 0.0 : 0.1;
    const size_t extended = 6 * 6 * 6 * 10;
    const size_t n = (size_t)VOLUME * LINKS;
    double* d_ext = device_field((extended + BLOCK - 1) / BLOCK * BLOCK * LINKS, 0);
    double* d_uncut = device_field(n, 0);
    double* d_out = device_field(n, 0);
    double* d_back[4];
    double* d_ahead[4];
    for (int mu = 0; mu < 4; ++mu) {
        const size_t layer = (extended / (LOCAL[mu] + 2) + BLOCK - 1) / BLOCK * BLOCK * LINKS;
        d_back[mu] = device_field(layer, 0);
        d_ahead[mu] = device_field(layer, 0);
    }

    bridge_cuda_stout_step(d_uncut, d_links, &uncut, rho, stream);
    extend_links(d_ext, d_links, d_back, d_ahead, &cut, mistake, stream);
    bridge_cuda_stout_step(d_out, d_ext, &cut, rho, stream);
    const int good = same_bits(d_out, d_uncut, n, stream) != mistake;

    for (int mu = 0; mu < 4; ++mu) {
        cudaFree(d_back[mu]);
        cudaFree(d_ahead[mu]);
    }
    cudaFree(d_out);
    cudaFree(d_uncut);
    cudaFree(d_ext);
    return good;
}

int main(void) {
    cudaStream_t stream;
    cudaStreamCreate(&stream);
    double* d_links = device_field((size_t)VOLUME * LINKS, 1);
    const char* const wrong = "FAILED";
    const int hop = check_hop(d_links, 0, stream);
    const int hop_mistake = check_hop(d_links, 1, stream);
    const int stout = check_stout(d_links, 0, stream);
    const int stout_mistake = check_stout(d_links, 1, stream);
    printf("hop, bit for bit that of the uncut lattice:    %s\n", hop ? "ok" : wrong);
    printf("hop, a face in the wrong buffer is found:      %s\n", hop_mistake ? "ok" : wrong);
    printf("stout, bit for bit that of the uncut lattice:  %s\n", stout ? "ok" : wrong);
    printf("stout, all directions sent at once is found:   %s\n", stout_mistake ? "ok" : wrong);
    const cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess) printf("CUDA: %s\n", cudaGetErrorString(error));
    cudaFree(d_links);
    cudaStreamDestroy(stream);
    return hop && hop_mistake && stout && stout_mistake && error == cudaSuccess ? 0 : 1;
}
