#ifndef BRIDGE_CUDA_MULTIGRID_BLOCK_LINALG_CUH
#define BRIDGE_CUDA_MULTIGRID_BLOCK_LINALG_CUH

#include "../base/types.h"
#include "../base/constant.h"
#include "../base/field_layout.cuh"
#include <cuda_runtime.h>

// Dense matrices on the coarse sites: their inverses and the inverses of their absolute values.

namespace bridge_cuda {

// The largest dim of a block, the length of the shared arrays of one value per row.
constexpr int BlockLinalgMaxDim = 1024;

// -------------------------------------------------------------------------
// Dense matrices on the coarse sites, dim x dim complex numbers each, row-major (re, im), in
// double precision. A block for each site (dim at most BlockLinalgMaxDim), of at most 256 threads; thread t
// takes the rows (or columns) t, t + threads, t + 2 threads, ... (threads the threads of the
// block). OneRow: a block of dim threads, one row each, with threads = dim known to the compiler,
// so the loops over the rows are one pass. The sums over the rows go in row order whatever
// threads is, so the result does not depend on it.
//
// The inverses, by Gauss-Jordan elimination with a pivot in the column: the rows of
// [A | 1] (d_scratch: 4 dim^2 reals per site), each row a thread's; in the steps along a row the
// columns. [A | 1] is kept column after column, so the threads of a warp, which hold
// consecutive rows, read consecutive addresses. d_fail[site]: 1 where a pivot is zero.
// -------------------------------------------------------------------------
template <bool OneRow>
__global__ void blocks_inverse_kernel(
    double* __restrict__ d_out,
    const double* __restrict__ d_a,
    double* __restrict__ d_scratch,
    unsigned* __restrict__ d_fail,
    int dim)
{
    __shared__ double size[BlockLinalgMaxDim];
    __shared__ double pivot_value[2];
    __shared__ int pivot_row;
    const int tid = threadIdx.x;
    const int threads = OneRow ? dim : blockDim.x;
    const int wide = 2 * dim;

    const size_t site = blockIdx.x;
    double* m = d_scratch + site * dim * wide * 2;
    const double* a = d_a + site * dim * dim * 2;

    for (int r = tid; r < dim; r += threads) {
        for (int c = 0; c < dim; ++c) {
            m[2 * (c * dim + r)] = a[2 * (r * dim + c)];
            m[2 * (c * dim + r) + 1] = a[2 * (r * dim + c) + 1];
            m[2 * ((dim + c) * dim + r)] = (r == c) ? 1.0 : 0.0;
            m[2 * ((dim + c) * dim + r) + 1] = 0.0;
        }
    }
    if (tid == 0) d_fail[site] = 0;
    __syncthreads();

    for (int k = 0; k < dim; ++k) {
        for (int r = tid; r < dim; r += threads) {
            const double re = m[2 * (k * dim + r)], im = m[2 * (k * dim + r) + 1];
            size[r] = (r >= k) ? re * re + im * im : -1.0;
        }
        __syncthreads();
        if (tid == 0) {
            int best = k;
            for (int i = k + 1; i < dim; ++i) {
                if (size[i] > size[best]) best = i;
            }
            pivot_row = (size[best] > 0.0) ? best : -1;
        }
        __syncthreads();
        const int p = pivot_row;
        if (p < 0) {
            if (tid == 0) d_fail[site] = 1;
            return;
        }

        // Rows k and p change places, a column at a time.
        if (p != k) {
            for (int c = tid; c < wide; c += threads) {
                #pragma unroll
                for (int ri = 0; ri < 2; ++ri) {
                    const double swapped = m[2 * (c * dim + k) + ri];
                    m[2 * (c * dim + k) + ri] = m[2 * (c * dim + p) + ri];
                    m[2 * (c * dim + p) + ri] = swapped;
                }
            }
        }
        __syncthreads();
        if (tid == 0) {
            pivot_value[0] = m[2 * (k * dim + k)];
            pivot_value[1] = m[2 * (k * dim + k) + 1];
        }
        __syncthreads();

        // Row k over the pivot.
        {
            const double pr = pivot_value[0], pi = pivot_value[1];
            const double inverse = 1.0 / (pr * pr + pi * pi);
            for (int c = tid; c < wide; c += threads) {
                const double x = m[2 * (c * dim + k)], y = m[2 * (c * dim + k) + 1];
                m[2 * (c * dim + k)] = (x * pr + y * pi) * inverse;
                m[2 * (c * dim + k) + 1] = (y * pr - x * pi) * inverse;
            }
        }
        __syncthreads();

        // The other rows: column k away (row k is only read here).
        for (int r = tid; r < dim; r += threads) {
            if (r == k) continue;
            const double fr = m[2 * (k * dim + r)], fi = m[2 * (k * dim + r) + 1];
            for (int c = 0; c < wide; ++c) {
                const double x = m[2 * (c * dim + k)], y = m[2 * (c * dim + k) + 1];
                m[2 * (c * dim + r)] -= fr * x - fi * y;
                m[2 * (c * dim + r) + 1] -= fr * y + fi * x;
            }
        }
        __syncthreads();
    }

    double* out = d_out + site * dim * dim * 2;
    for (int r = tid; r < dim; r += threads) {
        for (int c = 0; c < dim; ++c) {
            out[2 * (r * dim + c)] = m[2 * ((dim + c) * dim + r)];
            out[2 * (r * dim + c) + 1] = m[2 * ((dim + c) * dim + r) + 1];
        }
    }
}

// -------------------------------------------------------------------------
// |H|^-1 = V |Lambda|^-1 V^dag for H the Hermitian part of A Gamma_5 (Gamma_5: -1 on the
// second half of the columns), or of A itself without `gamma5`, by the cyclic Jacobi method
// as numerics::hermitian_eigen has it on the CPU: for every pair (p, q), a phase on column
// and row q that makes a_pq real, then a rotation. Index k of the loops of that method is
// taken by the threads as the rows of blocks_inverse_kernel. With cutoff > 0 the eigenvalues
// not above cutoff times the largest in magnitude are left out (abs_inverse of levels.rs);
// else 1 / max(|lambda|, 1e-300). d_scratch: H and V, 4 dim^2 reals a site.
// -------------------------------------------------------------------------
template <bool OneRow>
__global__ void blocks_abs_inverse_kernel(
    double* __restrict__ d_out,
    const double* __restrict__ d_a,
    double* __restrict__ d_scratch,
    int dim, int gamma5, double cutoff)
{
    __shared__ double part[BlockLinalgMaxDim];
    __shared__ double sum;
    const int tid = threadIdx.x;
    const int threads = OneRow ? dim : blockDim.x;
    const int n = dim;

    const size_t site = blockIdx.x;
    double* h = d_scratch + site * n * n * 4;
    double* v = h + static_cast<size_t>(n) * n * 2;
    const double* a = d_a + site * n * n * 2;

    auto flip = [&](int col) { return (gamma5 && col >= n / 2) ? -1.0 : 1.0; };
    for (int k = tid; k < n; k += threads) {
        for (int c = 0; c < n; ++c) {
            // ((A Gamma_5) + (A Gamma_5)^dag) / 2
            h[2 * (k * n + c)] = 0.5 * (flip(c) * a[2 * (k * n + c)] + flip(k) * a[2 * (c * n + k)]);
            h[2 * (k * n + c) + 1] = 0.5 * (flip(c) * a[2 * (k * n + c) + 1] - flip(k) * a[2 * (c * n + k) + 1]);
            v[2 * (k * n + c)] = (k == c) ? 1.0 : 0.0;
            v[2 * (k * n + c) + 1] = 0.0;
        }
    }
    __syncthreads();

    // The sum over the rows k of row_value(k), in row order, for all threads.
    auto total = [&](auto row_value) {
        for (int k = tid; k < n; k += threads) part[k] = row_value(k);
        __syncthreads();
        if (tid == 0) {
            double in_order = 0;
            for (int i = 0; i < n; ++i) in_order += part[i];
            sum = in_order;
        }
        __syncthreads();
        const double result = sum;
        __syncthreads();
        return result;
    };
    const double all = total([&](int k) {
        double x = 0;
        for (int c = 0; c < n; ++c) x += h[2 * (k * n + c)] * h[2 * (k * n + c)] + h[2 * (k * n + c) + 1] * h[2 * (k * n + c) + 1];
        return x;
    });

    for (int sweep = 0; sweep < 100; ++sweep) {
        const double off = total([&](int k) {
            double x = 0;
            for (int c = k + 1; c < n; ++c) x += h[2 * (k * n + c)] * h[2 * (k * n + c)] + h[2 * (k * n + c) + 1] * h[2 * (k * n + c) + 1];
            return x;
        });
        if (sqrt(off) <= 1e-15 * sqrt(all)) break;
        for (int p = 0; p < n; ++p) {
            for (int q = p + 1; q < n; ++q) {
                const double gr = h[2 * (p * n + q)], gi = h[2 * (p * n + q) + 1];
                const double g = sqrt(gr * gr + gi * gi);

                // Every thread has read a_pq before the thread of row p overwrites it below (h is
                // in global memory and the block may be several warps); all of them then take
                // the same branch.
                __syncthreads();
                if (g <= 1e-300) continue;

                // d = conj(a_pq) / |a_pq|: column q of H and V times d, then row q of H times conj(d).
                const double dr = gr / g, di = -gi / g;
                for (int k = tid; k < n; k += threads) {
                    double* x = h + 2 * (k * n + q);
                    const double xr = x[0], xi = x[1];
                    x[0] = xr * dr - xi * di;
                    x[1] = xr * di + xi * dr;
                    double* y = v + 2 * (k * n + q);
                    const double yr = y[0], yi = y[1];
                    y[0] = yr * dr - yi * di;
                    y[1] = yr * di + yi * dr;
                }
                __syncthreads();

                for (int k = tid; k < n; k += threads) {
                    double* x = h + 2 * (q * n + k);
                    const double xr = x[0], xi = x[1];
                    x[0] = xr * dr + xi * di;
                    x[1] = xi * dr - xr * di;
                }
                __syncthreads();

                const double theta = (h[2 * (q * n + q)] - h[2 * (p * n + p)]) / (2.0 * g);
                const double tangent = ((theta >= 0.0) ? 1.0 : -1.0) / (fabs(theta) + sqrt(theta * theta + 1.0));
                const double c = 1.0 / sqrt(tangent * tangent + 1.0), s = tangent * c;
                __syncthreads();

                for (int k = tid; k < n; k += threads) {
                    #pragma unroll
                    for (int which = 0; which < 2; ++which) {
                        double* m = which == 0 ? h : v;
                        #pragma unroll
                        for (int ri = 0; ri < 2; ++ri) {
                            const double kp = m[2 * (k * n + p) + ri], kq = m[2 * (k * n + q) + ri];
                            m[2 * (k * n + p) + ri] = c * kp - s * kq;
                            m[2 * (k * n + q) + ri] = s * kp + c * kq;
                        }
                    }
                }
                __syncthreads();

                for (int k = tid; k < n; k += threads) {
                    #pragma unroll
                    for (int ri = 0; ri < 2; ++ri) {
                        const double pk = h[2 * (p * n + k) + ri], qk = h[2 * (q * n + k) + ri];
                        h[2 * (p * n + k) + ri] = c * pk - s * qk;
                        h[2 * (q * n + k) + ri] = s * pk + c * qk;
                    }
                }
                __syncthreads();

                if (tid == 0) {
                    h[2 * (p * n + q)] = 0.0;
                    h[2 * (p * n + q) + 1] = 0.0;
                    h[2 * (q * n + p)] = 0.0;
                    h[2 * (q * n + p) + 1] = 0.0;
                }
                __syncthreads();
            }
        }
    }

    // out_ik = sum_j v_ij conj(v_kj) / |lambda_j|, for the rows i = k of the thread.
    double top = 0;
    for (int j = 0; j < n; ++j) top = fmax(top, fabs(h[2 * (j * n + j)]));
    double* out = d_out + site * n * n * 2;
    for (int k = tid; k < n; k += threads) {
        for (int col = 0; col < n; ++col) {
            double re = 0, im = 0;
            for (int j = 0; j < n; ++j) {
                const double l = fabs(h[2 * (j * n + j)]);
                const double w = (cutoff > 0) ? ((l > cutoff * top) ? 1.0 / l : 0.0) : 1.0 / fmax(l, 1e-300);
                const double xr = v[2 * (k * n + j)], xi = v[2 * (k * n + j) + 1];
                const double yr = v[2 * (col * n + j)], yi = v[2 * (col * n + j) + 1];
                re += (xr * yr + xi * yi) * w;
                im += (xi * yr - xr * yi) * w;
            }
            out[2 * (k * n + col)] = re;
            out[2 * (k * n + col) + 1] = im;
        }
    }
}

// -------------------------------------------------------------------------
// blocks_abs_inverse_kernel with the rotations of disjoint pairs at the same time and H
// in shared memory. The pairs (p, q) of a sweep in the round-robin order: n - 1 rounds of n/2
// pairs that share no index (a dummy index, never rotated, when n is odd), so that in a round
// every pair's phase and rotation act on columns (then rows) no other pair touches; the entry
// (p, q) after a round is that of its own rotation alone, and is set to zero as there.
//
// H in shared memory, rows abs_inverse_stride(n) doubles apart (an odd number, so that the
// threads of a warp, one row each, read different banks); V there too with VShared, where the
// shared memory of a block holds it, else in d_scratch as before.
// Shared memory: abs_inverse_shared(n, VShared).
// -------------------------------------------------------------------------
__host__ __device__ __forceinline__ int abs_inverse_stride(int n) { return 2 * n + 1; }

__host__ __device__ __forceinline__ size_t abs_inverse_shared(int n, bool v_shared)
{
    // H (and V), then per pair of a round its index pair, phase (2), cosine and sine.
    return static_cast<size_t>(v_shared ? 2 : 1) * n * abs_inverse_stride(n) * sizeof(double) +
           static_cast<size_t>((n + 1) / 2) * (2 * sizeof(int) + 4 * sizeof(double)) +
           static_cast<size_t>(n + 2) * sizeof(double);
}

template <bool VShared, bool OneRow>
__global__ void blocks_abs_inverse_rounds_kernel(
    double* __restrict__ d_out,
    const double* __restrict__ d_a,
    double* __restrict__ d_scratch,
    int dim, int gamma5, double cutoff)
{
    extern __shared__ __align__(16) unsigned char dynamic_shmem[];
    const int tid = threadIdx.x;
    const int threads = OneRow ? dim : blockDim.x;
    const int n = dim;
    const int ld = abs_inverse_stride(n);
    const int m = n + (n & 1), pairs = m / 2;

    const size_t site = blockIdx.x;
    double* h = reinterpret_cast<double*>(dynamic_shmem);
    double* v_shared = h + static_cast<size_t>(n) * ld;
    double* pair_d = h + static_cast<size_t>(VShared ? 2 : 1) * n * ld;  // re, im
    double* pair_c = pair_d + 2 * pairs;
    double* pair_s = pair_c + pairs;
    double* part = pair_s + pairs;                      // n + 2
    int* pair_p = reinterpret_cast<int*>(part + n + 2);
    int* pair_q = pair_p + pairs;
    double* v = d_scratch + site * n * n * 4 + static_cast<size_t>(n) * n * 2;
    const double* a = d_a + site * n * n * 2;

    auto H = [&](int r, int c) -> double* { return h + static_cast<size_t>(r) * ld + 2 * c; };
    auto V = [&](int r, int c) -> double* {
        if constexpr (VShared) {
            return v_shared + static_cast<size_t>(r) * ld + 2 * c;
        } else {
            return v + 2 * (static_cast<size_t>(r) * n + c);
        }
    };

    auto flip = [&](int col) { return (gamma5 && col >= n / 2) ? -1.0 : 1.0; };
    for (int k = tid; k < n; k += threads) {
        for (int c = 0; c < n; ++c) {
            // ((A Gamma_5) + (A Gamma_5)^dag) / 2
            H(k, c)[0] = 0.5 * (flip(c) * a[2 * (k * n + c)] + flip(k) * a[2 * (c * n + k)]);
            H(k, c)[1] = 0.5 * (flip(c) * a[2 * (k * n + c) + 1] - flip(k) * a[2 * (c * n + k) + 1]);
            V(k, c)[0] = (k == c) ? 1.0 : 0.0;
            V(k, c)[1] = 0.0;
        }
    }
    __syncthreads();

    // The sum over the rows k of row_value(k), in row order, for all threads.
    auto total = [&](auto row_value) {
        for (int k = tid; k < n; k += threads) part[k] = row_value(k);
        __syncthreads();
        if (tid == 0) {
            double in_order = 0;
            for (int i = 0; i < n; ++i) in_order += part[i];
            part[n] = in_order;
        }
        __syncthreads();
        const double result = part[n];
        __syncthreads();
        return result;
    };
    const double all = total([&](int k) {
        double row_all = 0;
        for (int c = 0; c < n; ++c) row_all += H(k, c)[0] * H(k, c)[0] + H(k, c)[1] * H(k, c)[1];
        return row_all;
    });

    for (int sweep = 0; sweep < 100; ++sweep) {
        const double off = total([&](int k) {
            double row_off = 0;
            for (int c = k + 1; c < n; ++c) row_off += H(k, c)[0] * H(k, c)[0] + H(k, c)[1] * H(k, c)[1];
            return row_off;
        });
        if (sqrt(off) <= 1e-15 * sqrt(all)) break;
        for (int round = 0; round < m - 1; ++round) {
            // The pairs of this round and their phases and rotations.
            for (int k = tid; k < pairs; k += threads) {
                int x = (k == 0) ? round : (round + k) % (m - 1);
                int y = (k == 0) ? m - 1 : (round + m - 1 - k) % (m - 1);
                const int p = x < y ? x : y, q = x < y ? y : x;
                double dr = 1, di = 0;
                double c = 1, s = 0;
                bool rotate = false;
                if (q < n) {
                    const double gr = H(p, q)[0], gi = H(p, q)[1];
                    const double g = sqrt(gr * gr + gi * gi);
                    if (g > 1e-300) {
                        rotate = true;

                        // d = conj(a_pq) / |a_pq|; theta from the diagonal, which the phase leaves.
                        dr = gr / g;
                        di = -gi / g;
                        const double theta = (H(q, q)[0] - H(p, p)[0]) / (2.0 * g);
                        const double tangent = ((theta >= 0.0) ? 1.0 : -1.0) / (fabs(theta) + sqrt(theta * theta + 1.0));
                        c = 1.0 / sqrt(tangent * tangent + 1.0);
                        s = tangent * c;
                    }
                }
                pair_p[k] = p;
                pair_q[k] = rotate ? q : -1;
                pair_d[2 * k] = dr;
                pair_d[2 * k + 1] = di;
                pair_c[k] = c;
                pair_s[k] = s;
            }
            __syncthreads();

            // Columns: q times d, then (p, q) rotated, in row k of H and of V.
            for (int k = tid; k < n; k += threads) {
                for (int pair = 0; pair < pairs; ++pair) {
                    const int p = pair_p[pair], q = pair_q[pair];
                    if (q < 0) continue;
                    const double dr = pair_d[2 * pair], di = pair_d[2 * pair + 1];
                    const double c = pair_c[pair], s = pair_s[pair];
                    #pragma unroll
                    for (int which = 0; which < 2; ++which) {
                        double* xp = which == 0 ? H(k, p) : V(k, p);
                        double* xq = which == 0 ? H(k, q) : V(k, q);
                        const double qr = xq[0] * dr - xq[1] * di, qi = xq[0] * di + xq[1] * dr;
                        const double pr = xp[0], pi = xp[1];
                        xp[0] = c * pr - s * qr;
                        xp[1] = c * pi - s * qi;
                        xq[0] = s * pr + c * qr;
                        xq[1] = s * pi + c * qi;
                    }
                }
            }
            __syncthreads();

            // Rows: q times conj(d), then (p, q) rotated, in column k of H.
            for (int k = tid; k < n; k += threads) {
                for (int pair = 0; pair < pairs; ++pair) {
                    const int p = pair_p[pair], q = pair_q[pair];
                    if (q < 0) continue;
                    const double dr = pair_d[2 * pair], di = pair_d[2 * pair + 1];
                    const double c = pair_c[pair], s = pair_s[pair];
                    double* xp = H(p, k);
                    double* xq = H(q, k);
                    const double qr = xq[0] * dr + xq[1] * di, qi = xq[1] * dr - xq[0] * di;
                    const double pr = xp[0], pi = xp[1];
                    xp[0] = c * pr - s * qr;
                    xp[1] = c * pi - s * qi;
                    xq[0] = s * pr + c * qr;
                    xq[1] = s * pi + c * qi;
                }
            }
            __syncthreads();
            for (int k = tid; k < pairs; k += threads) {
                if (pair_q[k] < 0) continue;
                const int p = pair_p[k], q = pair_q[k];
                H(p, q)[0] = 0.0;
                H(p, q)[1] = 0.0;
                H(q, p)[0] = 0.0;
                H(q, p)[1] = 0.0;
            }
            __syncthreads();
        }
    }

    // out_ik = sum_j v_ij conj(v_kj) / |lambda_j|, for the rows i = k of the thread.
    double top = 0;
    for (int j = 0; j < n; ++j) top = fmax(top, fabs(H(j, j)[0]));
    double* out = d_out + site * n * n * 2;
    for (int k = tid; k < n; k += threads) {
        for (int col = 0; col < n; ++col) {
            double re = 0, im = 0;
            for (int j = 0; j < n; ++j) {
                const double l = fabs(H(j, j)[0]);
                const double w = (cutoff > 0) ? ((l > cutoff * top) ? 1.0 / l : 0.0) : 1.0 / fmax(l, 1e-300);
                const double xr = V(k, j)[0], xi = V(k, j)[1];
                const double yr = V(col, j)[0], yi = V(col, j)[1];
                re += (xr * yr + xi * yi) * w;
                im += (xi * yr - xr * yi) * w;
            }
            out[2 * (k * n + col)] = re;
            out[2 * (k * n + col) + 1] = im;
        }
    }
}

} // namespace bridge_cuda

#endif // BRIDGE_CUDA_MULTIGRID_BLOCK_LINALG_CUH
