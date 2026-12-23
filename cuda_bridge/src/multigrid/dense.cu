// Dense complex matrices of the last level below the coarse lattice, of any size, by cuSOLVER
// and cuBLAS on the stream of the caller, with scratch from the stream-ordered pool. The matrices are row-major (re, im) in double precision;
// read as column-major they are the transposes, which is accounted for below.

#include "bridge_cuda.h"
#include "base/alloc.cuh"
#include "base/field_layout.cuh"
#include <cublas_v2.h>
#include <cuComplex.h>
#include <cusolverDn.h>

namespace {

// The handles, one for each thread and device (a handle is not to be shared by threads that
// call at the same time, and it belongs to the device that was current when it was made); null
// if it could not be made, which the calls report as their error. Set to `stream` at each call.
cusolverDnHandle_t solver(cudaStream_t stream)
{
    static thread_local cusolverDnHandle_t handles[bridge_cuda::MaxDevices] = {};
    static thread_local cusolverDnHandle_t other = nullptr;  // a device numbered above
    const int device = bridge_cuda::current_device();
    const bool kept = device >= 0 && device < bridge_cuda::MaxDevices;
    cusolverDnHandle_t& handle = kept ? handles[device] : other;
    if (!kept && other != nullptr) {
        cusolverDnDestroy(other);
        other = nullptr;
    }
    if (handle == nullptr && cusolverDnCreate(&handle) != CUSOLVER_STATUS_SUCCESS) handle = nullptr;
    if (handle != nullptr && cusolverDnSetStream(handle, stream) != CUSOLVER_STATUS_SUCCESS) return nullptr;
    return handle;
}

cublasHandle_t blas(cudaStream_t stream)
{
    static thread_local cublasHandle_t handles[bridge_cuda::MaxDevices] = {};
    static thread_local cublasHandle_t other = nullptr;
    const int device = bridge_cuda::current_device();
    const bool kept = device >= 0 && device < bridge_cuda::MaxDevices;
    cublasHandle_t& handle = kept ? handles[device] : other;
    if (!kept && other != nullptr) {
        cublasDestroy(other);
        other = nullptr;
    }
    if (handle == nullptr && cublasCreate(&handle) != CUBLAS_STATUS_SUCCESS) handle = nullptr;
    if (handle != nullptr && cublasSetStream(handle, stream) != CUBLAS_STATUS_SUCCESS) return nullptr;
    return handle;
}

constexpr int BLOCK_SIZE = 256;

// Column j of the column-major b (n x rows) is the unit vector of d_rows[j] (of j if d_rows is null).
__global__ void unit_columns_kernel(cuDoubleComplex* b, const unsigned* d_rows, int rows, int n)
{
    for (const size_t i : bridge_cuda::GridStride(static_cast<size_t>(rows) * n)) {
        const size_t j = i / n;
        const size_t one = (d_rows != nullptr) ? d_rows[j] : j;
        b[i] = make_cuDoubleComplex((one == i % n) ? 1.0 : 0.0, 0.0);
    }
}

// a = (a + a^dag) / 2 in place. The thread of (r, c) with r <= c writes both elements of the pair.
__global__ void hermitian_part_kernel(cuDoubleComplex* a, int n)
{
    for (const size_t i : bridge_cuda::GridStride(static_cast<size_t>(n) * n)) {
        const size_t r = i / n, c = i % n;
        if (r > c) continue;
        const cuDoubleComplex x = a[r * n + c], y = cuConj(a[c * n + r]);
        const cuDoubleComplex h = make_cuDoubleComplex(0.5 * (x.x + y.x), 0.5 * (x.y + y.y));
        a[r * n + c] = h;
        a[c * n + r] = cuConj(h);
    }
}

// Row j of the column-major out (rows x n) is row d_rows[j] of v (n x n), or j if d_rows is null.
__global__ void take_rows_kernel(cuDoubleComplex* out, const cuDoubleComplex* v, const unsigned* d_rows, int rows, int n)
{
    for (const size_t i : bridge_cuda::GridStride(static_cast<size_t>(rows) * n)) {
        const size_t j = i % rows, k = i / rows;
        const size_t row = (d_rows != nullptr) ? d_rows[j] : j;
        out[i] = v[k * n + row];
    }
}

// w_j = 1 / |lambda_j| where |lambda_j| > cutoff max |lambda|, else 0. One thread.
__global__ void weights_kernel(double* w, const double* lambda, int n, double cutoff)
{
    double top = 0;
    for (int j = 0; j < n; ++j) top = fmax(top, fabs(lambda[j]));
    for (int j = 0; j < n; ++j) {
        const double l = fabs(lambda[j]);
        w[j] = (l > cutoff * top) ? 1.0 / l : 0.0;
    }
}

// Column j of the column-major v times w_j, in place.
__global__ void scale_columns_kernel(cuDoubleComplex* v, const double* w, int n)
{
    for (const size_t i : bridge_cuda::GridStride(static_cast<size_t>(n) * n)) {
        const double s = w[i / n];
        v[i] = make_cuDoubleComplex(s * v[i].x, s * v[i].y);
    }
}

// The infos of the cuSOLVER calls of a routine, copied to the host after its last call and
// read after the one wait of the routine: the first one not zero, or zero.
int first_info(const int* infos, int count)
{
    for (int i = 0; i < count; ++i) {
        if (infos[i] != 0) return infos[i];
    }
    return 0;
}

// `run` on a copy of the n x n matrix d_a, which it overwrites.
template <typename Run>
int on_a_copy(const double* d_a, int n, cudaStream_t stream, Run run)
{
    const size_t bytes = static_cast<size_t>(n) * n * sizeof(cuDoubleComplex);
    double* copy = nullptr;
    if (bridge_cuda::malloc_async_or_trim(&copy, bytes, stream) != cudaSuccess) return -1;
    int result = -1;
    if (cudaMemcpyAsync(copy, d_a, bytes, cudaMemcpyDeviceToDevice, stream) == cudaSuccess) result = run(copy);
    cudaFreeAsync(copy, stream);
    return result;
}

} // namespace

extern "C" {

// Each routine queues its work on `stream` and waits for it once, at the end, to read the
// infos of cuSOLVER: the caller needs the status on the host.

int bridge_cuda_dense_inverse(double* d_inverse, const double* d_a, int n, cudaStream_t stream)
{
    return on_a_copy(d_a, n, stream, [&](double* d_copy) {
        return bridge_cuda_dense_inverse_rows(d_inverse, d_copy, nullptr, n, n, stream);
    });
}

int bridge_cuda_dense_inverse_rows(
    double* d_inverse, double* d_a, const unsigned* d_rows, int rows, int n, cudaStream_t stream)
{
    // Column-major, the buffer of a is a^T: LU of a^T in place, then a^T X = 1 gives X = (a^T)^-1,
    // whose buffer read row-major is a^-1. A column of the right-hand side gives one row of a^-1. If the LU fails (info of getrf not zero), getrs
    // still runs on it; the status reports the failure, and the caller drops the result.
    auto* lu = reinterpret_cast<cuDoubleComplex*>(d_a);
    int* pivots = nullptr;
    int* d_info = nullptr;
    cuDoubleComplex* work = nullptr;
    int infos[2] = {0, 0};
    int result = 0;
    int lwork = 0;
    cusolverStatus_t status;

    auto* inverse = reinterpret_cast<cuDoubleComplex*>(d_inverse);
    const cusolverDnHandle_t handle = solver(stream);
    if (handle == nullptr) return -100 - static_cast<int>(CUSOLVER_STATUS_NOT_INITIALIZED);
    if (bridge_cuda::malloc_async_or_trim(&pivots, n * sizeof(int), stream) != cudaSuccess ||
        bridge_cuda::malloc_async_or_trim(&d_info, 2 * sizeof(int), stream) != cudaSuccess) {
        result = -1;
        goto done;
    }

    unit_columns_kernel<<<bridge_cuda::grid_size_for(static_cast<size_t>(rows) * n, BLOCK_SIZE), BLOCK_SIZE, 0, stream>>>(inverse, d_rows, rows, n);
    if (cudaGetLastError() != cudaSuccess) { result = -1; goto done; }
    status = cusolverDnZgetrf_bufferSize(handle, n, n, lu, n, &lwork);
    if (status != CUSOLVER_STATUS_SUCCESS) { result = -100 - static_cast<int>(status); goto done; }
    if (bridge_cuda::malloc_async_or_trim(&work, static_cast<size_t>(lwork) * sizeof(cuDoubleComplex), stream) != cudaSuccess) {
        result = -1;
        goto done;
    }
    status = cusolverDnZgetrf(handle, n, n, lu, n, work, pivots, d_info);
    if (status != CUSOLVER_STATUS_SUCCESS) { result = -100 - static_cast<int>(status); goto done; }
    status = cusolverDnZgetrs(handle, CUBLAS_OP_N, n, rows, lu, n, pivots, inverse, n, d_info + 1);
    if (status != CUSOLVER_STATUS_SUCCESS) { result = -100 - static_cast<int>(status); goto done; }
    if (cudaMemcpyAsync(infos, d_info, 2 * sizeof(int), cudaMemcpyDeviceToHost, stream) != cudaSuccess) result = -1;

done:
    if (work != nullptr) cudaFreeAsync(work, stream);
    if (d_info != nullptr) cudaFreeAsync(d_info, stream);
    if (pivots != nullptr) cudaFreeAsync(pivots, stream);
    if (cudaStreamSynchronize(stream) != cudaSuccess && result == 0) result = -1;
    if (result == 0) result = first_info(infos, 2);
    return result;
}

int bridge_cuda_dense_abs_inverse(double* d_out, const double* d_a, int n, double cutoff, cudaStream_t stream)
{
    return on_a_copy(d_a, n, stream, [&](double* d_copy) {
        return bridge_cuda_dense_abs_inverse_rows(d_out, d_copy, nullptr, n, n, cutoff, stream);
    });
}

int bridge_cuda_dense_abs_inverse_rows(
    double* d_out, double* d_a, const unsigned* d_rows, int rows, int n, double cutoff, cudaStream_t stream)
{
    // Column-major, the Hermitian part h is read as h^T = conj(h); its |.|^+ is conj(m) for
    // m = |h|^+, whose buffer read row-major is conj(m)^T = m. Its rows need those rows of V only.
    const size_t count = static_cast<size_t>(n) * n;
    auto* h = reinterpret_cast<cuDoubleComplex*>(d_a);
    cuDoubleComplex* taken = nullptr;
    double* lambda = nullptr;
    double* weights = nullptr;
    int* d_info = nullptr;
    cuDoubleComplex* work = nullptr;
    int info = 0;
    int result = 0;
    int lwork = 0;
    cusolverStatus_t status;
    cublasStatus_t blas_status;
    const cuDoubleComplex one = make_cuDoubleComplex(1.0, 0.0), zero = make_cuDoubleComplex(0.0, 0.0);

    const cusolverDnHandle_t eig = solver(stream);
    if (eig == nullptr) return -100 - static_cast<int>(CUSOLVER_STATUS_NOT_INITIALIZED);
    const cublasHandle_t gemm = blas(stream);
    if (gemm == nullptr) return -200 - static_cast<int>(CUBLAS_STATUS_NOT_INITIALIZED);
    if (bridge_cuda::malloc_async_or_trim(&lambda, n * sizeof(double), stream) != cudaSuccess ||
        bridge_cuda::malloc_async_or_trim(&weights, n * sizeof(double), stream) != cudaSuccess ||
        bridge_cuda::malloc_async_or_trim(&d_info, sizeof(int), stream) != cudaSuccess) {
        result = -1;
        goto done;
    }

    hermitian_part_kernel<<<bridge_cuda::grid_size_for(count, BLOCK_SIZE), BLOCK_SIZE, 0, stream>>>(h, n);
    if (cudaGetLastError() != cudaSuccess) { result = -1; goto done; }
    status = cusolverDnZheevd_bufferSize(eig, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER,
                                         n, h, n, lambda, &lwork);
    if (status != CUSOLVER_STATUS_SUCCESS) { result = -100 - static_cast<int>(status); goto done; }
    if (bridge_cuda::malloc_async_or_trim(&work, static_cast<size_t>(lwork) * sizeof(cuDoubleComplex), stream) != cudaSuccess) {
        result = -1;
        goto done;
    }
    status = cusolverDnZheevd(eig, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER, n, h, n,
                              lambda, work, lwork, d_info);
    if (status != CUSOLVER_STATUS_SUCCESS) { result = -100 - static_cast<int>(status); goto done; }

    // h now holds the eigenvectors V (columns): out = (V w) V^dag, the columns of V^dag being the
    // rows taken from V. If heevd failed (its info
    // not zero), this runs on what it left; the status reports the failure.
    if (bridge_cuda::malloc_async_or_trim(&taken, static_cast<size_t>(rows) * n * sizeof(cuDoubleComplex), stream) != cudaSuccess) {
        result = -1;
        goto done;
    }
    take_rows_kernel<<<bridge_cuda::grid_size_for(static_cast<size_t>(rows) * n, BLOCK_SIZE), BLOCK_SIZE, 0, stream>>>(taken, h, d_rows, rows, n);
    weights_kernel<<<1, 1, 0, stream>>>(weights, lambda, n, cutoff);
    scale_columns_kernel<<<bridge_cuda::grid_size_for(count, BLOCK_SIZE), BLOCK_SIZE, 0, stream>>>(h, weights, n);
    if (cudaGetLastError() != cudaSuccess) { result = -1; goto done; }
    blas_status = cublasZgemm(gemm, CUBLAS_OP_N, CUBLAS_OP_C, n, rows, n, &one, h, n, taken, rows, &zero,
                              reinterpret_cast<cuDoubleComplex*>(d_out), n);
    if (blas_status != CUBLAS_STATUS_SUCCESS) { result = -200 - static_cast<int>(blas_status); goto done; }
    if (cudaMemcpyAsync(&info, d_info, sizeof(int), cudaMemcpyDeviceToHost, stream) != cudaSuccess) result = -1;
done:
    if (work != nullptr) cudaFreeAsync(work, stream);
    if (d_info != nullptr) cudaFreeAsync(d_info, stream);
    if (weights != nullptr) cudaFreeAsync(weights, stream);
    if (lambda != nullptr) cudaFreeAsync(lambda, stream);
    if (taken != nullptr) cudaFreeAsync(taken, stream);
    if (cudaStreamSynchronize(stream) != cudaSuccess && result == 0) result = -1;
    if (result == 0) result = first_info(&info, 1);
    return result;
}

} // extern "C"
