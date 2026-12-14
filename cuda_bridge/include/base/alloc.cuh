#ifndef BRIDGE_CUDA_BASE_ALLOC_CUH
#define BRIDGE_CUDA_BASE_ALLOC_CUH

#include <cuda_runtime.h>

namespace bridge_cuda {

// A failed query or a refused allocation leaves its error as the runtime's last error, where
// the next cudaGetLastError (`finish` on the Rust side) would report it as an error of the
// kernels. `QuietFailure` clears it, but only if no error was pending before the call: an
// earlier error of a kernel then stays pending (with the code of the later failure, the
// runtime keeps one), so it is still reported.
//     QuietFailure quiet;  // before the call
//     if (call() != cudaSuccess) quiet.clear();
struct QuietFailure {
    bool earlier = cudaPeekAtLastError() != cudaSuccess;
    void clear() const {
        if (!earlier) cudaGetLastError();
    }
};

// Caches of the launchers that belong to a device are kept for devices 0 to MaxDevices - 1;
// a device numbered above is asked every time.
constexpr int MaxDevices = 64;

// The device of the calling thread, or -1 if the runtime cannot say.
inline int current_device()
{
    QuietFailure quiet;
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess) {
        quiet.clear();
        return -1;
    }
    return device;
}

// Give back what the stream-ordered pool of the current device keeps unused, after the
// device is idle; false if the pool cannot be found.
inline bool trim_pool()
{
    QuietFailure quiet;
    int device = 0;
    cudaMemPool_t pool;
    if (cudaGetDevice(&device) != cudaSuccess || cudaDeviceGetDefaultMemPool(&pool, device) != cudaSuccess) {
        quiet.clear();
        return false;
    }
    cudaDeviceSynchronize();
    cudaMemPoolTrimTo(pool, 0);
    return true;
}

// cudaMalloc for the scratch the library keeps between calls (the reductions of
// linalg/blas.cu). The fields of the Rust side come from the stream-ordered pool of the
// device, which keeps what is freed for the next allocation (src/backend/cuda_bridge/mod.rs,
// `pool`): if the device refuses, what the pool keeps unused is given back and the allocation
// tried once more.
template <typename T>
cudaError_t malloc_or_trim(T** ptr, size_t bytes)
{
    QuietFailure quiet;
    const cudaError_t e = cudaMalloc(ptr, bytes);
    if (e != cudaErrorMemoryAllocation) return e;
    quiet.clear();
    if (!trim_pool()) return e;
    return cudaMalloc(ptr, bytes);
}

// Scratch of one call (multigrid/dense.cu) from the stream-ordered pool, in the order of
// `stream`, freed by cudaFreeAsync on it; refused, as malloc_or_trim.
template <typename T>
cudaError_t malloc_async_or_trim(T** ptr, size_t bytes, cudaStream_t stream)
{
    QuietFailure quiet;
    const cudaError_t e = cudaMallocAsync(reinterpret_cast<void**>(ptr), bytes, stream);
    if (e != cudaErrorMemoryAllocation) return e;
    quiet.clear();
    if (!trim_pool()) return e;
    return cudaMallocAsync(reinterpret_cast<void**>(ptr), bytes, stream);
}

} // namespace bridge_cuda

#endif // BRIDGE_CUDA_BASE_ALLOC_CUH
