#ifndef BRIDGE_CUDA_BASE_ALLOC_CUH
#define BRIDGE_CUDA_BASE_ALLOC_CUH

#include <cuda_runtime.h>
#include <algorithm>
#include <atomic>
#include <mutex>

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

// The default dynamic shared memory of a block, which needs no attribute.
constexpr size_t DefaultShared = 48 * 1024;

// Launchers of kernels that take more than the default shared memory keep two things they
// asked the device, its opt-in limit of shared memory and how much shared memory a kernel was
// allowed. Both belong to a device (a function attribute set on one device does not hold on
// another), and launchers are called from several host threads at once (LocalComm runs its
// ranks as threads). So each is kept per device (MaxDevices of them), in atomics.

// The most dynamic shared memory a block may take on the current device (the opt-in limit);
// the default 48 kB if the device cannot be asked.
inline size_t shared_optin() {
    static std::atomic<int> most[MaxDevices];  // static, so zero: not asked yet
    const int device = current_device();
    if (device < 0) return DefaultShared;
    const bool kept = device < MaxDevices;
    if (kept) {
        const int m = most[device].load(std::memory_order_relaxed);
        if (m > 0) return static_cast<size_t>(m);
    }
    int m = 0;
    const QuietFailure quiet;
    if (cudaDeviceGetAttribute(&m, cudaDevAttrMaxSharedMemoryPerBlockOptin, device) != cudaSuccess) {
        quiet.clear();
        return DefaultShared;
    }
    if (m <= 0) return DefaultShared;
    if (kept) most[device].store(m, std::memory_order_relaxed);
    return static_cast<size_t>(m);
}

// What one kernel was allowed on each device, in bytes of dynamic shared memory; zero is the
// default 48 kB. A launcher keeps one as a static for each kernel it launches.
struct Allowed {
    std::atomic<size_t> bytes[MaxDevices];  // static, so zero
};

// Let `kernel` take `shared` bytes of dynamic shared memory on the current device, above the
// default 48 kB. cudaFuncSetAttribute sets an absolute value, so two threads that set it at
// once could leave the smaller of their values on the device while the larger is recorded:
// the set and the record are done under one lock, and the value set is the larger of the
// recorded one and `shared`. The record grows only after the set, so a thread that reads a
// record of at least `shared` may launch at once. On a failure the error stays for the next
// cudaGetLastError, and the launch that follows fails as well.
// The sets are rare: one lock for all kernels and devices.
inline std::mutex attribute_lock;

template <typename Kernel>
inline void allow_shared(Kernel kernel, size_t shared, Allowed& allowed) {
    if (shared <= DefaultShared) return;
    const int device = current_device();
    if (device < 0 || device >= MaxDevices) {
        cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(shared));
        return;
    }
    std::atomic<size_t>& mine = allowed.bytes[device];
    if (shared <= mine.load(std::memory_order_acquire)) return;
    const std::lock_guard<std::mutex> hold(attribute_lock);
    const size_t want = std::max(shared, mine.load(std::memory_order_relaxed));
    if (cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             static_cast<int>(want)) == cudaSuccess)
        mine.store(want, std::memory_order_release);
}

} // namespace bridge_cuda

#endif // BRIDGE_CUDA_BASE_ALLOC_CUH
