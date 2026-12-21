#ifndef BRIDGE_CUDA_LINALG_CAST_CUH
#define BRIDGE_CUDA_LINALG_CAST_CUH

#include "../base/types.h"
#include "../base/field_layout.cuh"
#include <cuda_runtime.h>

namespace bridge_cuda {

__global__ void cast_f64_to_f32_kernel(float* __restrict__ d_dst, const double* __restrict__ d_src, size_t total_elements) {
    for (size_t idx : GridStride(total_elements)) {
        d_dst[idx] = static_cast<float>(d_src[idx]);
    }
}

__global__ void cast_f32_to_f64_kernel(double* __restrict__ d_dst, const float* __restrict__ d_src, size_t total_elements) {
    for (size_t idx : GridStride(total_elements)) {
        d_dst[idx] = static_cast<double>(d_src[idx]);
    }
}

} // namespace bridge_cuda

#endif // BRIDGE_CUDA_LINALG_CAST_CUH
