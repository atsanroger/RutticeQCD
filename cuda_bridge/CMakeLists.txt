cmake_minimum_required(VERSION 3.18)
project(bridge_cuda LANGUAGES C CXX CUDA)

set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CXX_STANDARD 17)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 80 86 90)
endif()

set(BRIDGE_CUDA_SOURCES
    src/fermion/clover.cu
    src/fermion/hops.cu
    src/fermion/mdwf.cu
    src/fermion/fifth_gemm.cu
    src/fermion/force.cu
    src/fermion/clover_links.cu
    src/multigrid/interpolation.cu
    src/multigrid/coarse_op.cu
    src/multigrid/block_linalg.cu
    src/multigrid/levels.cu
    src/multigrid/sap.cu
    src/multigrid/dense.cu
    src/gauge/stout.cu
    src/gauge/links.cu
    src/gauge/from_bridge.cu
    src/linalg/blas.cu
)

# The sources are compiled once (relocatable device code, position independent) for both
# libraries.
add_library(bridge_cuda_objects OBJECT ${BRIDGE_CUDA_SOURCES})
target_include_directories(bridge_cuda_objects PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>)
set_target_properties(bridge_cuda_objects PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    POSITION_INDEPENDENT_CODE ON)

add_library(bridge_cuda_static STATIC $<TARGET_OBJECTS:bridge_cuda_objects>)
add_library(bridge_cuda SHARED $<TARGET_OBJECTS:bridge_cuda_objects>)

# The dense matrices of the last level below the coarse lattice (multigrid/dense.cu).
find_package(CUDAToolkit REQUIRED)
foreach(library bridge_cuda_static bridge_cuda)
    target_include_directories(${library} PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>)
    target_link_libraries(${library} PUBLIC CUDA::cusolver CUDA::cublas)
    set_target_properties(${library} PROPERTIES
        CUDA_SEPARABLE_COMPILATION ON
        POSITION_INDEPENDENT_CODE ON)
endforeach()
# The device link is done in the archive, so that a linker other than nvcc (cargo's) can use it.
set_target_properties(bridge_cuda_static PROPERTIES CUDA_RESOLVE_DEVICE_SYMBOLS ON)

# The libraries and the public header (bridge_cuda.h and the base/ headers it includes).
install(TARGETS bridge_cuda bridge_cuda_static
    LIBRARY DESTINATION lib
    ARCHIVE DESTINATION lib)
install(FILES include/bridge_cuda.h DESTINATION include)
install(FILES include/base/types.h include/base/constant.h DESTINATION include/base)

add_executable(test_mdwf_dslash tests/test_mdwf_dslash.cu)
target_link_libraries(test_mdwf_dslash PRIVATE bridge_cuda_static)
add_executable(test_mdwf_alpha tests/test_mdwf_alpha.cu)
target_link_libraries(test_mdwf_alpha PRIVATE bridge_cuda_static)
add_executable(gauge_from_bridge tests/gauge_from_bridge.cu)
target_link_libraries(gauge_from_bridge PRIVATE bridge_cuda_static)
# The example of README.md: a caller in plain C.
add_executable(example_dslash tests/example_dslash.c)
target_link_libraries(example_dslash PRIVATE bridge_cuda_static CUDA::toolkit m)
# The hop and stout smearing on several processes, on one GPU without MPI.
add_executable(example_several_processes tests/example_several_processes.c)
target_link_libraries(example_several_processes PRIVATE bridge_cuda_static CUDA::toolkit m)
