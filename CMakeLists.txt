cmake_minimum_required(VERSION 3.20)

# Prefer full system CUDA (/usr/local/cuda/bin/nvcc); fall back to Conda nvcc only if complete (has cicc)
if(NOT DEFINED CMAKE_CUDA_COMPILER)
    if(EXISTS "/usr/local/cuda/bin/nvcc")
        set(CMAKE_CUDA_COMPILER "/usr/local/cuda/bin/nvcc" CACHE FILEPATH "System CUDA compiler")
    elseif(DEFINED ENV{CONDA_PREFIX} AND EXISTS "$ENV{CONDA_PREFIX}/bin/nvcc" AND EXISTS "$ENV{CONDA_PREFIX}/targets/x86_64-linux/nvvm/bin/cicc")
        set(CMAKE_CUDA_COMPILER "$ENV{CONDA_PREFIX}/bin/nvcc" CACHE FILEPATH "CUDA compiler from active Conda env")
    endif()
endif()

project(TensorRTZeroCopyEngine LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# Auto-detect local GPU compute capability (86 = RTX 3050, 89 = RTX 4050)
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    execute_process(
        COMMAND nvidia-smi --query-gpu=compute_cap --format=csv,noheader
        OUTPUT_VARIABLE GPU_COMPUTE_CAP
        ERROR_QUIET
        OUTPUT_STRIP_TRAILING_WHITESPACE
    )
    if(GPU_COMPUTE_CAP)
        string(REGEX REPLACE "\n.*" "" GPU_COMPUTE_CAP "${GPU_COMPUTE_CAP}")
        string(REPLACE "." "" GPU_ARCH "${GPU_COMPUTE_CAP}")
        set(CMAKE_CUDA_ARCHITECTURES "${GPU_ARCH}")
        message(STATUS "Auto-detected CUDA architecture: sm_${CMAKE_CUDA_ARCHITECTURES}")
    else()
        set(CMAKE_CUDA_ARCHITECTURES "86;89")
    endif()
endif()

set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -O3 -Wall -Wextra")
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -O3 --use_fast_math")

find_package(CUDAToolkit REQUIRED)

set(TENSORRT_DIR "$ENV{TENSORRT_DIR}" CACHE PATH "Root directory of TensorRT SDK (contains include/ and lib/)")

set(_TRT_INCLUDE_HINTS
    ${TENSORRT_DIR}/include
    /opt/tensorrt/include
    $ENV{CONDA_PREFIX}/include
    /usr/include
    /usr/include/x86_64-linux-gnu
    /usr/local/cuda/include
)

file(GLOB _CONDA_TRT_LIBS "$ENV{CONDA_PREFIX}/lib/python*/site-packages/tensorrt_libs")
set(_TRT_LIB_HINTS
    ${TENSORRT_DIR}/lib
    ${TENSORRT_DIR}/lib64
    /opt/tensorrt/lib
    ${_CONDA_TRT_LIBS}
    $ENV{CONDA_PREFIX}/lib
    /usr/lib/x86_64-linux-gnu
    /usr/lib
    /usr/local/cuda/lib64
)

find_path(TENSORRT_INCLUDE_DIR NvInfer.h HINTS ${_TRT_INCLUDE_HINTS})
find_library(TENSORRT_LIBRARY NAMES nvinfer libnvinfer.so.11 libnvinfer.so.10 HINTS ${_TRT_LIB_HINTS})
find_library(TENSORRT_ONNXPARSER_LIBRARY NAMES nvonnxparser libnvonnxparser.so.11 libnvonnxparser.so.10 HINTS ${_TRT_LIB_HINTS})
find_library(TENSORRT_PLUGIN_LIBRARY NAMES nvinfer_plugin libnvinfer_plugin.so.11 libnvinfer_plugin.so.10 HINTS ${_TRT_LIB_HINTS})

if(NOT TENSORRT_INCLUDE_DIR OR NOT TENSORRT_LIBRARY OR NOT TENSORRT_ONNXPARSER_LIBRARY OR NOT TENSORRT_PLUGIN_LIBRARY)
    message(FATAL_ERROR
        "TensorRT C++ SDK not found!\n"
        "  TENSORRT_INCLUDE_DIR        = ${TENSORRT_INCLUDE_DIR}\n"
        "  TENSORRT_LIBRARY            = ${TENSORRT_LIBRARY}\n"
        "  TENSORRT_ONNXPARSER_LIBRARY = ${TENSORRT_ONNXPARSER_LIBRARY}\n"
        "  TENSORRT_PLUGIN_LIBRARY     = ${TENSORRT_PLUGIN_LIBRARY}\n"
        "Set TENSORRT_DIR=/path/to/tensorrt (with include/ and lib/) or extract TensorRT to /opt/tensorrt."
    )
endif()

get_filename_component(TENSORRT_LIB_DIR "${TENSORRT_LIBRARY}" DIRECTORY)
message(STATUS "TensorRT headers: ${TENSORRT_INCLUDE_DIR}")
message(STATUS "TensorRT libs:    ${TENSORRT_LIB_DIR}")

add_library(trt_zero_copy_core STATIC
    src/preprocess/cuda_preprocess.cu
    src/engine/trt_engine.cpp
)
target_include_directories(trt_zero_copy_core PUBLIC
    ${PROJECT_SOURCE_DIR}/include
    ${TENSORRT_INCLUDE_DIR}
)
target_link_libraries(trt_zero_copy_core PUBLIC
    CUDA::cudart
    ${TENSORRT_LIBRARY}
    ${TENSORRT_ONNXPARSER_LIBRARY}
    ${TENSORRT_PLUGIN_LIBRARY}
)

add_executable(tensorrt_engine_runner src/main.cpp)
target_link_libraries(tensorrt_engine_runner PRIVATE trt_zero_copy_core)
set_target_properties(tensorrt_engine_runner PROPERTIES
    BUILD_RPATH "${TENSORRT_LIB_DIR};${CUDAToolkit_LIBRARY_DIR}"
    INSTALL_RPATH "${TENSORRT_LIB_DIR};${CUDAToolkit_LIBRARY_DIR}"
)