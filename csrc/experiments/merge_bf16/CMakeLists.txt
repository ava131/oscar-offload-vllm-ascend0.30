# Archive #91/#145/#164/#175 and startup D.4: correctness-only isolated build.
cmake_minimum_required(VERSION 3.18)
project(oscar_merge_bf16_experiment LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
if(NOT SOC_VERSION STREQUAL "ascend910b4")
  message(FATAL_ERROR "merge BF16 experiment requires SOC_VERSION=ascend910b4")
endif()
if(NOT ASCEND_HOME_PATH)
  message(FATAL_ERROR "set ASCEND_HOME_PATH to the CANN root")
endif()
set(ASCEND_COMPUTE_UNIT "${SOC_VERSION}" CACHE STRING "target compute unit" FORCE)
set(ASCEND_CANN_PACKAGE_PATH "${ASCEND_HOME_PATH}")
set(ENV{ASCEND_CANN_PACKAGE_PATH} "${ASCEND_HOME_PATH}")
if(OSCAR_MERGE_BF16_CPU_DEBUG)
  find_package(tikicpulib REQUIRED
    PATHS "${ASCEND_HOME_PATH}/tools/tikicpulib/lib/cmake" NO_DEFAULT_PATH)
  add_executable(oscar_merge_bf16_cpu merge_bf16_cpu.cpp
    ../current_only/baseline_cast.cpp ../../kernels/merge_lse.cpp
    ../../kernels/merge_lse_bf16.cpp)
  target_link_libraries(oscar_merge_bf16_cpu PRIVATE tikicpulib::Ascend910B4)
  target_compile_options(oscar_merge_bf16_cpu PRIVATE -O0 -g)
else()
  foreach(candidate
      "${ASCEND_HOME_PATH}/tools/tikcpp/ascendc_kernel_cmake"
      "${ASCEND_HOME_PATH}/compiler/tikcpp/ascendc_kernel_cmake"
      "${ASCEND_HOME_PATH}/ascendc_devkit/tikcpp/samples/cmake")
    if(EXISTS "${candidate}/ascendc.cmake")
      set(ASCENDC_CMAKE_DIR "${candidate}")
      break()
    endif()
  endforeach()
  if(NOT ASCENDC_CMAKE_DIR)
    message(FATAL_ERROR "CANN ascendc.cmake missing")
  endif()
  include("${ASCENDC_CMAKE_DIR}/ascendc.cmake")
  ascendc_library(oscar_merge_bf16_experimental SHARED ../../kernels/merge_lse_bf16.cpp)
endif()
