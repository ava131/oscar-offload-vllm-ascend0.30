# Standalone compile-only receipt for these candidates, never an NPU runner.
cmake_minimum_required(VERSION 3.18)
project(oscar_cluster_pipeline_device LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_BUILD_TYPE Release CACHE STRING "local compilation only" FORCE)
set(SOC_VERSION ascend910b4 CACHE STRING "A2 contract" FORCE)
set(ASCEND_COMPUTE_UNIT ascend910b4 CACHE STRING "A2 contract" FORCE)
set(ASCEND_CANN_PACKAGE_PATH "${ASCEND_HOME_PATH}")
set(ENV{ASCEND_CANN_PACKAGE_PATH} "${ASCEND_HOME_PATH}")
include("${ASCEND_HOME_PATH}/tools/tikcpp/ascendc_kernel_cmake/ascendc.cmake")
ascendc_library(oscar_cluster_pipeline_device SHARED
  ../../../kernels/attention_cv_official_pipeline_cluster4.cpp
  ../../../kernels/attention_cv_official_pipeline_cluster16.cpp
  ../../../kernels/attention_cv_official_resident_cluster4.cpp)
