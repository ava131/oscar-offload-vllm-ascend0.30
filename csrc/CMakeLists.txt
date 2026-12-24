# Archive G2-G13/G18/#79-85/#98-110/#125/#128/#153: direct-library build,
# explicit runtime paths and complete optional request-window/VectorInit capability registration.
# Native references/vllm-ascend/CMakeLists.txt:41-81,96-105,159-197.
cmake_minimum_required(VERSION 3.18)
project(oscar_ascend_ops LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
find_package(Python3 REQUIRED COMPONENTS Interpreter Development.Module)
execute_process(COMMAND "${Python3_EXECUTABLE}" -c
  "import torch, pybind11; print(torch.utils.cmake_prefix_path); print(pybind11.get_cmake_dir())"
  RESULT_VARIABLE _oscar_prefix_rc OUTPUT_VARIABLE _oscar_prefixes
  OUTPUT_STRIP_TRAILING_WHITESPACE)
if(NOT _oscar_prefix_rc EQUAL 0)
  message(FATAL_ERROR "Selected Python must provide torch and pybind11 for this target build")
endif()
string(REPLACE "\n" ";" _oscar_prefixes "${_oscar_prefixes}")
list(PREPEND CMAKE_PREFIX_PATH ${_oscar_prefixes})
find_package(pybind11 CONFIG REQUIRED)
find_package(Torch REQUIRED)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${TORCH_CXX_FLAGS}")

if(NOT SOC_VERSION OR SOC_VERSION STREQUAL "ascend910b")
  message(FATAL_ERROR "SOC_VERSION must specify a concrete Ascend SoC (e.g. ascend910b1, ascend910b4, ascend910_9391); do not use generic ascend910b")
endif()
set(ASCEND_COMPUTE_UNIT "${SOC_VERSION}" CACHE STRING "Ascend target compute unit" FORCE)
if(NOT EXISTS "${TORCH_NPU_PATH}/include/torch_npu/csrc/core/npu/NPUStream.h")
  message(FATAL_ERROR "TORCH_NPU_PATH must be the package root containing include/torch_npu/csrc/core/npu/NPUStream.h")
endif()
set(ASCEND_CANN_PACKAGE_PATH "${ASCEND_HOME_PATH}")
set(ENV{ASCEND_CANN_PACKAGE_PATH} "${ASCEND_HOME_PATH}")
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
  message(FATAL_ERROR "No ascendc.cmake found under ASCEND_HOME_PATH; target CANN toolkit required")
endif()
include("${ASCENDC_CMAKE_DIR}/ascendc.cmake")
ascendc_library(oscar_ascend_kernels SHARED kernels/store_int2.cpp kernels/merge_lse.cpp kernels/merge_lse_bf16.cpp
  kernels/store_aligned_int2_runs.cpp
  kernels/rotate_clip_store.cpp kernels/rotate_vector_init.cpp kernels/attention_cv.cpp kernels/attention_cv_q1.cpp
  kernels/attention_cv_profile.cpp
  kernels/attention_cv_cluster.cpp kernels/attention_cv_fast.cpp
  kernels/attention_cv_fast_q1.cpp kernels/attention_cv_fast_cluster4.cpp
  kernels/attention_cv_fast_balanced.cpp kernels/attention_cv_fast_cluster16.cpp
  kernels/attention_cv_striped.cpp kernels/attention_cv_striped_balanced.cpp
  kernels/attention_cv_striped_cluster4.cpp kernels/attention_cv_striped_cluster16.cpp
  kernels/attention_cv_striped_decode.cpp kernels/attention_cv_striped_decode_simd.cpp
  kernels/attention_cv_decode_bundle.cpp kernels/attention_cv_mdl_decode.cpp
  kernels/attention_cv_bf16_decode.cpp kernels/attention_cv_bf16_cluster4.cpp kernels/attention_cv_bf16_cluster16.cpp
  kernels/attention_cv_official_pipeline_cluster4.cpp kernels/attention_cv_official_pipeline_cluster16.cpp kernels/attention_cv_official_resident_cluster4.cpp
  kernels/attention_cv_official_perf_cluster4.cpp kernels/attention_cv_official_perf_cluster16.cpp
  kernels/attention_cv_official_finite_cluster4.cpp kernels/attention_cv_official_finite_cluster16.cpp
  kernels/attention_mixed_tasks.cpp kernels/attention_cv_mixed_decode.cpp kernels/mixed_final.cpp
  kernels/attention_official_tasks.cpp kernels/attention_cv_official_decode.cpp kernels/attention_cv_official_cluster4.cpp kernels/attention_cv_official_cluster16.cpp
  kernels/attention_cv_aligned_decode.cpp kernels/attention_cv_aligned_cluster4.cpp kernels/attention_cv_aligned_cluster16.cpp kernels/attention_cv_aligned_cluster16_control.cpp kernels/store_aligned_int2.cpp
  kernels/attention_cv_hybrid_l1_decode.cpp
  kernels/attention_cv_window_range.cpp kernels/attention_cv_window_range_balanced.cpp
  kernels/attention_cv_window_range_cluster4.cpp kernels/attention_cv_window_range_cluster16.cpp
  kernels/attention_cv_member_pipeline_cluster4.cpp
  kernels/attention_cv_member_pipeline_cluster16.cpp
  kernels/attention_cv_l1_reuse_cluster16.cpp
  kernels/rotate_clip_store_striped.cpp
  kernels/attention_request_window_decode.cpp kernels/attention_request_window.cpp
  kernels/attention_request_window_balanced.cpp kernels/attention_request_window_cluster4.cpp
  kernels/attention_request_window_cluster16.cpp kernels/attention_request_window_member_pipeline_cluster4.cpp
  kernels/rotate_clip_store_request_packed.cpp
  kernels/rotate_clip_store_request_window.cpp
  kernels/attention_tasks.cpp kernels/status_guard.cpp kernels/current_only.cpp)
# Archive G18/#85/#98: a versioned ELF SONAME cannot bind to an older OSCAR
# library with the same generic filename through inherited LD_LIBRARY_PATH.
if(NOT OSCAR_BUILD_SIGNATURE MATCHES "^[0-9a-f]+$")
  message(FATAL_ERROR "Build with tools.build_ops so the kernel SONAME is bound to its source signature")
endif()
string(SUBSTRING "${OSCAR_BUILD_SIGNATURE}" 0 16 OSCAR_BINARY_ID)
set_target_properties(oscar_ascend_kernels PROPERTIES OUTPUT_NAME "oscar_ascend_kernels_${OSCAR_BINARY_ID}")
# CANN legacy_modules/{host,bisheng}_config.cmake sets CMAKE_SKIP_RPATH TRUE
# in directory scope even when the cache says NO. Restore it in OUR project;
# the extension lives in the build root while AscendC emits its library in lib/.
set(CMAKE_SKIP_RPATH FALSE)
set(CMAKE_SKIP_INSTALL_RPATH FALSE)
set(CMAKE_SKIP_BUILD_RPATH FALSE)
set_target_properties(oscar_ascend_kernels PROPERTIES
  BUILD_WITH_INSTALL_RPATH TRUE
  INSTALL_RPATH "${ASCEND_HOME_PATH}/lib64")
# AscendC puts these host-stub dependencies on its INTERFACE only. The kernel
# library must also carry its own DT_NEEDED entries for absolute-path dlopen.
target_link_libraries(oscar_ascend_kernels PRIVATE ascendcl runtime profapi unified_dlog mmpa)
target_link_options(oscar_ascend_kernels PRIVATE "LINKER:-z,defs")
pybind11_add_module(_oscar_ascend_ops mixed_attention_bindings.cpp mixed_final_bindings.cpp
  official_pipeline_attention_bindings.cpp official_perf_attention_bindings.cpp merge_bf16_bindings.cpp official_finite_attention_bindings.cpp official_attention_bindings.cpp aligned_attention_bindings.cpp aligned_store_bindings.cpp torch_bindings.cpp rotation_bindings.cpp attention_bindings.cpp striped_attention_bindings.cpp status_bindings.cpp current_only_bindings.cpp
  request_window_attention_bindings.cpp request_window_store_bindings.cpp)
target_include_directories(_oscar_ascend_ops PRIVATE ${TORCH_INCLUDE_DIRS}
  "${TORCH_NPU_PATH}/include" "${ASCEND_HOME_PATH}/include")
target_link_directories(_oscar_ascend_ops PRIVATE "${TORCH_NPU_PATH}/lib"
  "${ASCEND_HOME_PATH}/lib64")
target_link_libraries(_oscar_ascend_ops PRIVATE oscar_ascend_kernels
  ${TORCH_LIBRARIES} torch_npu ascendcl)
# Use only the intended runtime paths, not CANN's simulator link directory.
# $ORIGIN handles both the checkout's lib/ layout and co-installed libraries.
set_target_properties(_oscar_ascend_ops PROPERTIES
  BUILD_WITH_INSTALL_RPATH TRUE
  INSTALL_RPATH "$ORIGIN;$ORIGIN/lib;$<TARGET_FILE_DIR:oscar_ascend_kernels>;${TORCH_NPU_PATH}/lib;${ASCEND_HOME_PATH}/lib64;${TORCH_INSTALL_PREFIX}/lib")
file(GENERATE OUTPUT "${CMAKE_BINARY_DIR}/build_manifest.json" CONTENT
"{\n  \"abi_version\": 1,\n  \"execution_interface\": \"direct_launch\",\n  \"soc\": \"${SOC_VERSION}\",\n  \"extension\": \"$<TARGET_FILE:_oscar_ascend_ops>\",\n  \"kernel_library\": \"$<TARGET_FILE:oscar_ascend_kernels>\",\n  \"source_capabilities\": [\"prepare_mixed_attention_tasks_out\", \"attention_cv_mixed_decode_out\", \"copy_validate_mixed_out\", \"attention_cv_official_pipeline_cluster4_out\", \"attention_cv_official_pipeline_cluster16_out\", \"attention_cv_official_resident_cluster4_out\", \"attention_cv_official_perf_cluster4_out\", \"attention_cv_official_perf_cluster16_out\", \"merge_lse_bf16_out\", \"attention_cv_official_finite_cluster4_out\", \"attention_cv_official_finite_cluster16_out\", \"prepare_official_attention_tasks_out\", \"attention_cv_official_decode_out\", \"attention_cv_official_decode_q1_out\", \"attention_cv_official_cluster4_out\", \"attention_cv_official_cluster16_out\", \"attention_cv_aligned_decode_out\", \"attention_cv_aligned_decode_q1_out\", \"attention_cv_aligned_cluster4_out\", \"attention_cv_aligned_cluster16_out\", \"attention_cv_aligned_cluster16_control_out\", \"store_aligned_int2_runs_out\", \"store_aligned_int2_out\", \"copy_validate_bf16_query_out\", \"attention_cv_bf16_decode_out\", \"attention_cv_bf16_decode_q1_out\", \"attention_cv_bf16_cluster4_out\", \"attention_cv_bf16_cluster16_out\", \"store_int2_out\", \"merge_lse_out\", \"rotate_out\", \"rotate_vector_init_out\", \"rotate_clip_store_out\", \"prepare_attention_tasks_out\", \"attention_cv_out\", \"attention_cv_q1_out\", \"attention_cv_profile_out\", \"attention_cv_cluster4_out\", \"attention_cv_fast_out\", \"attention_cv_fast_q1_out\", \"attention_cv_fast_cluster4_out\", \"attention_cv_fast_balanced_out\", \"attention_cv_fast_cluster16_out\", \"attention_cv_striped_out\", \"attention_cv_striped_q1_out\", \"attention_cv_striped_decode_out\", \"attention_cv_striped_balanced_out\", \"attention_cv_striped_cluster4_out\", \"attention_cv_striped_cluster16_out\", \"rotate_clip_store_striped_out\", \"attention_cv_bundle_decode_out\", \"attention_cv_mdl_decode_out\", \"attention_cv_mdl_decode_q1_out\", \"attention_cv_hybrid_l1_decode_out\", \"attention_cv_member_pipeline_cluster16_out\", \"attention_cv_l1_reuse_cluster16_out\", \"attention_cv_bundle_q1_out\", \"attention_cv_window_range_out\", \"attention_cv_window_range_balanced_out\", \"attention_cv_window_range_cluster4_out\", \"attention_cv_member_pipeline_cluster4_out\", \"attention_cv_window_range_cluster16_out\", \"copy_validate_current_out\", \"rotate_clip_store_request_window_out\", \"attention_request_window_decode_out\", \"attention_request_window_decode_q1_out\", \"attention_request_window_out\", \"attention_request_window_balanced_out\", \"attention_request_window_cluster4_out\", \"attention_request_window_member_pipeline_cluster4_out\", \"attention_request_window_cluster16_out\", \"status_guard\"],\n  \"missing_capabilities\": [],\n  \"target_numerics_verified\": false,\n  \"graph_capture_verified\": false,\n  \"graph_replay_verified\": false,\n  \"performance_verified\": false\n}\n")
install(TARGETS _oscar_ascend_ops oscar_ascend_kernels LIBRARY DESTINATION oscar_ascend)
