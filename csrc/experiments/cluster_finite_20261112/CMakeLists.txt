# Archive G7-G13/#92/#126/#145/#148/#164/#172: fresh functional-only pair.
cmake_minimum_required(VERSION 3.18)
project(oscar_cluster_finite_pair LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
if(NOT ASCEND_HOME_PATH)
  message(FATAL_ERROR "ASCEND_HOME_PATH must name the local CANN toolkit")
endif()
find_package(tikicpulib REQUIRED PATHS "${ASCEND_HOME_PATH}/tools/tikicpulib/lib/cmake" NO_DEFAULT_PATH)
# Reuse the complete guarded official harness. Extra current-source fault
# cases declare guaranteed load-owner errors in required_status_checks;
# marker -2 disables only the older metadata/QR-specific code formula.
# The Python runner compares every task/lane against the unchanged kernel.
file(READ "${CMAKE_CURRENT_SOURCE_DIR}/../official_math_20261021/cluster_probe.cpp" probe)
string(REPLACE "if(At<int32_t>(status.ptr,id*2+lane)!=expected)" "if(badQr!=-2 && At<int32_t>(status.ptr,id*2+lane)!=expected)" probe "${probe}")
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/cluster_probe.cpp" "${probe}")
foreach(family old candidate)
  if(family STREQUAL candidate)
    set(suffix official_finite)
  else()
    set(suffix official)
  endif()
  add_executable(oscar_cluster_finite_${family} "${CMAKE_CURRENT_BINARY_DIR}/cluster_probe.cpp"
    ../../kernels/attention_cv_${suffix}_cluster4.cpp ../../kernels/attention_cv_${suffix}_cluster16.cpp
    ../../kernels/attention_official_tasks.cpp ../../kernels/merge_lse.cpp)
  target_link_libraries(oscar_cluster_finite_${family} PRIVATE tikicpulib::Ascend910B4)
  target_compile_options(oscar_cluster_finite_${family} PRIVATE -O0 -g)
  if(family STREQUAL candidate)
    target_compile_definitions(oscar_cluster_finite_${family} PRIVATE
      oscar_attention_cv_official_cluster4_kernel=oscar_attention_cv_official_finite_cluster4_kernel
      oscar_attention_cv_official_cluster16_kernel=oscar_attention_cv_official_finite_cluster16_kernel)
  endif()
endforeach()
