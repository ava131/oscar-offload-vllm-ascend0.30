// SPDX-License-Identifier: Apache-2.0
// Archive #91/#145/#153/#175: exact out aliases and independent capability.
#include <algorithm>
#include <torch/extension.h>
#include <torch/library.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/core/npu/NPUGuard.h>
#include "include/oscar_merge_bf16_launch.h"
namespace {
void Check(const at::Tensor& t, const at::Tensor& owner, at::ScalarType dtype,
           const char* name) {
  TORCH_CHECK(t.device().type()==c10::DeviceType::PrivateUse1,
              name," must be on NPU");
  TORCH_CHECK(t.device()==owner.device(),name," must share the input NPU");
  TORCH_CHECK(t.scalar_type()==dtype,name," has incorrect dtype");
  TORCH_CHECK(t.is_contiguous(),name," must be contiguous");
}
void CheckDim(int64_t d) {
  TORCH_CHECK(d==64 || d==128 || d==256,"head dimension must be 64/128/256");
}
uint32_t Cores(int64_t rows) {
  return static_cast<uint32_t>(std::min<int64_t>(32,std::max<int64_t>(1,rows)));
}
void NoOverlap(const at::Tensor& a,const at::Tensor& b) {
  if (a.numel()==0 || b.numel()==0) return;
  const uintptr_t first=reinterpret_cast<uintptr_t>(a.data_ptr());
  const uintptr_t second=reinterpret_cast<uintptr_t>(b.data_ptr());
  const uint64_t aBytes=static_cast<uint64_t>(a.numel())*a.element_size();
  const uint64_t bBytes=static_cast<uint64_t>(b.numel())*b.element_size();
  TORCH_CHECK(first<=second ? second-first>=aBytes : first-second>=bBytes,
              "AscendC out tensors must not overlap inputs or other outputs");
}
void MergeBf16(const at::Tensor& partial,const at::Tensor& partialLse,
           at::Tensor output,at::Tensor lse,at::Tensor status) {
  Check(partial,partial,at::kFloat,"partial_out");
  Check(partialLse,partial,at::kFloat,"partial_lse");
  Check(output,partial,at::kBFloat16,"output"); Check(lse,partial,at::kFloat,"lse");
  Check(status,partial,at::kInt,"status");
  TORCH_CHECK(partial.dim()==3,"partial_out must be [R,S,D]");
  const int64_t r=partial.size(0),s=partial.size(1),d=partial.size(2); CheckDim(d);
  TORCH_CHECK(s>0 && s<=128,"split count must be in [1,128]");
  TORCH_CHECK(partialLse.dim()==2 && partialLse.size(0)==r && partialLse.size(1)==s,
              "partial_lse must be [R,S]");
  TORCH_CHECK(output.dim()==2 && output.size(0)==r && output.size(1)==d,
              "output must be [R,D]");
  TORCH_CHECK(lse.dim()==1 && lse.size(0)==r && status.dim()==1 && status.size(0)==r,
              "lse/status must be [R]");
  for (const auto& written : {output,lse,status}) {
    NoOverlap(written,partial); NoOverlap(written,partialLse);
  }
  NoOverlap(output,lse); NoOverlap(output,status); NoOverlap(lse,status);
  if (r==0) return;
  const c10_npu::OptionalNPUGuard guard(partial.device());
  oscar_ascend::merge_lse_bf16_launch(c10_npu::getCurrentNPUStream().stream(),
      partial.data_ptr(),partialLse.data_ptr(),output.data_ptr(),lse.data_ptr(),
      status.data_ptr(),r,s,d,Cores(r));
}
}
TORCH_LIBRARY_FRAGMENT(oscar_ascend_ops,m) {
  m.def("merge_lse_bf16_out(Tensor partial_out, Tensor partial_lse, Tensor(a!) output, "
        "Tensor(b!) lse, Tensor(c!) status) -> ()");
}
TORCH_LIBRARY_IMPL(oscar_ascend_ops,PrivateUse1,m) {
  m.impl("merge_lse_bf16_out",&MergeBf16);
}
