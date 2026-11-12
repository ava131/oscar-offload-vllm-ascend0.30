// SPDX-License-Identifier: Apache-2.0
// Archive #91/#126/#145/#164 and complete startup D.4: correctness only.
// Compare the unchanged production FP32 merge + separate CANN RNE Cast with
// its fused BF16 publication. Native torch_npu.copy_ parity is a separate gate.
#include "tikicpulib.h"
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

extern "C" void oscar_merge_lse_kernel(uint8_t*,uint8_t*,uint8_t*,uint8_t*,
    uint8_t*,int64_t,int64_t,int64_t);
extern "C" void oscar_merge_lse_bf16_kernel(uint8_t*,uint8_t*,uint8_t*,uint8_t*,
    uint8_t*,int64_t,int64_t,int64_t);
extern "C" void oscar_current_baseline_cast_kernel(uint8_t*,uint8_t*,int64_t,
    int64_t,bool);

namespace {
struct Gm {
  static constexpr size_t guard=64;
  uint8_t* allocation;
  uint8_t* ptr;
  size_t size;
  explicit Gm(size_t bytes):allocation(static_cast<uint8_t*>(AscendC::GmAlloc(bytes+2*guard))),
      ptr(allocation+guard),size(bytes) {
    if (!allocation) throw std::runtime_error("GmAlloc failed");
    std::memset(allocation,0xa5,size+2*guard);
  }
  ~Gm(){AscendC::GmFree(allocation);}
  Gm(const Gm&)=delete;
  void CheckGuard() const {
    for(size_t i=0;i<guard;++i)
      if(allocation[i]!=0xa5 || ptr[size+i]!=0xa5)
        throw std::runtime_error("GM canary changed");
  }
};
void Put(Gm& gm,size_t index,uint32_t bits) {
  if ((index+1)*4>gm.size) throw std::runtime_error("input OOB");
  std::memcpy(gm.ptr+index*4,&bits,4);
}
uint32_t ValueBits(int row,int split,int column) {
  switch(row) {
    case 0: return column%2 ? 0xbf818000U : 0x3f808000U; // ties odd/even
    case 1: return column%2 ? 0x80000000U : 0x00000000U;
    case 2: case 3: case 4: return 0x7fc12345U; // ignored invalid/empty
    case 5: return column==0 ? 0x7fc12345U : column==1 ? 0x7fa12345U : 0x3f800000U;
    case 6: return column%2 ? 0xff800000U : 0x7f800000U;
    case 7: return 0x7f7fffffU; // finite FP32 -> BF16 overflow
    case 8: return 0x3e800000U;
    case 9: return column%2 ? 0x80018000U : 0x00008000U; // subnormal ties
    case 10: return split ? 0x7fc12345U : 0x3f800000U; // zero-weight poison
    case 11: return column%2 ? 0xff7fffffU : 0x7f7fffffU;
    case 12: return split ? 0x7f800000U : 0x3f800000U; // underflow-weight poison
    case 13: return column%2 ? 0x3f818000U : 0x3f808000U;
    case 14: return column%2 ? 0x80000001U : 0x00000001U;
    case 15: return column==0 ? 0x7f7fffffU : 0U; // cast overflow, finite FP32 sum
    default: return column%2 ? 0xbe800000U : 0x3e800000U;
  }
}
uint32_t LseBits(int row,int split) {
  switch(row) {
    case 2: return 0xff800000U;
    case 3: return split==0 ? 0x7fc12345U : 0U;
    case 4: return split==0 ? 0x7f800000U : 0U;
    case 8: return 0x7f7fffffU;
    case 10: return split ? 0xff800000U : 0U;
    case 12: return split ? 0xc47a0000U : 0U; // -1000
    case 13: return 0x80000000U;
    case 16: return split%2 ? 0x3fc00000U : 0x40000000U;
    default: return 0U;
  }
}
void Equal(const Gm& expected,const Gm& actual,const std::string& label,size_t width) {
  for(size_t offset=0;offset<expected.size;offset+=width)
    if(std::memcmp(expected.ptr+offset,actual.ptr+offset,width))
      throw std::runtime_error(label+" raw word differs at "+std::to_string(offset/width));
}
void Case(int64_t dim,int64_t splits) {
  constexpr int64_t rows=17;
  Gm partial(rows*splits*dim*4),partialLse(rows*splits*4);
  Gm oldFloat(rows*dim*4),oldOutput(rows*dim*2),oldLse(rows*4),oldStatus(rows*4);
  Gm newOutput(rows*dim*2),newLse(rows*4),newStatus(rows*4);
  for(int row=0;row<rows;++row)
    for(int split=0;split<splits;++split) {
      Put(partialLse,row*splits+split,LseBits(row,split));
      for(int col=0;col<dim;++col)
        Put(partial,(row*splits+split)*dim+col,ValueBits(row,split,col));
    }
  std::vector<uint8_t> beforePartial(partial.ptr,partial.ptr+partial.size);
  std::vector<uint8_t> beforeLse(partialLse.ptr,partialLse.ptr+partialLse.size);
  AscendC::SetKernelMode(KernelMode::AIV_MODE);
  ICPU_RUN_KF(oscar_merge_lse_kernel,4,partial.ptr,partialLse.ptr,oldFloat.ptr,
      oldLse.ptr,oldStatus.ptr,rows,splits,dim);
  ICPU_RUN_KF(oscar_current_baseline_cast_kernel,4,oldFloat.ptr,oldOutput.ptr,rows,dim,false);
  ICPU_RUN_KF(oscar_merge_lse_bf16_kernel,4,partial.ptr,partialLse.ptr,newOutput.ptr,
      newLse.ptr,newStatus.ptr,rows,splits,dim);
  Equal(oldOutput,newOutput,"BF16 output",2);
  Equal(oldLse,newLse,"FP32 LSE",4);
  Equal(oldStatus,newStatus,"int32 status",4);
  if(std::memcmp(beforePartial.data(),partial.ptr,partial.size) ||
      std::memcmp(beforeLse.data(),partialLse.ptr,partialLse.size))
    throw std::runtime_error("input modified");
  for(const Gm* gm : {&partial,&partialLse,&oldFloat,&oldOutput,&oldLse,&oldStatus,
                     &newOutput,&newLse,&newStatus}) gm->CheckGuard();
  std::cout<<"MERGE_BF16_CPU D="<<dim<<" splits="<<splits<<" rows="<<rows
           <<" output_lse_status=bitwise_equal canaries=unchanged inputs=unchanged\n";
}
} // namespace
int main() {
  try {
    for(int64_t dim : {64,128,256})
      for(int64_t splits : {1,3,6,128}) Case(dim,splits);
    return 0;
  } catch(const std::exception& error) {
    std::cerr<<"MERGE_BF16_CPU_ERROR "<<error.what()<<'\n';
    return 1;
  }
}
