// Compare complete cache/window/status allocations with the original writer on CANN CPU debug.
#include "tikicpulib.h"
#include <array>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <vector>

#define STORE_ARGS uint8_t*,uint8_t*,uint8_t*,uint8_t*,uint8_t*,uint8_t*,uint8_t*, \
    uint8_t*,uint8_t*,uint8_t*,uint8_t*,int64_t,int64_t,int64_t,int64_t,int64_t, \
    int64_t,int64_t,int64_t,int64_t,int64_t,int64_t,int64_t,float,float
extern "C" void oscar_store_aligned_int2_kernel(STORE_ARGS);
extern "C" void oscar_store_aligned_int2_runs_kernel(STORE_ARGS,int32_t,uint8_t*);
#undef STORE_ARGS

namespace {
struct Buffer {
  uint8_t* allocation;
  uint8_t* ptr;
  size_t bytes;
  explicit Buffer(size_t n) : allocation(static_cast<uint8_t*>(AscendC::GmAlloc(n+128))),
      ptr(allocation+64), bytes(n) {
    if (!allocation) throw std::runtime_error("GmAlloc failed");
    std::memset(allocation,0xa5,n+128);
  }
  ~Buffer() { AscendC::GmFree(allocation); }
  void CheckGuard() const {
    for (size_t i=0;i<64;++i)
      if (allocation[i]!=0xa5 || ptr[bytes+i]!=0xa5) throw std::runtime_error("guard overwritten");
  }
  template<typename T> void Set(size_t index,T value) {
    std::memcpy(ptr+index*sizeof(T),&value,sizeof(T));
  }
  template<typename T> T Get(size_t index) const {
    T value;
    std::memcpy(&value,ptr+index*sizeof(T),sizeof(T));
    return value;
  }
  void Equals(const Buffer& other) const {
    CheckGuard(); other.CheckGuard();
    if (bytes!=other.bytes || std::memcmp(ptr,other.ptr,bytes)!=0)
      throw std::runtime_error("writer changed output bytes");
  }
};

void Check(const std::vector<int64_t>& mapping,int64_t heads,bool poison=false,unsigned cores=1) {
  const int64_t n=mapping.size(), block=128, blocks=2, dim=256, window=6;
  const int64_t stride=block*heads*144+64, rows=n*heads;
  Buffer k(rows*dim*2),v(rows*dim*2),slots(n*8),pos(n*8),counters(32*4*8);
  std::memset(counters.ptr,0,counters.bytes);
  for (int64_t i=0;i<rows*dim;++i) {
    k.Set<uint16_t>(i,0x3e00+((i*7+i/dim)%63)*7);
    v.Set<uint16_t>(i,0xbf00+((i*3+i/dim)%31)*5);
  }
  for (int64_t i=0;i<n;++i) {
    slots.Set<int64_t>(i,mapping[i]);
    pos.Set<int64_t>(i,poison && i==3 ? -1 : i+2);
  }
  if (poison) {
    // Finite check on active KV, invalid slot priority and invalid position
    // priority over poison. A negative slot discards its poison entirely.
    for (int64_t i=0;i<4;++i) k.Set<uint16_t>(i*heads*dim,0x7fc0);
    v.Set<uint16_t>(4*heads*dim,0x7fc0);
  }
  struct Outputs {
    Buffer packed,k,v,tags,status;
    Outputs(int64_t size,int64_t windowElems,int64_t tagElems,int64_t rows)
        : packed(64+size),k(windowElems*2),v(windowElems*2),tags(tagElems*8),status(rows*4) {}
  };
  Outputs gold(blocks*stride,blocks*window*heads*dim,blocks*window,rows);
  // Duplicate-slot cases use one block to keep row ordering deterministic.
#define INPUTS k.ptr,v.ptr,k.ptr,v.ptr,slots.ptr,pos.ptr
#define OUT(g) g.packed.ptr,g.k.ptr,g.v.ptr,g.tags.ptr,g.status.ptr
#define LAYOUT n,heads,dim,block,blocks,64,stride,window*heads*dim,window*heads*dim,window,2,4,0.96F,0.92F
  ICPU_RUN_KF(oscar_store_aligned_int2_kernel,cores,INPUTS,OUT(gold),LAYOUT);
  std::array<std::array<int64_t,4>,32> expected{};
  for (int32_t flags:{1,2,3}) {
    Outputs result(blocks*stride,blocks*window*heads*dim,blocks*window,rows);
    ICPU_RUN_KF(oscar_store_aligned_int2_runs_kernel,cores,INPUTS,OUT(result),LAYOUT,flags|4,counters.ptr);
    result.packed.Equals(gold.packed);result.k.Equals(gold.k);result.v.Equals(gold.v);
    result.tags.Equals(gold.tags);result.status.Equals(gold.status);
    int64_t lastRecord=-2, lastPage=-1;
    for (int64_t i=0;i<rows;++i) {
      const int64_t slot=mapping[i/heads];
      auto& counts=expected[(i/8)%cores];
      ++counts[3];
      if ((flags&1) && slot<0) ++counts[0];
      if (slot<0 || gold.status.Get<int32_t>(i)!=0) {lastRecord=-2;continue;}
      const int64_t page=slot/block, record=(slot%block)*heads+i%heads;
      ++counts[1];
      if (!(flags&2) || i%8==0 || page!=lastPage || record!=lastRecord+1) ++counts[2];
      lastPage=page;lastRecord=record;
    }
    for (int core=0;core<32;++core)
      for (int col=0;col<4;++col)
        if (counters.Get<int64_t>(4*core+col)!=expected[core][col])
          throw std::runtime_error("wrong per-core counter");
    counters.CheckGuard();
  }
#undef INPUTS
#undef OUT
#undef LAYOUT
}
}

int main() {
  try {
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    std::vector<int64_t> contiguous;
    for (int n=1;n<=9;++n) {contiguous.push_back(n-1);Check(contiguous,1);}
    Check({-1,-2,-1,-1,-1,-1,-1,-1,-1},1);
    Check({-1,2,256,4,5,5,6,7,8,130,131,132,10},1,true);
    Check({125,126,127,128,129,-1,18,18,100,101},2);
    Check({0,1,2,3,4,5,6,7,-1,-1,-1,-1,-1,-1,-1,-1,128,129,130},1,false,3);
    std::cout<<"writer_runs_cpu PASS cases=13 modes=1,2,3 words=exact counters=exact guards=exact\n";
  } catch(const std::exception& error) {std::cerr<<error.what()<<'\n';return 1;}
}
