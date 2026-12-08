// SPDX-License-Identifier: Apache-2.0
// Generated from the legacy writer by tools/generate_aligned_codec.py.
#pragma once
#include "striped_store_pack.h"
namespace oscar_aligned_store {
using namespace oscar_ascend_device;
class ClipQuantize {
 public:
  __aicore__ inline void Init(TPipe* pipe,int32_t dim) {
    dim_=dim;
    pipe->InitBuffer(workBuf_,kMaxDim*4); pipe->InitBuffer(redBuf_,kMaxDim*4);
    pipe->InitBuffer(sortBuf_,2*kMaxDim*4); pipe->InitBuffer(mergeBuf_,2*kMaxDim*4);
    pipe->InitBuffer(indicesBuf_,kMaxDim*4); pipe->InitBuffer(divisorBuf_,kMaxDim*4);
    pipe->InitBuffer(qBuf_,kMaxDim*4); pipe->InitBuffer(scalarBuf_,64);
    auto indices=indicesBuf_.Get<uint32_t>();
    for (int32_t i=0;i<dim_;++i) indices.SetValue(i,static_cast<uint32_t>(i));
    Fence<HardEvent::S_V>();
  }
  __aicore__ inline int32_t Process(LocalTensor<float> x,float ratio,
                                  LocalTensor<uint8_t> packed,int32_t packedOffset,
                                  int32_t metadataOffset) {
    auto work=workBuf_.Get<float>(); auto red=redBuf_.Get<float>();
    auto scalar=scalarBuf_.Get<float>();
    ReduceSum(scalar,x,red,dim_); Fence<HardEvent::V_S>();
    if (!Finite(scalar.GetValue(0))) return 2;
    if (ratio>0.0F) {
      Abs(work,x,dim_); PipeBarrier<PIPE_V>();
      auto sorted=sortBuf_.Get<float>(); auto merged=mergeBuf_.Get<float>();
      Sort32(sorted,work,indicesBuf_.Get<uint32_t>(),dim_/32); PipeBarrier<PIPE_V>();
      if (dim_==64) {
        Merge(merged,sorted,32,2); sorted=merged;
      } else if (dim_==128) {
        Merge(merged,sorted,32,4); sorted=merged;
      } else {
        Merge(merged,sorted,32,4);
        Merge(merged[256],sorted[256],32,4);
        Merge(sorted,merged,128,2);
      }
      Fence<HardEvent::V_S>();
      const int32_t index=static_cast<int32_t>(ratio*static_cast<float>(dim_));
      const int32_t bounded=index<dim_?index:dim_-1;
      const float threshold=sorted.GetValue(2*(dim_-1-bounded));
      Mins(x,x,threshold,dim_); PipeBarrier<PIPE_V>();
      Maxs(x,x,-threshold,dim_); PipeBarrier<PIPE_V>();
    }
    ReduceMax(scalar,x,red,dim_); Fence<HardEvent::V_S>();
    const float maximum=scalar.GetValue(0);
    Muls(work,x,-1.0F,dim_); PipeBarrier<PIPE_V>();
    ReduceMax(scalar,work,red,dim_); Fence<HardEvent::V_S>();
    const float minimum=-scalar.GetValue(0);
    float range=maximum-minimum;
    if(range<1.0e-8F)range=1.0e-8F;
    const float scale=range/3.0F;
    const float zero=-minimum/scale;
    if (!(scale>0.0F) || !Finite(scale) || !Finite(zero)) return 3;
    // Metadata stays FP32 and is NOT rounded before code assignment.
    scalar.SetValue(0,scale);scalar.SetValue(1,zero);
    Fence<HardEvent::S_V>();
    auto divisor=divisorBuf_.Get<float>();auto codes=qBuf_.Get<int32_t>();
    Duplicate(divisor,scale,dim_);PipeBarrier<PIPE_V>();
    Div(work,x,divisor,dim_);PipeBarrier<PIPE_V>();
    Adds(work,work,zero,dim_);PipeBarrier<PIPE_V>();
    Adds(work,work,0.5F,dim_); PipeBarrier<PIPE_V>();
    Maxs(work,work,0.0F,dim_); PipeBarrier<PIPE_V>();
    Mins(work,work,3.0F,dim_); PipeBarrier<PIPE_V>();
    Cast(codes,work,RoundMode::CAST_TRUNC,dim_); Fence<HardEvent::V_S>();
    oscar_striped_store_simd_pack::PackCodes(
        codes,work,packed,dim_,packedOffset);
    auto words=scalar.ReinterpretCast<uint32_t>();
    const uint32_t sc=words.GetValue(0),zr=words.GetValue(1);
    for(int32_t byte=0;byte<4;++byte) {
      packed.SetValue(metadataOffset+byte,static_cast<uint8_t>(sc>>(8*byte)));
      packed.SetValue(metadataOffset+4+byte,static_cast<uint8_t>(zr>>(8*byte)));
    }
    return 0;
  }
 private:
  __aicore__ inline void Merge(LocalTensor<float> dst,LocalTensor<float> src,
                              int32_t length,int32_t lists) {
    MrgSortSrcList<float> source;
    source.src1=src; source.src2=src[2*length];
    source.src3=src[lists==4 ? 4*length : 0];
    source.src4=src[lists==4 ? 6*length : 0];
    MrgSort4Info info;
    info.elementLengths[0]=length; info.elementLengths[1]=length;
    info.elementLengths[2]=lists==4 ? length : 0;
    info.elementLengths[3]=lists==4 ? length : 0;
    info.validBit=lists==4 ? 15 : 3;
    info.ifExhaustedSuspension=false; info.repeatTimes=1;
    MrgSort(dst,source,info); PipeBarrier<PIPE_V>();
  }
  int32_t dim_;
  TBuf<TPosition::VECCALC> workBuf_,redBuf_,sortBuf_,mergeBuf_,indicesBuf_,
      divisorBuf_,qBuf_,scalarBuf_;
};
}  // namespace oscar_aligned_store
