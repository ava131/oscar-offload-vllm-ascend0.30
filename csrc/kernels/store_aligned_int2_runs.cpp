// SPDX-License-Identifier: Apache-2.0
// Archive #17-20/#111/#145/#155/#164; startup D.4 original trace.
// 1. phase1_stores encodes the new rows after attention and updates its window.
// 2. D.4 measured 208.6-216 ms for store and 6499.8-6655.1 ms for restoring
//    all history. This writer never reads or materializes historical KV.
// 3. Read at most eight slots per tile, retain the original FP32 quantizer,
//    window ownership and error precedence. Only adjacent validated records
//    on the same page form a contiguous transfer.
// 4. Each skipped record avoids two quantizations; a full run saves up to
//    seven history DMA commands. Device and service latencies require measurement.
#include "aligned_writer_quantizer.h"
#include "../include/oscar_aligned_store_runs_launch.h"
using namespace oscar_ascend_device;
namespace {
constexpr int32_t kRowTile=8;
constexpr int32_t kSkipNegative=1, kMergeHistory=2, kObserve=4;
class AlignedStoreRuns {
 public:
  __aicore__ inline void Run(GM_ADDR key,GM_ADDR value,GM_ADDR originalKey,GM_ADDR originalValue,
      GM_ADDR slots,GM_ADDR positions,GM_ADDR packed,GM_ADDR rawKey,GM_ADDR rawValue,
      GM_ADDR tags,GM_ADDR status,int64_t tokens,int64_t heads,int32_t dim,
      int64_t blockTokens,int64_t blocks,int64_t offset,int64_t pageStride,
      int64_t kStride,int64_t vStride,int64_t tagStride,int64_t sink,
      int64_t recent,float kClip,float vClip,int32_t flags,GM_ADDR counters) {
    k_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(key));
    v_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(value));
    originalK_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(originalKey));
    originalV_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(originalValue));
    slots_.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(slots));
    positions_.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(positions));
    packed_.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(packed));
    rawK_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(rawKey));
    rawV_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(rawValue));
    tags_.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(tags));
    status_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(status));
    quant_.Init(&pipe_,dim);
    pipe_.InitBuffer(inputBuf_,kRowTile*kMaxDim*2);
    pipe_.InitBuffer(floatBuf_,kRowTile*kMaxDim*4);
    pipe_.InitBuffer(packBuf_,kRowTile*160); pipe_.InitBuffer(statusBuf_,32);
    pipe_.InitBuffer(metaBuf_,64); pipe_.InitBuffer(rawBuf_,kMaxDim*2);
    const int64_t total=tokens*heads; const int32_t headBytes=dim/2+16;
    int64_t skipped=0, records=0, commands=0, visited=0;
    for (int64_t base=GetBlockIdx()*kRowTile;base<total;base+=GetBlockNum()*kRowTile) {
      const int32_t count=static_cast<int32_t>(total-base<kRowTile ? total-base : kRowTile);
      const int64_t firstToken=base/heads;
      const int32_t tokenCount=static_cast<int32_t>((base+count-1)/heads-firstToken+1);
      int64_t slotValues[kRowTile], positionValues[kRowTile];
      int64_t destinations[kRowTile], pages[kRowTile];
      int32_t errors[kRowTile]{};
      ReadTokens(slots_,firstToken,tokenCount,slotValues);
      uint32_t skipMask=0;
      if (flags & kSkipNegative) {
        for (int32_t row=0;row<count;++row) {
          if (slotValues[(base+row)/heads-firstToken]<0) {
            skipMask |= 1U << row;
            ++skipped;
          }
        }
      }
      if (skipMask!=(1U << count)-1) {
        ReadTokens(positions_,firstToken,tokenCount,positionValues);
        Encode(k_,base,count,dim,skipMask,0,kClip,errors);
        Encode(v_,base,count,dim,skipMask,1,vClip,errors);
        for (int32_t row=0;row<count;++row) {
          const int64_t tokenIndex=(base+row)/heads-firstToken;
          const int64_t slot=slotValues[tokenIndex];
          destinations[row]=-1;
          if (slot<0) errors[row]=0;
          else if (slot>=blocks*blockTokens) errors[row]=1;
          else if (positionValues[tokenIndex]<0) errors[row]=4;
          else if (errors[row]==0) {
            pages[row]=slot/blockTokens;
            const int64_t physicalRecord=(slot%blockTokens)*heads+(base+row)%heads;
            destinations[row]=offset+pages[row]*pageStride+physicalRecord*headBytes;
          }
        }
        for (int32_t row=0;row<count;) {
          if (destinations[row]<0) {++row;continue;}
          int32_t end=row+1;
          if (flags & kMergeHistory) {
            while (end<count && destinations[end]>=0 && pages[end]==pages[row] &&
                   destinations[end]-destinations[end-1]==headBytes) ++end;
          }
          // UB->GM srcStride=0 adds zero blocks to the aligned 160 B UB pitch.
          // dstStride=0 packs exactly 144 B/record on 910B4.
          DataCopyExtParams copy{static_cast<uint16_t>(end-row),
                                 static_cast<uint32_t>(headBytes),0,0,0};
          Fence<HardEvent::S_MTE3>();
          DataCopyPad(packed_[destinations[row]],packBuf_.Get<uint8_t>()[row*160],copy);
          Fence<HardEvent::MTE3_S>();
          records+=end-row;
          ++commands;
          for (;row<end;++row) {
            const int64_t token=(base+row)/heads, index=token-firstToken;
            WriteWindow(token,(base+row)%heads,pages[row],slotValues[index],positionValues[index],
                        tokens,heads,dim,blockTokens,kStride,vStride,tagStride,sink,recent);
          }
        }
      }
      auto localStatus=statusBuf_.Get<int32_t>();
      for (int32_t row=0;row<count;++row) localStatus.SetValue(row,errors[row]);
      Fence<HardEvent::S_MTE3>();
      DataCopyExtParams copyStatus{1,static_cast<uint32_t>(count*4),0,0,0};
      DataCopyPad(status_[base],localStatus,copyStatus);
      Fence<HardEvent::MTE3_S>();
      visited+=count;
    }
    if (flags & kObserve) Accumulate(counters,skipped,records,commands,visited);
  }
 private:
  __aicore__ inline void ReadTokens(const GlobalTensor<int64_t>& source,int64_t first,
                                     int32_t count,int64_t* values) {
    auto local=metaBuf_.Get<int64_t>();
    DataCopyExtParams copy{1,static_cast<uint32_t>(count*8),0,0,0};
    DataCopyPadExtParams<int64_t> pad{false,0,0,0};
    DataCopyPad(local,source[first],copy,pad); Fence<HardEvent::MTE2_S>();
    for (int32_t i=0;i<count;++i) values[i]=local.GetValue(i);
    Fence<HardEvent::S_MTE2>();
  }

  __aicore__ inline void Encode(const GlobalTensor<bfloat16_t>& source,int64_t base,
      int32_t count,int32_t dim,uint32_t skipMask,int32_t side,float clip,int32_t* errors) {
    auto input=inputBuf_.Get<bfloat16_t>(); auto values=floatBuf_.Get<float>();
    DataCopy(input,source[base*dim],count*dim);
    Fence<HardEvent::MTE2_V>();
    Cast(values,input,RoundMode::CAST_NONE,count*dim); PipeBarrier<PIPE_V>();
    auto bytes=packBuf_.Get<uint8_t>();
    for (int32_t row=0;row<count;++row) {
      if ((skipMask & (1U << row))==0) {
        const int32_t error=quant_.Process(values[row*dim],clip,bytes,
            row*160+side*(dim/4),row*160+dim/2+side*8);
        if (errors[row]==0) errors[row]=error;
      }
    }
    Fence<HardEvent::V_MTE2>();
  }

  __aicore__ inline void Accumulate(GM_ADDR counters,int64_t skipped,int64_t records,
                                    int64_t commands,int64_t visited) {
    GlobalTensor<int64_t> dst;
    dst.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(counters));
    const int32_t offset=GetBlockIdx()*4;
    auto local=metaBuf_.Get<int64_t>();
    DataCopy(local,dst[offset],4); Fence<HardEvent::MTE2_S>();
    local.SetValue(0,local.GetValue(0)+skipped);
    local.SetValue(1,local.GetValue(1)+records);
    local.SetValue(2,local.GetValue(2)+commands);
    local.SetValue(3,local.GetValue(3)+visited);
    Fence<HardEvent::S_MTE3>(); DataCopy(dst[offset],local,4); Fence<HardEvent::MTE3_S>();
  }

  __aicore__ inline void WriteWindow(int64_t token,int64_t head,int64_t page,int64_t slot,
      int64_t position,int64_t tokens,int64_t heads,int32_t dim,int64_t blockTokens,
      int64_t kStride,int64_t vStride,int64_t tagStride,int64_t sink,int64_t recent) {
    const int64_t inPage=slot%blockTokens;
    // A later member of the same page/ring owns this raw slot. Native
    // slot mapping supplies one contiguous writable interval per page.
    bool keepRecent=recent>0 && position>=sink;
    if (keepRecent && token+recent<tokens) {
      const int64_t later=Read(slots_,token+recent);
      if (later>=0 && later/blockTokens==page && later==slot+recent) keepRecent=false;
    }
    if (position<sink) {
      WriteRaw(token,head,page,position,kStride,vStride,heads,dim);
      if (head==0) WriteTag(page*tagStride+position,inPage);
    }
    if (keepRecent) {
      const int64_t index=sink+inPage%recent;
      WriteRaw(token,head,page,index,kStride,vStride,heads,dim);
      if (head==0) WriteTag(page*tagStride+index,inPage);
    }
  }
  __aicore__ inline int64_t Read(const GlobalTensor<int64_t>& source,int64_t index) {
    auto local=metaBuf_.Get<int64_t>(); DataCopyExtParams copy{1,8,0,0,0};
    DataCopyPadExtParams<int64_t> pad{false,0,0,0};
    DataCopyPad(local,source[index],copy,pad); Fence<HardEvent::MTE2_S>();
    const int64_t value=local.GetValue(0); Fence<HardEvent::S_MTE2>(); return value;
  }
  __aicore__ inline void WriteTag(int64_t index,int64_t value) {
    auto local=metaBuf_.Get<int64_t>(); local.SetValue(0,value);
    Fence<HardEvent::S_MTE3>(); DataCopyExtParams copy{1,8,0,0,0};
    DataCopyPad(tags_[index],local,copy); Fence<HardEvent::MTE3_S>();
  }
  __aicore__ inline void WriteRaw(int64_t token,int64_t head,int64_t page,
      int64_t index,int64_t kStride,int64_t vStride,int64_t heads,int32_t dim) {
    // The source K/V are read again only for the bounded exact window, never
    // for history. No rotation or quantizer rounding can touch these bytes.
    auto converted=rawBuf_.Get<bfloat16_t>();
    for (int32_t side=0;side<2;++side) {
      DataCopy(converted,(side==0?originalK_:originalV_)[(token*heads+head)*dim],dim);
      Fence<HardEvent::MTE2_V>();Fence<HardEvent::V_MTE3>();
      DataCopy((side==0 ? rawK_ : rawV_)[page*(side==0 ? kStride : vStride)
          +(index*heads+head)*dim],converted,dim);
      Fence<HardEvent::MTE3_MTE2>();
    }
  }
  TPipe pipe_;oscar_aligned_store::ClipQuantize quant_;
  TBuf<TPosition::VECCALC> packBuf_,statusBuf_,metaBuf_,rawBuf_,inputBuf_,floatBuf_;
  GlobalTensor<bfloat16_t> k_,v_,originalK_,originalV_;
  GlobalTensor<int64_t> slots_,positions_,tags_;
  GlobalTensor<uint8_t> packed_; GlobalTensor<bfloat16_t> rawK_,rawV_;
  GlobalTensor<int32_t> status_;
};
}
#define OSCAR_ALIGNED_RUNS_ARGS GM_ADDR key,GM_ADDR value,GM_ADDR originalKey,GM_ADDR originalValue, \
    GM_ADDR slots,GM_ADDR positions,GM_ADDR packed,GM_ADDR rawKey,GM_ADDR rawValue, \
    GM_ADDR tags,GM_ADDR status,int64_t tokens,int64_t heads,int64_t dim, \
    int64_t blockTokens,int64_t blocks,int64_t offset,int64_t pageStride, \
    int64_t kStride,int64_t vStride,int64_t tagStride,int64_t sink,int64_t recent, \
    float kClip,float vClip,int32_t flags,GM_ADDR counters
extern "C" __global__ __aicore__ void oscar_store_aligned_int2_runs_kernel(OSCAR_ALIGNED_RUNS_ARGS) {
  AlignedStoreRuns op;op.Run(key,value,originalKey,originalValue,slots,positions,
      packed,rawKey,rawValue,tags,status,tokens,heads,dim,blockTokens,blocks,
      offset,pageStride,kStride,vStride,tagStride,sink,recent,kClip,vClip,flags,counters);
}
#undef OSCAR_ALIGNED_RUNS_ARGS
#ifndef ASCENDC_CPU_DEBUG
namespace oscar_ascend {
void store_aligned_int2_runs_launch(void* stream,void* key,void* value,
    void* originalKey,void* originalValue,void* slots,void* positions,
    void* packed,void* rawKey,void* rawValue,void* tags,void* status,
    int64_t tokens,int64_t heads,int64_t dim,int64_t blockTokens,int64_t blocks,
    int64_t offset,int64_t pageStride,int64_t kStride,int64_t vStride,
    int64_t tagStride,int64_t sink,int64_t recent,float kClip,float vClip,int32_t flags,void* counters,uint32_t cores) {
  oscar_store_aligned_int2_runs_kernel<<<cores,nullptr,stream>>>(
      static_cast<uint8_t*>(key),static_cast<uint8_t*>(value),
      static_cast<uint8_t*>(originalKey),static_cast<uint8_t*>(originalValue),
      static_cast<uint8_t*>(slots),static_cast<uint8_t*>(positions),
      static_cast<uint8_t*>(packed),static_cast<uint8_t*>(rawKey),static_cast<uint8_t*>(rawValue),
      static_cast<uint8_t*>(tags),static_cast<uint8_t*>(status),tokens,heads,dim,
      blockTokens,blocks,offset,pageStride,kStride,vStride,tagStride,sink,recent,kClip,vClip,flags,static_cast<uint8_t*>(counters));
}
}
#endif
