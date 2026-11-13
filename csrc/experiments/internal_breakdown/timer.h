// Archive #145/#157/#164/#172/#176; complete D.4 original timing reviewed.
// D.4: bounded CV/prepare/store/merge diagnosis; never full history restore;
// independent counter bank only, original math/ownership preserved; added
// completion drains perturb overlap and are NOT production speed evidence.
#pragma once
#include "kernel_operator.h"
#include "../../kernels/oscar_common.h"
namespace oscar_internal {
// AIC/AIV GlobalTensor layouts differ. Never let the mixed-device linker
// coalesce out-of-line Recorder/Scope methods across those object layouts.
// Internal linkage keeps each translation unit and engine's helpers local.
namespace {
using namespace AscendC;
using oscar_ascend_device::Fence;
constexpr int kPhases=40,kWords=128,kHeader=24,kState=8,kActors=96,kDepth=32;
enum Phase {InitPhase,ProcessOther,TaskMetadata,QueryLoad,HistoryLoad,PreciseLoad,
 UnpackK,UnpackV,PublishKv,B1Load,Qk,Pv,SoftmaxLoad,SoftmaxMath,SoftmaxPublish,
 StateRestore,StateSpill,Normalize,OutputPublish,CrossWait,Bf16Cast,TaskOther,
 ClusterOther,FiniteMask,SoftmaxTiling,SoftmaxCompute,AlphaUpdate,Quantize,Pack,
 MetadataRead,RawStore,TagCommit,MergeLoad,MergeWeights,MergeReduce,PrepareMap,
 PreparePublish,CopyValidate,FinalInverse,Reserved};
enum Drain {None=0,Vector=1,Load=2,Store=4,Fix=8};
struct Recorder {
 GlobalTensor<int64_t> bank,control;
 uint64_t cycles[kPhases],counts[kPhases],starts[kDepth],children[kDepth];
 int phases[kDepth],depth=0,maximum=0,flags=0,dropped=0;
 int actor=0,engine=0,core=0,lane=-1,slot=0,samples=0;
 int64_t base=0,epoch=0,node=0,batch=0;uint64_t begin=0;bool enabled=false,mixedActor=true;
 __aicore__ void Start(GM_ADDR pointer,GM_ADDR selector,int64_t nodeId,bool mixed=true) {
  control.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(selector));
  // The selector is never written by readers. Invalidate its private scalar
  // cache before observing a new stream-ordered control-kernel publication.
  DataCacheCleanAndInvalid<int64_t,CacheLine::SINGLE_CACHE_LINE>(control);
  epoch=control.GetValue(0);samples=static_cast<int>(control.GetValue(2));
  if(control.GetValue(1)!=1 || epoch<=0 || samples<1 || samples>8)return;
  core=GetBlockIdx();mixedActor=mixed;
  if ASCEND_IS_AIV {if(mixed){lane=core%2;core/=2;engine=lane+1;}else{engine=1;lane=0;}}
  actor=mixed?core*3+engine:core;if(actor>=kActors)return;
  bank.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(pointer));
  base=actor*(kState+8*kWords);
  DataCacheCleanAndInvalid<int64_t,CacheLine::SINGLE_CACHE_LINE>(bank[base]);
  slot=bank.GetValue(base)==epoch?static_cast<int>(bank.GetValue(base+1)):0;
  if(slot<0 || slot>=samples)return;
  node=nodeId;batch=control.GetValue(3);enabled=true;begin=GetSystemCycle();
  for(int p=0;p<kPhases;++p){cycles[p]=0;counts[p]=0;}
 }
 __aicore__ bool Enter(int phase) {
  if(!enabled)return false;
  if(depth>=kDepth){flags|=1;++dropped;return false;}
  phases[depth]=phase;children[depth]=0;starts[depth]=GetSystemCycle();
  ++depth;if(depth>maximum)maximum=depth;return true;
 }
 __aicore__ void Leave(int drain) {
  if(drain&Vector){PipeBarrier<PIPE_V>();Fence<HardEvent::V_S>();}
  if(drain&Load)Fence<HardEvent::MTE2_S>();
  if(drain&Store)Fence<HardEvent::MTE3_S>();
  if(drain&Fix)Fence<HardEvent::FIX_S>();
  const uint64_t end=GetSystemCycle();--depth;const uint64_t start=starts[depth];
  if(end<start){flags|=2;return;}const uint64_t elapsed=end-start;
  if(elapsed<children[depth]){flags|=4;return;}
  const int p=phases[depth];const uint64_t own=elapsed-children[depth];
  if(cycles[p]+own<cycles[p] || cycles[p]+own>0x7fffffffffffffffULL){flags|=8;return;}
  cycles[p]+=own;++counts[p];
  if(depth)children[depth-1]+=elapsed;
 }
 __aicore__ void Finish() {
  if(!enabled)return;const uint64_t end=GetSystemCycle();uint64_t sum=0;
  for(int p=0;p<kPhases;++p)sum+=cycles[p];
  if(depth || end<begin || sum>end-begin)flags|=16;
  const int64_t at=base+kState+slot*kWords;
  const int64_t header[kHeader]={0x4f534349,1,actor,engine,core,lane,
   static_cast<int64_t>(end-begin),static_cast<int64_t>(sum),flags,1,maximum,dropped,
   static_cast<int64_t>(begin),static_cast<int64_t>(end),epoch,node,batch,samples,kPhases,kWords,mixedActor?1:0,0,0,0};
  for(int i=0;i<kHeader;++i)bank.SetValue(at+i,header[i]);
  for(int p=0;p<kPhases;++p){bank.SetValue(at+kHeader+2*p,cycles[p]);bank.SetValue(at+kHeader+2*p+1,counts[p]);}
  for(int i=0;i<kWords/8;++i)
   DataCacheCleanAndInvalid<int64_t,CacheLine::SINGLE_CACHE_LINE,DcciDst::CACHELINE_OUT>(bank[at+8*i]);
  bank.SetValue(base,epoch);bank.SetValue(base+1,slot+1);
  DataCacheCleanAndInvalid<int64_t,CacheLine::SINGLE_CACHE_LINE,DcciDst::CACHELINE_OUT>(bank[base]);
  enabled=false;
 }
};
struct Scope {Recorder& recorder;int drain;bool entered;
 __aicore__ Scope(Recorder& r,int p,int d=None):recorder(r),drain(d),entered(r.Enter(p)){}
 __aicore__ void Stop(){if(entered){recorder.Leave(drain);entered=false;}}
 __aicore__ ~Scope(){Stop();}
};
}
}
