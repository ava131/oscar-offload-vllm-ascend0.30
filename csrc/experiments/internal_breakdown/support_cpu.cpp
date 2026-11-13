// Archive #91/#126/#145/#164 and D.4: CPU correctness only, never clock evidence.
// Separate executables run production/diagnostic once from identical GM state.
#include "tikicpulib.h"
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef OSCAR_INTERNAL_DIAGNOSTIC_CPU
#define EXTRA ,uint8_t*,uint8_t*,int64_t
#define CALL_EXTRA ,bank.ptr,selector.ptr,1
#else
#define EXTRA
#define CALL_EXTRA
#endif
extern "C" void oscar_merge_lse_bf16_kernel(uint8_t*,uint8_t*,uint8_t*,uint8_t*,uint8_t*,int64_t,int64_t,int64_t EXTRA);
extern "C" void oscar_copy_validate_bf16_query_kernel(uint8_t*,uint8_t*,uint8_t*,uint8_t*,int64_t,int64_t,int64_t EXTRA);
extern "C" void oscar_prepare_official_attention_tasks_kernel(uint8_t*,uint8_t*,uint8_t*,uint8_t*,uint8_t*,
    int64_t,int64_t,int64_t,int64_t,int64_t,int64_t,int64_t,bool,uint8_t*,int64_t,bool EXTRA);
extern "C" void oscar_store_aligned_int2_kernel(uint8_t*,uint8_t*,uint8_t*,uint8_t*,uint8_t*,uint8_t*,
    uint8_t*,uint8_t*,uint8_t*,uint8_t*,uint8_t*,int64_t,int64_t,int64_t,int64_t,int64_t,int64_t,
    int64_t,int64_t,int64_t,int64_t,int64_t,int64_t,float,float EXTRA);
namespace {
struct Gm {
 uint8_t* allocation;uint8_t* ptr;size_t size;
 explicit Gm(size_t n):allocation(static_cast<uint8_t*>(AscendC::GmAlloc(n+128))),ptr(allocation+64),size(n){
  if(!allocation)throw std::runtime_error("GmAlloc failed");std::memset(allocation,0xa5,n+128);
 }
 ~Gm(){AscendC::GmFree(allocation);}
 void Check(){for(size_t i=0;i<64;++i)if(allocation[i]!=0xa5||ptr[size+i]!=0xa5)throw std::runtime_error("canary changed");}
 template<class T>void Put(size_t i,T value){if((i+1)*sizeof(T)>size)throw std::runtime_error("OOB");std::memcpy(ptr+i*sizeof(T),&value,sizeof(T));}
 void Export(std::ofstream& file){Check();file.write(reinterpret_cast<char*>(ptr),size);if(!file)throw std::runtime_error("export failed");}
};
}
int main(int argc,char** argv){
 try{
  if(argc!=2)throw std::runtime_error("output file required");std::ofstream file(argv[1],std::ios::binary);
  AscendC::SetKernelMode(KernelMode::AIV_MODE);
  Gm bank(96*(8+8*128)*8),selector(64);
  std::memset(bank.ptr,0,bank.size);std::memset(selector.ptr,0,64);
  selector.Put<int64_t>(0,1);selector.Put<int64_t>(1,1);selector.Put<int64_t>(2,8);
  constexpr int64_t tokens=17,heads=1,dim=256,blocks=2,blockTokens=16;
  Gm key(tokens*heads*dim*2),value(tokens*heads*dim*2),slots(tokens*8),positions(tokens*8);
  for(int64_t i=0;i<tokens*dim;++i){key.Put<uint16_t>(i,0x3e80+(i%16)*16);value.Put<uint16_t>(i,0xbf00+(i%8)*16);}
  for(int64_t i=0;i<tokens;++i){slots.Put<int64_t>(i,i);positions.Put<int64_t>(i,i);}
  slots.Put<int64_t>(3,-1);slots.Put<int64_t>(4,32);positions.Put<int64_t>(5,-1);
  Gm starts(12),lengths(8),tasks(tokens*6*128),preparedPositions(tokens*8);
  starts.Put<int32_t>(0,0);starts.Put<int32_t>(1,4);starts.Put<int32_t>(2,tokens);
  lengths.Put<int32_t>(0,10);lengths.Put<int32_t>(1,20);
  ICPU_RUN_KF(oscar_prepare_official_attention_tasks_kernel,4,starts.ptr,lengths.ptr,slots.ptr,
    tasks.ptr,preparedPositions.ptr,2,tokens,6,1,2,4,2,true,static_cast<uint8_t*>(nullptr),0,false CALL_EXTRA);
  tasks.Export(file);preparedPositions.Export(file);
  Gm packed(blocks*blockTokens*144),rawK(blocks*6*dim*2),rawV(blocks*6*dim*2),tags(blocks*6*8),storeStatus(tokens*4);
  ICPU_RUN_KF(oscar_store_aligned_int2_kernel,4,key.ptr,value.ptr,key.ptr,value.ptr,slots.ptr,positions.ptr,
    packed.ptr,rawK.ptr,rawV.ptr,tags.ptr,storeStatus.ptr,tokens,heads,dim,blockTokens,blocks,0,
    blockTokens*144,6*dim,6*dim,6,2,4,0.96F,0.92F CALL_EXTRA);
  for(Gm* output:{&packed,&rawK,&rawV,&tags,&storeStatus})output->Export(file);
  // Poison on padding must be cleared; active nonfinite status must remain.
  key.Put<uint16_t>(3*dim,0x7fc0);key.Put<uint16_t>(6*dim,0x7fc0);
  Gm query(tokens*dim*2),queryStatus(tokens*4);
  ICPU_RUN_KF(oscar_copy_validate_bf16_query_kernel,4,key.ptr,slots.ptr,query.ptr,queryStatus.ptr,tokens,heads,dim CALL_EXTRA);
  query.Export(file);queryStatus.Export(file);
  constexpr int64_t rows=5,splits=3;
  Gm partial(rows*splits*dim*4),lse(rows*splits*4),out(rows*dim*2),outLse(rows*4),status(rows*4);
  for(int64_t i=0;i<rows*splits*dim;++i)partial.Put<float>(i,(i%19-9)*0.125F);
  for(int64_t i=0;i<rows*splits;++i)lse.Put<float>(i,(i%3)*0.25F);
  for(int s=0;s<splits;++s)lse.Put<uint32_t>(s,0xff800000U);
  lse.Put<uint32_t>(splits,0x7fc00000U);
  partial.Put<uint32_t>(2*splits*dim,0x7fc00000U);
  ICPU_RUN_KF(oscar_merge_lse_bf16_kernel,4,partial.ptr,lse.ptr,out.ptr,outLse.ptr,status.ptr,rows,splits,dim CALL_EXTRA);
  out.Export(file);outLse.Export(file);status.Export(file);
  for(Gm* input:{&key,&value,&slots,&positions,&partial,&lse,&bank,&selector,&starts,&lengths})input->Check();
  std::cout<<"INTERNAL_SUPPORT_CPU completed prepare=1 store_once=1 query=1 merge=1 canaries=unchanged timing=not_measured\n";
  return 0;
 }catch(const std::exception& error){std::cerr<<error.what()<<'\n';return 1;}
}
