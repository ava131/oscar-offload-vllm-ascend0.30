"""Compare generated UB metadata checks with the old scalar contract on the host."""
import hashlib
from pathlib import Path
import shutil
import subprocess
import textwrap

import pytest

from tools import generate_aligned_codec as codec


KERNELS = Path(__file__).resolve().parents[1] / "csrc/kernels"
HEADER = (KERNELS / "attention_aligned_unpack.h").read_text()


def test_restore_original_arithmetic_and_both_metadata_checks():
    # Check identity of all other statements, including the sub result's BF16
    # rounding in mode 1, the metadata gathers, and invalid mode precedence.
    assert codec.unpack_helper() == HEADER
    call = "ValidateMetadata<HalfKv>(metadata,liveKvRows,error,wordBuf,planeBuf,wordIndexBuf,laneIndexBuf);"
    scalar = """Fence<HardEvent::V_S>();
for(int32_t row=0;row<liveKvRows;++row) {
  const float scale=metadata.GetValue(row),zero=metadata.GetValue(HalfKv+row);
  if(!(scale>0.0F) || !Finite(scale) || !Finite(zero))error=3;
}
Fence<HardEvent::S_V>();"""
    original = HEADER.replace(codec.METADATA_CHECK, "").replace(
        "Mode 0 keeps FP32 subtract/multiply. Mode 1 rounds metadata,",
        "Prefill uses FP32 subtract/multiply then BF16; decode rounds metadata,",
    ).replace("castStride);\n  PipeBarrier<PIPE_V>();", "castStride);\n  Fence<HardEvent::V_S>();")
    for indent in ("    ", "  "):
        original = original.replace(indent + "PipeBarrier<PIPE_V>();\n" + indent + call,
                                    textwrap.indent(scalar, indent))
    digest = hashlib.sha256(original.encode()).hexdigest()
    assert digest == "ad8e7aee0a6521a71e9346fa12eac81f4b4356c01507a4257e5c72c866376e07"


def test_live_row_masks_match_scalar_on_every_lane(tmp_path):
    compiler = shutil.which("c++")
    if not compiler:
        pytest.skip("requires host C++17 compiler")
    # Only emulate lane comparison, byte layout and bounds. No timing or
    # accelerator instruction behavior is inferred from the host test.
    stub = r"""
#include <cassert>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <type_traits>
#define __aicore__
enum class HardEvent {V_S, S_V};
enum class TPosition {VECCALC};
enum class CMPMODE {LE, GE};
constexpr int PIPE_V=0;
template<int> void PipeBarrier() {}
template<HardEvent> void Fence() {}
int reads;
template<class T> struct LocalTensor {
  uint8_t* bytes;
  size_t size;
  template<class U> LocalTensor<U> ReinterpretCast() {return {bytes,size};}
  LocalTensor operator[](int i) const {
    assert(i>=0 && i*sizeof(T)<size);
    return {bytes+i*sizeof(T),size-i*sizeof(T)};
  }
  T GetValue(int i) const {
    if constexpr(std::is_same_v<T,float>) ++reads;
    T value;
    memcpy(&value,(*this)[i].bytes,sizeof(T));
    return value;
  }
};
template<TPosition> struct TBuf {
  alignas(32) uint8_t data[32];
  template<class T> LocalTensor<T> Get() {return {data,sizeof(data)};}
};
void Duplicate(LocalTensor<uint16_t> dst,uint16_t x,int n) {
  assert(!x && n==16 && dst.size>=32);
  memset(dst.bytes,0,32);
}
template<typename T,typename U> void Compares(LocalTensor<U> dst,LocalTensor<T> src,
                                            float v,CMPMODE op,int n) {
  assert(n==64 && dst.size>=32 && src.size>=n*sizeof(T));
  assert(uintptr_t(src.bytes)%32==0 && uintptr_t(dst.bytes)%32==0);
  for(int i=0;i<n;++i) {
    T x;
    memcpy(&x,src[i].bytes,sizeof(T));
    if(op==CMPMODE::LE ? x<=v : x>=v) dst.bytes[i/8]|=1u<<(i%8);
  }
}
"""
    main = r"""
template<int H> void exercise() {
  TBuf<TPosition::VECCALC> a,b,c,d;
  for(int live=0;live<=H;++live) for(int i=0;i<2*H;++i)
    for(float x : {0.f,-0.f,1.f,-1.f,FLT_MIN,-FLT_MIN,FLT_TRUE_MIN,-FLT_TRUE_MIN,
                   FLT_MAX,-FLT_MAX,INFINITY,-INFINITY,NAN}) {
      alignas(32) float data[2*H];
      for(int j=0;j<2*H;++j) data[j]=(j%H>=live)?NAN:(j<H?1.f:-2.f);
      data[i]=x;
      float before[2*H];
      memcpy(before,data,sizeof(data));
      int error=4;
      reads=0;
      ValidateMetadata<H>({reinterpret_cast<uint8_t*>(data),sizeof(data)},
                          live,error,a,b,c,d);
      bool valid=i%H>=live || (std::isfinite(x) && (i>=H || x>0.f));
      assert(error==(valid?4:3));
      assert(memcmp(before,data,sizeof(data))==0);
      if(H>=32 && valid && (i%H>=live || i>=H || x>=FLT_MIN)) assert(reads==0);
    }
}
int main() { exercise<16>(); exercise<32>(); exercise<64>(); }
"""
    common = (KERNELS / "oscar_common.h").read_text()
    finite = common[common.index("__aicore__ inline bool Finite"):common.index("}  // namespace")]
    exe = tmp_path / "masks"
    subprocess.run([compiler, "-std=c++17", "-O2", "-x", "c++", "-", "-o", str(exe)],
                   input=stub + finite + codec.METADATA_CHECK + main, text=True, check=True)
    subprocess.run([str(exe)], check=True)
