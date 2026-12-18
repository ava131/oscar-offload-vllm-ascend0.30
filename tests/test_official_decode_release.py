"""Source coverage and host differential tests for the release decoder."""
import shutil
import subprocess

import pytest

from tools import generate_official_attention as generated
from tools import official_decode_release as release


@pytest.mark.parametrize("group", release.GROUPS, ids=["pages", "cube", "rows", "softmax"])
def test_each_change_is_reversible_and_preserves_every_other_statement(group):
    original = generated.decode()
    candidate = release.transform(original, groups=[group])
    assert candidate != original
    assert release.transform(candidate, groups=[group], reverse=True) == original
    with pytest.raises(ValueError, match="anchor drift"):
        release.transform(candidate, groups=[group])


def test_fixed_ownership_and_tail_fill():
    original = generated.decode()
    source = release.transform(original)
    assert source == (generated.ROOT / "csrc/kernels/attention_cv_official_decode.cpp").read_text()
    for name in ("LoadQueries", "PublishRows", "Matmul", "LoadWindowRuns",
                 "PipelineConsumePv", "HistoryCubeTask", "CubeTask"):
        assert source[slice(*generated.function_bounds(source, name))] == (
            original[slice(*generated.function_bounds(original, name))])
    assert source.count("LoadQueries();\n    LoadPageMap();") == 2
    assert "kCubeConfig.baseM==64 && kCubeConfig.baseN==256 && kCubeConfig.baseK==128" in source
    assert "if(softTilingRows!=softmaxRows)" in source
    assert "if(activeRows==0)" in source
    assert "DataCopy(scores,work[scoreOffset+rowBase*kKvRows],activeRows*kKvRows);" in source
    assert "Muls(scores,scores,g.scale,activeRows*kKvRows);" in source
    # Include all partial-visibility reductions, empty rows, and masks.
    for start, end in (("if(activeRows<softmaxRows)", "if(fullyVisibleHistory)"),
                       ("const int64_t row=rowBase+r;", "const int32_t block=rowBase-lane*kLaneRows;")):
        assert source[source.index(start):source.index(end)] == original[original.index(start):original.index(end)]


def test_actual_page_map_and_scalar_reader_have_identical_addresses_and_errors(tmp_path):
    compiler = shutil.which("c++")
    if not compiler:
        pytest.skip("requires C++ compiler")
    old = generated.decode()
    new = release.transform(old)
    prefix = r"""
#include <cassert>
#include <cstdint>
#include <algorithm>
#include <vector>
#define __aicore__
enum class HardEvent { S_MTE2, MTE2_S };
template<HardEvent> void Fence() {}
struct DataCopyExtParams { unsigned count, bytes, a, b, c; };
template<class T> struct DataCopyPadExtParams { bool pad; int a,b,c; };
struct Buffer {
  std::vector<int32_t> storage;
  int32_t GetValue(int32_t i) const {return storage.at(i);}
};
int64_t Min64(int64_t a,int64_t b) {return std::min(a,b);}
struct Reader {
  struct { int64_t blockTokens, columns, blocks; } g;
  int64_t request=0, context=0, kind=0, kvbegin=0, kvend=1;
  int32_t error=0, reads=0;
  std::vector<int32_t> bt;
  Buffer addressBuf, pageMapBuf;
  // Mimic LocalTensor handles with a pointer to the original buffer.
  struct Handle { Buffer* b; int32_t GetValue(int i) const {return b->GetValue(i);} };
  void DataCopyPad(Handle dest, const int32_t& first, DataCopyExtParams spec,
                   DataCopyPadExtParams<int32_t>) {
    ++reads;
    const auto n=spec.bytes/4;
    assert(spec.count==1 && n>0 && n<=dest.b->storage.size());
    assert(&first>=bt.data()+request*g.columns && &first+n<=bt.data()+(request+1)*g.columns);
    std::copy_n(&first,n,dest.b->storage.begin());
  }
  Reader(int columns,int ratio):g{128*ratio,columns,137},bt(columns*2) {
    addressBuf.storage.resize(32);
    pageMapBuf.storage.resize(kPageMapEntries);
    for(int i=0;i<columns*2;i++) bt[i]=(i*79+5)%(137*ratio);
    bt[3]=-1; bt[columns+1]=137*ratio;
  }
"""
    # Use the actual production initializers and both versions of Physical.
    def read_method(source):
        return source[source.index("  __aicore__ bool Physical("):source.index("  __aicore__ void LoadPackedInto(")]

    methods = (read_method(old).replace("bool Physical(", "bool Scalar(")
               + new[slice(*generated.function_bounds(new, "LoadPageMap"))] + "\n" + read_method(new))
    for buf in ("pageMapBuf", "addressBuf"):
        methods = methods.replace(buf + ".Get<int32_t>()", "Handle{&" + buf + "}")
    fields = "\n".join(line for line in new.splitlines() if any(
        item in line for item in ("int32_t kPageMapEntries=", "int64_t pageMapRequest=", "int32_t pageMapCount=")))
    main = r"""
  void check(int64_t pos) {
    int64_t a=-1,b=-1,c=-1,d=-1;
    error=4;
    const bool old=Scalar(pos,a,b);
    const int prev=error, before=reads;
    error=4;
    assert(old==Physical(pos,c,d) && a==c && b==d && error==prev);
    if(pos>=0 && pos/128<pageMapCount) assert(before==reads);
  }
};
int main() {
  for(int cols:{4,257,2048,2057}) for(int ratio:{1,4,6,18}) {
    Reader r(cols,ratio);
    r.kind=2; r.LoadPageMap(); assert(r.reads==0);
    r.kind=1; r.kvend=0; r.LoadPageMap(); assert(r.reads==0);
    r.kvend=1;
    for(int req:{0,1,0}) for(int ctx:{1,128,32768,65536,131072,262144,263168}) {
      r.request=req; r.context=ctx;
      r.LoadPageMap();
      const int loaded=r.reads;
      r.kind=0; r.LoadPageMap(); assert(loaded==r.reads);
      r.check(-1); r.check(cols*128);
      for(int i=0;i<cols;++i) {r.check(i*128); r.check(i*128+127);}
    }
  }
}
"""
    path = tmp_path / "map.cpp"
    path.write_text(prefix + fields + "\n" + methods + main)
    exe = tmp_path / "map"
    subprocess.run([compiler, "-std=c++17", str(path), "-o", str(exe)], check=True)
    subprocess.run([str(exe)], check=True)
