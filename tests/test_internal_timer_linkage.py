"""Host linker regression for engine-dependent diagnostic recorder layouts."""
from pathlib import Path
import shutil
import subprocess

import pytest


@pytest.mark.parametrize('internal_linkage', [False, True])
def test_recorder_helpers_cannot_coalesce_across_engine_layouts(tmp_path, internal_linkage):
    compiler = shutil.which('c++')
    nm = shutil.which('nm')
    if not compiler or not nm:
        pytest.skip('C++ compiler and nm required for linkage regression')
    header = (Path(__file__).resolve().parents[1] /
              'csrc/experiments/internal_breakdown/timer.h').read_text()
    header = '\n'.join(line for line in header.splitlines()
                       if not line.startswith(('#include', '#pragma')))
    if not internal_linkage:
        # Reproduce the previous shared helper, without changing repository files.
        header = header.replace('namespace {\n', '', 1).rsplit('}', 1)[0]
    stub = r'''
#include <cstdint>
#define __aicore__
#define __gm__
#define ASCEND_IS_AIV (true)
using GM_ADDR = uint8_t*;
namespace AscendC {
enum class CacheLine { SINGLE_CACHE_LINE };
enum class DcciDst { CACHELINE_OUT };
enum class HardEvent { V_S, MTE2_S, MTE3_S, FIX_S };
constexpr int PIPE_V=0;
template<int> void PipeBarrier() {}
template<class T> struct GlobalTensor {
  char engineLayout[ENGINE_BYTES]; T* pointer=nullptr;
  void SetGlobalBuffer(T* p) { pointer=p; }
  T GetValue(int64_t i) { return pointer[i]; }
  void SetValue(int64_t i,T v) { pointer[i]=v; }
  GlobalTensor operator[](int64_t i) { auto x=*this;x.pointer+=i;return x; }
};
template<class T,CacheLine,DcciDst=DcciDst::CACHELINE_OUT>
void DataCacheCleanAndInvalid(GlobalTensor<T>) {}
inline int GetBlockIdx() { return 0; }
inline uint64_t GetSystemCycle() { return 1; }
}
namespace oscar_ascend_device {
template<AscendC::HardEvent> void Fence() {}
}
'''
    objects=[]
    for engine, size in [('cube', 8), ('vector', 80)]:
        source=tmp_path/f'{engine}.cpp'
        source.write_text(stub + header +
                          f'\nextern "C" void {engine}() {{ oscar_internal::Recorder r;r.Finish(); }}\n')
        obj=source.with_suffix('.o')
        subprocess.run([compiler, '-std=c++17', '-O0', f'-DENGINE_BYTES={size}',
                        '-c', str(source), '-o', str(obj)], check=True, capture_output=True)
        objects.append(obj)
    linked=tmp_path/'combined.o'
    subprocess.run([compiler, '-r', *(str(p) for p in objects), '-o', str(linked)],
                   check=True, capture_output=True)
    symbols=subprocess.check_output([nm, '-C', str(linked)], text=True)
    helpers=[line for line in symbols.splitlines() if 'Recorder::Finish()' in line]
    if internal_linkage:
        assert len(helpers)==2, 'linker coalesced distinct engine recorder methods'
        assert all(line.split()[1]=='t' for line in helpers), helpers
    else:
        assert len(helpers)==1 and helpers[0].split()[1]=='W', helpers
