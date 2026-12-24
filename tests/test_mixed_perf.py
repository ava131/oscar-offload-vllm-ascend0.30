"""Host contracts for the unified decode path. No NPU timing claims."""
from dataclasses import replace
import shutil
import subprocess
from types import SimpleNamespace as NS

import pytest
import torch

from oscar_ascend.integration.mixed_attention import (
    RouteEntries, compact, dispatch, masked_decode, unified_decode_supported,
)
from test_mixed_length import metadata
from tools.generate_mixed_decode import outputs, ROOT


def test_generated_and_registered():
    from oscar_ascend.ops.contracts import SOURCE_CAPABILITIES
    for path, content in outputs().items():
        assert path.read_text() == content
    cmake = (ROOT / "CMakeLists.txt").read_text()
    for name in ("prepare_mixed_attention_tasks_out", "attention_cv_mixed_decode_out",
                 "copy_validate_mixed_out"):
        assert name in SOURCE_CAPABILITIES and name in cmake
    assert unified_decode_supported(NS(config={"experimental_bf16_attention": True,
        "experimental_official_math": True}, workspaces={0:NS(geometry=NS(
        head_dim=256, query_heads=6, kv_heads=1))}))


@pytest.mark.parametrize("merged", [True, False])
def test_real_impl_mixed_target(merged):
    from test_runtime import test_forward_dispatches_native_draft_strides_and_int32_slots_in_order as forward
    forward(8, 1, 1, 8, 16, False, True, True, True, _member_pipeline=True, _c16_l1=True,
            _aligned=True, _official=True, _bf16_expected="attention_cv_mixed_decode_out",
            _mixed=True, _bundle={"experimental_merge_bf16_output": merged})


@pytest.mark.parametrize("q", [1, 4])
def test_single_reader_replay_no_stale_rows(monkeypatch, q):
    calls = []
    buffers = {}
    entries = RouteEntries()
    entries.route = "mixed"

    def store(query, key, value, aliases, meta, output):
        calls.append(("store", meta.slot_mapping.tolist()))

    def read(layer, query, key, value, cache, meta, output):
        assert torch.equal(meta.mixed_slots, slots)
        calls.append(("read", meta.slot_mapping.tolist()))
        output.copy_(meta.native_mask.view(-1, 1))
        return output

    impl = NS(native_impl=NS(use_bnsd_kv_cache=False, reshape_and_cache=store), forward=read)
    slots = torch.arange(3*q)
    previous = None
    template, oscar = metadata(monkeypatch, [q, 2*q, 3*q])
    for i, flags in enumerate([(True, False, True), (True, False, True), (False, True, False)]):
        native = replace(template)
        native.oscar_route = "mixed"
        slots.add_(17)
        slots[-1] = -1
        oscar = replace(oscar, slot_mapping=slots)
        original_table = native.block_tables
        native = masked_decode(buffers, native, oscar, flags, unified=True)
        assert native.block_tables is original_table
        entries.check_inputs(3*q, native)
        entries[3*q] = True
        buf = next(iter(buffers.values()))
        assert buf.short_table is None
        if i == 1:
            assert previous is buf.staging
        previous = buf.staging
        x = torch.zeros(3*q, 1)
        out = dispatch(impl, NS(native_kv=()), None, x, x, x, (), native, torch.empty_like(x))
        mask = torch.tensor(flags).repeat_interleave(q)
        assert torch.equal(out[:, 0].bool(), mask)
        assert calls[-2:] == [("store", slots.masked_fill(~mask, -1).tolist()),
                              ("read", slots.masked_fill(mask, -1).tolist())]
    assert len(calls) == 6
    assert len(buffers) == 1
    native.oscar_compressed = replace(native.oscar_compressed, mixed_slots=slots.clone())
    with pytest.raises(RuntimeError, match="inputs moved"):
        entries.check_inputs(3*q, native)


def test_mtp_reuse_only_indices(monkeypatch):
    cache = {}
    previous = None
    for i, flags in enumerate([(True,False,True), (True,False,True), (False,True,False)]):
        native, oscar = metadata(monkeypatch, [1, 2, 3], draft=i+1)
        oscar.slot_mapping.add_(i*10)
        oscar.seq_lens.add_(i)
        oscar.block_tables.add_(i*100)
        compact(native, oscar, flags, cache)
        short, _, long, _ = native.oscar_parts
        assert (cache["draft"][1] is previous) == (i == 1)
        previous = cache["draft"][1]
        for part, pick in ((short, True), (long, False)):
            ids = [j for j, f in enumerate(flags) if f == pick]
            assert torch.equal(part.slot_mapping, oscar.slot_mapping[ids])
            assert torch.equal(part.seq_lens, oscar.seq_lens[ids])
            assert torch.equal(part.block_tables, oscar.block_tables[ids])


def test_native_address_and_partitions_cpp(tmp_path):
    compiler = shutil.which("c++")
    if not compiler:
        pytest.skip("requires c++")
    src = tmp_path / "layout.cpp"
    src.write_text(r"""
#include "oscar_mixed_layout.h"
#include <cassert>
#include <initializer_list>
using namespace oscar_mixed;
int main() {
  for(int heads: {1,2,4}) for(int ratio: {1,2,3}) for(bool bnsd: {true,false}) {
    const int64_t s=768LL*heads*256*2, p=ratio*s, n=7, offset=30720*n;
    for(int v=0;v<2;++v) for(int page=0;page<n;++page) {
      const auto base=(offset + (ratio==1 ? v*n*s : n*s+v*s) + page*p)/2;
      for(int h=0;h<heads;++h) for(int pos=0;pos<768;++pos) {
        const auto logical=page*ratio*6+pos/128;
        const auto expected=base+256*(bnsd ? (pos/128*heads+h)*128+pos%128 : pos*heads+h);
        assert(NativeOffset(logical,pos%128,h,heads,n,s,p,offset,v,bnsd)==expected);
      }
      if(ratio>1) assert(NativeOffset(page*ratio*6+6,0,0,heads,n,s,p,offset,v,bnsd)==-1);
      assert(NativeOffset(-1,0,0,heads,n,s,p,offset,v,bnsd)==-1);
      assert(NativeOffset(n*ratio*6,0,0,heads,n,s,p,offset,v,bnsd)==-1);
    }
  }
  for(int n: {1,4,127,128,129,32768,262144}) for(int parts=3;parts<=96;parts+=3) {
    assert(Boundary(n,parts,0)==0 && Boundary(n,parts,parts)==n);
    for(int i=0;i<parts;++i) assert(Boundary(n,parts,i)<=Boundary(n,parts,i+1));
  }
}
""")
    binary = tmp_path / "layout"
    subprocess.run([compiler, "-std=c++17", "-I", str(ROOT / "include"), str(src), "-o", str(binary)], check=True)
    subprocess.run([str(binary)], check=True)


@pytest.mark.parametrize("tp,q_len", [(4, 4), (8, 1), (8, 4)])
def test_device_reader_and_acl_replay(tp, q_len):
    """Use the repo's real-device gate. Compare V4 bitwise and BF16 vs FP32."""
    from test_cv_contracts import _npu_ops
    from test_mixed_length import layer
    from oscar_ascend.integration.mixed_length import Geometry, native_views
    from oscar_ascend.lifecycle import SnapshotLayout

    ops = _npu_ops()
    device = "npu"
    state = layer(tp, n=5)
    state.raw = state.raw.to(device)
    raw, blocks, spec = state.raw, state.num_blocks, state.spec
    wk, wv, tags = SnapshotLayout(spec.layout, 64, 256, 3).views(raw, blocks)
    nk, nv = native_views(state)
    geo = Geometry.from_spec(spec)
    ctx, heads, d, splits, cores = 795, 6, 256, 2, 2
    n, parts, total = q_len*2, splits*3, ctx+q_len
    # Virtual 128-token blocks reverse physical order and cross a slab boundary.
    native_table = geo.expand([4, 2, 1]).tolist()
    long_table = list(range(3*spec.block_size//128, 4*spec.block_size//128))
    cols = max(len(native_table), len(long_table))
    rng = torch.Generator().manual_seed(410)
    def data(*shape):
        return (torch.randn(shape, generator=rng)*0.4).bfloat16()
    def buf(*shape, dtype=torch.float32):
        return torch.empty(shape, device=device, dtype=dtype)

    keys, values = data(total, 1, d), data(total, 1, d)
    for page, block in enumerate(native_table):
        part = slice(128*page, min(total, 128*(page+1)))
        if part.start >= total:
            break
        count = part.stop - part.start
        nk[block, :count].copy_(keys[part])
        nv[block, :count].copy_(values[part])
    offset = blocks*spec.layout.conv_bytes
    pos = torch.arange(ctx, device=device, dtype=torch.long)
    status = buf(ctx, 1, dtype=torch.int32)
    rk, rv = data(ctx, 1, d).to(device), data(ctx, 1, d).to(device)
    ops.store_aligned_int2_out(rk, rv, rk, rv, pos + 3*spec.block_size, pos, raw,
        wk, wv, tags, status, spec.block_size, blocks, offset, spec.layout.ssm_bytes, 64, 259, .96, .92)
    assert not status.cpu().any()
    query = data(n, heads, d)
    q = query.to(device)
    qr = -q
    ck, cv = data(n, 1, d).to(device), data(n, 1, d).to(device)
    rotation = torch.eye(d, dtype=torch.bfloat16).to(device)
    starts = torch.tensor([0, q_len, n], dtype=torch.int32, device=device)
    lengths = torch.full((2,), total, dtype=torch.int32, device=device)
    table = buf(2, cols, dtype=torch.int32)
    mask = buf(n, dtype=torch.bool)
    slots = buf(n, dtype=torch.long)
    dims = (n, heads, parts)
    tasks, positions = buf(n*parts, 16, dtype=torch.long), buf(n, dtype=torch.long)
    partial, lse = buf(*dims, d), buf(*dims)
    check = buf(n*parts, 2, dtype=torch.int32)
    scratch = buf(cores*1146880, dtype=torch.uint8)
    merged = buf(n, heads, d, dtype=torch.bfloat16)
    inverse, final = torch.empty_like(merged), torch.empty_like(merged)
    merge_lse, final_lse = buf(n, heads), buf(n, heads)
    merge_status = buf(n, heads, dtype=torch.int32)
    final_status = torch.empty_like(merge_status)

    def update(native_first):
        rows = [native_table, long_table] if native_first else [long_table, native_table]
        table.copy_(torch.tensor([r+[0]*(cols-len(r)) for r in rows], dtype=torch.int32))
        mask.copy_(torch.tensor([native_first]*q_len+[not native_first]*q_len))
        slots.copy_(torch.tensor([r[j//128]*128+j%128 for r in rows for j in range(ctx, total)]))

    def execute(mixed):
        if mixed:
            ops.prepare_mixed_attention_tasks_out(starts, lengths, slots, mask, tasks, positions,
                                                  heads, 1, 64, 256, splits)
        else:
            ops.prepare_official_attention_tasks_out(starts, lengths, slots.masked_fill(mask, -1),
                                                     tasks, positions, heads, 1, 64, 256, splits)
        reader = ops.attention_cv_mixed_decode_out if mixed else ops.attention_cv_official_decode_out
        reader(q if mixed else qr, qr, ck, cv, rotation, raw, table, wk, wv, tags,
               tasks, partial, lse, check, scratch, spec.block_size, blocks, offset, spec.layout.ssm_bytes,
               64, 256, 3, splits, d**-.5, 1, cores, *((False,) if mixed else ()))
        ops.merge_lse_bf16_out(partial.view(-1, parts, d), lse.view(-1, parts),
                               merged.view(-1, d), merge_lse.view(-1), merge_status.view(-1))
        torch.neg(merged, out=inverse)
        if mixed:
            ops.copy_validate_mixed_out(inverse, merged, mask, merge_lse.view(n, heads, 1),
                                        final, final_lse, final_status)
        else:
            ops.copy_validate_current_out(inverse, merge_lse.view(n, heads, 1), final, final_lse, final_status)

    update(True)
    execute(True)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, capture_error_mode="thread_local", auto_dispatch_capture=True):
        execute(True)
    for first in (True, False, True):
        update(first)
        execute(False)
        ref = final.cpu()
        assert not any(x.cpu().any() for x in (check, merge_status, final_status))
        final.fill_(float("nan"))
        graph.replay()
        torch.npu.synchronize()
        out = final.cpu()
        assert not any(x.cpu().any() for x in (check, merge_status, final_status))
        native = mask.cpu()
        assert torch.equal(out[~native], ref[~native])
        for i, row in enumerate(query[native].float()):
            stop = ctx+i+1
            scores = row @ keys[:stop, 0].float().T * (d**-.5)
            wanted = scores.softmax(-1) @ values[:stop, 0].float()
            torch.testing.assert_close(out[native][i].float(), wanted, atol=.002, rtol=.02)


def test_real_task_generator_on_host(tmp_path):
    """Compile the production task body, substituting CPU storage for GM/UB."""
    compiler = shutil.which("c++")
    if not compiler:
        pytest.skip("requires c++")
    source = (ROOT / "kernels/attention_mixed_tasks.cpp").read_text()
    body = source[source.index("namespace {"):source.index('extern "C"')]
    src = tmp_path / "tasks.cpp"
    src.write_text(r"""
#include "oscar_mixed_layout.h"
#include "oscar_attention_launch.h"
#include <cassert>
#include <cstring>
#include <vector>
#define __aicore__
#define __gm__
using GM_ADDR = void*;
enum class HardEvent { MTE2_S, S_MTE2, S_MTE3, MTE3_S };
template<HardEvent> void Fence() {}
int GetBlockIdx() { return 0; }
int GetBlockNum() { return 1; }
struct DataCopyExtParams { unsigned count, bytes, a, b, c; };
template<class T> struct DataCopyPadExtParams { bool a; int b,c,d; };
template<class T> struct GlobalTensor {
  T* p;
  void SetGlobalBuffer(T* addr) { p=addr; }
  GlobalTensor operator[](int64_t i) const {return {p+i};}
  T GetValue(int64_t i) const {return p[i];}
  void SetValue(int64_t i, T v) {p[i]=v;}
};
enum class TPosition { VECCALC };
template<TPosition> struct TBuf {
  std::vector<int64_t> buf;
  template<class T> GlobalTensor<T> Get() {return {reinterpret_cast<T*>(buf.data())};}
};
struct TPipe {
  void InitBuffer(TBuf<TPosition::VECCALC>& b,int n) {b.buf.resize((n+7)/8);}
};
template<class T> void DataCopyPad(GlobalTensor<T> d,GlobalTensor<T> s,
    DataCopyExtParams c, DataCopyPadExtParams<T> pad={}) {
  assert(c.count==1); std::memcpy(d.p,s.p,c.bytes);
}
template<class T> void DataCopy(GlobalTensor<T> d,GlobalTensor<T> s,int n) {
  std::memcpy(d.p,s.p,n*sizeof(T));
}
""" + body + r"""
template<class Slot> void check(int q, int splits, bool flip) {
  int32_t starts[]={0,q,2*q}, lengths[]={32768+q,795+q};
  int n=2*q+1;
  std::vector<Slot> slots(n,10); slots.back()=-1;
  std::vector<uint8_t> mask(n);
  for(int i=0;i<2*q;i++) mask[i]=(i<q)!=flip;
  std::vector<int64_t> tasks(n*3*splits*16,-99), positions(n,-99);
  AttentionTasks<Slot> op;
  op.Run(starts,lengths,slots.data(),mask.data(),tasks.data(),positions.data(),
         2,n,6,1,64,256,splits,nullptr,0,false);
  for(int i=0;i<n;i++) {
    int64_t last=0;
    for(int part=0;part<3*splits;part++) {
      auto row=tasks.data()+(i*3*splits+part)*16;
      assert(row[0]==i && row[6]==part && row[10]==0);
      if(i==2*q) {assert(row[1]==-1 && positions[i]==-1);continue;}
      assert(positions[i]==lengths[i/q]-q+i%q);
      if(i%q) {assert(row[1]==0);continue;}
      assert(row[1]==q && row[5]==i/q && row[8]==lengths[i/q]-q);
      if(mask[i]) {
        assert(row[7]==3 && row[3]==last && row[4]>=last);
        last=row[4];
        if(part+1==3*splits) assert(last==lengths[i/q]);
      } else {
        assert(row[7]==part/splits);
        if(part==0) assert(row[3]==64);
        if(part+1==3*splits) assert(row[4]==lengths[i/q]);
      }
    }
  }
}
int main() {
  for(int q:{1,4}) for(int splits:{1,2,8,32}) for(bool flip:{false,true}) {
    check<int32_t>(q,splits,flip); check<int64_t>(q,splits,flip);
  }
}
""")
    binary = tmp_path / "tasks"
    subprocess.run([compiler, "-std=c++17", "-I", str(ROOT / "include"), str(src), "-o", str(binary)], check=True)
    subprocess.run([str(binary)], check=True)
