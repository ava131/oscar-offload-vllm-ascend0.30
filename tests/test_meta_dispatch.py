# Archive #27/#34/#50/#108: real torch dispatcher/FakeTensor schemas, not claimed NPU graph execution.
import json
from pathlib import Path
import re
import torch
from oscar_ascend.ops.meta import register_meta
from oscar_ascend.ops.contracts import SOURCE_CAPABILITIES


def test_cpp_schemas_accept_out_only_abstract_dispatch():
    root=Path(__file__).resolve().parents[1]
    library=torch.library.Library("oscar_meta_contract","DEF")
    names=[]
    for path in (root/"csrc").glob("*bindings.cpp"):
        text=path.read_text()
        for match in re.finditer(r'm\.def\(\s*((?:"(?:[^"\\]|\\.)*"\s*)+)\)',text):
            schema="".join(json.loads(literal) for literal in re.findall(r'"(?:[^"\\]|\\.)*"',match.group(1)))
            library.define(schema);names.append(schema.split("(",1)[0])
    assert set(names)==set(SOURCE_CAPABILITIES)
    register_meta("oscar_meta_contract")
    q=torch.empty((4,6,256),device="meta",dtype=torch.bfloat16)
    rot=torch.empty((256,256),device="meta")
    out=torch.empty((4,6,256),device="meta")
    status=torch.empty((4,6),device="meta",dtype=torch.int32)
    assert torch.ops.oscar_meta_contract.rotate_out(q,rot,out,status,False) is None
    assert torch.ops.oscar_meta_contract.status_guard(status,status,status,status) is None
    partial=torch.empty((24,3,256),device="meta")
    partial_lse=torch.empty((24,3),device="meta")
    merged=torch.empty((24,256),device="meta",dtype=torch.bfloat16)
    lse=torch.empty((24,),device="meta")
    merge_status=torch.empty((24,),device="meta",dtype=torch.int32)
    assert torch.ops.oscar_meta_contract.merge_lse_bf16_out(partial,partial_lse,merged,lse,merge_status) is None
    writer = torch.ops.oscar_meta_contract.store_aligned_int2_runs_out
    kv = torch.empty((8, 1, 256), device="meta", dtype=torch.bfloat16)
    indices = torch.empty(8, device="meta", dtype=torch.int64)
    packed = torch.empty(128*144, device="meta", dtype=torch.uint8)
    counts = torch.empty((32, 4), device="meta", dtype=torch.int64)
    for flags in (1, 2, 3):
        for observed in (None, counts):
            assert writer(kv, kv, kv, kv, indices, indices, packed, kv, kv, indices,
                          status, 128, 1, 0, 128*144, 2, 4, .96, .92, flags, observed) is None
    # All tensors remain caller-owned. The new scalar must survive graph
    # abstract dispatch for every bit combination, without a fake computation.
    tensor_args=[q,q,q,q,rot,out,status,q,q,status,status,out,lse,status,status,status]
    for size in (4,16):
        op=getattr(torch.ops.oscar_meta_contract,f"attention_cv_official_perf_cluster{size}_out")
        for mask in range(16):
            assert op(*tensor_args,128,1,0,1,64,256,3,1,.125,0,1,mask) is None
