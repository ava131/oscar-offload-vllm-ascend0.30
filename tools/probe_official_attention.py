"""Archive #111/#126/#145/#148/#157/#164: v4 rotated-source attention device gate.

D.4: bounded new-token writer and KV256 fused reader; no whole-history device
restore. All goldens come from independent predeclared v4 math. This command
requires a real NPU, never substitutes host execution, and never times kernels.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
from oscar_ascend.attention_options import writer_flags, writer_selection
from .phase import atomic_json
from .probe_native_current_fia import qwen27b_geometry
from .probe_bf16_attention import WORKSPACE, CLUSTER, allocate as _allocate, require_real_npu

ROOT = Path(__file__).resolve().parents[1]
CONTRACT = 'oscar_bf16_attention_v4'
CACHE_FORMAT = 'striped_rotated_fp32_v3'
OPERATORS = {'q4': 'attention_cv_official_decode_out', 'q1': 'attention_cv_official_decode_q1_out',
             'c4': 'attention_cv_official_cluster4_out', 'c16': 'attention_cv_official_cluster16_out'}


def operators_for_config(config=None):
    # The same reversible C4/C16 selection is used in serving and this gate.
    from oscar_ascend.ops.cv_dispatch import official_cv_operator
    return {family: official_cv_operator(op, config or {}) for family, op in OPERATORS.items()}
WRITER = 'store_aligned_int2_out'
QUERY_COPY = 'copy_validate_bf16_query_out'
PREPARE = 'prepare_official_attention_tasks_out'
SOURCE_PATHS = (
 'csrc/include/oscar_aligned_store_runs_launch.h',
 'csrc/kernels/store_aligned_int2_runs.cpp', 'csrc/kernels/aligned_writer_quantizer.h',
 'oscar_ascend/attention_options.py', 'tools/probe_strided_projection.py',
 'csrc/kernels/attention_cv_official_pipeline_cluster4.cpp',
 'csrc/kernels/attention_cv_official_pipeline_cluster16.cpp',
 'csrc/kernels/attention_cv_official_resident_cluster4.cpp',
 'csrc/include/oscar_official_pipeline_cluster_launch.h', 'csrc/official_pipeline_attention_bindings.cpp',
 'csrc/kernels/attention_cv_official_perf_cluster4.cpp',
 'csrc/kernels/attention_cv_official_perf_cluster16.cpp',
 'csrc/include/oscar_official_perf_cluster_launch.h', 'csrc/official_perf_attention_bindings.cpp',
 'tools/generate_cluster_perf_attention.py', 'csrc/kernels/merge_lse_bf16.cpp',
 'csrc/include/oscar_merge_bf16_launch.h', 'csrc/merge_bf16_bindings.cpp',
 'tools/probe_merge_bf16.py',
 'csrc/kernels/attention_cv_official_finite_cluster4.cpp',
 'csrc/kernels/attention_cv_official_finite_cluster16.cpp',
 'csrc/include/oscar_official_finite_cluster_launch.h', 'csrc/official_finite_attention_bindings.cpp',
 'tools/generate_cluster_finite_attention.py', 'csrc/kernels/attention_official_finite.h',
 'csrc/kernels/attention_c16_softmax_helpers.h', 'csrc/kernels/attention_c16_cast.h',
 'csrc/kernels/attention_cv_official_decode.cpp', 'csrc/kernels/attention_cv_official_cluster4.cpp',
 'csrc/kernels/attention_cv_official_cluster16.cpp', 'csrc/kernels/attention_aligned_unpack.h',
 'csrc/kernels/store_aligned_int2.cpp', 'csrc/include/oscar_official_decode_launch.h',
 'csrc/include/oscar_official_cluster_launch.h', 'csrc/include/oscar_aligned_store_launch.h',
 'csrc/kernels/attention_bf16_cast.h', 'csrc/kernels/attention_official_tasks.cpp', 'csrc/kernels/merge_lse.cpp',
 'csrc/include/oscar_official_tasks_launch.h', 'tools/generate_official_attention.py',
 'csrc/striped_attention_bindings.cpp', 'csrc/torch_bindings.cpp',
 'csrc/official_attention_bindings.cpp', 'csrc/aligned_store_bindings.cpp',
 'csrc/current_only_bindings.cpp', 'csrc/include/oscar_current_only_launch.h',
 'csrc/kernels/current_only.cpp', 'csrc/experiments/current_only/current_only.cpp',
 'csrc/kernels/status_guard.cpp', 'oscar_ascend/integration/guard_diag.py',
 'tools/official_reference.py', 'tools/official_runtime_oracle.py', 'tools/official_fixture.py',
 'tools/bf16_reference.py', 'oscar_ascend/ops/reference.py',
 'tools/probe_history_reuse.py', 'tools/probe_bf16_attention.py',
 'tools/probe_mdl_decode.py', 'tools/probe_striped_cache.py',
 'configs/acceptance_official_bf16.json', 'configs/acceptance_fp32_dequant_bf16.json', 'oscar_ascend/runtime.py',
 'oscar_ascend/integration/impl.py', 'oscar_ascend/integration/aligned_math.py',
 'oscar_ascend/integration/official_math.py',
 'oscar_ascend/integration/cache_storage_ops.py', 'oscar_ascend/layout.py', 'oscar_ascend/integration/specs.py',
 'oscar_ascend/ops/cv_dispatch.py', 'oscar_ascend/ops/contracts.py',
 'tools/serving_variants.py', 'tools/probe_official_attention.py', 'tools/probe_current_only.py',
 'tools/probe_first_mtp_current.py', 'tools/probe_mixed_decode_split.py', 'tools/probe_prefix_cache.py',
 'tools/observe_serve.py')


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source_binding(root=ROOT):
    return {name: digest(root / name) for name in SOURCE_PATHS}


def case_plan():
    from dataclasses import replace
    from .probe_bf16_attention import case_plan as legacy_plan
    rows = []
    for case in legacy_plan():
        for mode in (0, 1):
            shape = replace(case['shape'], name=case['shape'].name.replace('bf16_', 'official_') + f'_mode{mode}')
            rows.append({**case, 'shape': shape, 'dequant_mode': mode})
    return tuple(rows)


def allocate(torch, fixture, device, cores, family):
    buffers = _allocate(torch, fixture, device, cores, family)
    buffers['pre_inverse'] = torch.empty_like(buffers['bf16'])
    buffers['inverse_result'] = torch.empty_like(buffers['bf16'])
    buffers['final_lse'] = torch.empty_like(buffers['output_lse'])
    buffers['final_status'] = torch.empty_like(buffers['merge_status'])
    return buffers


def check_task_coverage(fixture, tasks):
    """Check task coverage against the declared map, not a candidate output."""
    spec = fixture['spec']; intervals = {}
    starts = fixture['cpu']['starts'].tolist()
    for row in tasks.tolist():
        qb, count, head, begin, end, request, segment, kind, context, request_begin, error = row[:11]
        if count <= 0:
            continue
        if error or not 0 <= request < len(spec.qlens) or not 0 <= head < spec.kv_heads or kind not in (0,1,2):
            raise RuntimeError('official prepare emitted an invalid live task')
        if (context != spec.contexts[request] or request_begin != starts[request]
                or segment // spec.splits != kind or begin > end):
            raise RuntimeError('official prepare owner/context differs')
        for token in range(qb, qb + count):
            if not starts[request] <= token < starts[request + 1]:
                raise RuntimeError('official prepare task crosses request/padding boundary')
            cut = fixture['cached_quant_ends'][request]
            if kind == 0:
                # The reader deliberately receives wide [sink,C) history
                # tasks for clustering, then applies the fixed tier mask.
                interval = (max(begin,min(64,context)),min(end,cut))
            elif kind == 1:
                if begin < 0 or end > min(64,context)+context-cut:
                    raise RuntimeError('official prepare exact-window range exceeds fixed cached map')
                interval = (begin,end)
            else:
                interval = (begin,min(end,context+token-request_begin+1))
            if interval[0] < interval[1]:
                intervals.setdefault((request, head, token, kind), []).append(interval)
    for request, (context, length, cut) in enumerate(zip(spec.contexts, spec.qlens, fixture['cached_quant_ends'])):
        expected = ((min(64,context), cut), (0,min(64,context)+context-cut))
        for head in range(spec.kv_heads):
            for local in range(length):
                token = starts[request] + local
                for kind, (low, high) in enumerate((*expected,(context,context+local+1))):
                    cursor = low
                    for begin,end in sorted(intervals.get((request,head,token,kind), [])):
                        if begin != cursor or end > high:
                            raise RuntimeError('official prepare task gap/overlap or cached-map mismatch')
                        cursor = end
                    if cursor != high:
                        raise RuntimeError('official prepare omitted a source interval')


def prepare(torch, ops, tensors, fixture, buffers):
    from . import probe_history_reuse as reuse
    spec = fixture['spec']
    args = (tensors['starts'], tensors['lens'], tensors['slots'], buffers['tasks'],
            buffers['positions'], spec.heads, spec.kv_heads, reuse.SINK, spec.recent_tokens, spec.splits)
    if spec.slot_context:
        getattr(ops, PREPARE)(*args, tensors['table'], True)
    else:
        getattr(ops, PREPARE)(*args)
    torch.npu.synchronize()
    expected = torch.cat([torch.arange(context,context+length) for context,length in zip(spec.contexts,spec.qlens)])
    if fixture['tokens'] > fixture['actual_tokens']:
        expected = torch.cat((expected,torch.full((fixture['tokens']-fixture['actual_tokens'],),-1,dtype=torch.int64)))
    positions = buffers['positions'].cpu()
    torch.testing.assert_close(positions,expected,atol=0,rtol=0)
    tasks = buffers['tasks'].cpu()
    reuse._check_padding_tasks(torch,fixture,tasks,positions)
    check_task_coverage(fixture,tasks)
    return {'prepare_operator':PREPARE,'fixed_cached_map':'exact',
            'task_sha256':reuse._fingerprint({'tasks':tasks})}


def poison(torch, buffers):
    from . import probe_mdl_decode as mdl
    mdl.poison(torch,buffers)
    buffers['pre_inverse'].fill_(float('nan'))
    buffers['inverse_result'].fill_(float('nan'))
    buffers['final_lse'].fill_(float('nan'))
    buffers['final_status'].fill_(-99)


def launch(ops, family, tensors, fixture, buffers, cores, *, dequant_mode, merge=True, operator=None,
           optimization_mask=0, merge_bf16_output=False, lazy_acc_init=False):
    from . import probe_history_reuse as reuse
    if dequant_mode not in (0, 1):
        raise ValueError('explicit prefill0/decode1 dequant_mode required')
    spec = fixture['spec']
    args = [tensors[k] for k in ('q', 'qr', 'ck', 'cv', 'rv', 'raw', 'table', 'wk', 'wv', 'tags')]
    args += [buffers[k] for k in ('tasks', 'partial', 'lse', 'status', 'workspace')]
    if CLUSTER[family] > 1:
        args.append(buffers['cluster_stats'])
    args += [reuse.BLOCK_TOKENS, fixture['blocks'], reuse.PREFIX, fixture['stride'],
             reuse.SINK, spec.recent_tokens, reuse.SPECULATIVE, spec.splits,
             fixture['scale'], dequant_mode, cores]
    from oscar_ascend.ops.cv_dispatch import CLUSTER_PERF_CV_OPS, CLUSTER_PIPELINE_CV_OPS
    selected = operator or OPERATORS[family]
    if selected in CLUSTER_PERF_CV_OPS | CLUSTER_PIPELINE_CV_OPS:
        args.append(optimization_mask)
    if selected in CLUSTER_PIPELINE_CV_OPS:
        args.append(lazy_acc_init)
    getattr(ops, selected)(*args)
    if merge:
        n, h, d, s = fixture['tokens'], spec.heads, spec.dim, 3 * spec.splits
        if merge_bf16_output:
            ops.merge_lse_bf16_out(buffers['partial'].view(n*h, s, d), buffers['lse'].view(n*h, s),
                                  buffers['pre_inverse'], buffers['output_lse'], buffers['merge_status'])
        else:
            ops.merge_lse_out(buffers['partial'].view(n*h, s, d), buffers['lse'].view(n*h, s),
                              buffers['output'], buffers['output_lse'], buffers['merge_status'])
            buffers['pre_inverse'].copy_(buffers['output'])
        import torch
        torch.matmul(buffers['pre_inverse'], tensors['rv'].T, out=buffers['inverse_result'])
        ops.copy_validate_current_out(buffers['inverse_result'].view(n,h,d),
            buffers['output_lse'].view(n,h,1),buffers['bf16'].view(n,h,d),
            buffers['final_lse'].view(n,h),buffers['final_status'].view(n,h))
        # Same priority as production: preserve source/merge error attribution
        # before checking the newly materialized final inverse/copy status.
        empty = buffers['merge_status'][:0]
        ops.status_guard(buffers['status'],empty,buffers['merge_status'],empty)
        ops.status_guard(buffers['final_status'],empty,empty,empty)


def expected_fault_status(torch, fixture, tasks, family):
    """Declared task/lane error domain; no candidate status is used as golden."""
    spec = fixture['spec']; rows = torch.zeros((tasks.shape[0], 2), dtype=torch.int32)
    # C4/C16 H32 unpack batches preserve the original alternating H16 lane
    # ownership (lane0:0..15,32..47; lane1:16..31,48..63).
    lane_rows, half_kv = (16, 64) if family in ('q4', 'q1') else (64, 16)
    group = spec.heads // spec.kv_heads
    for index, task in enumerate(tasks.tolist()):
        qb, count, head, begin, end, request, segment, kind = task[:8]
        if count <= 0 or kind != 0:
            continue
        if spec.corrupt_metadata and request == 0 and head == spec.kv_heads - 1 and begin <= spec.corrupt_position < end:
            # KV publication alternates two AIV lanes within each 2*HalfKv.
            lane = ((spec.corrupt_position - begin) % (2 * half_kv)) // half_kv
            rows[index, lane] = 3
        if spec.corrupt_qr and head == 0 and qb <= spec.corrupt_qr_token < qb + count:
            rows[index, ((spec.corrupt_qr_token - qb) * group) // lane_rows] = 2
    if not bool(rows.ne(0).any()):
        raise RuntimeError('fault fixture failed to address a real source0 task')
    return rows


def check_outputs(torch, fixture, buffers, golden, tasks, family, *, merge_bf16_output=False):
    from .official_reference import error_metrics
    if not torch.equal(buffers['tasks'].cpu(), tasks):
        raise RuntimeError('official reader modified prepared tasks')
    spec = fixture['spec']; invalid = spec.corrupt_metadata or spec.corrupt_qr
    if invalid:
        want = expected_fault_status(torch, fixture, tasks, family)
        if not torch.equal(buffers['status'].cpu(), want):
            raise RuntimeError('official exact task/lane status differs from declared error domain')
        mask = torch.zeros_like(buffers['lse'], device='cpu', dtype=torch.bool)
        lane_rows = 16 if family in ('q4', 'q1') else 64
        group = spec.heads // spec.kv_heads
        for index, row in enumerate(tasks.tolist()):
            qb, count, head, _, _, _, segment = row[:7]
            if count <= 0:
                continue
            for lane in (0, 1):
                if want[index, lane]:
                    for r in range(lane * lane_rows, min((lane + 1) * lane_rows, count * group)):
                        mask[qb + r // group, head * group + r % group, segment] = True
        if not torch.equal(torch.isnan(buffers['lse'].cpu()), mask):
            raise RuntimeError('official error LSE classification changed')
        if not torch.equal(torch.isnan(buffers['partial'].cpu()), mask[..., None].expand_as(buffers['partial'])):
            raise RuntimeError('official error output classification changed')
        return {'status': 'passed', 'precision': 'exact_declared_task_lane_status_and_NaN'}
    for name in ('status', 'merge_status', 'final_status'):
        if bool(buffers[name].ne(0).any()):
            raise RuntimeError('official valid case has nonzero ' + name)
    details = {}
    for name, field in (('partial','partial'), ('lse','lse'), ('output','merged_rotated'),
                        ('output_lse','output_lse'), ('pre_inverse','pre_inverse_bf16'),
                        ('inverse_result','output'), ('final_lse','output_lse'), ('bf16','output')):
        if merge_bf16_output and name == 'output':
            continue  # BF16 ABI: the independent golden is pre_inverse_bf16.
        actual = buffers[name].cpu(); want = golden[field].reshape_as(actual)
        details[name] = error_metrics(actual, want)
        if not details[name]['passed']:
            raise RuntimeError('independent official v4 oracle mismatch ' + name + ': ' + str(details[name]))
    if not merge_bf16_output and not torch.equal(buffers['pre_inverse'], buffers['output'].to(torch.bfloat16)):
        raise RuntimeError('pre-inverse BF16 operand differs from actual FP32 merge cast')
    dead = fixture['cpu']['slots'] < 0
    if bool(dead.any()) and (bool(buffers['partial'].cpu()[dead].view(torch.int32).ne(0).any()) or
                             not bool(torch.isneginf(buffers['lse'].cpu()[dead]).all())):
        raise RuntimeError('official padded output/LSE not exactly initialized')
    if bool(dead.any()):
        for name in ('output','pre_inverse','inverse_result','bf16'):
            if merge_bf16_output and name == 'output':
                continue
            padded = buffers[name].cpu().reshape(fixture['tokens'],spec.heads,spec.dim)[dead]
            bits = torch.int32 if padded.dtype == torch.float32 else torch.int16
            if bool(padded.view(bits).ne(0).any()):
                raise RuntimeError('official padded merge/inverse output is not exact positive zero: '+name)
        if not bool(torch.isneginf(buffers['output_lse'].cpu().view(fixture['tokens'],spec.heads)[dead]).all()):
            raise RuntimeError('official padded merged LSE is not exact negative infinity')
        if not bool(torch.isneginf(buffers['final_lse'].cpu().view(fixture['tokens'],spec.heads)[dead]).all()):
            raise RuntimeError('official padded final-copy LSE is not exact negative infinity')
    return {'status': 'passed', 'precision': 'independent_v4_all_outputs', 'detail': details}


def run_case(torch, ops, case, device, cores):
    from dataclasses import replace
    from . import probe_history_reuse as reuse
    from . import probe_mdl_decode as mdl
    from .official_fixture import make_fixture
    from .official_reference import fixture_tasks_reference
    from .probe_striped_cache import _store_bits_equal
    family, mode = case['family'], case['dequant_mode']
    operator = case.get('operator', OPERATORS[family])
    merge_bf16 = case.get('merge_bf16_output', False)
    fixture = make_fixture(torch, case['shape'])
    tensors = {name: value.to(device) for name, value in fixture['cpu'].items()}
    buffers = allocate(torch, fixture, device, cores, family)
    prepare(torch, ops, tensors, fixture, buffers)
    tasks = buffers['tasks'].cpu(); invalid = case['shape'].corrupt_metadata or case['shape'].corrupt_qr
    golden = None if invalid else fixture_tasks_reference(fixture, tasks, mode)
    before = {name: value.clone() for name, value in tensors.items()}
    def execute():
        launch(ops, family, tensors, fixture, buffers, cores, dequant_mode=mode, merge=not invalid,
               operator=operator, optimization_mask=case.get('optimization_mask', 0), merge_bf16_output=merge_bf16,
               lazy_acc_init=case.get('lazy_acc_init', False))
    poison(torch, buffers); execute(); torch.npu.synchronize()
    check = check_outputs(torch, fixture, buffers, golden, tasks, family, merge_bf16_output=merge_bf16)
    if not all(_store_bits_equal(torch, before[name], value) for name, value in tensors.items()):
        raise RuntimeError('official reader mutated an input')
    if not invalid and CLUSTER[family] > 1:
        count = int(buffers['cluster_stats'][:, 0].sum().cpu())
        if bool(count) != bool(case['shape'].expect_clusters):
            raise RuntimeError('declared mature/generic official schedule was not exercised')
    graph_report = None
    if case['graph']:
        addresses = {name: value.data_ptr() for name, value in tensors.items()}
        addresses.update({'buffer_' + name: value.data_ptr() for name, value in buffers.items() if value is not None})
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, capture_error_mode='thread_local', auto_dispatch_capture=True):
            execute()
        states = []
        for state in ('original', 'changed_query', 'changed_context'):
            if state == 'changed_query':
                fixture['cpu']['q'][0].neg_(); fixture['cpu']['qr'][0].neg_()
                tensors['q'].copy_(fixture['cpu']['q']); tensors['qr'].copy_(fixture['cpu']['qr'])
            elif state == 'changed_context':
                shape = replace(case['shape'], contexts=tuple(x + 32 for x in case['shape'].contexts))
                fixture = make_fixture(torch, shape)
                for name, value in fixture['cpu'].items():
                    if value.shape != tensors[name].shape:
                        raise RuntimeError('official graph allocation changed ' + name)
                    tensors[name].copy_(value)
                prepare(torch, ops, tensors, fixture, buffers); tasks = buffers['tasks'].cpu()
            golden = fixture_tasks_reference(fixture, tasks, mode)
            poison(torch, buffers); graph.replay(); torch.npu.synchronize()
            check_outputs(torch, fixture, buffers, golden, tasks, family, merge_bf16_output=merge_bf16)
            snapshot = mdl.snapshot(buffers)
            snapshot.update({name:buffers[name].clone()
                             for name in ('pre_inverse','inverse_result','final_lse','final_status')})
            poison(torch, buffers); execute(); torch.npu.synchronize()
            mdl.same_bits(torch, snapshot, buffers)
            states.append({'state': state, 'v4_oracle': 'passed', 'eager_replay_bitwise': 'passed'})
        current = {name: value.data_ptr() for name, value in tensors.items()}
        current.update({'buffer_' + name: value.data_ptr() for name, value in buffers.items() if value is not None})
        if current != addresses:
            raise RuntimeError('official graph input/workspace address changed')
        graph_report = {'capture': 'passed', 'replay': 'passed', 'same_addresses': True,
                        'final_copy_and_guard': 'passed', 'states': states}
    return {'case': case['shape'].name, 'family': family, 'operator': operator, 'prepare_operator': PREPARE,
            'optimization_mask': case.get('optimization_mask', 0), 'merge_bf16_output': merge_bf16,
            'lazy_acc_init':case.get('lazy_acc_init',False),
            'dequant_mode': mode, 'status': 'passed', 'all_tasks': tasks.shape[0],
            'check': check, 'graph': graph_report, 'timing': None}


def writer_rotation_gate(torch, ops, device, cores, config=None):
    """Exact input-driven codec/window checks plus BF16 rotation and Q guard."""
    from .official_reference import pack_kv, rotate_bf16
    from . import probe_history_reuse as reuse
    from .probe_striped_cache import _store_bits_equal
    n, h, d, block, blocks, prefix = 17, 2, 256, 512, 2, 64
    generator = torch.Generator().manual_seed(188144)
    original_k = torch.randn(n, h, d, generator=generator).bfloat16()
    original_v = torch.randn(n, h, d, generator=generator).bfloat16()
    rotation = reuse._hadamard(torch, d).bfloat16()
    kr, vr = rotate_bf16(original_k, rotation), rotate_bf16(original_v, rotation)
    # Cross the sink/recent boundary in the same writer launch.
    positions = torch.arange(60,60+n,dtype=torch.int64)
    slots = positions.clone(); slots[-1] = -1
    stride = block * h * 144
    initial_raw = torch.full((prefix + blocks * stride + 64,), 0xA5, dtype=torch.uint8)
    wk = torch.full((blocks, 64 + 259, h, d), float('nan'), dtype=torch.bfloat16)
    wv = wk.clone(); tags = torch.full((blocks, 323), -1, dtype=torch.int64)
    # v4 exact windows and INT2 write inputs share the same rotated frame.
    inputs = [x.to(device).clone() for x in (kr, vr, kr, vr, slots, positions)]
    raw, key, value, tag = [x.to(device).clone() for x in (initial_raw, wk, wv, tags)]
    status = torch.empty(n, h, dtype=torch.int32, device=device)
    flags = writer_flags(config or {})
    writer = writer_selection(config or {})
    counts = torch.zeros(32, 4, dtype=torch.int64, device=device) if flags else None
    extra = (flags, counts) if flags else ()
    def execute():
        getattr(ops, writer)(*inputs, raw, key, value, tag, status,
            block, blocks, prefix, stride, 64, 259, .96, .92, *extra)
    want = initial_raw.clone(); encoded = pack_kv(kr, vr, .96, .92)
    for token in range(n - 1):
        within = int(positions[token]); row = within if within < 64 else 64 + within % 259
        begin = prefix + within * h * 144
        want[begin:begin + h * 144] = encoded[token].reshape(-1)
        wk[0, row] = kr[token]; wv[0, row] = vr[token]; tags[0, row] = within
    execute(); torch.npu.synchronize()
    if not torch.equal(raw.cpu(), want) or bool(status.ne(0).any()):
        raise RuntimeError('official writer packed bytes/FP32 metadata/status differ from independent v4 oracle')
    for actual, expected in ((key.cpu(), wk), (value.cpu(), wv), (tag.cpu(), tags)):
        if not _store_bits_equal(torch, actual, expected):
            raise RuntimeError('official writer changed precise rotated-space windows or canaries')
    graph = torch.npu.NPUGraph()
    addresses = [x.data_ptr() for x in (*inputs, raw, key, value, tag, status)]
    with torch.npu.graph(graph, capture_error_mode='thread_local', auto_dispatch_capture=True):
        execute()
    for input_value in inputs[:4]: input_value.neg_()
    changed = pack_kv(-kr, -vr, .96, .92)
    for token in range(n - 1):
        within = int(positions[token]); row = within if within < 64 else 64 + within % 259
        begin = prefix + within * h * 144; want[begin:begin + h * 144] = changed[token].reshape(-1)
        wk[0, row] = -kr[token]; wv[0, row] = -vr[token]
    graph.replay(); torch.npu.synchronize()
    if not torch.equal(raw.cpu(), want) or bool(status.ne(0).any()):
        raise RuntimeError('official writer changed-input graph did not publish exact new bytes')
    for actual, expected in ((key.cpu(),wk),(value.cpu(),wv),(tag.cpu(),tags)):
        if not _store_bits_equal(torch,actual,expected):
            raise RuntimeError('official writer graph did not publish changed rotated windows')
    if addresses != [x.data_ptr() for x in (*inputs, raw, key, value, tag, status)]:
        raise RuntimeError('official writer graph changed addresses')
    protected = [x.clone() for x in (raw, key, value, tag)]
    if flags:
        # Same captured writer, different live slot values on each replay.
        for empty in (True, False):
            if empty:
                inputs[4].fill_(-1)
            else:
                inputs[4].copy_(slots)
            counts.zero_()
            graph.replay()
            torch.npu.synchronize()
            skipped, records, commands, visited = counts.cpu().sum(0).tolist()
            valid = 0 if empty else (n - 1) * h
            if ((visited, records, skipped) != (n*h, valid, (n*h-valid) if flags & 1 else 0)
                    or commands != (valid // 8 if flags & 2 else valid)
                    or bool(status.ne(0).any())
                    or not all(_store_bits_equal(torch,a,b) for a,b in zip((raw,key,value,tag), protected))):
                raise RuntimeError("writer graph replay changed cache canaries or counted stale slots")
    inputs[4][0] = block * blocks; inputs[5][1] = -1
    inputs[0][2, 0, 0] = float('nan'); inputs[0][-1].fill_(float('nan'))
    execute(); torch.npu.synchronize()
    writer_status = torch.zeros(n, h, dtype=torch.int32, device=device)
    writer_status[0] = 1; writer_status[1] = 4; writer_status[2, 0] = 2
    if not torch.equal(status, writer_status):
        raise RuntimeError('writer slot/position/nonfinite/padding exact status differs')
    if not all(_store_bits_equal(torch, a, b) for a, b in zip((raw, key, value, tag), protected)):
        raise RuntimeError('invalid writer row changed a cache payload/window')
    inputs[4].copy_(slots.to(device))
    # Rotation is the actual native torch BF16 matmul used by the external
    # provider. The Q copy must preserve its BF16 payload and strict statuses.
    rotated = torch.matmul(original_k.to(device), rotation.to(device))
    torch.testing.assert_close(rotated.float().cpu(), kr.float(), atol=.005, rtol=.005)
    qr = torch.empty(n, h, d, dtype=torch.bfloat16, device=device)
    qstatus = torch.empty(n, h, dtype=torch.int32, device=device)
    getattr(ops, QUERY_COPY)(rotated, inputs[4], qr, qstatus, cores)
    torch.npu.synchronize()
    expected_qr = rotated.clone(); expected_qr[-1].zero_()
    if not torch.equal(qr, expected_qr) or bool(qstatus.ne(0).any()):
        raise RuntimeError('BF16 rotated Q publication/status differs')
    rotated[0, 0, 0] = float('nan'); rotated[-1].fill_(float('nan'))
    getattr(ops, QUERY_COPY)(rotated, inputs[4], qr, qstatus, cores)
    torch.npu.synchronize(); want_status = torch.zeros_like(qstatus); want_status[0, 0] = 2
    if not torch.equal(qstatus, want_status) or bool(qr[-1].ne(0).any()):
        raise RuntimeError('Q nonfinite/padding error domain differs')
    return {'status': 'passed', 'writer': writer, 'writer_flags': flags, 'query_copy': QUERY_COPY,
            'codec_bytes': 'exact', 'rotated_windows': 'exact', 'canaries': 'exact',
            'query_status': 'exact', 'writer_status': 'exact', 'rotation': 'BF16_operands_FP32acc_BF16_output',
            'graph_capture': 'passed', 'graph_replay': 'passed', 'graph_same_addresses': True}


def runtime_precision(config):
    """Bind selected runtime arithmetic without rewriting the dual-mode v4 oracle."""
    from types import SimpleNamespace
    from oscar_ascend.integration.aligned_math import dequant_mode
    policy = config.get('oscar_dequant_policy', 'native_phase')
    modes = {stage: dequant_mode(SimpleNamespace(attn_state=SimpleNamespace(name=state),
             capture_origin=stage == 'capture'), config)
             for stage,state in (('prefill','ChunkedPrefill'),('decode','DecodeOnly'),
                                 ('mtp','SpecDecoding'),('capture','DecodeOnly'))}
    acceptance = 'configs/acceptance_fp32_dequant_bf16.json' if policy == 'fp32_metadata' else 'configs/acceptance_official_bf16.json'
    declared = json.loads((ROOT / acceptance).read_text())
    if policy == 'fp32_metadata' and declared.get('dequant_modes') != modes:
        raise RuntimeError('runtime dequant modes differ from the declared precision overlay')
    return {'policy':policy, 'contract':('oscar_bf16_runtime_fp32_dequant_v1' if policy == 'fp32_metadata' else CONTRACT),
            'dequant_modes':modes, 'acceptance_sha256':digest(ROOT / acceptance)}


def grouped_rotation_gate(torch, ops, device, cores, tp):
    """Check each local head's production rotations against exact signed shifts."""
    from types import SimpleNamespace
    from oscar_ascend.integration.official_math import rotate_inputs, finalize_rounded_output

    tokens = 4
    heads, kv_heads, dim = qwen27b_geometry(tp)
    groups = range(kv_heads)
    generator = torch.Generator(device='cpu').manual_seed(179)
    cpu = [torch.randint(-32, 32, (tokens, h, dim), generator=generator).bfloat16()
           for h in (heads, kv_heads, kv_heads, heads)]
    q, k, v, rounded = [x.to(device).clone() for x in cpu]
    slots = torch.arange(tokens, dtype=torch.int64, device=device)
    lse = torch.ones((tokens, heads), dtype=torch.float32, device=device)
    output = torch.empty_like(q)
    workspace = SimpleNamespace(
        geometry=SimpleNamespace(kv_heads=kv_heads, cube_cores=cores),
        query_rot=torch.empty_like(q), query_rot_bf16=torch.empty_like(q),
        key_rot_bf16=torch.empty_like(k), value_rot_bf16=torch.empty_like(v),
        centered_key_bf16=torch.empty_like(k), final_lse=torch.empty_like(lse),
        final_status=torch.empty_like(lse, dtype=torch.int32),
        rotate_status=torch.empty_like(lse, dtype=torch.int32))
    eye = torch.eye(dim, dtype=torch.bfloat16)
    signs = [(-1) ** i for i in groups]
    shifts_k = [2 * i + 1 for i in groups]
    shifts_v = [3 * i + 2 for i in groups]
    means = [signs[i] * (i + 2) for i in groups]
    state = SimpleNamespace(
        workspace=workspace,
        rotation_k_bf16=torch.stack([signs[i] * eye.roll(shifts_k[i], 1) for i in groups]).to(device),
        rotation_v_bf16=torch.stack([-signs[i] * eye.roll(shifts_v[i], 1) for i in groups]).to(device),
        key_mean_bf16=torch.stack([eye.new_full((dim,), means[i]) for i in groups]).to(device))

    def execute():
        rotate_inputs(ops, state, q, k, v, slots)
        finalize_rounded_output(ops, state, rounded, lse, output)

    def check(sign):
        query, key, value, merged = [x * sign for x in cpu]
        q_groups = query.chunk(kv_heads, dim=1)
        v_groups = merged.chunk(kv_heads, dim=1)
        expected = (
            torch.cat([signs[i] * q_groups[i].roll(shifts_k[i], -1) for i in groups], dim=1),
            torch.stack([signs[i] * (key[:, i] - means[i]).roll(shifts_k[i], -1) for i in groups], dim=1),
            torch.stack([-signs[i] * value[:, i].roll(shifts_v[i], -1) for i in groups], dim=1),
            torch.cat([-signs[i] * v_groups[i].roll(-shifts_v[i], -1) for i in groups], dim=1))
        actual = (workspace.query_rot, workspace.key_rot_bf16, workspace.value_rot_bf16, output)
        for name, result, wanted in zip(('Q', 'K', 'V', 'inverse'), actual, expected):
            if not torch.equal(result.cpu(), wanted):
                raise RuntimeError(f'TP{tp} per-head rotation differs from signed-shift oracle: ' + name)
        if (not torch.equal(workspace.final_lse, lse) or bool(workspace.final_status.ne(0).any())
                or bool(workspace.rotate_status.ne(0).any())):
            raise RuntimeError(f'TP{tp} per-head rotation changed LSE or status')

    def addresses():
        buffers = (q, k, v, rounded, slots, lse, output, state.rotation_k_bf16,
                   state.rotation_v_bf16, state.key_mean_bf16)
        return [x.data_ptr() for x in (*buffers, *vars(workspace).values()) if torch.is_tensor(x)]

    before = addresses()
    execute()
    torch.npu.synchronize()
    check(1)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, capture_error_mode='thread_local', auto_dispatch_capture=True):
        execute()
    for tensor in (q, k, v, rounded):
        tensor.neg_()
    graph.replay()
    torch.npu.synchronize()
    check(-1)
    if addresses() != before:
        raise RuntimeError(f'TP{tp} grouped rotation graph changed addresses')
    return {'query_heads': heads, 'kv_heads': kv_heads, 'head_dim': dim, 'eager': 'passed',
            'changed_input_replay': 'passed', 'stable_addresses': True}


def validate_evidence(report, config=None):
    from oscar_ascend.ops.cv_dispatch import cluster_optimization_mask
    operators = operators_for_config(config)
    required = {'status': 'passed', 'contract': CONTRACT, 'cache_format': CACHE_FORMAT,
                'slot_bytes': 144, 'device_completion': 'passed', 'precision': 'passed',
                'error_domain': 'passed', 'graph_capture': 'passed', 'graph_replay': 'passed',
                'performance': 'not_run_user_requested'}
    bad = [k for k, v in required.items() if report.get(k) != v]
    tp = (config or {}).get('tensor_parallel_size', 4)
    heads, kv_heads, dim = qwen27b_geometry(tp)
    if kv_heads > 1 and report.get(f'tp{tp}_grouped_rotation') != {
            'query_heads':heads, 'kv_heads':kv_heads, 'head_dim':dim, 'eager':'passed',
            'changed_input_replay':'passed', 'stable_addresses':True}:
        bad.append(f'tp{tp}_grouped_rotation')
    if config is not None and report.get('runtime_precision') != runtime_precision(config):
        bad.append('runtime_precision')
    if config is not None and report.get('attention_bundle') != {
            'optimization_mask':cluster_optimization_mask(config),
            'merge_bf16_output':config.get('experimental_merge_bf16_output',False),
            'inverse_copy_elision':config.get('experimental_inverse_copy_elision',False),
            'c4_resident_kv':config.get('experimental_c4_resident_kv',False),
            'lazy_acc_init':config.get('experimental_cluster_lazy_acc_init',False)}:
        bad.append('attention_bundle')
    if config is not None and config.get('experimental_merge_bf16_output',False):
        parity = report.get('merge_bf16_parity',{})
        cases = parity.get('cases',[])
        if (parity.get('status') != 'passed' or len(cases) != 12 or
                {(row.get('dim'),row.get('splits')) for row in cases} !=
                {(dim,splits) for dim in (64,128,256) for splits in (1,3,6,128)} or
                any(row.get('native_copy_bit_parity') != 'passed' or row.get('graph_replay') != 'passed'
                    for row in cases)):
            bad.append('merge_bf16_parity')
    for field, path in (('acceptance_sha256', 'configs/acceptance_official_bf16.json'),
                        ('oracle_sha256', 'tools/official_reference.py'), ('probe_sha256', 'tools/probe_official_attention.py')):
        if report.get(field) != digest(ROOT / path):
            bad.append(field)
    if report.get('source_binding') != source_binding(): bad.append('source_binding')
    if report.get('operator_families') != operators: bad.append('operator_families')
    writer = report.get('writer_rotation', {})
    if writer_flags(config or {}) and writer.get('writer_flags') != writer_flags(config):
        bad.append('writer_rotation.writer_flags')
    if (config or {}).get('experimental_strided_projection'):
        projection = report.get('strided_projection') or {}
        if projection.get('status') != 'passed' or not all(projection.get(k) is True for k in (
                'eager_bitwise', 'changed_input_replay_bitwise', 'kv_bypass', 'stable_addresses')):
            bad.append('strided_projection')
    for key, value in {'status': 'passed', 'writer': writer_selection(config or {}), 'query_copy': QUERY_COPY,
                       'codec_bytes': 'exact', 'rotated_windows': 'exact', 'canaries': 'exact',
                       'query_status': 'exact', 'writer_status': 'exact', 'graph_capture': 'passed', 'graph_replay': 'passed',
                       'graph_same_addresses': True}.items():
        if writer.get(key) != value: bad.append('writer_rotation.' + key)
    rows, plan = report.get('cases', []), case_plan()
    if len(rows) != len(plan): return bad + ['complete_case_plan']
    for row, case in zip(rows, plan):
        if config is not None and (row.get('optimization_mask') != cluster_optimization_mask(config)
                or row.get('lazy_acc_init',False) != config.get('experimental_cluster_lazy_acc_init',False)
                or row.get('merge_bf16_output') != config.get('experimental_merge_bf16_output',False)):
            bad.append(case['shape'].name + '.attention_bundle')
        if any(row.get(k) != v for k, v in {'case': case['shape'].name, 'family': case['family'],
                'operator': operators[case['family']], 'prepare_operator':PREPARE,
                'dequant_mode': case['dequant_mode'], 'status': 'passed'}.items()):
            bad.append(case['shape'].name + '.identity')
        tasks = (case['shape'].padded_tokens or sum(case['shape'].qlens)) * case['shape'].kv_heads * 3 * case['shape'].splits
        if row.get('all_tasks') != tasks or row.get('check', {}).get('status') != 'passed': bad.append(case['shape'].name + '.outputs')
        if row.get('timing') is not None: bad.append(case['shape'].name + '.timing')
        if case['graph']:
            graph = row.get('graph') or {}
            if (graph.get('capture') != 'passed' or graph.get('replay') != 'passed' or graph.get('same_addresses') is not True or
                    graph.get('final_copy_and_guard') != 'passed' or
                    [x.get('state') for x in graph.get('states', [])] != ['original', 'changed_query', 'changed_context'] or
                    any(x.get('v4_oracle') != 'passed' or x.get('eager_replay_bitwise') != 'passed' for x in graph.get('states', []))):
                bad.append(case['shape'].name + '.graph')
    return bad


def run_npu(config_path=ROOT / 'configs/target.json'):
    import gc
    from . import probe_history_reuse as reuse
    from .official_reference import load_acceptance, ACCEPTANCE
    load_acceptance(); config_path = Path(config_path).resolve(); config = json.loads(config_path.read_text())
    from oscar_ascend.ops.cv_dispatch import cluster_optimization_mask, validate_attention_bundle
    validate_attention_bundle(config)
    mask = cluster_optimization_mask(config)
    merge_bf16 = config.get('experimental_merge_bf16_output', False)
    operators = operators_for_config(config)
    if (config.get('experimental_official_math') is not True or config.get('experimental_aligned_math') is not True
            or config.get('experimental_bf16_attention') is not True):
        raise RuntimeError('official gate requires experimental_official_math=True, experimental_aligned_math=True and experimental_bf16_attention=True')
    reuse._active_device(config)
    torch = require_real_npu(); torch.npu.set_device(0); torch.set_num_threads(min(4, torch.get_num_threads()))
    from .build_ops import normalize_soc
    if normalize_soc(torch.npu.get_device_name(0)) != config['soc_version']:
        raise RuntimeError('official target SoC differs from compiled contract')
    from oscar_ascend.ops.loader import validate_build_artifacts, require_capabilities
    manifest = validate_build_artifacts(ROOT / 'build/ascendc/build_manifest.json')
    require_capabilities(set(operators.values()) | {writer_selection(config), QUERY_COPY, PREPARE,
        'merge_lse_bf16_out' if merge_bf16 else 'merge_lse_out', 'copy_validate_current_out', 'status_guard'})
    bindings, config_hash = source_binding(), digest(config_path)
    merge_parity = None
    if merge_bf16:
        from .probe_merge_bf16 import probe as merge_probe
        merge_parity = merge_probe()
    cores = reuse._core_count(torch, config); device = torch.device('npu:0')
    writer = writer_rotation_gate(torch, torch.ops.oscar_ascend_ops, device, cores, config)
    tp = config.get('tensor_parallel_size', 4)
    grouped = (grouped_rotation_gate(torch, torch.ops.oscar_ascend_ops, device, cores, tp)
               if qwen27b_geometry(tp)[1] > 1 else None)
    projection = None
    if config.get('experimental_strided_projection'):
        from .probe_strided_projection import stride_rotation_gate
        projection = stride_rotation_gate(torch, device)
    rows = []
    for case in case_plan():
        case = {**case, 'operator': operators[case['family']], 'optimization_mask':mask,
                'merge_bf16_output':merge_bf16,
                'lazy_acc_init':config.get('experimental_cluster_lazy_acc_init',False)}
        row = run_case(torch, torch.ops.oscar_ascend_ops, case, device, cores); rows.append(row)
        print('OFFICIAL_PROBE ' + json.dumps({'case': row['case'], 'status': row['status']}), flush=True)
        gc.collect(); torch.npu.empty_cache()
    if bindings != source_binding() or digest(config_path) != config_hash:
        raise RuntimeError('official source/config changed during device gate')
    report = {'status': 'passed', 'contract': CONTRACT, 'cache_format': CACHE_FORMAT, 'slot_bytes': 144,
        'merge_bf16_parity':merge_parity,
        'attention_bundle':{'optimization_mask':mask, 'merge_bf16_output':merge_bf16,
                            'inverse_copy_elision':config.get('experimental_inverse_copy_elision',False),
                            'c4_resident_kv':config.get('experimental_c4_resident_kv',False),
                            'lazy_acc_init':config.get('experimental_cluster_lazy_acc_init',False)},
        'runtime_precision': runtime_precision(config), 'strided_projection': projection,
        'source_binding': bindings, 'effective_config_sha256': config_hash, 'operator_families': operators,
        'acceptance_sha256': digest(ACCEPTANCE), 'oracle_sha256': digest(ROOT / 'tools/official_reference.py'),
        'probe_sha256': digest(__file__), 'artifact_signature': manifest['signature'], 'artifact_sha256': manifest['sha256'],
        **({f'tp{tp}_grouped_rotation': grouped} if grouped is not None else {}),
        'writer_rotation': writer, 'cases': rows, 'device_completion': 'passed', 'precision': 'passed',
        'error_domain': 'passed', 'graph_capture': 'passed', 'graph_replay': 'passed',
        'performance': 'not_run_user_requested', 'model_quality': 'not_established'}
    bad = validate_evidence(report, config)
    if bad: report.update(status='failed', evidence_mismatches=bad)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__); sub = parser.add_subparsers(dest='command', required=True)
    npu = sub.add_parser('npu'); npu.add_argument('--config', type=Path, default=ROOT / 'configs/target.json')
    npu.add_argument('--output', type=Path, required=True); args = parser.parse_args(argv)
    try:
        report = run_npu(args.config)
    except Exception as error:
        import traceback
        traceback.print_exc()
        report = {'status': 'failed', 'error': str(error), 'NPU': 'not_passed', 'contract': CONTRACT,
                  'cache_format': CACHE_FORMAT, 'performance': 'not_run_user_requested'}
    atomic_json(args.output, report)
    return 0 if report['status'] == 'passed' else 2


if __name__ == '__main__':
    raise SystemExit(main())
