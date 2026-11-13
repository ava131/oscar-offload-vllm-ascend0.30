"""Archive #153/#175: configuration must select the shipped ABI at every seam.

Host routing/schema checks are not NPU correctness or performance acceptance.
All 64 independent feature combinations exercise the actual attention forward.
"""
from itertools import product
import json
from pathlib import Path
from types import SimpleNamespace as NS
import re

import pytest

from oscar_ascend.ops.cv_dispatch import (
    CLUSTER_PERF_FLAGS, OFFICIAL_FUSION_FLAGS, CLUSTER_PERF_CV_OPS,
    CLUSTER_FINITE_CV_OPS, CLUSTER_CV_OPS, cluster_optimization_mask,
)
from oscar_ascend.runtime import AscendRuntimeProvider
from oscar_ascend.integration.runtime_api import OscarReadinessError
from tools.serving_variants import variant_config, runtime_feature_summary
from tools.probe_official_attention import operators_for_config

FLAGS = (*CLUSTER_PERF_FLAGS, *OFFICIAL_FUSION_FLAGS)
COMBINATIONS = [dict(zip(FLAGS, bits)) for bits in product((False, True), repeat=6)]
ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize('bundle', COMBINATIONS)
def test_all64_actual_forward_and_shared_startup_selection(bundle):
    from test_runtime import test_forward_dispatches_native_draft_strides_and_int32_slots_in_order as forward
    config = variant_config({**variant_config({}, 'candidate'), 'experimental_c4_resident_kv':False, 'experimental_cluster_lazy_acc_init':False, **bundle}, None)
    mask = sum(bit for flag,bit in CLUSTER_PERF_FLAGS.items() if bundle[flag])
    assert cluster_optimization_mask(config) == mask
    name = ('attention_cv_official_perf_cluster4_out' if mask
            else 'attention_cv_official_finite_cluster4_out')
    assert operators_for_config(config)['c4'] == name
    summary = runtime_feature_summary(config,None)
    assert summary['cluster_optimization_mask'] == mask
    assert summary['cluster_operators'][0] == name
    assert summary['merge_operator'] == ('merge_lse_bf16_out' if bundle[FLAGS[-2]] else 'merge_lse_out')
    assert summary['bf16_inverse_input_copy_elision'] == bundle[FLAGS[-1]]
    forward(256,1,1,256,16,False,True,True,True,
            _bf16_expected=name,_aligned=True,_official=True,_bundle=bundle)


@pytest.mark.parametrize('mask', range(16))
def test_c16_actual_forward_receives_mask_after_cores(mask):
    from test_runtime import test_forward_dispatches_native_draft_strides_and_int32_slots_in_order as forward
    bundle = {flag:bool(mask & bit) for flag,bit in CLUSTER_PERF_FLAGS.items()}
    bundle.update(dict.fromkeys(OFFICIAL_FUSION_FLAGS,True))
    name = ('attention_cv_official_perf_cluster16_out' if mask
            else 'attention_cv_official_finite_cluster16_out')
    forward(8192,1,1,8192,16,False,True,True,True,
            _bf16_expected=name,_aligned=True,_official=True,_bundle=bundle)


@pytest.mark.parametrize('later', [False,True])
def test_full_bundle_preserves_q4_and_q1_abi(later):
    from test_runtime import test_forward_dispatches_native_draft_strides_and_int32_slots_in_order as forward
    name = 'attention_cv_official_decode_q1_out' if later else 'attention_cv_official_decode_out'
    forward(8,1,1,8,16,later,True,True,True,_bf16_expected=name,_aligned=True,
            _official=True,_bundle=dict.fromkeys(FLAGS,True))


def test_candidate_enables_and_native_baseline_clear_entire_bundle():
    candidate = variant_config({'enable_prefix_caching':True}, 'candidate')
    assert all(candidate[flag] for flag in FLAGS)
    assert candidate['enable_prefix_caching'] is True
    for variant in ('native','baseline'):
        selected = variant_config(candidate,variant)
        assert all(selected[flag] is False for flag in FLAGS)
        assert selected['enable_prefix_caching'] is True
    assert CLUSTER_PERF_CV_OPS <= CLUSTER_CV_OPS


@pytest.mark.parametrize('flag', FLAGS)
@pytest.mark.parametrize('value', [1,'true',None])
def test_invalid_boolean_fails_in_both_launch_and_runtime(flag,value):
    config = {**variant_config({},'candidate'),flag:value}
    with pytest.raises(ValueError,match='explicit boolean'):
        variant_config(config,None)
    with pytest.raises(OscarReadinessError,match='explicit boolean'):
        AscendRuntimeProvider(config)


@pytest.mark.parametrize('flag', FLAGS)
def test_independent_flags_require_their_numerical_base(flag):
    config = {flag:True}
    pattern = 'cluster finite fastpath' if flag in CLUSTER_PERF_FLAGS else 'official BF16 math'
    with pytest.raises(ValueError,match=pattern):variant_config(config,None)
    with pytest.raises(OscarReadinessError,match=pattern):AscendRuntimeProvider(config)


@pytest.mark.parametrize('missing', sorted(CLUSTER_PERF_CV_OPS | {'merge_lse_bf16_out'}))
def test_missing_bundle_capability_fails_before_device_initialization(monkeypatch,missing):
    import torch
    from oscar_ascend.ops import loader
    config = variant_config({'devices':[0,1,2,3]},'candidate')
    provider = AscendRuntimeProvider(config)
    monkeypatch.setenv('ASCEND_RT_VISIBLE_DEVICES','0,1,2,3')
    monkeypatch.setattr(loader,'require_production_ops',lambda:None)
    def require(names):
        if missing in names:raise loader.OperatorUnavailable(missing)
    monkeypatch.setattr(loader,'require_capabilities',require)
    monkeypatch.setattr(torch,'npu',NS(is_available=lambda:pytest.fail('capability must fail first')),raising=False)
    with pytest.raises(loader.OperatorUnavailable,match=missing):provider.assert_ready()


def test_new_cluster_schema_only_appends_mask_and_keeps_aliases():
    old = (ROOT/'csrc/official_finite_attention_bindings.cpp').read_text()
    new = (ROOT/'csrc/official_perf_attention_bindings.cpp').read_text()
    def schemas(source):
        result = {}
        for match in re.finditer(r'm\.def\(\s*((?:"(?:[^"\\]|\\.)*"\s*)+)\)',source):
            schema = ''.join(json.loads(literal) for literal in re.findall(r'"(?:[^"\\]|\\.)*"',match.group(1)))
            name, body = schema.split('(',1)
            result[name] = '(' + body
        return result
    controls, candidates = schemas(old), schemas(new)
    for size in (4,16):
        name = f'attention_cv_official_perf_cluster{size}_out'
        schema = candidates[name]
        assert schema.endswith(', int optimization_mask) -> ()')
        assert schema.replace(', int optimization_mask','') == controls[f'attention_cv_official_finite_cluster{size}_out']
