from itertools import product
from types import SimpleNamespace
import pytest
from oscar_ascend.ops.cv_dispatch import (official_cv_operator, CLUSTER_PIPELINE_FLAGS,
    CLUSTER_PIPELINE_CV_OPS, CLUSTER_CV_OPS, CLUSTER_PERF_FLAGS, OFFICIAL_FUSION_FLAGS)
from tools.serving_variants import variant_config, runtime_feature_summary


@pytest.mark.parametrize('resident,lazy', list(product((False,True),repeat=2)))
@pytest.mark.parametrize('size', [4,16])
def test_pipeline_all_ablations_actual_forward(resident,lazy,size):
    from test_runtime import test_forward_dispatches_native_draft_strides_and_int32_slots_in_order as forward
    bundle=dict.fromkeys((*CLUSTER_PERF_FLAGS,*OFFICIAL_FUSION_FLAGS),True)
    bundle.update(experimental_c4_resident_kv=resident,experimental_cluster_lazy_acc_init=lazy)
    config={**variant_config({},'candidate'),**bundle}
    expected=(f'attention_cv_official_resident_cluster4_out' if resident and size==4 else
              f'attention_cv_official_pipeline_cluster{size}_out' if lazy else
              f'attention_cv_official_perf_cluster{size}_out')
    assert official_cv_operator(f'attention_cv_official_cluster{size}_out',config)==expected
    assert runtime_feature_summary(config,None)['cluster_operators'][size==16]==expected
    tokens=256 if size==4 else 8192
    forward(tokens,1,1,tokens,16,False,True,True,True,_bf16_expected=expected,
            _aligned=True,_official=True,_bundle=bundle)


def test_candidate_and_native_flags_and_q1_are_exact():
    config=variant_config({'enable_prefix_caching':True},'candidate')
    assert all(config[k] for k in CLUSTER_PIPELINE_FLAGS)
    assert CLUSTER_PIPELINE_CV_OPS <= CLUSTER_CV_OPS
    for variant in ('native','baseline'):
        clean=variant_config(config,variant)
        assert all(clean[k] is False for k in CLUSTER_PIPELINE_FLAGS)
        assert clean['enable_prefix_caching'] is True
    for name in ('attention_cv_official_decode_out','attention_cv_official_decode_q1_out'):
        assert official_cv_operator(name,config)==name


def test_mask_zero_pipeline_telemetry_names_only_actual_operators():
    config=variant_config({},'candidate')
    config.update(dict.fromkeys(CLUSTER_PERF_FLAGS,False))
    summary=runtime_feature_summary(config,None)
    assert summary['cluster_optimization_mask']==0
    assert summary['cluster_operators']==['attention_cv_official_resident_cluster4_out',
                                          'attention_cv_official_pipeline_cluster16_out']
    assert 'cluster_finite_operators' not in summary
    config.update(dict.fromkeys(CLUSTER_PIPELINE_FLAGS,False))
    summary=runtime_feature_summary(config,None)
    assert summary['cluster_finite_operators']==summary['cluster_operators']


@pytest.mark.parametrize('flag',CLUSTER_PIPELINE_FLAGS)
def test_dependency_and_bool_validation(flag):
    with pytest.raises(ValueError,match='finite fastpath'):
        variant_config({flag:True},None)
    with pytest.raises(ValueError,match='explicit boolean'):
        variant_config({flag:1},None)
