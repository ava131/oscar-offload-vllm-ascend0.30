"""Archive #92/#126/#134/#145/#148/#164/#172: isolated candidate contracts.

Real SDK CPU pairs separately check bytes, finite/error domain and guards.
These tests protect the exact edit boundary, ABI, reversible routing and build.
"""
from pathlib import Path
import re
from types import SimpleNamespace

import pytest

from tools import generate_cluster_finite_attention as generated
from tools import generate_official_attention as original
from tools.probe_official_attention import operators_for_config, source_binding
from tools.serving_variants import variant_config, runtime_feature_summary
from oscar_ascend.ops.cv_dispatch import CLUSTER_FINITE_CV_MAP, CLUSTER_FINITE_CV_OPS, CLUSTER_CV_OPS
from oscar_ascend.integration.cache_storage_ops import storage_reader

ROOT = Path(__file__).resolve().parents[1]


def test_all_exported_capabilities_match_manifest_and_python_contract():
    from oscar_ascend.ops.contracts import SOURCE_CAPABILITIES
    binding = (ROOT / 'csrc/torch_bindings.cpp').read_text()
    body = binding.split('m.def("capabilities",', 1)[1].split('};});', 1)[0]
    exported = re.findall(r'"([a-z0-9_]+)"', body)
    cmake = (ROOT / 'csrc/CMakeLists.txt').read_text().replace('\\"', '"')
    manifest = re.search(r'"source_capabilities":\s*\[([^]]+)\]', cmake).group(1)
    declared = re.findall(r'"([a-z0-9_]+)"', manifest)
    assert len(exported) == len(set(exported))
    assert len(declared) == len(set(declared))
    assert set(exported) == set(declared) == SOURCE_CAPABILITIES


@pytest.mark.parametrize('size', [4, 16])
def test_complete_candidate_has_only_the_reviewed_finite_changes(size):
    source = generated.candidate(size)
    assert source.startswith(generated.HEADER)
    source = source[len(generated.HEADER):]
    source = source.replace('attention_cv_official_finite_cluster', 'attention_cv_official_cluster')
    source = source.replace('oscar_official_finite_cluster_launch.h', 'oscar_official_cluster_launch.h')
    assert source.count(generated.PRECISE_NEW) == 1
    source = source.replace(generated.PRECISE_NEW, generated.PRECISE_OLD)
    if size == 4:
        start, stop = original.function_bounds(source, 'Softmax')
        softmax = source[start:stop]
        begin = softmax.index('    // Complete history tile:')
        end = softmax.index('    for(int32_t r=0;r<activeRows;++r)', begin)
        softmax = softmax[:begin] + softmax[end:]
        softmax = softmax.replace('    } // unchanged partially visible/tail row checks\n', '')
        source = source[:start] + softmax + source[stop:]
        source = source.replace('#include "attention_official_finite.h"\n', '')
    assert source == original.cluster(size)


def test_generated_files_and_source_provenance_are_current():
    for path, source in generated.outputs().items():
        assert path.read_text() == source
    provenance = source_binding()
    for path in generated.outputs():
        assert str(path.relative_to(ROOT)) in provenance
    assert 'csrc/kernels/attention_c16_softmax_helpers.h' in provenance


def test_cluster_schemas_match_control_aliases_and_build_contract():
    old = (ROOT / 'csrc/official_attention_bindings.cpp').read_text()
    new = generated.binding()
    cmake = (ROOT / 'csrc/CMakeLists.txt').read_text()
    from oscar_ascend.ops.contracts import SOURCE_CAPABILITIES
    meta = (ROOT / 'oscar_ascend/ops/meta.py').read_text()
    def schema(source, name):
        begin = source.index(f'm.def("{name}(')
        end = source.index(' -> ()");', begin) + len(' -> ()");')
        return source[begin:end]
    assert new.count('  m.def(') == new.count('  m.impl(') == 2
    for control, candidate in CLUSTER_FINITE_CV_MAP.items():
        assert schema(new, candidate).replace(candidate, control) == schema(old, control)
        assert candidate in SOURCE_CAPABILITIES and candidate in meta and candidate in cmake
        assert candidate in CLUSTER_CV_OPS
        assert candidate.replace('_out', '_launch') in new
    assert 'official_finite_attention_bindings.cpp' in cmake
    for size in (4, 16):
        assert f'kernels/attention_cv_official_finite_cluster{size}.cpp' in cmake


def test_candidate_selection_is_reversible_and_storage_compatible():
    candidate = variant_config({}, 'candidate')
    from oscar_ascend.ops.cv_dispatch import CLUSTER_PERF_FLAGS, CLUSTER_PIPELINE_FLAGS
    candidate.update({flag:False for flag in (*CLUSTER_PERF_FLAGS,*CLUSTER_PIPELINE_FLAGS)})
    assert candidate['experimental_cluster_finite_fastpath'] is True
    ops = operators_for_config(candidate)
    assert {ops['c4'], ops['c16']} == CLUSTER_FINITE_CV_OPS
    assert ops['q4'] == 'attention_cv_official_decode_out'
    assert ops['q1'] == 'attention_cv_official_decode_q1_out'
    state = SimpleNamespace(cache_format='striped_rotated_fp32_v3')
    for name in CLUSTER_FINITE_CV_OPS:
        assert storage_reader(state, name) == name
    for variant in ('native', 'baseline'):
        config = variant_config(candidate, variant)
        assert config['experimental_cluster_finite_fastpath'] is False
        assert operators_for_config(config) == operators_for_config()
    disabled = {**candidate, 'experimental_cluster_finite_fastpath': False}
    assert operators_for_config(variant_config(disabled, None)) == operators_for_config()
    summary = runtime_feature_summary(candidate, 'candidate')
    assert set(summary['cluster_finite_operators']) == CLUSTER_FINITE_CV_OPS


@pytest.mark.parametrize('value', [1, 'true', None])
def test_nonboolean_flag_is_rejected(value):
    with pytest.raises(ValueError, match='explicit boolean'):
        variant_config({'experimental_cluster_finite_fastpath': value}, None)


def test_candidate_requires_the_official_numerical_contract():
    with pytest.raises(ValueError, match='official BF16 math'):
        variant_config({'experimental_cluster_finite_fastpath': True}, None)
