"""Generation/ownership invariants for the independent masked CV kernels."""
from pathlib import Path

import pytest

from tools.generate_cluster_perf_attention import candidate, outputs
from tools.generate_cluster_finite_attention import candidate as finite_candidate
from tools.generate_official_attention import function_bounds

ROOT = Path(__file__).resolve().parents[1]


def test_generated_perf_sources_match_generator():
    for path, source in outputs().items():
        assert path.read_text() == source


@pytest.mark.parametrize('size', (4, 16))
def test_cluster_cube_protocol_remains_identical(size):
    before, after = finite_candidate(size), candidate(size)
    # These routines own QK/PV/atomic updates and the cross-core token graph.
    # None of the four AIV-side bits may change that protocol.
    for name in ('CubeTask', 'CubeCluster'):
        a, b = function_bounds(before, name)
        c, d = function_bounds(after, name)
        assert before[a:b] == after[c:d]


@pytest.mark.parametrize('size', (4, 16))
def test_scalar_normalization_and_unselected_publication_remain_identical(size):
    before, after = finite_candidate(size), candidate(size)
    for name in ('VectorTask', 'VectorCluster'):
        a, b = function_bounds(before, name);old = before[a:b]
        c, d = function_bounds(after, name);new = after[c:d]
        # Keep the complete scalar reciprocal and zero/nonfinite priority.
        begin = old.index('for(int32_t r=0;r<kLaneRows;++r)')
        end = old.index('PublishRows(', begin)
        assert old[begin:end] in new
    a, b = function_bounds(before, 'PublishRows')
    c, d = function_bounds(after, 'PublishRows')
    assert before[a:b].replace('statsBuf.Get<float>()', 'StatsState()') == after[c:d].replace(
        '    if(g.optimizationMask&8) {PublishRowsBatched(id);return;}\n', '')


def test_finite_controls_are_not_regenerated_as_perf():
    for size in (4, 16):
        assert (ROOT / f'csrc/kernels/attention_cv_official_finite_cluster{size}.cpp').read_text() == finite_candidate(size)
