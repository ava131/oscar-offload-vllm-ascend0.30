"""Existing arithmetic/control protection for the new pipeline variants."""
import re

import pytest

from tools.generate_cluster_perf_attention import candidate as control
from tools.generate_cluster_pipeline_attention import candidate, outputs


def method(source, name):
    match = re.search(r'  __aicore__ (?:void|bool) ' + name + r'\(', source)
    assert match is not None, name
    start = match.start()
    opening = source.index('{', match.end())
    depth = 1
    end = opening + 1
    while depth:
        depth += (source[end] == '{') - (source[end] == '}')
        end += 1
    return source[start:end]


def test_generated_pipeline_sources_are_current():
    for path, source in outputs().items():
        assert path.read_text() == source


@pytest.mark.parametrize('size,resident', [(4, False), (16, False), (4, True)])
def test_arithmetic_guards_and_independent_path_unchanged(size, resident):
    old, new = control(size), candidate(size, resident=resident)
    for name in ('Softmax', 'Unpack', 'LoadQueries', 'LoadQueriesBatched', 'PublishRows',
                 'PublishRowsBatched', 'PublishStatus', 'VectorTask', 'LoadClusterKv',
                 'SpillState', 'RestoreState', 'IsClusterMember', 'Process'):
        assert method(new, name) == method(old, name), name
    old_cluster, new_cluster = method(old, 'VectorCluster'), method(new, 'VectorCluster')
    # Preserve final atomic readback, normalization, publication and completion.
    final = old_cluster[old_cluster.index('    // No final next-KV token;'):]
    assert new_cluster.endswith(final)
    assert 'if(g.lazyAccInit && start==first)' in new_cluster
    assert new_cluster.count('SpillState(member);') == 2
    # The first writable GM accumulator is still completed before PReady.
    assert re.search(r'SpillState\(member\);\n        CrossCoreSetFlag<2,PIPE_MTE3>\(kClusterP0', new_cluster)


@pytest.mark.parametrize('size', [4, 16])
def test_lazy_variant_cube_protocol_is_identical(size):
    for name in ('CubeTask', 'CubeCluster', 'Matmul', 'MatmulAtomic'):
        assert method(candidate(size), name) == method(control(size), name)


def test_resident_variant_preserves_cross_core_order_and_bounds():
    old, new = control(4), candidate(4, resident=True)
    flags = r'CrossCore(?:SetFlag<[^>]+>|WaitFlag)\([^;]+;'
    for name in ('CubeTask', 'CubeCluster', 'VectorCluster'):
        assert re.findall(flags, method(old, name)) == re.findall(flags, method(new, name))
    cube = method(new, 'CubeCluster')
    assert cube.count('LoadResidentB(kOffset,0);LoadResidentB(vOffset,1);') == 1
    assert 'QK0,QK1,PV0,QK2,PV1,QK3,PV2,PV3' in cube
    assert 'shareL1Size+256*1024<=512*1024' in new
    assert 'pipe.InitBuffer(residentB,256*1024)' in new
    load = method(new, 'LoadResidentB')
    assert load.index('MTE1_MTE2') < load.index('DataCopy(') < load.index('MTE2_MTE1')
    assert 'slot*kKvRows*D' in load
    assert 'static_cast<uint8_t>(1)' in cube


def test_uniform_abi_has_exactly_three_variants():
    generated = outputs()
    kernels = [path for path in generated if path.parent.name == 'kernels']
    assert len(kernels) == 3
    binding = next(text for path, text in generated.items() if path.name == 'official_pipeline_attention_bindings.cpp')
    assert binding.count('bool lazy_acc_init) -> ()') == 3
    assert 'optimization_mask must be in [0,15]' in binding
