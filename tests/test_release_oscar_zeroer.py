"""#37-49/#127/#128: execute pinned native zero metadata and isolate page writes.

CPU address/byte evidence only; no NPU kernel or model-performance claim.
"""
from types import SimpleNamespace as NS

import pytest
import torch

from oscar_ascend.integration.cache_release import init_release_zero_meta, zero_release_cache_blocks
from oscar_ascend.integration.runtime_api import OscarReadinessError
from test_runtime_native import definitions


def native_init(monkeypatch):
    class Full:
        block_size = 2304
    api = definitions('references/vllm-ascend-v0.30.0/vllm_ascend/worker/utils.py',
        'native_oscar_zero_metadata', {'_component_views_share_slot', '_is_page_strided_mla_cache'},
        dict(torch=torch, FullAttentionSpec=Full, MLAAttentionSpec=type('MLA', (), {}),
             largest_power_of_2_divisor=lambda n: n & -n), monkeypatch,
        methods=[('AscendKVBlockZeroer', 'init_meta')])
    return api.init_meta, Full


def state(owner, offset):
    # Four already-physical pages, with holes occupied by native state bytes.
    packed = owner.as_strided((4, 2, 1, 4), (32, 4, 4, 1), offset)
    key = owner.as_strided((4, 2, 1, 4), (32, 4, 4, 1), offset + 256)
    value = owner.as_strided((4, 2, 1, 4), (32, 4, 4, 1), offset + 512)
    tags = torch.full((4, 2), 9, dtype=torch.int64)
    return NS(packed=packed, window_key=key, window_value=value, window_tags=tags)


def test_native_virtual_expansion_produces_out_of_pool_oscar_addresses(monkeypatch):
    init, Full = native_init(monkeypatch)
    owner = torch.full((1024,), 7, dtype=torch.uint8)
    layer = state(owner, 16)
    zeroer = NS(device='cpu', pin_memory=False)
    init(zeroer, attn_groups_iter=[NS(kv_cache_spec=Full(), kv_cache_group_id=0, layer_names=['mtp'])],
         kernel_block_sizes=[128], cache_dtype='auto', runner_only_attn_layers=set(),
         static_forward_context={'mtp': NS(kv_cache=layer.packed)})
    addresses, lengths, *_ = zeroer._meta
    # The pinned zeroer creates 18 segments for a tensor already indexed by
    # physical page. Page 3 addresses land past even the entire storage owner.
    assert len(addresses) == 18
    ends = addresses.to(torch.int64) + 3 * zeroer._seg_page_strides * 4 + lengths * 4
    assert int(ends.max()) > owner.data_ptr() + owner.numel()


@pytest.mark.parametrize('ids', [[0], [3], [1, 3], [2, 2]])
def test_fixed_zeroing_preserves_other_pages_and_shared_native_slabs(monkeypatch, ids):
    init, Full = native_init(monkeypatch)
    owner = torch.full((2048,), 7, dtype=torch.uint8)
    layers = {'target': state(owner, 16), 'mtp': state(owner, 1040)}
    original_bytes = owner.clone()
    previous = {'runner_only'}
    runner = NS(device='cpu', runner_only_attn_layers=previous, kv_cache_config=NS(num_blocks=4))
    def original_init(runner):
        zeroer = NS(device='cpu', pin_memory=False)
        init(zeroer, attn_groups_iter=[NS(kv_cache_spec=Full(), kv_cache_group_id=0,
             layer_names=list(layers))], kernel_block_sizes=[128], cache_dtype='auto',
             runner_only_attn_layers=runner.runner_only_attn_layers,
             static_forward_context={name: NS(kv_cache=s.packed) for name, s in layers.items()})
        assert zeroer._meta is None
    init_release_zero_meta(runner, original_init, layers)
    assert runner.runner_only_attn_layers is previous
    native_calls = []
    zero_release_cache_blocks(runner, ids, lambda _, pages: native_calls.append(pages))
    assert native_calls == [ids]
    expected = original_bytes.clone()
    for offset in (16, 1040):
        for page in set(ids):
            for slab in (0, 256, 512):
                expected[offset + slab + page * 32:offset + slab + page * 32 + 8] = 0
    assert torch.equal(owner, expected)
    for layer in layers.values():
        for page in range(4):
            assert torch.all(layer.window_tags[page] == (-1 if page in ids else 9))
    # A completed restore after zeroing remains visible to the next MTP read.
    layers['mtp'].packed[ids[0]].fill_(23)
    assert torch.all(layers['mtp'].packed[ids[0]] == 23)


def test_zero_initialization_failure_restores_native_skip_set():
    runner = NS(runner_only_attn_layers={'original'}, kv_cache_config=NS(num_blocks=4))
    previous = runner.runner_only_attn_layers
    def fail(_):
        raise RuntimeError('native init failed')
    with pytest.raises(RuntimeError, match='native init failed'):
        init_release_zero_meta(runner, fail, {'mtp': state(torch.zeros(1024, dtype=torch.uint8), 16)})
    assert runner.runner_only_attn_layers is previous
    assert not hasattr(runner, '_oscar_zero_components')


def test_invalid_page_id_cannot_clear_any_registered_bytes():
    layer = state(torch.full((1024,), 7, dtype=torch.uint8), 16)
    runner = NS(device='cpu', runner_only_attn_layers=set(), kv_cache_config=NS(num_blocks=4))
    init_release_zero_meta(runner, lambda _: None, {'mtp': layer})
    with pytest.raises(OscarReadinessError, match='physical pool'):
        zero_release_cache_blocks(runner, [4], lambda *_: pytest.fail('must validate before native zero'))
    assert torch.all(layer.packed == 7)
