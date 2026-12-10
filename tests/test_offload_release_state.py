"""Exercise the v0.30 native state-copy ABI with nonzero layer offsets on CPU."""
from dataclasses import dataclass
from types import SimpleNamespace as NS

import pytest
import torch

from oscar_ascend.offload.scheduler import OffloadLifecycleError
from oscar_ascend.offload.state import (
    _flat_storage_view, committed_position, copy_canonical_mamba, restore_canonical_mamba,
)
from test_runtime_native import definitions


@pytest.mark.parametrize("mode, running, committed", [("none", 0, 100), ("align", 1, 11)])
@pytest.mark.parametrize("accepted", [1, 2, 3, 4])
def test_release_native_accepted_state_survives_reallocation(monkeypatch, mode, running, committed, accepted):
    api = definitions("references/vllm-v0.30.0/vllm/model_executor/layers/mamba/mamba_utils.py",
        "offload_release_mamba", {"MambaCopySpec", "get_conv_copy_spec", "get_temporal_copy_spec"},
        dict(dataclass=dataclass, torch=torch, is_conv_state_dim_first=lambda: False), monkeypatch)
    pages, stride = 24, 32
    owner = torch.arange(2 * pages * stride + 64, dtype=torch.float32)
    conv = owner.as_strided((pages, 6, 2), (stride, 2, 1), 64)
    temporal = owner.as_strided((pages, 2, 2), (stride, 2, 1), 64 + pages * stride)
    gdn_spec = NS(block_size=8, mamba_type="gdn")
    group = NS(layer_names=["gdn"], kv_cache_spec=NS(block_size=8, kv_cache_specs={"gdn": gdn_spec}))
    runner = NS(_get_ascend_mamba_state_copy_funcs=lambda: {
        "gdn": (api.get_conv_copy_spec, api.get_temporal_copy_spec)},
        compilation_config=NS(static_forward_context={"gdn": NS(kv_cache=(conv, temporal))}))
    blocks = ((), (3, 5, 7, 9, 11))
    saved = copy_canonical_mamba(runner, blocks, running, accepted, groups=[(1, group)])
    borrowed = copy_canonical_mamba(runner, blocks, running, accepted, groups=[(1, group)], clone=False)
    source_conv = conv[blocks[1][running], accepted - 1:]
    source_ssm = temporal[blocks[1][running + accepted - 1]]
    assert borrowed[0].values.data_ptr() == source_conv.data_ptr()
    assert borrowed[1].values.data_ptr() == source_ssm.data_ptr()
    assert torch.equal(saved[0].values, source_conv.flatten())
    assert torch.equal(saved[1].values, source_ssm.flatten())
    owner.fill_(-1)
    dest = ((), (14, 16, 18, 20, 22))
    restore_canonical_mamba(runner, saved, dest, committed, mode, groups=[(1, group)])
    idx = dest[1][0 if mode == "none" else (committed - 1) // 8]
    length = saved[0].values.numel()
    assert torch.equal(conv[idx].flatten()[:length], saved[0].values)
    assert torch.count_nonzero(conv[idx].flatten()[length:]) == 0
    assert torch.equal(temporal[idx].flatten(), saved[1].values)
    assert torch.all(owner[:64] == -1)
    assert committed_position(100, 4, 3, accepted) == 100 + accepted
    assert committed_position(100, 4, 0, 0) == 104


def test_native_copy_cannot_escape_registered_component_into_neighbouring_slab():
    owner = torch.zeros(512, dtype=torch.uint8)
    state = owner.as_strided((4, 8), (16, 1), 64)
    for pointer, size in [(state[3].data_ptr() + 7, 2), (state.data_ptr() + 64, 1)]:
        with pytest.raises(OffloadLifecycleError, match="registered state page"):
            _flat_storage_view(state, pointer, size)
