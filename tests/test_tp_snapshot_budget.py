"""Qwen 27B snapshot geometry before the v0.30 scheduler sizes its pool."""

import json
import sys
from types import SimpleNamespace as NS

import pytest
import torch

from oscar_ascend.integration.cache_release import align_hybrid_cache
from oscar_ascend.layout import HybridPageLayout, SlotLayout
from oscar_ascend.lifecycle import SnapshotLayout


def _plan(monkeypatch, tmp_path, tp, mode, target):
    path = tmp_path / "target.json"
    path.write_text(json.dumps(target))
    monkeypatch.setenv("OSCAR_TARGET_CONFIG", str(path))
    backend = type("OscarAttentionBackend", (), {})
    monkeypatch.setitem(sys.modules, "oscar_ascend.integration.backend", NS(OscarAttentionBackend=backend))
    monkeypatch.setitem(sys.modules, "vllm.utils.torch_utils",
                        NS(get_dtype_size=lambda dtype: torch.empty((), dtype=dtype).element_size()))
    mtp = target.get("speculative_config", {}).get("num_speculative_tokens", 0)
    conv = (3 + mtp, 10240 // tp)
    ssm = (48 // tp, 128, 128)
    model_cls = NS(get_mamba_state_shape_from_config=lambda _: (conv, ssm),
                   get_mamba_state_dtype_from_config=lambda _: (torch.bfloat16, torch.bfloat16))
    monkeypatch.setitem(sys.modules, "vllm.model_executor.models", NS(ModelRegistry=NS(
        resolve_model_cls=lambda *args, **kwargs: (model_cls, None))))
    model = NS(architecture="Qwen3_5", use_mla=False, dtype=torch.bfloat16,
               get_num_kv_heads=lambda p: max(4 // p.tensor_parallel_size, 1), get_head_size=lambda: 256)
    cache = NS(cache_dtype="auto", block_size=128, mamba_cache_mode=mode,
               mamba_block_size=262144, prefix_match_unit=None)
    config = NS(model_config=model, cache_config=cache, parallel_config=NS(tensor_parallel_size=tp))
    align_hybrid_cache(None, config, backend, None)
    slot = SlotLayout(256, num_kv_heads=model.get_num_kv_heads(config.parallel_config), metadata_bytes=4)
    return HybridPageLayout(slot, torch.Size(conv).numel() * 2, torch.Size(ssm).numel() * 2,
                            cache.mamba_block_size, native_page_size_bytes=cache.mamba_page_size_padded,
                            native_mamba_cache_mode=mode)


@pytest.mark.parametrize("tp", [1, 2, 4, 8])
@pytest.mark.parametrize("mode", ["align", "none"])
def test_snapshot_budget_preserves_block_geometry(monkeypatch, tmp_path, tp, mode):
    page = _plan(monkeypatch, tmp_path, tp, mode, {
        "sink_tokens": 64, "recent_tokens": 256, "speculative_config": {"num_speculative_tokens": 3}})
    assert page.page_size_bytes == (545312 if tp == 8 else 817152 * (4 // tp))
    if mode == "align":
        assert page.native_mamba_block_size == (384 if tp == 8 else 768)
        assert page.block_size == (1152 if tp == 8 else 2304)
    else:
        assert page.native_mamba_block_size == 262144
        assert page.block_size == (1280 if tp == 8 else 2688)
    snapshot = SnapshotLayout(page, 64, 256, 3)
    raw = torch.empty(2 * page.page_size_bytes, dtype=torch.uint8)
    key, value, tags = snapshot.views(raw, 2)
    assert page.native_padding_bytes % 32 == 0
    for tensor in (key, value, tags):
        assert tensor.stride(0) * tensor.element_size() == page.native_padding_bytes
    assert key.data_ptr() - raw.data_ptr() == page.ssm_interval(2, 1)[1]
    assert tags[1, -1].data_ptr() + 8 <= raw.data_ptr() + raw.numel()


def test_tp8_uses_effective_window_and_skips_request_sidecars(monkeypatch, tmp_path):
    target = {"sink_tokens": 32, "recent_tokens": 193}
    page = _plan(monkeypatch, tmp_path, 8, "none", target)
    snapshot = SnapshotLayout(page, 32, 193, 0)
    assert page.native_padding_bytes % 32 == 0
    assert 0 <= page.native_padding_bytes - snapshot.required_bytes < 32
    target["experimental_request_windows"] = True
    sidecar = _plan(monkeypatch, tmp_path, 8, "none", target)
    assert sidecar.native_padding_bytes == sidecar.ssm_bytes
