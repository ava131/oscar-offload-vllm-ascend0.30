"""Execute v0.30.0's cache spec, descriptor, GDN reshape and copy contracts on CPU."""

from collections import defaultdict
from dataclasses import dataclass, field, replace
from enum import IntEnum
import math
from math import prod
import sys
from types import ModuleType, SimpleNamespace as NS

import pytest
import numpy as np
import torch

from oscar_ascend.integration.cache_release import (
    align_hybrid_cache, allocate_release_cache, prepare_cache_block_copies,
    reshape_release_states, shared_cache_views,
)
from oscar_ascend.integration.runtime_api import OscarReadinessError
from oscar_ascend.lifecycle import SnapshotLayout
from oscar_ascend.offload.config import ALIGNMENT, transfer_config
from oscar_ascend.offload.layout import export_kv_caches, registration_regions
from test_runtime_native import definitions, load_our_module


VLLM = "references/vllm-v0.30.0/vllm/v1/"
ASCEND = "references/vllm-ascend-v0.30.0/vllm_ascend/worker/"


@pytest.mark.parametrize("cache_mode", ["none", "align"])
@pytest.mark.parametrize("offload", [False, True])
@pytest.mark.parametrize("tp", [1, 2, 4, 8])
def test_release_shared_descriptor_preserves_physical_abi(monkeypatch, cache_mode, offload, tp):
    def put_module(name, **members):
        module = ModuleType(name)
        module.__dict__.update(members)
        monkeypatch.setitem(sys.modules, name, module)
        return module

    def dtype_size(dtype):
        return torch.empty((), dtype=dtype).element_size()

    dtypes = (torch.bfloat16, torch.bfloat16)
    shapes = ((6, 10240 // tp), (48 // tp, 128, 128))
    kv_heads = max(1, 4 // tp)
    put_module("vllm.utils.torch_utils", get_dtype_size=dtype_size)
    put_module("vllm.v1.core.single_type_kv_cache_manager", FullAttentionManager=object)
    put_module("vllm.v1.kv_cache_spec_registry", KVCacheSpecRegistry=object)
    backend = type("OscarAttentionBackend", (), {})
    put_module("oscar_ascend.integration.backend", OscarAttentionBackend=backend)
    model_cls = NS(get_mamba_state_shape_from_config=lambda _: shapes,
                   get_mamba_state_dtype_from_config=lambda _: dtypes)
    put_module("vllm.model_executor.models", ModelRegistry=NS(
        resolve_model_cls=lambda *a, **kw: (model_cls, None)))
    cache = NS(cache_dtype="auto", block_size=128, mamba_cache_mode=cache_mode,
               mamba_block_size=262144, prefix_match_unit=None)
    model = NS(architecture="Qwen3_5", use_mla=False, dtype=torch.bfloat16,
               get_num_kv_heads=lambda _: kv_heads, get_head_size=lambda: 256)
    align_hybrid_cache(None, NS(model_config=model, cache_config=cache, parallel_config=None),
                       backend, None)
    page = cache.mamba_page_size_padded
    assert (cache.block_size, page) == ((384, 545312) if tp == 8 else (768, 817152 * kv_heads))
    assert cache.mamba_block_size == (cache.block_size if cache_mode == "align" else 262144)

    api = definitions(
        VLLM + "kv_cache_interface.py", "vllm.v1.kv_cache_interface",
        {"KVQuantMode", "KVCacheSpec", "AttentionSpec", "FullAttentionSpec", "MambaSpec",
         "KVCacheTensor", "compute_layer_kv_cache_shape_bytes", "compute_layout_strides"},
        dict(dataclass=dataclass, prod=prod, IntEnum=IntEnum, torch=torch, replace=replace,
             get_dtype_size=dtype_size, MambaAttentionBackendEnum=NS(MAMBA2="mamba2"),
             _DIM_L=0, _DIM_B=1), monkeypatch)
    bridge = load_our_module("oscar_ascend.integration.specs", monkeypatch)
    # The release NPU runner collects layer-produced specs and aligns dense
    # page budgets before the OSCAR provider transforms FULL layers.
    class Attention:
        kv_sharing_target_layer_name = None
        attn_type = "decoder"
        sliding_window = None
        num_kv_heads = kv_heads
        head_size = head_size_v = 256
        kv_cache_dtype = "auto"
        kv_cache_torch_dtype = torch.bfloat16

    class GDN:
        get_state_shape = staticmethod(lambda: shapes)
        get_state_dtype = staticmethod(lambda: dtypes)
        mamba_type = "gdn"
        is_kv_cache_tp_replicated = False

    model_prefix = "references/vllm-v0.30.0/vllm/model_executor/layers/"
    Attention.get_kv_cache_spec = definitions(model_prefix + "attention/attention.py",
        "oscar_release_attention_layer", set(), dict(FullAttentionSpec=api.FullAttentionSpec,
        AttentionType=NS(ENCODER_ONLY="eo", ENCODER="e", DECODER="decoder"),
        get_kv_quant_mode=lambda dtype: api.KVQuantMode.NONE),
        monkeypatch, methods=[("Attention", "get_kv_cache_spec")]).get_kv_cache_spec
    GDN.get_kv_cache_spec = definitions(model_prefix + "mamba/abstract.py",
        "oscar_release_state_layer", set(), {"MambaSpec": api.MambaSpec}, monkeypatch,
        methods=[("MambaBase", "get_kv_cache_spec")]).get_kv_cache_spec
    put_module("vllm.model_executor.models.deepseek_v2", DeepseekV32IndexerCache=type("Indexer", (), {}))
    cache.use_kda_recoverssm = False
    layers = {"f0": Attention(), "f1": Attention(), "g": GDN()}
    if offload:
        layers["g1"] = GDN()
    runner_api = definitions(ASCEND + "model_runner_v1.py", "oscar_release_spec_runner", set(),
        dict(get_layers_from_vllm_config=lambda *_: layers, AttentionLayerBase=object, Attention=Attention,
             v41_cache_layer_type=(), MLAAttention=type("MLA", (), {}), has_ec_transfer=lambda: False,
             MambaBase=GDN), monkeypatch, methods=[("NPUModelRunner", "get_kv_cache_spec")])
    native_specs = runner_api.get_kv_cache_spec(NS(
        use_compress=False, _is_c8_mxfp_kv_cache=lambda _: False, sparse_kv_offload_enabled=False,
        vllm_config=NS(cache_config=cache, num_speculative_tokens=3)))
    native_gdn = native_specs["g"]
    assert native_specs["f0"].page_size_bytes == native_gdn.page_size_bytes == page
    specs = bridge.transform_native_specs(native_specs, metadata_bytes=4)
    full = specs["f1"]
    align_block, none_block = (1152, 1280) if tp == 8 else (2304, 2688)
    assert full.block_size == (align_block if cache_mode == "align" else none_block)
    assert full.state_content_size_bytes == 144
    assert full.unpadded_page_size_bytes == full.block_size * kv_heads * 144
    assert specs["g"] is native_gdn
    blocks = 3
    strides = api.compute_layout_strides(full, blocks, 2, NS(stride_order=(0, 1, 3, 2, 4)))
    assert strides[:2] == (blocks * page, page)
    groups = [NS(layer_names=["f0", "f1"], kv_cache_spec=full),
              NS(layer_names=["g", "g1"] if offload else ["g"], kv_cache_spec=native_gdn)]
    planner = definitions(VLLM + "core/kv_cache_utils.py", "oscar_release_cache_planner",
        {"get_kv_cache_config_from_groups", "_get_per_layer_spec", "_get_kv_cache_bytes_per_block",
         "validate_kv_cache_layout", "may_override_num_blocks"},
        dict(UniformTypeKVCacheSpecs=type("Uniform", (), {}), HiSparseHotSpec=type("Hot", (), {}),
             _glm5_next_tensor_layout=lambda _: None, defaultdict=defaultdict,
             compute_layout_strides=api.compute_layout_strides, KVCacheTensor=api.KVCacheTensor,
             KVCacheConfig=NS), monkeypatch)
    cache.get_resolved_kv_cache_layout = lambda: NS(stride_order=(0, 1, 3, 2, 4), is_block_outermost=False)
    cache.num_gpu_blocks_override = cache.prefix_cache_retention_interval = None
    config = planner.get_kv_cache_config_from_groups(NS(
        cache_config=cache, attention_config=NS(hisparse_config=None)), groups, 2 * page * blocks)
    assert config.num_blocks == blocks
    # Exercise upstream kernel-block negotiation, draft metadata and slot
    # expansion. The allocation specs stay physical throughout.
    class Builder:
        requires_block_table_width = False

        def __init__(self, spec, names, config, device):
            self.kv_cache_spec = spec

        def set_kernel_block_size(self, size):
            self.kernel_block_size = size

    backend.get_builder_cls = staticmethod(lambda: Builder)
    backend.get_supported_kernel_block_sizes = staticmethod(lambda: [128])
    group_api = definitions(VLLM + "worker/utils.py", "oscar_release_attn_group",
        {"AttentionGroup", "prepare_kernel_block_sizes", "select_common_block_size"},
        dict(dataclass=dataclass, field=field, MLAAttentionSpec=type("MLA", (), {}),
             UniformTypeKVCacheSpecs=type("Uniform", (), {}), EncoderOnlyAttentionSpec=type("Encoder", (), {}),
             AttentionSpec=api.AttentionSpec, MambaSpec=api.MambaSpec), monkeypatch)
    draft = group_api.AttentionGroup(backend, ["f1"], full, 0)
    sizes = group_api.prepare_kernel_block_sizes(config, [[draft], []])
    assert sizes == [128, native_gdn.block_size]
    draft.create_metadata_builders(None, "cpu", kernel_block_size=sizes[0])
    builder = draft.get_metadata_builder()
    assert draft.kv_cache_spec is full
    assert builder.kernel_block_size == builder.kv_cache_spec.block_size == 128
    assert builder.kv_cache_spec.metadata_block_view
    assert builder.kv_cache_spec.storage_block_size == full.block_size
    table_api = definitions(ASCEND + "block_table.py", "oscar_release_table",
        {"BlockTable"}, dict(torch=torch, np=np, get_dcp_group=lambda: NS(world_size=1, rank_in_group=0),
            is_circular_kv_cache_spec=lambda _: False), monkeypatch)
    def cpu_buffer(self, *shape, dtype):
        data = torch.empty(shape, dtype=dtype)
        return NS(np=data.numpy(), gpu=data, copy_to_gpu=lambda _: None)
    monkeypatch.setattr(table_api.BlockTable, "_make_buffer", cpu_buffer)
    table = table_api.BlockTable(full.block_size, 1, 2, 8, False, torch.device("cpu"), [128])
    table.add_row([2, 1], 0)
    positions = np.array([127, 128, full.block_size - 1, full.block_size, full.block_size + 129])
    table.compute_slot_mapping_draft(np.zeros(len(positions), dtype=int), positions)
    assert table.slot_mapping.np[:len(positions)].tolist() == [
        2 * full.block_size + 127, 2 * full.block_size + 128, 3 * full.block_size - 1,
        full.block_size, full.block_size + 129]
    runner = NS(device="cpu", vllm_config=NS(kv_transfer_config=None, num_speculative_tokens=3),
                _get_layer_kv_cache_specs=lambda _: specs, kv_cache_config=config)
    with pytest.raises(OscarReadinessError, match="requires NPU"):
        allocate_release_cache(runner, config)
    # Execute the release allocator with a CPU-backed device allocator.
    with monkeypatch.context() as local:
        runner.device = "npu"
        requested = []
        def cpu_allocation(size, dtype, device):
            requested.append((size, dtype, device))
            return torch.zeros(size, dtype=dtype)
        local.setitem(sys.modules, "torch", NS(device=lambda dev: NS(type=dev), zeros=cpu_allocation,
                                               int8=torch.int8))
        runner.vllm_config.kv_transfer_config = object()
        with pytest.raises(OscarReadinessError, match="KV transfer"):
            allocate_release_cache(runner, config)
        target = {"kv_offload": {"enabled": offload}}
        provider = NS(config=target)
        runner.vllm_config.kv_transfer_config = NS(**transfer_config(target)) if offload else None
        if offload:
            conv_layout = put_module("vllm.model_executor.layers.mamba.mamba_utils",
                                     is_conv_state_dim_first=lambda: True)
            with pytest.raises(OscarReadinessError, match="SD convolution"):
                allocate_release_cache(runner, config, provider)
            conv_layout.is_conv_state_dim_first = lambda: False
        raw = allocate_release_cache(runner, config, provider)
    assert requested == [(2 * blocks * page + (ALIGNMENT if offload else 0), torch.int8, "npu")]
    if offload:
        assert provider._offload_runner is runner
        assert raw["f0"].data_ptr() % ALIGNMENT == 0
        assert raw["g1"] is raw["f1"]
    assert raw["f0"] is raw["g"]
    assert raw["f1"].storage_offset() - raw["g"].storage_offset() == blocks * page
    assert raw["f1"].untyped_storage().data_ptr() == raw["g"].untyped_storage().data_ptr()
    with pytest.raises(OscarReadinessError, match="compact"):
        broken = NS(kv_cache_tensors=[api.KVCacheTensor(page * blocks * 2, ["g"], page, page * 2)],
                    num_blocks=blocks)
        shared_cache_views(broken, specs, lambda _: pytest.fail("allocated invalid layout"))

    # Run the native GDN reshape on an OSCAR-shared region.
    attn_groups = [NS(kv_cache_group_id=0, backend=None, layer_names=["f0", "f1"], kv_cache_spec=full),
                   NS(kv_cache_group_id=1, backend=None, layer_names=groups[1].layer_names, kv_cache_spec=native_gdn)]
    native = definitions(ASCEND + "model_runner_v1.py", "oscar_release_reshape_contract", set(),
        dict(torch=torch, math=math, get_dtype_size=dtype_size, MambaSpec=api.MambaSpec,
             AttentionSpec=api.AttentionSpec, requires_padded_page_layout=lambda _: False,
             is_deepseek_v41_cache=lambda _: False, is_glm5_next_cache_spec=lambda _: False,
             AscendSFAIndexerCacheSpec=type("Indexer", (), {})),
        monkeypatch, methods=[("NPUModelRunner", "_reshape_kv_cache_tensors")])
    runner.runner_only_attn_layers = {"f0", "f1"}
    runner._kv_cache_spec_attn_group_iterator = lambda: iter(attn_groups)
    runner._is_c8_mxfp_kv_cache = runner._uses_page_strided_kv_layout = lambda _: False
    gdn_layers = reshape_release_states(runner, native._reshape_kv_cache_tensors, config, raw,
                                        [128, native_gdn.block_size])
    gdn = gdn_layers["g"]
    assert runner.hybrid_with_attn_and_mamba
    assert [t.data_ptr() - raw["g"].data_ptr() for t in gdn] == [0, blocks * full.conv_bytes]
    assert all(t.is_contiguous() for t in gdn)

    # A fork must preserve the packed payload, exact K/V, and logical tags,
    # including for a layer at a non-zero offset into the shared allocation.
    snapshots = SnapshotLayout(full.layout, 64, 256, 3)
    if offload:
        registered = dict(gdn_layers)
        full_states = {}
        for name in ("f0", "f1"):
            byte_raw = raw[name].view(torch.uint8)
            registered[name] = bridge.packed_view(byte_raw, blocks, full.layout)
            wk, wv, tags = snapshots.views(byte_raw, blocks)
            full_states[name] = NS(raw=byte_raw, spec=specs[name], packed=registered[name],
                window_key=wk, window_value=wv, window_tags=tags, snapshots=snapshots,
                num_blocks=blocks, cache_format="striped_rotated_fp32_v3")
        exports = export_kv_caches(registered, full_states, specs)
        region, = registration_regions(exports)
        assert region.address == raw["f0"].data_ptr()
        for name, export in exports.items():
            spans = export.page_spans([blocks - 1], valid_tokens=[1])
            assert len(spans) == (2 if name.startswith("g") else 4)
            for span, component in zip(spans, export.components):
                assert span.address == component.tensor[-1].data_ptr()
                assert raw[name].data_ptr() <= span.address < span.address + span.length <= raw[name].data_ptr() + blocks * page
                assert region.address <= span.address < span.address + span.length <= region.address + region.length
        for missing in ("f1", "g1"):
            with pytest.raises(ValueError, match="registered layers"):
                export_kv_caches({k: v for k, v in registered.items() if k != missing}, full_states, specs)
        with pytest.raises(OscarReadinessError, match="physical slab"):
            reshape_release_states(runner, lambda *args: {"g1": gdn}, config, raw)
    packed = bridge.packed_view(raw["f1"], blocks, full.layout)
    views = (packed, *snapshots.views(raw["f1"], blocks), *gdn)
    for tensor in views:
        for physical in range(blocks):
            tensor[physical].fill_(physical + 13)
    assert len(runner._oscar_physical_copy_segments) == 6
    definitions(ASCEND + "utils.py", "vllm_ascend.worker.utils",
                {"copy_kv_cache_blocks_inplace"}, {"torch": torch}, monkeypatch)
    @dataclass
    class Step:
        new_block_ids_to_zero: list
        kv_cache_block_copies: list
    zeros = []
    runner._zero_block_ids = zeros.append
    step = Step([2], [NS(src_block_id=0, dst_block_id=1)])
    consumed = prepare_cache_block_copies(runner, step)
    assert zeros == [[2]] and consumed == Step([], []) and len(step.kv_cache_block_copies) == 1
    for tensor in views:
        assert torch.all(tensor[0] == 13) and torch.all(tensor[1] == 13) and torch.all(tensor[2] == 15)
