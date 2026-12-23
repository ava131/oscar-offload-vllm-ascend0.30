"""v0.30 host adapters for the perf branch's physical-page ABI (#17–20/#127–129)."""

from dataclasses import replace
from math import prod

from .runtime_api import OscarReadinessError


def init_release_zero_meta(runner, original, layers):
    """#127/#128: OSCAR exposes physical pages, not native kernel subblocks.

    Keep native zeroing for other attention layers. Its ratio expansion must
    never run on the already-physical packed view or the exact-window slabs.
    """
    components = []
    blocks = runner.kv_cache_config.num_blocks
    for name, state in layers.items():
        if getattr(state, "native_kv", None) is not None:
            # Native aliases consume bytes beyond INT2 payload and exact rows.
            # Never clear gaps by flattening strided views across page IDs.
            layout = state.spec.layout
            offset = blocks * layout.conv_bytes
            for size in (layout.ssm_bytes, layout.native_padding_bytes):
                components.append((state.raw.narrow(0, offset, blocks * size).view(blocks, size), 0))
                offset += blocks * size
            components.append((state.window_tags, -1))
            continue
        for tensor, fill in ((state.packed, 0), (state.window_key, 0),
                             (state.window_value, 0), (state.window_tags, -1)):
            if tensor.shape[0] != blocks:
                raise OscarReadinessError(f"{name}: zeroing requires physical-page OSCAR views")
            components.append((tensor, fill))
    previous = runner.runner_only_attn_layers
    runner.runner_only_attn_layers = set(previous) | set(layers)
    try:
        result = original(runner)
    finally:
        runner.runner_only_attn_layers = previous
    runner._oscar_zero_components = tuple(components)
    return result


def zero_release_cache_blocks(runner, block_ids, original):
    """Clear only allocated physical pages, before offload restore/forward.

    #37-49/#127/#128: preserve other pages and GDN slabs; invalidate exact
    tags on reuse. Tensor addresses stay fixed and work stays on native stream.
    """
    components = getattr(runner, "_oscar_zero_components", ())
    if not components or not block_ids:
        return original(runner, block_ids)
    blocks = runner.kv_cache_config.num_blocks
    if any(type(i) is not int or not 0 <= i < blocks for i in block_ids):
        raise OscarReadinessError("OSCAR zero page ID exceeds physical pool")
    unique_ids = tuple(dict.fromkeys(block_ids))
    result = original(runner, block_ids)
    # Clear each physical page via its contiguous slice instead of index_fill_
    # on a strided multi-page KV pool view (avoids temporary device allocations
    # and non-contiguous index_fill_ overhead/restrictions on NPU).
    native_ids = getattr(runner, "_oscar_native_zero", ())
    for tensor, fill in components:
        for page_id in unique_ids:
            # All-one tag bytes decode as NaNs through a BF16 V alias.
            if fill == -1 and page_id in native_ids:
                continue
            page = tensor[page_id]
            if fill == 0:
                page.zero_()
            else:
                page.fill_(fill)
    return result


def align_hybrid_cache(platform_cls, config, backend_cls, original):
    """Budget the OSCAR padding before cache specs and scheduler pools are built."""
    from .backend import OscarAttentionBackend

    if backend_cls is not OscarAttentionBackend:
        return original(platform_cls, config, backend_cls)

    from vllm.model_executor.models import ModelRegistry
    from vllm.utils.torch_utils import get_dtype_size
    from ..layout import SlotLayout, ceil_div
    from ..plugin import _read_target_config

    model = config.model_config
    cache = config.cache_config
    if cache.cache_dtype != "auto" or model.use_mla:
        raise OscarReadinessError("OSCAR requires native unquantized dense attention")
    model_cls, _ = ModelRegistry.resolve_model_cls(model.architecture, model_config=model)
    shapes = model_cls.get_mamba_state_shape_from_config(config)
    dtypes = model_cls.get_mamba_state_dtype_from_config(config)
    if len(shapes) != 2 or len(dtypes) != 2:
        raise OscarReadinessError("OSCAR requires a conv state and an SSM state")
    conv, ssm = [prod(shape) * get_dtype_size(dtype) for shape, dtype in zip(shapes, dtypes)]
    slot = SlotLayout(model.get_head_size(), num_kv_heads=model.get_num_kv_heads(config.parallel_config))
    key_bytes = slot.num_kv_heads * slot.head_size * get_dtype_size(model.dtype)
    block_size = max(cache.block_size, ssm // key_bytes)
    if ssm % (128 * key_bytes) or block_size % 128:
        raise OscarReadinessError("native SSM and attention geometry must align to 128 tokens")
    if cache.mamba_cache_mode == "align":
        if cache.prefix_match_unit is not None and cache.prefix_match_unit < block_size:
            raise OscarReadinessError("OSCAR exact snapshots require full physical-page prefix hits")
        cache.mamba_block_size = block_size
    elif cache.mamba_cache_mode != "none":
        raise OscarReadinessError("OSCAR supports native Mamba none and align modes")
    cache.block_size = block_size
    cache.mamba_page_size_padded = conv + 2 * block_size * key_bytes
    # With replicated KV heads, SSM shards shrink while each rank still
    # stores the full BF16 window and one int64 tag per row. Grow only the
    # snapshot slab and preserve both the SSM stride and token block sizes.
    target = _read_target_config()
    if not target.get("experimental_request_windows", False):
        rows = (int(target["sink_tokens"]) + int(target["recent_tokens"])
                + int(target.get("speculative_config", {}).get("num_speculative_tokens", 0)))
        snapshot_stride = ceil_div(rows * (slot.bf16_token_bytes + 8), 32) * 32
        cache.mamba_page_size_padded = max(cache.mamba_page_size_padded, conv + ssm + snapshot_stride)
        if target.get("mixed_length") and cache.mamba_page_size_padded > conv + 2 * ssm:
            # Replicated heads: fit [K,V] inside each oversized snapshot stride.
            stride = max(2 * ssm, ceil_div(snapshot_stride, 128 * key_bytes) * 128 * key_bytes)
            cache.mamba_page_size_padded = conv + ssm + stride


def shared_cache_views(config, specs, allocate):
    """Materialize v0.30 layer-outermost placements over one native-sized backing."""
    descriptors = config.kv_cache_tensors
    sizes = {desc.size for desc in descriptors}
    pages = {spec.page_size_bytes for spec in specs.values()}
    if len(sizes) != 1 or len(pages) != 1 or config.num_blocks < 1:
        raise OscarReadinessError("OSCAR needs a uniform physical page in one shared allocation")
    size = sizes.pop()
    page = pages.pop()
    layer_bytes = config.num_blocks * page
    placements = {}
    for desc in descriptors:
        if (desc.host_resident or not desc.layers or desc.block_stride != page
                or desc.layer_stride != layer_bytes or desc.offset % layer_bytes):
            raise OscarReadinessError("OSCAR needs compact device-resident layer regions")
        for index, name in enumerate(desc.layers):
            start = desc.offset + index * desc.layer_stride
            if name in placements or name not in specs or not 0 <= start <= size - layer_bytes:
                raise OscarReadinessError(f"invalid native layer placement for {name}")
            placements[name] = start
    if placements.keys() != specs.keys():
        raise OscarReadinessError("OSCAR native descriptors omit a cache layer")
    backing = allocate(size)
    # The native GDN reshape recognizes shared regions by object identity.
    owners = {start: backing.narrow(0, start, layer_bytes) for start in set(placements.values())}
    return {name: owners[start] for name, start in placements.items()}


def physical_copy_segments(raw, blocks, geometry):
    """Expose each distinct conv/SSM/padding slab once to native block copies."""
    segments = []
    for owner in {id(owner): owner for owner in raw.values()}.values():
        start = 0
        for length in (geometry.conv_bytes, geometry.ssm_bytes, geometry.native_padding_bytes):
            if length:
                span = blocks * length
                segments.append(owner.narrow(0, start, span).view(blocks, length))
                start += span
        if start != owner.numel():
            raise OscarReadinessError("native cache slice does not match the physical page geometry")
    return segments


def allocate_release_cache(runner, config, provider=None):
    """Allocate v0.30's byte descriptors on the target NPU."""
    import torch
    from vllm.v1.kv_cache_interface import MambaSpec
    from ..offload.config import allocate_aligned_bytes, offload_options, validate_transfer_config
    from .specs import OscarFullAttentionSpec

    if torch.device(runner.device).type != "npu":
        raise OscarReadinessError("production KV allocation requires NPU")
    transfer = runner.vllm_config.kv_transfer_config
    options = offload_options(provider.config) if provider is not None else None
    if transfer is not None:
        try:
            validate_transfer_config(transfer)
            if options != transfer.kv_connector_extra_config:
                raise ValueError("offload options differ from the OSCAR runtime configuration")
        except ValueError as exc:
            raise OscarReadinessError(f"invalid OSCAR KV transfer configuration: {exc}") from exc
        if runner.vllm_config.num_speculative_tokens:
            from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first
            if is_conv_state_dim_first():
                # Native get_conv_copy_spec supports an accepted-token bias
                # only for sequence-first state. A DS suffix is noncontiguous.
                raise OscarReadinessError("OSCAR MTP offload requires native SD convolution state layout")
    elif options is not None:
        raise OscarReadinessError("OSCAR offload requires its native KV transfer configuration")
    specs = runner._get_layer_kv_cache_specs(config)
    full = [spec for spec in specs.values() if isinstance(spec, OscarFullAttentionSpec)]
    if not full or not all(isinstance(spec, (MambaSpec, OscarFullAttentionSpec)) for spec in specs.values()):
        raise OscarReadinessError("target shared cache pool contains an undeclared cache spec or no FULL layer")

    def allocate(size):
        if transfer is not None:
            return allocate_aligned_bytes(torch, size, runner.device)
        return torch.zeros(size, dtype=torch.int8, device=runner.device)

    raw = shared_cache_views(config, specs, allocate)
    layout = full[0].layout
    runner._oscar_physical_copy_segments = physical_copy_segments(
        raw, config.num_blocks, getattr(layout, "native", layout))
    runner.hybrid_with_attn_and_mamba = True
    if transfer is not None:
        provider._offload_runner = runner
    return raw


def reshape_release_states(runner, native_reshape, config, raw, *args, **kwargs):
    """Select native contiguous GDN state views within the provider's GDN-only callback."""
    hybrid = runner.hybrid_with_attn_and_mamba
    runner.hybrid_with_attn_and_mamba = False
    try:
        states = native_reshape(runner, config, raw, *args, **kwargs)
    finally:
        runner.hybrid_with_attn_and_mamba = hybrid
    if runner.vllm_config.kv_transfer_config is not None:
        # All layer slices may share one underlying storage pointer. Verify
        # the native conv/SSM views start in their own descriptor's slab.
        for name, tensors in states.items():
            owner = raw[name]
            start = owner.data_ptr()
            for state in tensors:
                if state.data_ptr() != start or not state.is_contiguous():
                    raise OscarReadinessError(f"{name}: native GDN state differs from its physical slab")
                start += state.numel() * state.element_size()
            if start > owner.data_ptr() + owner.numel():
                raise OscarReadinessError(f"{name}: native GDN states exceed their physical slab")
    return states


def prepare_cache_block_copies(runner, scheduler_output):
    """Use native copy-on-write on every physical component before updating runner state."""
    from vllm_ascend.worker.utils import copy_kv_cache_blocks_inplace

    if scheduler_output.new_block_ids_to_zero:
        runner._zero_block_ids(scheduler_output.new_block_ids_to_zero)
    copy_kv_cache_blocks_inplace(
        runner._oscar_physical_copy_segments, runner.kv_cache_config.num_blocks,
        scheduler_output.kv_cache_block_copies)
    return replace(scheduler_output, new_block_ids_to_zero=[], kv_cache_block_copies=[])
