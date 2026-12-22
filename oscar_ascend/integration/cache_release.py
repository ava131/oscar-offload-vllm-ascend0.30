"""v0.30 host adapters for the perf branch's physical-page ABI (#17–20/#127–129)."""

from dataclasses import dataclass, replace
from math import prod
from typing import Any

from ..opt_log import emit_opt_once
from .runtime_api import OscarReadinessError


@dataclass(frozen=True)
class _CoalescedPageSegment:
    view: Any
    fill: int
    base_addr: int
    payload_bytes: int
    stride_bytes: int
    storage_ptr: int


@dataclass
class _BatchPageZeroPlan:
    raw_count: int
    zero_segments: tuple[_CoalescedPageSegment, ...]
    tag_segments: tuple[_CoalescedPageSegment, ...]
    triton_enabled: bool = False
    ids_pinned: Any = None
    ids_gpu: Any = None
    id_cap: int = 0
    zero_addrs: Any = None
    zero_sizes_i32: Any = None
    zero_strides_i32: Any = None
    zero_max_chunks: int = 0
    zero_blk_size: int = 0
    zero_kernel: Any = None
    tag_addrs: Any = None
    tag_sizes_i64: Any = None
    tag_strides_i64: Any = None
    tag_max_chunks: int = 0
    tag_blk_size: int = 512
    tag_kernel: Any = None
    get_vector_cores: Any = None


_TRITON_TAG_KERNEL = None


def _get_triton_tag_kernel():
    global _TRITON_TAG_KERNEL
    if _TRITON_TAG_KERNEL is not None:
        return _TRITON_TAG_KERNEL
    from vllm.triton_utils import tl, triton

    @triton.jit
    def _fill_oscar_tags_neg1_kernel(
        seg_addrs_ptr,
        seg_page_elems_ptr,
        seg_page_strides_ptr,
        block_ids_ptr,
        n_blocks,
        N_SEGS: tl.constexpr,
        MAX_CHUNKS: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
        GRID_SIZE: tl.constexpr,
    ):
        pid = tl.program_id(0)
        work_per_block = N_SEGS * MAX_CHUNKS
        total_work = n_blocks * work_per_block
        for work_idx in range(pid, total_work, GRID_SIZE):
            block_index = work_idx // work_per_block
            remainder = work_idx % work_per_block
            seg_index = remainder // MAX_CHUNKS
            chunk_index = remainder % MAX_CHUNKS
            page_elems = tl.load(seg_page_elems_ptr + seg_index)
            base_col = chunk_index * BLOCK_SIZE
            if base_col < page_elems:
                block_id = tl.load(block_ids_ptr + block_index).to(tl.int64)
                seg_addr = tl.load(seg_addrs_ptr + seg_index)
                ptr = tl.cast(seg_addr, tl.pointer_type(tl.int64))
                page_stride_el = tl.load(seg_page_strides_ptr + seg_index).to(tl.int64)
                cols = base_col.to(tl.int64) + tl.arange(0, BLOCK_SIZE).to(tl.int64)
                mask = cols < page_elems
                tl.store(
                    ptr + block_id * page_stride_el + cols,
                    tl.full([BLOCK_SIZE], -1, dtype=tl.int64),
                    mask=mask,
                )

    _TRITON_TAG_KERNEL = _fill_oscar_tags_neg1_kernel
    return _TRITON_TAG_KERNEL


def _make_flat_segment(torch, tensor, fill: int, blocks: int) -> _CoalescedPageSegment | None:
    page0 = tensor[0]
    if not page0.is_contiguous():
        return None
    el = tensor.element_size()
    payload_bytes = page0.numel() * el
    stride_bytes = tensor.stride(0) * el
    if payload_bytes <= 0 or stride_bytes < payload_bytes:
        return None
    storage = tensor.untyped_storage()
    storage_ptr = storage.data_ptr()
    base_addr = tensor.data_ptr()
    offset_bytes = base_addr - storage_ptr
    if fill == 0:
        owner_u8 = torch.empty(0, dtype=torch.uint8, device=tensor.device).set_(
            storage, 0, (storage.nbytes(),), (1,)
        )
        view = owner_u8.as_strided((blocks, payload_bytes), (stride_bytes, 1), offset_bytes)
    elif fill == -1 and tensor.dtype == torch.int64 and offset_bytes % 8 == 0 and stride_bytes % 8 == 0:
        owner_i64 = torch.empty(0, dtype=torch.int64, device=tensor.device).set_(
            storage, 0, (storage.nbytes() // 8,), (1,)
        )
        view = owner_i64.as_strided((blocks, payload_bytes // 8), (stride_bytes // 8, 1), offset_bytes // 8)
    else:
        view = tensor
    return _CoalescedPageSegment(
        view=view,
        fill=fill,
        base_addr=base_addr,
        payload_bytes=payload_bytes,
        stride_bytes=stride_bytes,
        storage_ptr=storage_ptr,
    )


def _coalesce_segments(torch, components, blocks: int) -> list[_CoalescedPageSegment] | None:
    merged: list[_CoalescedPageSegment] = []
    for tensor, fill in components:
        seg = _make_flat_segment(torch, tensor, fill, blocks)
        if seg is None:
            return None
        if merged:
            prev = merged[-1]
            if (prev.fill == seg.fill == 0
                    and prev.storage_ptr == seg.storage_ptr
                    and prev.stride_bytes == seg.stride_bytes
                    and prev.base_addr + prev.payload_bytes == seg.base_addr
                    and prev.payload_bytes + seg.payload_bytes <= prev.stride_bytes):
                combined_bytes = prev.payload_bytes + seg.payload_bytes
                storage = tensor.untyped_storage()
                owner_u8 = torch.empty(0, dtype=torch.uint8, device=tensor.device).set_(
                    storage, 0, (storage.nbytes(),), (1,)
                )
                offset_bytes = prev.base_addr - prev.storage_ptr
                view = owner_u8.as_strided((blocks, combined_bytes), (prev.stride_bytes, 1), offset_bytes)
                merged[-1] = _CoalescedPageSegment(
                    view=view,
                    fill=0,
                    base_addr=prev.base_addr,
                    payload_bytes=combined_bytes,
                    stride_bytes=prev.stride_bytes,
                    storage_ptr=prev.storage_ptr,
                )
                continue
        merged.append(seg)
    return merged


def _build_batch_zero_plan(runner, components, blocks: int) -> _BatchPageZeroPlan | None:
    import torch

    if not components or blocks <= 0:
        return None
    coalesced = _coalesce_segments(torch, components, blocks)
    if coalesced is None:
        return None
    zero_segs = tuple(s for s in coalesced if s.fill == 0)
    tag_segs = tuple(s for s in coalesced if s.fill == -1)
    if len(zero_segs) + len(tag_segs) != len(coalesced):
        return None
    plan = _BatchPageZeroPlan(
        raw_count=len(components),
        zero_segments=zero_segs,
        tag_segments=tag_segs,
    )
    device = components[0][0].device
    if device.type != "npu":
        return plan
    if any(s.payload_bytes % 4 != 0 or s.stride_bytes % 4 != 0 for s in zero_segs):
        return plan
    if any(s.payload_bytes % 8 != 0 or s.stride_bytes % 8 != 0 or s.base_addr % 8 != 0 for s in tag_segs):
        return plan
    try:
        from vllm.utils.math_utils import largest_power_of_2_divisor
        from vllm_ascend.ops.triton.triton_utils import get_vectorcore_num
        from vllm_ascend.worker.utils import _zero_kv_blocks_kernel
        tag_kernel = _get_triton_tag_kernel() if tag_segs else None
    except Exception:
        return plan

    cap = max(blocks, 64)
    pin_memory = bool(getattr(runner, "pin_memory", False))
    plan.id_cap = cap
    plan.ids_pinned = torch.empty(cap, dtype=torch.int64, pin_memory=pin_memory)
    plan.ids_gpu = torch.empty(cap, dtype=torch.int64, device=device)
    plan.get_vector_cores = get_vectorcore_num

    if zero_segs:
        sizes_i32 = [s.payload_bytes // 4 for s in zero_segs]
        strides_i32 = [s.stride_bytes // 4 for s in zero_segs]
        blk_size = min(min(largest_power_of_2_divisor(sz) for sz in sizes_i32), 8192)
        if blk_size < 16:
            return plan
        plan.zero_addrs = torch.tensor([s.base_addr for s in zero_segs], dtype=torch.uint64, device=device)
        plan.zero_sizes_i32 = torch.tensor(sizes_i32, dtype=torch.int64, device=device)
        plan.zero_strides_i32 = torch.tensor(strides_i32, dtype=torch.int64, device=device)
        plan.zero_blk_size = blk_size
        plan.zero_max_chunks = max(sizes_i32) // blk_size
        plan.zero_kernel = _zero_kv_blocks_kernel

    if tag_segs:
        sizes_i64 = [s.payload_bytes // 8 for s in tag_segs]
        strides_i64 = [s.stride_bytes // 8 for s in tag_segs]
        tag_blk = 512
        plan.tag_addrs = torch.tensor([s.base_addr for s in tag_segs], dtype=torch.uint64, device=device)
        plan.tag_sizes_i64 = torch.tensor(sizes_i64, dtype=torch.int64, device=device)
        plan.tag_strides_i64 = torch.tensor(strides_i64, dtype=torch.int64, device=device)
        plan.tag_blk_size = tag_blk
        plan.tag_max_chunks = (max(sizes_i64) + tag_blk - 1) // tag_blk
        plan.tag_kernel = tag_kernel

    plan.triton_enabled = True
    return plan


def _contiguous_runs(page_ids: tuple[int, ...]) -> tuple[tuple[int, int], ...]:
    ordered = sorted(page_ids)
    runs: list[tuple[int, int]] = []
    start = prev = ordered[0]
    for pid in ordered[1:]:
        if pid == prev + 1:
            prev = pid
        else:
            runs.append((start, prev + 1))
            start = prev = pid
    runs.append((start, prev + 1))
    return tuple(runs)


def init_release_zero_meta(runner, original, layers):
    """#127/#128: OSCAR exposes physical pages, not native kernel subblocks.

    Keep native zeroing for other attention layers. Its ratio expansion must
    never run on the already-physical packed view or the exact-window slabs.
    """
    components = []
    blocks = runner.kv_cache_config.num_blocks
    for name, state in layers.items():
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
    plan = _build_batch_zero_plan(runner, components, blocks)
    runner._oscar_zero_plan = plan
    if plan is not None:
        emit_opt_once(
            "OPT_BATCH_PAGE_ZERO_READY",
            layers=len(layers),
            raw_components=plan.raw_count,
            coalesced_zero_segs=len(plan.zero_segments),
            tag_segs=len(plan.tag_segments),
            backend="triton" if plan.triton_enabled else "coalesced_slice",
        )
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
    plan: _BatchPageZeroPlan | None = getattr(runner, "_oscar_zero_plan", None)
    n_pages = len(unique_ids)
    legacy_launches = len(components) * n_pages

    if plan is not None and plan.triton_enabled:
        import torch

        if n_pages > plan.id_cap:
            plan.id_cap = n_pages * 2
            pin_memory = bool(getattr(runner, "pin_memory", False))
            plan.ids_pinned = torch.empty(plan.id_cap, dtype=torch.int64, pin_memory=pin_memory)
            plan.ids_gpu = torch.empty(plan.id_cap, dtype=torch.int64, device=plan.ids_gpu.device)
        plan.ids_pinned[:n_pages].copy_(torch.tensor(unique_ids, dtype=torch.int64))
        idx = plan.ids_gpu[:n_pages]
        idx.copy_(plan.ids_pinned[:n_pages], non_blocking=True)
        vcores = int(plan.get_vector_cores())
        launches = 0
        if plan.zero_segments:
            n_segs = len(plan.zero_segments)
            total_work = n_pages * n_segs * plan.zero_max_chunks
            grid = min(total_work, vcores) if total_work > 0 else 0
            if grid > 0:
                plan.zero_kernel[(grid,)](
                    plan.zero_addrs,
                    plan.zero_sizes_i32,
                    idx,
                    n_pages,
                    plan.zero_strides_i32,
                    N_SEGS=n_segs,
                    MAX_CHUNKS=plan.zero_max_chunks,
                    BLOCK_SIZE=plan.zero_blk_size,
                    GRID_SIZE=grid,
                )
                launches += 1
        if plan.tag_segments:
            n_tsegs = len(plan.tag_segments)
            total_twork = n_pages * n_tsegs * plan.tag_max_chunks
            tgrid = min(total_twork, vcores) if total_twork > 0 else 0
            if tgrid > 0:
                plan.tag_kernel[(tgrid,)](
                    plan.tag_addrs,
                    plan.tag_sizes_i64,
                    plan.tag_strides_i64,
                    idx,
                    n_pages,
                    N_SEGS=n_tsegs,
                    MAX_CHUNKS=plan.tag_max_chunks,
                    BLOCK_SIZE=plan.tag_blk_size,
                    GRID_SIZE=tgrid,
                )
                launches += 1
        emit_opt_once(
            "OPT_BATCH_PAGE_ZERO_EXEC",
            pages=n_pages,
            launches=launches,
            legacy_launches=legacy_launches,
            saved_launches=max(0, legacy_launches - launches),
            backend="triton",
        )
        return result

    if plan is not None:
        runs = _contiguous_runs(unique_ids)
        launches = 0
        for seg in (*plan.zero_segments, *plan.tag_segments):
            dense_pages = seg.payload_bytes == seg.stride_bytes
            if dense_pages:
                for start, end in runs:
                    span = seg.view[start:end]
                    if seg.fill == 0:
                        span.zero_()
                    else:
                        span.fill_(seg.fill)
                    launches += 1
            else:
                for page_id in unique_ids:
                    page = seg.view[page_id]
                    if seg.fill == 0:
                        page.zero_()
                    else:
                        page.fill_(seg.fill)
                    launches += 1
        emit_opt_once(
            "OPT_BATCH_PAGE_ZERO_EXEC",
            pages=n_pages,
            launches=launches,
            legacy_launches=legacy_launches,
            saved_launches=max(0, legacy_launches - launches),
            backend="coalesced_slice",
        )
        return result

    for tensor, fill in components:
        for page_id in unique_ids:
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
