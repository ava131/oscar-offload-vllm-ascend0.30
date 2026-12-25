"""Serializable physical-page plans for the external AscendStore connector.

Archive #37-49/#127/#128/#157/#163/#171: addresses are worker-local; keys
identify a committed logical state across every physical group and TP shard.
Packed v2 schema groups all FULL layers per logical page into content-addressed
large objects (INT2 packed per page + endpoint-only BF16 sink/recent windows
for shared prefixes) and packs GDN layers into <=16-layer chunks matching
native AscendStore's scatter-gather shape.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
from math import ceil


PACKED_KEY_PREFIX = "oscar-kv-v2:"
GDN_PACK_MAX_LAYERS = 16


@dataclass(frozen=True)
class PayloadPlan:
    request_id: str
    generation: int
    version: int
    epoch: int
    committed_tokens: int
    block_ids: tuple[tuple[int, ...], ...]
    base_key: str
    # Optional content-addressed FULL page hashes for immutable shared prefix pages.
    page_hashes: tuple[tuple[str, tuple[str, ...]], ...] = ()
    local_tokens: int = 0
    native: bool = False


def _digest_key(namespace: str, rank: int, tail: str) -> str:
    # Memcache's public API limits keys to fewer than 256 bytes and dir_store
    # writes <shard_dir>/<key>.tmp without escaping '/'. Keep every identity
    # dimension in the SHA-256 digest.
    identity = f"{namespace}:tp{rank}:{tail}".encode()
    return PACKED_KEY_PREFIX + hashlib.sha256(identity).hexdigest()


def full_layer_groups(geometry, *, native=False) -> tuple[tuple[int, int, tuple[dict, ...]], ...]:
    """Partition oscar_full layers by storage_block_size in deterministic geometry order.

    Returns tuples of (group_index, storage_block_size, layers).
    """
    by_block: dict[int, list[dict]] = {}
    order: list[int] = []
    for layer in geometry:
        if layer["cache_family"] != "oscar_full":
            continue
        block = int(layer["native_block_size" if native else "storage_block_size"])
        if block not in by_block:
            by_block[block] = []
            order.append(block)
        by_block[block].append(layer)
    # Native K and V each consume one vector entry. Keep each scatter
    # list within 32 segments even when a draft FULL layer is present.
    groups = []
    for block in order:
        layers = by_block[block]
        chunk = 16 if native else len(layers)
        for start in range(0, len(layers), chunk):
            groups.append((len(groups), block, tuple(layers[start:start + chunk])))
    return tuple(groups)


def gdn_layer_chunks(geometry, *, max_layers: int = GDN_PACK_MAX_LAYERS) -> tuple[tuple[int, int, str, tuple[dict, ...]], ...]:
    """Partition gdn layers into deterministic chunks of at most max_layers.

    Layers are grouped by (storage_block_size, mamba_cache_mode) so every layer
    in a chunk shares the same logical page mapping. For Qwen3.8-27B (48 GDN
    layers) this produces 3 chunks of 16 layers, matching native AscendStore's
    32-segment scatter-gather load vectors.
    """
    by_kind: dict[tuple[int, str], list[dict]] = {}
    order: list[tuple[int, str]] = []
    for layer in geometry:
        if layer["cache_family"] != "gdn":
            continue
        block = int(layer["storage_block_size"])
        mode = str(layer.get("format", {}).get("mamba_cache_mode", "align"))
        kind = (block, mode)
        if kind not in by_kind:
            by_kind[kind] = []
            order.append(kind)
        by_kind[kind].append(layer)
    chunks = []
    chunk_index = 0
    for block, mode in order:
        layers = by_kind[(block, mode)]
        for start in range(0, len(layers), max_layers):
            chunks.append((chunk_index, block, mode, tuple(layers[start:start + max_layers])))
            chunk_index += 1
    return tuple(chunks)


def group_sink_tokens(layers) -> int:
    """Return the shared sink_tokens count for a FULL layer group (0 if unset)."""
    sinks = {int(layer.get("format", {}).get("sink_tokens", 0) or 0) for layer in layers}
    if len(sinks) > 1:
        raise ValueError(f"FULL layer group disagrees on sink_tokens: {sorted(sinks)}")
    return next(iter(sinks), 0)


def _group_page_hashes(plan: PayloadPlan, block_size: int, layers) -> tuple[str, ...] | None:
    if not plan.page_hashes:
        return None
    pages = dict(plan.page_hashes)
    key = f"block:{block_size}"
    if key in pages:
        return pages[key]
    first = layers[0]["layer_name"]
    if first in pages:
        return pages[first]
    return None


def packed_full_key(namespace: str, rank: int, plan: PayloadPlan, group_index: int,
                    block_size: int, layers, kind: str, logical_page: int = 0) -> str:
    """Key for a layer-packed FULL object: kind in ('packed', 'sink', 'recent', 'swap_full')."""
    if plan.version == 0:
        hashes = _group_page_hashes(plan, block_size, layers)
        if hashes is not None:
            page_hash = hashes[logical_page]
            tail = f"prefix/{kind}/{page_hash}/fg{group_index}"
        else:
            tail = f"{plan.base_key}/fg{group_index}/{kind}/p{logical_page}"
    else:
        tail = f"{plan.base_key}/fg{group_index}/{kind}/p{logical_page}"
    return _digest_key(namespace, rank, tail)


def packed_gdn_key(namespace: str, rank: int, plan: PayloadPlan, chunk_index: int) -> str:
    """Key for a layer-packed GDN chunk (up to GDN_PACK_MAX_LAYERS layers)."""
    return _digest_key(namespace, rank, f"{plan.base_key}/gg{chunk_index}")


def object_key(namespace: str, rank: int, plan: PayloadPlan, layer_index: int,
               family: str, logical_page: int = 0, component: int = 0,
               layer_name: str = "") -> str:
    """Legacy per-layer helper retained for callers/tests referencing single-layer digests."""
    pages = dict(plan.page_hashes)
    if family == "oscar_full" and layer_name in pages:
        tail = f"prefix/page/{pages[layer_name][logical_page]}/l{layer_index}"
    elif family == "oscar_full":
        tail = f"{plan.base_key}/l{layer_index}/p{logical_page}"
    else:
        tail = f"{plan.base_key}/l{layer_index}/s{component}"
    return _digest_key(namespace, rank, tail)


def first_load_page(plan: PayloadPlan, block_size: int) -> int:
    """A restore may only write the suffix after complete, shared HBM pages."""
    if not 0 <= plan.local_tokens < plan.committed_tokens or plan.local_tokens % block_size:
        raise ValueError("restore requires an aligned local prefix and a nonempty suffix")
    return plan.local_tokens // block_size


def payload_key_sets(namespace: str, world_size: int, plan: PayloadPlan, geometry
                     ) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Derive the full inventory and all-rank read set in one hashing pass."""
    geometry = tuple(geometry)
    for layer in geometry:
        if layer["cache_family"] not in ("oscar_full", "gdn"):
            raise ValueError(f"unrecognized offload cache family {layer['cache_family']!r}")
    full_groups = full_layer_groups(geometry, native=plan.native)
    gdn_chunks = gdn_layer_chunks(geometry)
    kind = "native_bf16" if plan.native else ("swap_full" if plan.version else "packed")
    inventory = []
    reads = []
    for rank in range(world_size):
        for group_index, block_size, layers in full_groups:
            count = ceil(plan.committed_tokens / block_size)
            start = first_load_page(plan, block_size) if plan.local_tokens else 0
            first = len(inventory)
            for page in range(count):
                inventory.append(packed_full_key(
                    namespace, rank, plan, group_index, block_size, layers, kind, page))
            if start:
                reads.extend(inventory[first + start:])
            if not plan.native and plan.version == 0:
                if group_sink_tokens(layers) > 0:
                    inventory.append(packed_full_key(
                        namespace, rank, plan, group_index, block_size, layers, "sink", 0))
                inventory.append(packed_full_key(
                    namespace, rank, plan, group_index, block_size, layers, "recent", count - 1))
                if start:
                    # The local first page owns the sink. The tail is external.
                    reads.append(inventory[-1])
        for chunk_index, _, _, _ in gdn_chunks:
            key = packed_gdn_key(namespace, rank, plan, chunk_index)
            inventory.append(key)
            if plan.local_tokens:
                reads.append(key)
    keys = tuple(inventory)
    return keys, tuple(reads) if plan.local_tokens else keys


def expected_keys(namespace: str, world_size: int, plan: PayloadPlan, geometry,
                  *, loading: bool = False) -> tuple[str, ...]:
    inventory, reads = payload_key_sets(namespace, world_size, plan, geometry)
    return reads if loading else inventory


def snapshot_key(session: str, snapshot, committed: int) -> str:
    request = hashlib.sha256(snapshot.request_id.encode()).hexdigest()
    return (f"swap/{session}/{request}/g{snapshot.generation}/v{snapshot.version}"
            f"/e{snapshot.epoch}/n{committed}" + ("/bf16" if getattr(snapshot, "native", False) else ""))


def hash_at(request, tokens: int, hash_block_size: int) -> str:
    """Use native salted/LoRA/multimodal hashes, never a bare token-only key."""
    if tokens <= 0 or tokens % hash_block_size:
        raise ValueError("prefix checkpoint must end at a native hash boundary")
    index = tokens // hash_block_size - 1
    if index >= len(request.block_hashes):
        raise ValueError("prefix checkpoint has not acquired its native block hash")
    value = request.block_hashes[index]
    if isinstance(value, bytes):
        return value.hex()
    if isinstance(value, int):
        return hex(value)[2:]
    raise ValueError("native block hash encoding changed")


def prefix_identity(request, tokens: int, geometry, hash_block_size: int) -> str:
    """Return the existing stable index identity without materializing pages."""
    digest = hash_at(request, tokens, hash_block_size)
    for layer in geometry:
        if layer["cache_family"] != "oscar_full":
            continue
        field = "native_block_size" if getattr(request, "_oscar_native", False) else "storage_block_size"
        if tokens % layer[field]:
            raise ValueError("prefix publication requires a complete physical FULL page")
    return f"prefix/state/{digest}" + ("/bf16" if getattr(request, "_oscar_native", False) else "")


def prefix_plan(request, generation: int, epoch: int, tokens: int, blocks,
                geometry, hash_block_size: int, *, local_tokens: int = 0,
                include_page_hashes: bool = True) -> PayloadPlan:
    from .scheduler import freeze_block_ids
    geometry = tuple(geometry)
    identity = prefix_identity(request, tokens, geometry, hash_block_size)
    native = getattr(request, "_oscar_native", False)
    page_hashes = []
    if include_page_hashes:
        seen_blocks: set[int] = set()
        for layer in geometry:
            if layer["cache_family"] == "oscar_full":
                block = int(layer["native_block_size" if native else "storage_block_size"])
                if block in seen_blocks:
                    continue
                seen_blocks.add(block)
                page_hashes.append((f"block:{block}", tuple(
                    hash_at(request, end, hash_block_size) for end in range(block, tokens + 1, block))))
    return PayloadPlan(request.request_id, generation, 0, epoch, tokens,
                       freeze_block_ids(blocks), identity,
                       tuple(page_hashes), local_tokens, native=native)
