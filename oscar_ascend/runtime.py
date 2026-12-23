"""Concrete AscendC runtime, allocation and per-layer bindings.

Archive #27/#31-49: real operators, module-owned state, physical-page lifetime,
and fixed workspaces. #28/#77/#78: imported only after native initialization.
#86/#97: fingerprinted target rotations and explicit PR draft identity.
#69/#111: NPU-only production; exact BF16 projection and FP32 rotation.
#148: fe0 is the accepted precision baseline. Cluster4 is an explicit
# experimental operator with separate bounded state, never the default route.
#34/#36/#127-129/#140/#142/#145/#155: optional history-query capacity is
# independent of current-only input capacity; ordinary CV, dummy and capture
# retain strict capacity checks. Every buffer is reserved before KV profiling.
#13-20/#148/#164: V4 adds a separate rotated-window format and final-output
# status buffers; old numerical contracts and native GDN storage remain intact.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
import hashlib
import json
import os
from pathlib import Path
import re
import warnings
from typing import Any

from .integration.runtime_api import OscarReadinessError
from .lifecycle import SnapshotLayout
from .request_window_storage import RequestWindowLayout, FixedWindowMap, INVALID_TAG

# Archive #144: mirrored by oscar_attention_launch.h and checked in contracts.
from .ops.cv_dispatch import ATTENTION_QUERY_ROWS
ATTENTION_KV_ROWS = 256

# Explicit experimental bundle only. Capability presence is not device/graph
# acceptance; the serving presets do not enable this unqualified layout.
REQUEST_WINDOW_CAPABILITIES = frozenset({
    "rotate_clip_store_request_window_out", "attention_request_window_decode_out",
    "attention_request_window_decode_q1_out", "attention_request_window_out",
    "attention_request_window_balanced_out", "attention_request_window_cluster4_out",
    "attention_request_window_cluster16_out",
})


def canonical_rotation_name(name: str) -> str | None:
    """Qwen3.5 multimodal wrapper prefixes do not alter layer identity."""
    target = re.search(r"(?:^|\.)model\.layers\.(\d+)\.self_attn\.attn$", name)
    if target:
        return f"model.layers.{int(target[1])}.self_attn.attn"
    if re.search(r"(?:^|\.)mtp\.layers\.\d+\.self_attn\.attn$", name):
        return None
    raise OscarReadinessError(f"unrecognized target/draft FULL layer identity: {name}")


@dataclass(frozen=True)
class WorkspaceGeometry:
    tokens: int
    query_heads: int
    kv_heads: int
    head_dim: int
    # Capacity multiplier, not the per-call split count. Small captured token
    # shapes can use otherwise idle arena rows without enlarging this budget.
    splits: int = 1
    cube_cores: int = 1
    history_cluster_size: int = 1
    # None preserves every existing allocation. This limits current query rows
    # processed by historical CV, never the number of cached historical tokens.
    history_token_capacity: int | None = None
    # #148/#154: independent bounded pipeline arena, never the old C4 size.
    c4_member_pipeline: bool = False
    c16_member_pipeline: bool = False
    c16_l1_reuse: bool = False
    aligned_math: bool = False
    official_math: bool = False

    def __post_init__(self):
        dimensions = (self.tokens, self.query_heads, self.kv_heads, self.head_dim,
                      self.splits, self.cube_cores, self.history_cluster_size)
        if any(type(x) is not int or x <= 0 for x in dimensions):
            raise ValueError("workspace dimensions must be positive integers")
        if self.history_token_capacity is not None and (
                type(self.history_token_capacity) is not int or
                not 1 <= self.history_token_capacity <= self.tokens):
            raise ValueError("history token capacity must be an integer in [1,input capacity]")
        if self.query_heads % self.kv_heads or self.query_heads // self.kv_heads > 16:
            raise ValueError("CV query grouping requires integral GQA ratio <= 16")
        if self.head_dim not in (64, 128, 256) or self.splits > 32 or self.cube_cores > 32:
            raise ValueError("unsupported CV workspace geometry")
        if self.history_cluster_size not in (1, 4, 16):
            raise ValueError("history cluster size must be 1, 4 or 16")
        if type(self.c4_member_pipeline) is not bool:
            raise ValueError("C4 member pipeline must be an explicit boolean")
        if self.c4_member_pipeline and self.history_cluster_size not in (4, 16):
            raise ValueError("C4 member pipeline requires a cluster workspace")
        if type(self.c16_member_pipeline) is not bool:
            raise ValueError("C16 member pipeline must be an explicit boolean")
        if self.c16_member_pipeline and self.history_cluster_size != 16:
            raise ValueError("C16 member pipeline requires a C16 workspace")
        if type(self.c16_l1_reuse) is not bool:
            raise ValueError("C16 L1 reuse must be an explicit boolean")
        if self.c16_l1_reuse and self.history_cluster_size != 16:
            raise ValueError("C16 L1 reuse requires a C16 workspace")
        if type(self.official_math) is not bool or (self.official_math and not self.aligned_math):
            raise ValueError("official math requires explicit aligned BF16 buffers")

    @property
    def history_tokens(self):
        return self.tokens if self.history_token_capacity is None else self.history_token_capacity

    @property
    def task_count(self):
        # Current-only still prepares/guards three S1 sources for every input
        # row. CV can reinterpret the same arena using its bounded split count.
        return max(self.tokens, self.history_tokens * self.splits) * self.kv_heads * 3

    def splits_for_tokens(self, tokens: int) -> int:
        """Choose parallelism from captured shape and measured Cube count.

        Archive #34/#36/#70-73: no seq_len readback, length-based route switch
        or new decode-only allocation. The same shape always chooses the same
        S. A partition's cv_shape_tokens can retain the original larger input
        shape even though its live CV rows are smaller. partial_views validates
        those live rows against the bounded history arena before any CV call.
        """
        if type(tokens) is not int or not 1 <= tokens <= self.tokens:
            raise ValueError(f"active tokens must be in [1,{self.tokens}]")
        query_tile = ATTENTION_QUERY_ROWS // (self.query_heads // self.kv_heads)
        groups = ((tokens + query_tile - 1) // query_tile) * self.kv_heads
        cube_parallelism = (self.cube_cores + groups - 1) // groups
        arena_limit = self.history_tokens * self.splits // tokens
        return max(1, min(32, cube_parallelism, arena_limit))

    @property
    def cv_bytes(self):
        if self.history_cluster_size == 16:
            # Same bounded GM layout as the independent C16 kernel: sixteen
            # Q/FP32 state groups share one KV tile. This arena is allocated
            # once per device, then sequentially reused by all FULL layers.
            m, b, d = ATTENTION_QUERY_ROWS, ATTENTION_KV_ROWS, self.head_dim
            base = ((16 * m + 2 * b + m + 16 * m) * d
                    + m * b + 16 * 2 * m) * 4
            if self.c16_l1_reuse:
                # Single B1 and sixteen score/P tiles; count the additional
                # fixed arena during native KV profiling, never after it.
                base += (2 * b * d + 15 * m * b) * 4
            elif self.c16_member_pipeline:
                base += (2 * b * d + m * b) * 4
            return self.cube_cores * base
        if self.history_cluster_size == 4:
            # Original Q buffer holds group0; extra3 Q +4 FP32 accumulators
            # and4 independent max/sum arrays. Independent of history length.
            base = (1664 * self.head_dim + 33792) * 4
            if self.c4_member_pipeline:
                # Second KV256 pair and second Q128 x KV256 score/P slot.
                base += (2 * ATTENTION_KV_ROWS * self.head_dim
                         + ATTENTION_QUERY_ROWS * ATTENTION_KV_ROWS) * 4
            return self.cube_cores * base
        # Archive #71/#144, D.4: bounded Q128/KV256; acc stays in Vector UB.
        m, b = ATTENTION_QUERY_ROWS, ATTENTION_KV_ROWS
        return self.cube_cores * ((2 * m + 2 * b) * self.head_dim + m * b) * 4

    @property
    def buffer_bytes(self):
        """Exact allocation ledger; shared current-only buffers keep input size."""
        n, c = self.tokens, self.history_tokens
        h, k, d, p = self.query_heads, self.kv_heads, self.head_dim, 3 * self.splits
        return {
            "query_rot": c * h * d * (2 if self.aligned_math else 4),
            **({"query_rot_bf16": (n if self.official_math else c)*h*d*2, "key_rot_bf16": n*k*d*2,
                "value_rot_bf16": n*k*d*2} if self.aligned_math else {}),
            **({"final_status": n*h*4, "final_lse": n*h*4,
                "centered_key_bf16": n*k*d*2} if self.official_math else {}),
            "query_input": n * h * d * 2,
            "key_input": n * k * d * 2,
            "value_input": n * k * d * 2,
            "partial": c * h * p * d * 4,
            "partial_lse": c * h * p * 4,
            "output": c * h * d * 4,
            "lse": n * h * 4,
            "merge_status": n * h * 4,
            "rotate_status": n * h * 4,
            "store_status": n * k * 4,
            "tasks": self.task_count * 16 * 8,
            "attention_status": self.task_count * 2 * 4,
            "positions": n * 8,
            "slots": n * 8,
            "cv": self.cv_bytes,
            "cluster_stats": self.cube_cores * 8 * 8 if self.history_cluster_size in (4, 16) else 0,
        }

    @property
    def total_bytes(self):
        return sum(self.buffer_bytes.values())


class GraphWorkspace:
    """One stream-ordered scratch arena reused across sequential FULL layers."""
    def __init__(self, geometry: WorkspaceGeometry, device):
        import torch
        if torch.device(device).type != "npu":
            raise OscarReadinessError("production graph workspace requires NPU")
        self.geometry = geometry
        n, h, d, p = geometry.tokens, geometry.query_heads, geometry.head_dim, 3 * geometry.splits
        c = geometry.history_tokens
        self.query_rot = torch.empty((c, h, d), dtype=torch.bfloat16 if geometry.aligned_math else torch.float32, device=device)
        # qkv.split leaves a strided value projection in the native model.
        # Back (query_input, key_input) and (query_rot_bf16, key_rot_bf16) with
        # contiguous [(H+Hk)*N, D] slabs at zero extra byte cost so Q and
        # centered K can share one [7*N, D] @ R_k GEMM without extra HBM.
        self._qk_input_arena = torch.empty(((h + geometry.kv_heads) * n, d), dtype=torch.bfloat16, device=device)
        self.query_input = self._qk_input_arena[:n * h].view(n, h, d)
        self.key_input = self._qk_input_arena[n * h:].view(n, geometry.kv_heads, d)
        self.value_input = torch.empty_like(self.key_input)
        if geometry.official_math:
            self._qk_rot_arena = torch.empty(((h + geometry.kv_heads) * n, d), dtype=torch.bfloat16, device=device)
            self.query_rot_bf16 = self._qk_rot_arena[:n * h].view(n, h, d)
            self.key_rot_bf16 = self._qk_rot_arena[n * h:].view(n, geometry.kv_heads, d)
        else:
            self._qk_rot_arena = None
            self.query_rot_bf16 = (torch.empty((c, h, d), dtype=torch.bfloat16, device=device)
                                   if geometry.aligned_math else None)
            self.key_rot_bf16 = torch.empty_like(self.key_input) if geometry.aligned_math else None
        self.value_rot_bf16 = torch.empty_like(self.key_input) if geometry.aligned_math else None
        self.centered_key_bf16 = torch.empty_like(self.key_input) if geometry.official_math else None
        self.final_status = torch.empty((n,h),dtype=torch.int32,device=device) if geometry.official_math else None
        self.final_lse = torch.empty((n,h),dtype=torch.float32,device=device) if geometry.official_math else None
        self.partial = torch.empty((c, h, p, d), dtype=torch.float32, device=device)
        self.partial_lse = torch.empty((c, h, p), dtype=torch.float32, device=device)
        self.output = torch.empty((c, h, d), dtype=torch.float32, device=device)
        # Current-only writes validated LSE and reuses rotate_status for its
        # widened native LSE; these status/LSE tensors require all input rows.
        self.lse = torch.empty((n, h), dtype=torch.float32, device=device)
        self.merge_status = torch.empty((n, h), dtype=torch.int32, device=device)
        self.rotate_status = torch.empty((n, h), dtype=torch.int32, device=device)
        self.store_status = torch.empty((n, geometry.kv_heads), dtype=torch.int32, device=device)
        self.tasks = torch.empty((geometry.task_count, 16), dtype=torch.int64, device=device)
        self.attention_status = torch.empty((geometry.task_count, 2), dtype=torch.int32, device=device)
        self.positions = torch.empty((n,), dtype=torch.int64, device=device)
        self.slots = torch.empty((n,), dtype=torch.int64, device=device)
        self.cv = torch.empty((geometry.cv_bytes,), dtype=torch.uint8, device=device)
        self.cluster_stats = (torch.empty((geometry.cube_cores, 8), dtype=torch.int64, device=device)
                              if geometry.history_cluster_size in (4, 16) else None)

    def validate(self, tokens, heads, kv_heads, dim):
        """Validate live ordinary CV rows, including dummy/capture rows."""
        self._validate_capacity(tokens, heads, kv_heads, dim, self.geometry.history_tokens)

    def validate_current_only(self, tokens, heads, kv_heads, dim):
        """Capacity check for a caller that separately proves zero history.

        This does not establish routing eligibility. The dispatcher retains
        eager/origin, metadata-context, slot and padding guards, and validates
        any historical prefix using validate() before executing that prefix.
        """
        self._validate_capacity(tokens, heads, kv_heads, dim, self.geometry.tokens)

    def _validate_capacity(self, tokens, heads, kv_heads, dim, capacity):
        g = self.geometry
        if (type(tokens) is not int or not 1 <= tokens <= capacity or
                (heads, kv_heads, dim) != (g.query_heads, g.kv_heads, g.head_dim)):
            raise OscarReadinessError(
                f"OSCAR fixed workspace mismatch: tokens={tokens}/{capacity}, "
                f"Hq/Hkv/D={(heads, kv_heads, dim)}/{(g.query_heads, g.kv_heads, g.head_dim)}")

    @cached_property
    def _workspace_storages(self):
        import torch
        # GraphWorkspace owns fixed allocations for its lifetime. A non-contiguous
        # projection that aliases any of them needs its original snapshot.
        return {t.untyped_storage().data_ptr() for t in vars(self).values()
                if torch.is_tensor(t)}

    def _strided_rotation_input(self, view, destination):
        import torch
        # Target TP4 split K/V: each physical row contains an aligned D256
        # slice of a wider QKV allocation. The singleton head has no stride
        # constraint. Expanded, interleaved and workspace-backed rows use a copy.
        if (view.shape[1:] != (1, 256) or view.dtype != torch.bfloat16
                or view.device != destination.device or view.stride(2) != 1
                or view.stride(0) < 256 or view.stride(0) % 16
                or view.storage_offset() % 16
                or view.untyped_storage().data_ptr() in self._workspace_storages):
            return False
        if view.device.type == "npu":
            import torch_npu
            # CANN aclFormat ABI. get_npu_format also works on torch_npu
            # releases that don't expose the Python Format enum.
            return int(torch_npu.get_npu_format(view)) == 2  # ACL_FORMAT_ND
        return True

    def projection(self, tensor, destination, tokens, heads, dim, *, allow_strided=False):
        view = tensor.view(tokens, heads, dim)
        if view.is_contiguous() or (allow_strided and self._strided_rotation_input(view, destination)):
            return view
        destination[:tokens].copy_(view)
        return destination[:tokens]

    def partial_views(self, tokens, splits):
        """Reinterpret fixed flat arenas for this graph's static split count."""
        g = self.geometry
        if (type(tokens) is not int or type(splits) is not int or
                not 1 <= tokens <= g.history_tokens or not 1 <= splits <= 32 or
                tokens * splits > g.history_tokens * g.splits):
            raise OscarReadinessError("attention splits exceed the preallocated workspace")
        rows = tokens * g.query_heads * 3 * splits
        partial = self.partial.view(-1)[:rows * g.head_dim].view(
            tokens, g.query_heads, 3 * splits, g.head_dim)
        lse = self.partial_lse.view(-1)[:rows].view(tokens, g.query_heads, 3 * splits)
        return partial, lse


@dataclass(frozen=True)
class LayerState:
    raw: Any
    packed: Any
    spec: Any
    snapshots: SnapshotLayout | RequestWindowLayout
    window_key: Any
    window_value: Any
    window_tags: Any
    rotation_k: Any
    rotation_v: Any
    rotation_k_transpose: Any
    rotation_v_transpose: Any
    hadamard: bool
    num_blocks: int
    workspace: GraphWorkspace
    cache_format: str = "canonical_v1"
    window_map: Any = None
    window_status: Any = None
    rotation_v_nz: Any = None
    rotation_v_bf16: Any = None
    rotation_k_bf16: Any = None
    key_mean_bf16: Any = None
    key_clip_ratio: float | None = None
    attention_counters: Any = None
    is_identity_rotation: bool = False
    v_pre_rotated: bool = False


@dataclass(frozen=True)
class RequestWindowSidecar:
    layout: RequestWindowLayout
    raw: Any
    key: Any
    value: Any
    tags: Any
    status: Any


class AscendRuntimeProvider:
    """Production provider installed lazily by the external plugin factory."""
    def __init__(self, config=None):
        path = Path(os.environ.get("OSCAR_TARGET_CONFIG", Path(__file__).resolve().parents[1] / "configs/target.json"))
        self.config = dict(config) if config is not None else json.loads(path.read_text())
        self._request_windows = self.config.get("experimental_request_windows", False)
        if type(self._request_windows) is not bool:
            raise OscarReadinessError("experimental_request_windows must be an explicit boolean")
        self._history_token_capacity = self.config.get("history_token_capacity")
        if self._history_token_capacity is not None and (
                type(self._history_token_capacity) is not int or self._history_token_capacity <= 0):
            raise OscarReadinessError("history token capacity must be an explicit positive integer or None")
        if type(self.config.get("experimental_history_reuse", False)) is not bool:
            raise OscarReadinessError("experimental_history_reuse must be an explicit boolean")
        if type(self.config.get("experimental_fast_unpack", False)) is not bool:
            raise OscarReadinessError("experimental_fast_unpack must be an explicit boolean")
        if type(self.config.get("experimental_mixed_cv", False)) is not bool:
            raise OscarReadinessError("experimental_mixed_cv must be an explicit boolean")
        if type(self.config.get("experimental_striped_cache", False)) is not bool:
            raise OscarReadinessError("experimental_striped_cache must be an explicit boolean")
        if type(self.config.get("experimental_current_only", False)) is not bool:
            raise OscarReadinessError("experimental_current_only must be an explicit boolean")
        for flag in ("experimental_first_mtp_current_fia", "experimental_compact_later_mtp",
                     "experimental_mixed_decode_split", "experimental_decode_bundle",
                     "experimental_quantization_bundle", "experimental_c4_member_pipeline",
                     "experimental_mdl_decode", "experimental_hybrid_l1_decode",
                     "experimental_c16_member_pipeline", "experimental_c16_l1_reuse",
                     "experimental_prepare_reuse", "experimental_bf16_attention", "experimental_aligned_math", "experimental_c16_tuned", "experimental_official_math", "experimental_cluster_finite_fastpath"):
            if type(self.config.get(flag, False)) is not bool:
                raise OscarReadinessError(f"{flag} must be an explicit boolean")
        if self.config.get("experimental_fast_unpack", False) and not self.config.get("experimental_history_reuse", False):
            raise OscarReadinessError("fast unpack requires explicit candidate history configuration")
        if self.config.get("experimental_mixed_cv", False) and not (
                self.config.get("experimental_fast_unpack", False) and
                self.config.get("experimental_history_reuse", False)):
            raise OscarReadinessError("mixed CV requires explicit fast/history candidate configuration")
        if self.config.get("experimental_striped_cache", False) and not (
                self.config.get("experimental_mixed_cv", False) and
                self.config.get("experimental_fast_unpack", False) and
                self.config.get("experimental_history_reuse", False)):
            raise OscarReadinessError("striped cache requires explicit mixed/fast/history candidate configuration")
        if self.config.get("experimental_bf16_attention", False) and not (
                self.config.get("experimental_decode_bundle", False) and
                self.config.get("experimental_c4_member_pipeline", False) and
                self.config.get("experimental_c16_l1_reuse", False) and not self._request_windows):
            raise OscarReadinessError("BF16 attention requires the complete physical-page candidate bundle")
        if self.config.get("experimental_aligned_math",False) and not self.config.get("experimental_bf16_attention",False):
            raise OscarReadinessError("aligned math requires BF16 attention")
        if self.config.get("experimental_c16_tuned",False) and not self.config.get("experimental_aligned_math",False):
            raise OscarReadinessError("timer-directed C16 requires aligned BF16 attention")
        if self.config.get("experimental_official_math",False) and not self.config.get("experimental_aligned_math",False):
            raise OscarReadinessError("official math requires the aligned BF16 codec")
        if self.config.get("experimental_cluster_finite_fastpath",False) and not self.config.get("experimental_official_math",False):
            raise OscarReadinessError("cluster finite fastpath requires official BF16 math")
        from .ops.cv_dispatch import validate_attention_bundle
        try:
            validate_attention_bundle(self.config)
        except ValueError as error:
            raise OscarReadinessError(str(error)) from error
        self._cache_format = ("striped_rotated_fp32_v3" if self.config.get("experimental_official_math",False) else "striped_fp32_v2" if self.config.get("experimental_aligned_math",False) else "striped_v1" if self.config.get("experimental_striped_cache", False)
                              else "canonical_v1")
        if self.config.get("experimental_decode_bundle", False) and self._cache_format not in ("striped_v1", "striped_fp32_v2", "striped_rotated_fp32_v3"):
            raise OscarReadinessError("decode bundle requires the explicit striped cache bundle")
        if self.config.get("experimental_mdl_decode", False) and not self.config.get("experimental_decode_bundle", False):
            raise OscarReadinessError("MDL decode requires the explicit decode bundle")
        if self.config.get("experimental_hybrid_l1_decode", False) and not self.config.get("experimental_mdl_decode", False):
            raise OscarReadinessError("hybrid L1 decode requires the explicit MDL decode bundle")
        if self.config.get("experimental_c16_member_pipeline", False) and not (
                self.config.get("experimental_decode_bundle", False) and
                self.config.get("experimental_mixed_cv", False)):
            raise OscarReadinessError("C16 member pipeline requires the mixed striped decode bundle")
        if self.config.get("experimental_c16_l1_reuse", False) and not (
                self.config.get("experimental_decode_bundle", False) and
                self.config.get("experimental_mixed_cv", False)):
            raise OscarReadinessError("C16 L1 reuse requires the mixed striped decode bundle")
        if self.config.get("experimental_mdl_decode", False) and self._request_windows:
            raise OscarReadinessError("MDL decode requires physical-page snapshots; request-window MDL reader is not qualified")
        if self.config.get("experimental_c16_member_pipeline", False) and self._request_windows:
            raise OscarReadinessError("C16 member pipeline requires physical-page snapshots")
        if self.config.get("experimental_c16_l1_reuse", False) and self._request_windows:
            raise OscarReadinessError("C16 L1 reuse requires physical-page snapshots")
        if self.config.get("experimental_c4_member_pipeline", False) and not self.config.get("experimental_decode_bundle", False):
            raise OscarReadinessError("C4 member pipeline requires the explicit decode bundle")
        if self.config.get("experimental_mixed_decode_split", False) and not self.config.get("experimental_decode_bundle", False):
            raise OscarReadinessError("mixed decode partition requires the optimized decoder bundle")
        if self.config.get("experimental_mixed_decode_split", False) and not self.config.get("experimental_first_mtp_current_fia", False):
            raise OscarReadinessError("mixed decode partition requires the qualified first-MTP current path")
        if self._request_windows:
            if self._cache_format not in ("striped_v1", "striped_fp32_v2"):
                raise OscarReadinessError("request windows require the explicit striped candidate bundle")
            if self.config.get("experimental_decode_bundle") is not True:
                raise OscarReadinessError("request windows require the complete decode reader bundle")
            if self.config.get("scheduler_cls") is not None:
                raise OscarReadinessError("request windows retain the native scheduler without a custom scheduler_cls")
            if self._history_token_capacity is not None:
                raise OscarReadinessError("request windows use actual native token capacity, without a history override")
            if (self.config.get("experimental_bounded_whole_prefill", False) or
                    self.config.get("experimental_whole_prefill", False)):
                raise OscarReadinessError("request windows cannot enable a whole-prefill budget policy")
            request_capacity = self.config.get("max_num_seqs")
            if type(request_capacity) is not int or not 1 <= request_capacity <= 128:
                raise OscarReadinessError("request-window owner kernel requires max_num_seqs in [1,128]")
            if (type(self.config.get("max_model_len")) is not int or
                    not 1 <= self.config["max_model_len"] <= 1 << 31):
                raise OscarReadinessError("request-window tag writer supports up to 31 logical position bits")
            self._cache_format = "striped_request_window_v1"
        self._request_window_config = self._window_config_signature() if self._request_windows else None
        self._request_window_layers: dict[str, RequestWindowSidecar] = {}
        self._request_window_binding = None
        self._request_window_leases = None
        self._request_window_stream = None
        self._request_window_runner = None
        self._request_window_prep_runner = None
        self._request_windows_sealed = False
        self._ready = False
        self.layers: dict[str, LayerState] = {}
        self.workspaces: dict[tuple, GraphWorkspace] = {}
        self.rotations: dict[tuple, dict] = {}
        self.hybrid_rotations: dict[tuple, dict] = {}
        self.bf16_rotations: dict[tuple, dict] = {}
        self.bf16_key_rotations: dict[tuple, dict] = {}
        self.bf16_key_means: dict[tuple, dict] = {}
        self.device_cores: dict[str, int] = {}
        self.ops = None

    def assert_ready(self):
        if (type(self.config.get("experimental_request_windows", False)) is not bool or
                self.config.get("experimental_request_windows", False) != self._request_windows):
            raise OscarReadinessError("request-window storage changed after runtime construction")
        if self.config.get("experimental_striped_cache", False) != self._cache_format.startswith("striped_"):
            raise OscarReadinessError("cache format changed after runtime construction")
        if self._request_windows and self._window_config_signature() != self._request_window_config:
            raise OscarReadinessError("request-window geometry changed after runtime construction")
        if self._ready:
            return
        from .ops.loader import require_production_ops, require_capabilities
        devices = self.config.get("devices")
        if not isinstance(devices, list) or not devices:
            raise OscarReadinessError("configs/target.json must select current-task devices before NPU initialization")
        if "device_ids" in self.config:
            from tools.device_config import resolve_visible_devices
            try:
                selected = resolve_visible_devices(
                    self.config["tensor_parallel_size"], self.config["data_parallel_size"],
                    os.environ, self.config["device_ids"])
            except ValueError as exc:
                raise OscarReadinessError(f"invalid worker device selection: {exc}") from exc
            matches = selected == devices
        else:
            matches = os.environ.get("ASCEND_RT_VISIBLE_DEVICES") == ",".join(map(str, devices))
        if not matches:
            raise OscarReadinessError("visible NPU selection does not match the current target configuration")
        require_production_ops()
        from .ops.cv_dispatch import (cluster_optimization_mask, CLUSTER_PERF_CV_OPS,
                                     CLUSTER_PIPELINE_CV_MAP, C4_RESIDENT_CV_OP)
        if self.config.get("experimental_cluster_lazy_acc_init", False):
            require_capabilities(set(CLUSTER_PIPELINE_CV_MAP.values()))
        if self.config.get("experimental_c4_resident_kv", False):
            require_capabilities({C4_RESIDENT_CV_OP})
        if cluster_optimization_mask(self.config):
            require_capabilities(CLUSTER_PERF_CV_OPS)
        if self.config.get("experimental_merge_bf16_output", False):
            require_capabilities({"merge_lse_bf16_out"})
        if self.config.get("experimental_cluster_finite_fastpath", False):
            from .ops.cv_dispatch import CLUSTER_FINITE_CV_OPS
            require_capabilities(CLUSTER_FINITE_CV_OPS)
        if self.config.get("experimental_official_math", False):
            from .ops.cv_dispatch import OFFICIAL_CV_OPS
            from .attention_options import writer_selection
            require_capabilities({writer_selection(self.config)})
            require_capabilities(OFFICIAL_CV_OPS | {"prepare_official_attention_tasks_out", "copy_validate_current_out"})
        if self.config.get("experimental_aligned_math", False):
            from .ops.cv_dispatch import ALIGNED_CV_OPS
            require_capabilities(ALIGNED_CV_OPS | {"store_aligned_int2_out", "copy_validate_bf16_query_out"})
        if self.config.get("experimental_bf16_attention", False):
            from .ops.cv_dispatch import BF16_CV_OPS
            require_capabilities(BF16_CV_OPS)
        if self.config.get("experimental_quantization_bundle", False):
            from .ops.loader import require_capabilities
            require_capabilities({"rotate_vector_init_out"})
        if self.config.get("experimental_history_reuse", False):
            from .ops.loader import require_capabilities
            require_capabilities({"attention_cv_cluster4_out", "attention_cv_q1_out"})
        if self.config.get("experimental_fast_unpack", False):
            from .ops.cv_dispatch import FAST_CV_OPS
            require_capabilities(FAST_CV_OPS)
        if self.config.get("experimental_mixed_cv", False):
            from .ops.cv_dispatch import MIXED_CV_OPS
            require_capabilities(MIXED_CV_OPS)
        if self._cache_format.startswith("striped_"):
            from .ops.cv_dispatch import STRIPED_CV_OPS
            require_capabilities(STRIPED_CV_OPS | {"rotate_clip_store_striped_out"})
        if self.config.get("experimental_current_only", False):
            from .ops.loader import require_capabilities
            require_capabilities({"copy_validate_current_out"})
        if self.config.get("experimental_decode_bundle", False):
            from .ops.cv_dispatch import DECODE_BUNDLE_OPS
            require_capabilities(DECODE_BUNDLE_OPS)
        if self.config.get("experimental_mdl_decode", False):
            from .ops.cv_dispatch import MDL_DECODE_CV_OPS
            require_capabilities(MDL_DECODE_CV_OPS)
        if self.config.get("experimental_hybrid_l1_decode", False):
            from .ops.cv_dispatch import HYBRID_L1_DECODE_CV_OP
            require_capabilities({HYBRID_L1_DECODE_CV_OP})
        if self.config.get("experimental_c16_member_pipeline", False):
            from .ops.cv_dispatch import C16_MEMBER_PIPELINE_CV_OP
            require_capabilities({C16_MEMBER_PIPELINE_CV_OP})
        if self.config.get("experimental_c16_l1_reuse", False):
            from .ops.cv_dispatch import C16_L1_REUSE_CV_OP
            require_capabilities({C16_L1_REUSE_CV_OP})
        if self.config.get("experimental_c4_member_pipeline", False):
            from .ops.cv_dispatch import MEMBER_PIPELINE_CV_OP
            require_capabilities({MEMBER_PIPELINE_CV_OP})
            if self._request_windows:
                from .integration.cache_storage_ops import REQUEST_MEMBER_PIPELINE_CV_OP
                require_capabilities({REQUEST_MEMBER_PIPELINE_CV_OP})
        if self._request_windows:
            from .ops.loader import require_capabilities
            require_capabilities(REQUEST_WINDOW_CAPABILITIES)
        import torch
        if not torch.npu.is_available():
            raise OscarReadinessError("OSCAR production requires an available NPU")
        self.ops = torch.ops.oscar_ascend_ops
        if os.environ.get("OSCAR_INTERNAL_BREAKDOWN_DIR"):
            from .internal_breakdown import wrap_ops
            self.ops = wrap_ops(self.ops)
        self._ready = True
        import sys
        from .opt_log import BRANCH_TAG, emit_opt_once
        ext_mod = sys.modules.get("_oscar_ascend_ops")
        cpp_opt_level = (
            int(ext_mod.kernel_opt_level())
            if ext_mod is not None and hasattr(ext_mod, "kernel_opt_level")
            else 0
        )
        emit_opt_once(
            "OPT_SUITE_ACTIVE",
            branch=BRANCH_TAG,
            guard_copy_elim=True,
            mtp_identity_bypass=True,
            batch_page_zero=True,
            mtp_fused_discard=True,
            current_only_prepare_reuse=True,
            host_fastpath=True,
            cpp_kernels_v2=cpp_opt_level >= 2,
            wv_weight_fusion=True,
            qk_fused_rotation=True,
        )
        if cpp_opt_level >= 2:
            emit_opt_once(
                "OPT_CPP_KERNELS_V2",
                kernel_opt_level=cpp_opt_level,
                unpack_fast=True,
                task_min_tile_align=True,
                empty_split_shortcircuit=True,
                merge_batched_dma=True,
                quant_recip_mul=True,
            )

    def get_impl_cls(self):
        from .integration.impl import OscarAttentionImpl
        return OscarAttentionImpl

    @property
    def request_windows_enabled(self):
        return self._request_windows

    def _window_config_signature(self):
        return tuple(self.config[name] for name in
                     ("max_num_seqs", "sink_tokens", "recent_tokens", "max_model_len")) + (
            self.config["speculative_config"]["num_speculative_tokens"],)

    def _allocate_request_window_sidecar(self, layout):
        """Called inside native Attention construction and model memory profiler."""
        import torch
        device = torch.device("npu", torch.npu.current_device())
        raw = torch.empty(layout.required_bytes, dtype=torch.uint8, device=device)
        key, value, tags = layout.views(raw)
        tags.fill_(INVALID_TAG)
        status = torch.zeros(layout.max_num_seqs, dtype=torch.int32, device=device)
        return RequestWindowSidecar(layout, raw, key, value, tags, status)

    def _allocate_request_window_map(self, layout):
        import torch
        device = torch.device("npu", torch.npu.current_device())
        host = torch.empty(layout.map_shape, dtype=torch.int64, device="cpu", pin_memory=True)
        target = torch.empty(layout.map_shape, dtype=torch.int64, device=device)
        host[:, 0].fill_(-1); host[:, 1].zero_()
        target.copy_(host, non_blocking=False)  # initialization only
        self._request_window_stream = torch.npu.current_stream()
        return FixedWindowMap(layout, host, target)

    def register_request_window_layer(self, layer):
        """The native Attention has already registered its exact layer identity."""
        if not self._request_windows:
            return
        if self._request_windows_sealed:
            raise OscarReadinessError("FULL layer registered after request-window budget was sealed")
        name = layer.layer_name
        canonical_rotation_name(name)
        if name in self._request_window_layers:
            raise OscarReadinessError(f"request-window layer registered twice: {name}")
        impl = layer.impl
        if getattr(impl, "provider", None) is not self or impl.head_size != 256:
            raise OscarReadinessError("request windows require the actual OSCAR D256 FULL layer")
        layout = RequestWindowLayout.from_config(self.config, num_kv_heads=impl.num_kv_heads,
                                                head_dim=impl.head_size)
        sidecar = self._allocate_request_window_sidecar(layout)
        if self._request_window_binding is None:
            self._request_window_binding = self._allocate_request_window_map(layout)
            self._request_window_leases = layout.make_leases()
        elif (self._request_window_binding.layout.map_shape != layout.map_shape or
              self._request_window_binding.layout.position_bits != layout.position_bits):
            raise OscarReadinessError("FULL request-window identity geometry differs across layers")
        self._request_window_layers[name] = sidecar

    def seal_request_windows(self, runner):
        """After target + draft load: verify coverage, never allocate missing layers."""
        if not self._request_windows:
            return
        from .plugin import (request_window_runner_hooks_present,
                             request_window_scheduler_hooks_present)
        if not request_window_runner_hooks_present(runner):
            raise OscarReadinessError("request-window runner lifecycle hooks are incomplete")
        cache, parallel = runner.vllm_config.cache_config, runner.vllm_config.parallel_config
        scheduler_config = runner.vllm_config.scheduler_config
        scheduler = scheduler_config.get_scheduler_cls()
        selected_scheduler = f"{scheduler.__module__}.{scheduler.__qualname__}"
        if (scheduler_config.scheduler_cls is not None or
                self.config.get("scheduler_cls") is not None or
                selected_scheduler not in {
                    "vllm.v1.core.sched.scheduler.Scheduler",
                    "vllm.v1.core.sched.async_scheduler.AsyncScheduler"} or
                not request_window_scheduler_hooks_present(scheduler)):
            raise OscarReadinessError("request windows require the native scheduler and complete preemption notification hooks")
        if (runner.vllm_config.scheduler_config.max_num_seqs != self.config["max_num_seqs"] or
                runner.model_config.max_model_len != self.config["max_model_len"]):
            raise OscarReadinessError("native request or logical position capacity differs from sidecar reservation")
        if cache.enable_prefix_caching is not False or cache.mamba_cache_mode != "none":
            raise OscarReadinessError("request windows require prefix caching disabled and Mamba mode none")
        if (runner.vllm_config.kv_transfer_config is not None or
                getattr(runner.vllm_config, "ec_transfer_config", None) is not None) or any(
                getattr(parallel, name, 1) != 1 for name in
                ("pipeline_parallel_size", "data_parallel_size", "prefill_context_parallel_size", "decode_context_parallel_size")):
            raise OscarReadinessError("request-window publication requires local TP with PP/DP/CP=1")
        if getattr(parallel, "enable_dbo", False):
            raise OscarReadinessError("request-window publication has no DBO stream contract")
        if runner.use_async_scheduling and runner.prepare_inputs_event is None:
            raise OscarReadinessError("async request-window publication lacks native input-prep event")
        context = runner.compilation_config.static_forward_context
        expected = {name for name, layer in context.items()
                    if getattr(getattr(layer, "impl", None), "provider", None) is self}
        if not expected or expected != set(self._request_window_layers):
            raise OscarReadinessError("registered FULL layer sidecars do not cover native target/draft layers")
        if (runner.vllm_config.speculative_config is not None and
                not any(canonical_rotation_name(name) is None for name in expected)):
            raise OscarReadinessError("native MTP FULL layer has no pre-profile request-window sidecar")
        self._request_window_runner = runner
        self._request_windows_sealed = True

    def begin_request_window_input_prep(self, runner):
        if not self._request_windows:
            return
        if (not self._request_windows_sealed or runner is not self._request_window_runner or
                self._request_window_prep_runner is not None):
            raise OscarReadinessError("request-window input-prep scope is missing or reentrant")
        self._request_window_prep_runner = runner

    def end_request_window_input_prep(self, runner):
        if self._request_windows:
            if self._request_window_prep_runner is not runner:
                raise OscarReadinessError("request-window input-prep ownership changed")
            self._request_window_prep_runner = None

    def publish_request_window_map(self, runner, scheduler_output):
        """After native condense/reorder, inside its protected input-prep scope."""
        if not self._request_windows:
            return
        if self._request_window_prep_runner is not runner:
            raise OscarReadinessError("request-window map publication requires native input-prep scope")
        import torch
        if torch.npu.current_stream() != self._request_window_stream:
            raise OscarReadinessError("request-window map changed compute stream without an event contract")
        batch = self._request_window_leases.update(
            scheduler_output, runner.input_batch.req_ids, padded_rows=self.config["max_num_seqs"])
        self._request_window_binding.write_host(batch)
        # Native synchronize_input_prep records its event after this H2D. It
        # protects pinned host reuse; same-stream order protects old KV writes.
        self._request_window_binding.device_map.copy_(self._request_window_binding.host_map,
                                                     non_blocking=runner.use_async_scheduling)

    def request_window_map(self, rows):
        if not self._request_windows:
            return None
        if (not self._request_windows_sealed or type(rows) is not int or
                not 0 <= rows <= self.config["max_num_seqs"]):
            raise OscarReadinessError("request-window metadata rows exceed sealed capacity")
        return self._request_window_binding.device_map[:rows]

    def ensure_workspace(self, heads, kv_heads, dim, device):
        """Reserve scratch during model loading, before native KV profiling."""
        configured_history = self.config.get("history_token_capacity")
        if (type(configured_history) is not type(self._history_token_capacity) or
                configured_history != self._history_token_capacity):
            raise OscarReadinessError("history token capacity changed after runtime construction")
        if self._cache_format.startswith("striped_") and dim != 256:
            raise OscarReadinessError("striped INT2 cache is valid only for D256")
        captures = self.config.get("compilation_config", {}).get("cudagraph_capture_sizes", [])
        capacity = max(int(self.config["max_num_batched_tokens"]), max(captures, default=0))
        geometry = WorkspaceGeometry(capacity, heads, kv_heads, dim,
                                     int(self.config.get("attention_splits", 1)),
                                     self._device_cube_cores(device),
                                     16 if self.config.get("experimental_mixed_cv", False) else
                                     4 if self.config.get("experimental_history_reuse", False) else 1,
                                     history_token_capacity=self._history_token_capacity,
                                     c4_member_pipeline=self.config.get("experimental_c4_member_pipeline", False),
                                     c16_member_pipeline=self.config.get("experimental_c16_member_pipeline", False),
                                     c16_l1_reuse=self.config.get("experimental_c16_l1_reuse", False),
                                     aligned_math=self.config.get("experimental_aligned_math",False),
                                     official_math=self.config.get("experimental_official_math",False))
        key = (str(device), geometry)
        if key not in self.workspaces:
            self.workspaces[key] = GraphWorkspace(geometry, device)
        self._prepare_rotations(dim, device)
        return self.workspaces[key]

    def _device_cube_cores(self, device):
        """Read native device properties once, never guess the active SoC.

        The native Triton utility queries the driver for hardware properties;
        it does not execute an OSCAR numerical kernel or change its AscendC
        implementation. The same initialized property source drives native
        GDN operators (triton_utils.py:46-67).
        """
        key = str(device)
        if key in self.device_cores:
            return self.device_cores[key]
        import torch
        from vllm_ascend.ops.triton.triton_utils import (
            get_aicore_num, get_vectorcore_num, init_device_properties_triton)
        selected = torch.device(device)
        if selected.type != "npu" or selected.index != torch.npu.current_device():
            raise OscarReadinessError("core discovery must use the current worker NPU")
        init_device_properties_triton()
        aic, aiv = int(get_aicore_num()), int(get_vectorcore_num())
        if aic <= 0 or aiv < 2 * aic:
            raise OscarReadinessError(f"OSCAR A2 CV requires two Vector cores per Cube: AIC={aic}, AIV={aiv}")
        requested = self.config.get("cube_cores")
        cores = min(aic, 32) if requested is None else requested
        if type(cores) is not int or not 1 <= cores <= min(aic, 32):
            raise OscarReadinessError(f"cube_cores={cores!r} exceeds measured AIC count {aic} or ABI maximum 32")
        self.device_cores[key] = cores
        from .telemetry import emit_once
        emit_once("device_cores", key=key, device=key, measured_aic=aic,
                  measured_aiv=aiv, selected_cube_cores=cores)
        return cores

    def transform_kv_cache_specs(self, runner, native_specs):
        from .integration.specs import transform_native_specs
        if self._request_windows:
            if not self._request_windows_sealed or runner is not self._request_window_runner:
                raise OscarReadinessError("request-window sidecars must be registered during model load before KV planning")
            converted = transform_native_specs(native_specs, request_windows=True)
        else:
            converted = transform_native_specs(native_specs, metadata_bytes=4 if self.config.get("experimental_aligned_math",False) else 2)
        # Validate precise snapshot geometry before the scheduler budgets its
        # pool. A page advertised as compressed must also preserve its window.
        from .integration.specs import OscarFullAttentionSpec
        full_names = set()
        for name, spec in converted.items():
            if isinstance(spec, OscarFullAttentionSpec):
                full_names.add(name)
                if self._request_windows:
                    sidecar = self._request_window_layers.get(name)
                    if (sidecar is None or spec.head_size != spec.head_size_v or
                            sidecar.layout.num_kv_heads != spec.num_kv_heads or
                            sidecar.layout.head_dim != spec.head_size):
                        raise OscarReadinessError("native FULL spec differs from its pre-profile sidecar geometry")
                else:
                    self._snapshot_layout(spec)
        if self._request_windows and full_names != set(self._request_window_layers):
            raise OscarReadinessError("native FULL specs omit or add registered request-window layers")
        if (os.environ.get("OSCAR_ATTENTION_RUN_ID")
                and not getattr(runner.parallel_config, "use_ubatching", False)):
            from .attention_observation import bind_sample_layer
            target_names = [name for name in full_names if canonical_rotation_name(name) is not None]
            bind_sample_layer(target_names, runner.device)
        return converted

    def _snapshot_layout(self, spec):
        if spec.head_size != spec.head_size_v:
            raise OscarReadinessError("target CV FULL spec requires equal K/V head dimensions")
        return SnapshotLayout(
            spec.layout, int(self.config["sink_tokens"]), int(self.config["recent_tokens"]),
            int(self.config.get("speculative_config", {}).get("num_speculative_tokens", 0)))

    def allocate_kv_cache_tensors(self, runner, config, native_allocate):
        """Allocate each native shared tensor exactly once as raw bytes."""
        import torch
        from vllm.v1.kv_cache_interface import MambaSpec
        from .integration.specs import OscarFullAttentionSpec
        if torch.device(runner.device).type != "npu":
            raise OscarReadinessError("production KV allocation requires NPU")
        if runner.vllm_config.kv_transfer_config is not None:
            raise OscarReadinessError("target local-hybrid cache cannot be used by a KV transfer connector")
        specs = runner._get_layer_kv_cache_specs(config)
        raw = {}
        for tensor in config.kv_cache_tensors:
            if not all(isinstance(specs[name], (MambaSpec, OscarFullAttentionSpec)) for name in tensor.shared_by):
                raise OscarReadinessError("target shared cache pool contains an undeclared cache spec")
            allocation = torch.zeros(tensor.size, dtype=torch.int8, device=runner.device)
            for name in tensor.shared_by:
                if name in raw:
                    raise OscarReadinessError(f"layer appears in multiple native allocations: {name}")
                raw[name] = allocation
        runner.hybrid_with_attn_and_mamba = True
        return raw

    def _prepare_rotations(self, dim, device):
        import torch
        if self.config.get("experimental_bf16_attention", False) and dim != 256:
            raise OscarReadinessError("BF16 attention branch requires D256")
        from .rotations import prepare_device_rotations, DeviceRotation
        cache_key = (str(device), dim)
        if cache_key in self.rotations:
            return self.rotations[cache_key]
        from .rotations import checkpoint_identity, load_active_artifact
        target, expected_dim, fingerprint = checkpoint_identity(Path(self.config["model"]))
        if dim != expected_dim:
            raise OscarReadinessError("runtime rotation dimension differs from model config")
        artifact = load_active_artifact(self.config, layer_names=target, head_dim=dim,
                                       model_fingerprint=fingerprint, device=device)
        from .offload.config import offload_options
        if offload_options(self.config) is not None:
            from .offload.identity import rotation_artifact_identity
            self._offload_rotation_identity = rotation_artifact_identity(artifact)
        mean_shape = None
        if artifact.get("format_version") == 2:
            if not self.config.get("experimental_official_math", False):
                raise OscarReadinessError("perhead-center artifacts require the official candidate math path")
            from vllm.distributed import (get_tensor_model_parallel_rank,
                                          get_tensor_model_parallel_world_size)
            rank, world = get_tensor_model_parallel_rank(), get_tensor_model_parallel_world_size()
            if world != self.config.get("tensor_parallel_size"):
                raise OscarReadinessError("rotation TP configuration differs from the native worker group")
            try:
                prepared = prepare_device_rotations(artifact, device=device, tp_rank=rank, tp_size=world)
            except ValueError as error:
                raise OscarReadinessError(str(error)) from error
            from .tensor_parallel import kv_head_indices
            local_heads = len(kv_head_indices(artifact["global_kv_heads"], rank, world))
            shape = (dim, dim) if local_heads == 1 else (local_heads, dim, dim)
            mean_shape = (dim,) if local_heads == 1 else (local_heads, dim)
            for rotation in prepared.values():
                mean = getattr(rotation, "key_mean", None)
                if (tuple(rotation.key_transposed.shape) != shape or tuple(rotation.inverse_value_transposed.shape) != shape
                        or mean is None or tuple(mean.shape) != mean_shape):
                    raise OscarReadinessError("perhead-center runtime rotation/mean geometry differs from the native TP KV heads")
        else:
            prepared = prepare_device_rotations(artifact, device=device)
        # Archive #86/#97: target-head constants are loaded once before KV
        # profiling. A requested calibrated clip must never silently use the
        # shared scalar. The uncalibrated MTP identity is added only afterward.
        require_clip = self.config.get("rotation_k_clip") == "per_head_calibrated"
        for name, rotation in prepared.items():
            clip = getattr(rotation, "key_clip_ratio", None)
            if (require_clip and clip is None) or (clip is not None and
                    (type(clip) is not float or not 0.0 < clip <= 1.0)):
                raise OscarReadinessError(
                    f"{name}: per_head_calibrated requires a finite host K clip ratio in (0, 1]")
        identity = torch.eye(dim, device=device, dtype=torch.float32)
        # The uncalibrated native draft is its own layer: identity + zero mean,
        # never any target layer's per-head centering vector (archive #86).
        prepared[None] = DeviceRotation(identity, identity, identity, False,
                                       key_mean=(torch.zeros(mean_shape, device=device, dtype=torch.float32)
                                                 if mean_shape is not None else None))
        if self.config.get("experimental_bf16_attention", False):
            # Reserve natural BF16 Rv before native KV profiling. The writer
            # retains FP32 artifact constants; aligned producers use BF16 copies.
            if self.config.get("experimental_aligned_math",False):
                self.bf16_key_rotations[cache_key] = {
                    name: rotation.key_transposed.transpose(-1, -2).to(dtype=torch.bfloat16).contiguous()
                    for name, rotation in prepared.items()}
            self.bf16_rotations[cache_key] = {
                name: rotation.inverse_value_transposed.to(dtype=torch.bfloat16).contiguous()
                for name, rotation in prepared.items()}
            if self.config.get("experimental_official_math", False):
                self.bf16_key_means[cache_key] = {
                    name: (rotation.key_mean.to(dtype=torch.bfloat16).contiguous()
                           if getattr(rotation, "key_mean", None) is not None else None)
                    for name, rotation in prepared.items()}
        elif self.config.get("experimental_hybrid_l1_decode", False):
            # #34/#36/#148: reserve immutable constants before native KV
            # profiling. NZ changes addresses only, not the FP32 Rv values.
            from .ops.hybrid_layout import pack_rotation_nz
            self.hybrid_rotations[cache_key] = {
                name: pack_rotation_nz(rotation.inverse_value_transposed)
                for name, rotation in prepared.items()}
        self.rotations[cache_key] = prepared
        return prepared

    def _rotations(self, specs, device):
        result = {}
        for name, spec in specs.items():
            canonical = canonical_rotation_name(name)
            prepared = self._prepare_rotations(spec.head_size, device)
            if canonical is None:
                # This is an explicit PR rule for the native MTP layer, whose
                # covariance is absent from the target-model calibration.
                warnings.warn(f"OSCAR MTP rotation is explicit PR identity: {name}", RuntimeWarning)
            if canonical not in prepared:
                raise OscarReadinessError(f"FULL layer has no matching rotation: {name}")
            result[name] = prepared[canonical]
        return result

    def _maybe_absorb_wv_rotations(self, runner, full_specs, rotations) -> dict[str, int]:
        """Pre-absorb R_v into unquantized BF16 qkv_proj W_v weights (FRACTAL_NZ-safe).

        In Qwen3.5/3.8 FULL layers, v = linear(x, W_v, b_v) goes directly into
        OSCAR self.attn without RMSNorm, RoPE, or pre-attn gating, where
        rotate_inputs computes v_rot = v @ R_v = linear(x, R_v.T @ W_v, b_v @ R_v).
        Pre-rotating W_v in FP32 once after model loading eliminates 16 Cube
        GEMMs on every forward step while preserving FRACTAL_NZ weight layout.
        """
        if not self.config.get("experimental_official_math", False):
            return {}
        model = getattr(runner, "model", None)
        if model is None or not hasattr(model, "named_modules"):
            return {}
        import torch
        qkv_by_layer: dict[str, Any] = {}
        for _, module in model.named_modules():
            attn_mod = getattr(module, "attn", None)
            qkv_mod = getattr(module, "qkv_proj", None)
            lname = getattr(attn_mod, "layer_name", None) if attn_mod is not None else None
            if isinstance(lname, str) and lname in full_specs and qkv_mod is not None:
                qkv_by_layer[lname] = qkv_mod
        if not qkv_by_layer:
            return {}

        absorbed: dict[str, int] = {}
        with torch.no_grad():
            for name, spec in full_specs.items():
                canonical = canonical_rotation_name(name)
                if canonical is None:
                    continue
                qkv_proj = qkv_by_layer.get(name)
                if qkv_proj is None:
                    continue
                quant_method = getattr(qkv_proj, "quant_method", None)
                if (quant_method is None
                        or type(quant_method).__name__ not in {
                            "AscendUnquantizedLinearMethod", "UnquantizedLinearMethod"}
                        or getattr(qkv_proj, "precast_fp32_weight", False)):
                    continue
                weight_param = getattr(qkv_proj, "weight", None)
                if (weight_param is None
                        or not torch.is_tensor(weight_param.data)
                        or weight_param.data.dtype != torch.bfloat16):
                    continue
                q_heads = int(getattr(qkv_proj, "num_heads", -1))
                k_heads = int(getattr(qkv_proj, "num_kv_heads", -1))
                h_size = int(getattr(qkv_proj, "head_size", -1))
                vh_size = int(getattr(qkv_proj, "v_head_size", h_size))
                kv_size = spec.num_kv_heads * spec.head_size
                expected_out = q_heads * h_size + k_heads * h_size + k_heads * vh_size
                if (k_heads != spec.num_kv_heads
                        or h_size != spec.head_size
                        or vh_size != spec.head_size
                        or expected_out <= kv_size):
                    continue

                w_data = weight_param.data
                orig_fmt = 2  # ACL_FORMAT_ND
                if w_data.device.type == "npu":
                    import torch_npu
                    orig_fmt = int(torch_npu.get_npu_format(w_data))

                rv_fp32 = rotations[name].inverse_value_transposed
                if rv_fp32.ndim not in (2, 3):
                    continue
                if rv_fp32.ndim == 3 and tuple(rv_fp32.shape) != (
                        spec.num_kv_heads, spec.head_size, spec.head_size):
                    continue
                if rv_fp32.ndim == 2 and tuple(rv_fp32.shape) != (
                        spec.head_size, spec.head_size):
                    continue

                rot_sig = (canonical, int(rv_fp32.data_ptr()), tuple(rv_fp32.shape))
                prev_sig = getattr(qkv_proj, "_oscar_wv_absorbed_sig", None)
                if prev_sig == rot_sig:
                    absorbed[name] = orig_fmt
                    continue
                if prev_sig is not None:
                    raise OscarReadinessError(
                        f"qkv_proj W_v for {name} was already absorbed with a different rotation"
                    )

                if w_data.device.type == "npu" and orig_fmt != 2:
                    import torch_npu
                    w_nd = torch_npu.npu_format_cast(w_data, 2)
                else:
                    w_nd = w_data
                if w_nd.ndim != 2 or w_nd.shape[0] != expected_out:
                    continue

                w_work = w_nd.clone() if (w_data.device.type == "npu" and orig_fmt != 2) else w_nd
                wv_view = w_work[-kv_size:, :].view(spec.num_kv_heads, spec.head_size, -1)
                for head_idx in range(spec.num_kv_heads):
                    mat = rv_fp32 if rv_fp32.ndim == 2 else rv_fp32[head_idx]
                    mat_f32 = mat.to(device=w_work.device, dtype=torch.float32)
                    head_f32 = wv_view[head_idx].to(dtype=torch.float32)
                    wv_view[head_idx].copy_(
                        torch.matmul(mat_f32.T, head_f32).to(dtype=torch.bfloat16)
                    )

                bias_param = getattr(qkv_proj, "bias", None)
                if (bias_param is not None
                        and torch.is_tensor(bias_param.data)
                        and bias_param.data.numel() == expected_out):
                    bv_view = bias_param.data[-kv_size:].view(spec.num_kv_heads, spec.head_size)
                    for head_idx in range(spec.num_kv_heads):
                        mat = rv_fp32 if rv_fp32.ndim == 2 else rv_fp32[head_idx]
                        mat_f32 = mat.to(device=bias_param.data.device, dtype=torch.float32)
                        b_f32 = bv_view[head_idx].to(dtype=torch.float32)
                        bv_view[head_idx].copy_(
                            torch.matmul(b_f32, mat_f32).to(dtype=bias_param.data.dtype)
                        )

                if w_data.device.type == "npu" and orig_fmt != 2:
                    import torch_npu
                    weight_param.data = torch_npu.npu_format_cast(w_work.contiguous(), orig_fmt)
                setattr(qkv_proj, "_oscar_wv_absorbed_sig", rot_sig)
                absorbed[name] = orig_fmt

        if absorbed:
            from .opt_log import emit_opt_once
            target_total = sum(1 for lname in full_specs if canonical_rotation_name(lname) is not None)
            fmts = ",".join(str(fmt) for fmt in sorted(set(absorbed.values())))
            emit_opt_once(
                "OPT_WV_WEIGHT_FUSION",
                fused_layers=len(absorbed),
                target_layers=target_total,
                npu_weight_formats=fmts,
                saved_cube_gemms_per_step=len(absorbed),
            )
        return absorbed

    def reshape_kv_cache_tensors(self, runner, config, raw, native_reshape):
        import torch
        from .integration.specs import OscarFullAttentionSpec, packed_view
        specs = runner._get_layer_kv_cache_specs(config)
        full = {name: spec for name, spec in specs.items() if isinstance(spec, OscarFullAttentionSpec)}
        # Reuse the exact native GDN reshape on its original objects and bytes.
        # The native skip set is an existing initializer seam, restored even
        # if reshape raises. No GDN dimensions or dtype are reconstructed here.
        previous = runner.runner_only_attn_layers
        runner.runner_only_attn_layers = set(previous) | set(full)
        try:
            views = native_reshape(config, raw)
        finally:
            runner.runner_only_attn_layers = previous
        rotations = self._rotations(full, runner.device)
        absorbed_wv = self._maybe_absorb_wv_rotations(runner, full, rotations)
        scheduler = runner.vllm_config.scheduler_config
        capture_sizes = runner.vllm_config.compilation_config.cudagraph_capture_sizes or []
        token_capacity = max(scheduler.max_num_batched_tokens, max(capture_sizes, default=0))
        heads = runner.model_config.get_num_attention_heads(runner.parallel_config)
        for name, spec in full.items():
            allocation = raw[name]
            if not torch.is_tensor(allocation) or allocation.numel() % spec.page_size_bytes:
                raise OscarReadinessError(f"invalid native raw allocation for {name}")
            blocks = allocation.numel() // spec.page_size_bytes
            if blocks < config.num_blocks:
                raise OscarReadinessError("worker physical blocks are fewer than scheduler blocks")
            byte_raw = allocation.view(torch.uint8)
            if bool(getattr(spec, "request_window_storage", False)) != self._request_windows:
                raise OscarReadinessError("FULL spec and runtime disagree on request-window storage")
            if self._request_windows:
                if not self._request_windows_sealed:
                    raise OscarReadinessError("request-window storage was not budgeted during model load")
                sidecar = self._request_window_layers.get(name)
                if sidecar is None:
                    raise OscarReadinessError(f"FULL layer lacks pre-profile request-window allocation: {name}")
                packed = byte_raw  # genuine opaque storage owner; never a fake strided dual view
                snapshots = sidecar.layout
                wk, wv, tags = sidecar.key, sidecar.value, sidecar.tags
                window_map = self._request_window_binding.device_map
                window_status = sidecar.status
            else:
                packed = packed_view(byte_raw, blocks, spec.layout)
                snapshots = self._snapshot_layout(spec)
                wk, wv, tags = snapshots.views(byte_raw, blocks)
                tags.fill_(-1)
                window_map = window_status = None
            workspace = self.ensure_workspace(heads, spec.num_kv_heads, spec.head_size, runner.device)
            if workspace.geometry.tokens < token_capacity:
                raise OscarReadinessError("native token capacity exceeds the profiled OSCAR workspace")
            rotation = rotations[name]
            rk = rotation.key_transposed.transpose(-1, -2)
            rv = rotation.inverse_value_transposed
            canonical = canonical_rotation_name(name)
            is_identity = (
                canonical is None
                and not rotation.hadamard
                and self.config.get("experimental_official_math", False)
            )
            self.layers[name] = LayerState(byte_raw, packed, spec, snapshots, wk, wv, tags,
                                          rk, rv, rotation.key_transposed, rotation.value_transposed,
                                          rotation.hadamard, blocks, workspace, self._cache_format,
                                          window_map, window_status,
                                          self.hybrid_rotations[(str(runner.device), spec.head_size)][canonical]
                                          if self.config.get("experimental_hybrid_l1_decode", False)
                                          and not self.config.get("experimental_bf16_attention", False) else None,
                                          self.bf16_rotations[(str(runner.device), spec.head_size)][canonical]
                                          if self.config.get("experimental_bf16_attention", False) else None,
                                          self.bf16_key_rotations[(str(runner.device), spec.head_size)][canonical]
                                          if self.config.get("experimental_aligned_math",False) else None,
                                          self.bf16_key_means[(str(runner.device), spec.head_size)][canonical]
                                          if self.config.get("experimental_official_math",False) else None,
                                          getattr(rotation, "key_clip_ratio", None),
                                          self._attention_counters(name),
                                          is_identity,
                                          name in absorbed_wv)
            views[name] = packed
            from .telemetry import emit_once
            emit_once("cache_layout", key=name, layer=name, physical_blocks=blocks,
                      physical_block_tokens=spec.block_size, page_bytes=spec.page_size_bytes,
                      cache_format=self._cache_format,
                      snapshot_bytes_per_page=0 if self._request_windows else snapshots.required_bytes,
                      request_window_sidecar_bytes=snapshots.required_bytes if self._request_windows else 0,
                      scratch_bytes=workspace.geometry.total_bytes,
                      raw_storage_ptr=byte_raw.data_ptr(), gdn_reshape="native")
        return views

    @staticmethod
    def _attention_counters(name):
        if os.environ.get("OSCAR_ATTENTION_RUN_ID"):
            from .attention_observation import worker_observation
            if name == worker_observation.layer:
                return worker_observation.device_counts
        return None

    def layer_state(self, name):
        try:
            state = self.layers[name]
        except KeyError as error:
            raise OscarReadinessError(f"FULL layer cache was not initialized: {name}") from error
        if state.cache_format != self._cache_format:
            raise OscarReadinessError("FULL layer cache format differs from the runtime's immutable format")
        return state


def create_runtime():
    return AscendRuntimeProvider()
