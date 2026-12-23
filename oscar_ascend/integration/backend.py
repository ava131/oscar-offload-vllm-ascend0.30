"""Native backend and metadata construction seams.

Archive #27/#28/#34/#36/#37–49/#140/#142/#148/#155/#157/#158: no placeholder attention, host length
readback, or capture-only suppression masquerading as graph replay.
Only an installed, ready runtime can provide the real AttentionImpl.
"""

from dataclasses import replace

import torch
from vllm.v1.attention.backend import AttentionBackend, AttentionCGSupport, AttentionMetadataBuilder

from ..layout import SlotLayout
from .first_draft_current_only import supports_first_draft_current_only
from .metadata import GraphMetadataBindings, from_common
from .runtime_api import require_runtime


class OscarAttentionBackend(AttentionBackend):
    accept_output_buffer = True
    forward_includes_kv_cache_update = True
    supported_dtypes = [torch.bfloat16]

    @staticmethod
    def get_supported_head_sizes():
        return [64, 128, 256]

    @staticmethod
    def get_name():
        return "CUSTOM"

    @staticmethod
    def get_impl_cls():
        return require_runtime().get_impl_cls()

    @staticmethod
    def get_builder_cls():
        return OscarMetadataBuilder

    @staticmethod
    def get_kv_cache_shape(num_blocks, block_size, num_kv_heads, head_size, cache_dtype_str=""):
        # Native signature has no head_size_v. Actual hybrid allocation must
        # use OscarFullAttentionSpec.layout and packed_view, not this hint.
        return (num_blocks, block_size, num_kv_heads, SlotLayout(head_size, metadata_bytes=4 if require_runtime().config.get("experimental_aligned_math",False) else 2).slot_bytes)

    @staticmethod
    def get_supported_kernel_block_sizes():
        return [128]

    @classmethod
    def supported_kv_cache_layouts(cls):
        from vllm.v1.kv_cache_layout import KVCacheLayout
        return (KVCacheLayout.LBNHC, KVCacheLayout.LBHNC)


class OscarMetadataBuilder(AttentionMetadataBuilder):
    # The intended graph contract is uniform decode (q_len = 1 + MTP).
    # This declaration is not evidence that graph capture/replay has passed.
    _cudagraph_support = AttentionCGSupport.UNIFORM_BATCH
    reorder_batch_threshold = None

    def __init__(self, kv_cache_spec, layer_names, vllm_config, device):
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        self.capacity = None
        self.bindings = GraphMetadataBindings()
        provider = require_runtime()
        self._request_window_provider = provider if getattr(provider, "request_windows_enabled", False) else None
        self._mixed = getattr(provider, "mixed_length", False)
        if self._mixed:
            from vllm_ascend.attention.attention_v1 import AscendAttentionMetadataBuilder
            self._provider = provider
            self._native = AscendAttentionMetadataBuilder(kv_cache_spec, layer_names, vllm_config, device)
            self.reorder_batch_threshold = self._native.reorder_batch_threshold
            self._decode_buffers = {}
        runtime_config = provider.config
        # #158: a missing native proposer hook must not silently bypass the
        # #157 discard bridge and surface only later as a fused device Trap.
        self._requires_native_mtp_discard = (
            getattr(getattr(vllm_config, "speculative_config", None), "method", None) == "mtp")
        self.current_only = runtime_config.get("experimental_current_only", False)
        self.first_draft_current_only = (
            self.current_only and supports_first_draft_current_only(vllm_config))
        first_current = runtime_config.get("experimental_first_mtp_current_fia", False)
        if type(first_current) is not bool:
            raise ValueError("experimental_first_mtp_current_fia must be an explicit boolean")
        self.first_draft_current_fia = first_current and supports_first_draft_current_only(vllm_config)
        mixed_split = runtime_config.get("experimental_mixed_decode_split", False)
        if type(mixed_split) is not bool:
            raise ValueError("experimental_mixed_decode_split must be an explicit boolean")
        cache = getattr(vllm_config, "cache_config", None)
        parallel = getattr(vllm_config, "parallel_config", None)
        # Native APC shares only complete immutable FULL pages; each request's
        # writable suffix is newly allocated. Splitting at request boundaries
        # therefore remains valid with shared prefixes (#26/#37-49), and must
        # not bind short decode rows back to the global prefill CV shape.
        self.mixed_decode_split = (
            mixed_split and type(getattr(cache, "enable_prefix_caching", None)) is bool
            and getattr(parallel, "prefill_context_parallel_size", None) == 1
            and getattr(parallel, "decode_context_parallel_size", None) == 1)

    def reorder_batch(self, input_batch, scheduler_output):
        return False

    def _bind(self, metadata):
        if self._request_window_provider is not None:
            metadata = replace(metadata, window_map=self._request_window_provider.request_window_map(metadata.num_reqs))
        return self.bindings.bind(metadata)

    def _native_metadata(self, common, *, draft_index=None, state=None):
        if not getattr(self, "_mixed", False):
            return None, ()
        from .mixed_attention import route
        mode, flags = route(self._provider, common)
        if mode == "oscar":
            return None, ()
        if state is not None:
            native = self._native.build_for_graph_capture(common, state)
        elif draft_index is not None:
            native = self._native.build_for_drafting(common, draft_index)
        else:
            native = self._native.build(0, common)
        native.oscar_route = mode
        native.oscar_draft = draft_index is not None
        return native, flags

    def _finish(self, native, flags, metadata):
        metadata = self._bind(metadata)
        if native is None:
            return metadata
        from .mixed_attention import compact, masked_decode
        if (metadata.capture_origin or metadata.dummy_origin
                or (not metadata.is_draft and getattr(self._provider, "in_full_graph", False))):
            return masked_decode(self._decode_buffers, native, metadata, flags)
        batch = compact(native, metadata, flags)
        if (not metadata.is_draft and metadata.max_query_len > 4
                and getattr(self._provider, "mixed_batches_logged", None) is not None):
            short, _, long, _ = batch.oscar_parts
            plan = long.current_only_plan
            fresh = plan.fresh_tokens if plan is not None else 0
            print(f"[oscar] MIXED_PREFILL native_tokens={short.num_actual_tokens} "
                  f"native_decode_rows={short.num_decodes} oscar_tokens={long.num_actual_tokens} "
                  f"fresh_fia_tokens={fresh} cv_tokens={long.num_actual_tokens-fresh} "
                  "evidence=full_metadata", flush=True)
        return batch

    def build(self, common_prefix_len, common_attn_metadata, fast_build=False):
        # Native llm_base_proposer.py:913 calls first draft with its model as
        # positional argument 3; later drafts call build_for_drafting. Mark
        # both, including draft_index=0. The separate experimental suffix
        # qualification never enables native-current for the MTP prefix.
        first_draft = type(fast_build) is not bool
        native, flags = self._native_metadata(common_attn_metadata)
        if native is not None:
            native.oscar_draft = first_draft
            if native.oscar_route == "native":
                return native
        metadata = from_common(common_attn_metadata, capacity=self.capacity,
                               is_draft=first_draft, current_only=self.current_only,
                               first_draft_current_only=(
                                   first_draft and self.first_draft_current_only),
                               first_draft_current_fia=(first_draft and self.first_draft_current_fia),
                               mixed_decode_split=self.mixed_decode_split)
        return self._finish(native, flags, metadata)

    def build_for_graph_capture(self, common_attn_metadata, attn_state=None):
        # Native _dummy_run does not necessarily initialize slot values when
        # is_graph_capturing=True (model_runner_v1.py:3548). Mark its synthetic
        # inputs explicitly. The complete kernels are still captured; replay
        # reads the same native buffer after _prepare_inputs fills real slots.
        common_attn_metadata.slot_mapping.fill_(-1)
        native, flags = self._native_metadata(common_attn_metadata, state=attn_state)
        if native is not None and native.oscar_route == "native":
            return native
        from .draft_discard import later_draft_slot_copy
        slots = later_draft_slot_copy(common_attn_metadata, capture=True)
        metadata = from_common(common_attn_metadata, capacity=self.capacity, capture_origin=True)
        return self._finish(native, flags, replace(metadata, slot_mapping=slots))

    def build_for_cudagraph_capture(self, common_attn_metadata):
        return self.build_for_graph_capture(common_attn_metadata)

    def build_for_drafting(self, common_attn_metadata, draft_index):
        # Native padded first pass retains rejected verification rows. Later
        # draft slots follow the accepted position, while seq_lens is merely
        # incremented (llm_base_proposer.py:1608/1654/1953). Recover the logical
        # query position from slot + virtual block table on device, not mRoPE.
        if type(draft_index) is not int or draft_index < 0:
            raise ValueError("draft_index must be a nonnegative integer")
        native, flags = self._native_metadata(common_attn_metadata, draft_index=draft_index)
        if native is not None and native.oscar_route == "native":
            return native
        metadata = from_common(common_attn_metadata, capacity=self.capacity,
                               is_draft=True, draft_index=draft_index)
        from .draft_discard import later_draft_slot_copy, later_draft_lengths_copy
        slots = later_draft_slot_copy(
            common_attn_metadata, draft_index=draft_index,
            require_scope=self._requires_native_mtp_discard and not metadata.dummy_origin)
        lengths = later_draft_lengths_copy(common_attn_metadata, slots, draft_index=draft_index)
        return self._finish(native, flags, replace(metadata, slot_mapping=slots, seq_lens=lengths))
