"""Native AttentionImpl backed entirely by the external AscendC operators.

Archive #27/#34/#36/#37-49/#55-69/#111/#140: complete forward dispatch, fixed buffers,
device metadata, exact physical-page snapshots, and no BF16 history restore.
#148: only an explicit experimental workspace selects cluster4; default
#keeps the accepted fe0 operator and original FP32 arithmetic.
#142/#155: first-draft current-only requires a separate builder qualification;
#the original native-current predicate still rejects every MTP draft.
#34/#36/#129/#157: eager prepare reuse retains the original tasks/positions,
#each layer's statuses and every alternate-writer invalidation boundary.
#13-20/#148/#164: V4 keeps all source partials FP32 in one rotated frame;
# final inverse follows the merge, and original error families retain priority.
PR oscar_attn.py:486-577: current-chunk K/V are exact; cached history is INT2.
Native acl_graph.py:270 and attention_v1.py:454: graph-update interface.
Native attention_cp.py:1017-1032: exact current TND FIA yields output plus LSE.
"""
import os
import torch
from vllm.v1.attention.backend import AttentionImpl

from .current_attention import (guard_current_slots, native_current_partial,
                                suppress_current_source_tasks, use_native_current,
                                write_current_partial)
from .guard_diag import guard_diag_enabled, run_status_guard
from .official_math import _direct_inverse_input, project_inputs
from .prepare_reuse import (can_reuse_prepare, invalidate_prepare_reuse,
                            mixed_prepare_eligible, prepare_views, registered_prepare_owner,
                            remember_prepared, reused_slots)
from .runtime_api import OscarReadinessError, require_runtime
from ..opt_log import emit_opt_once
from ..telemetry import emit_once, emit_throttled, trace_active
from ..timing import _NOOP as _NOOP_PHASE, any_active as timing_any_active, phase
from ..ops.cv_dispatch import CLUSTER_CV_OPS, select_cv_op


def _log_forward_opt_milestones(layer_name, state, attn_metadata, tokens,
                                is_prefill, direct_output):
    if attn_metadata.capture_origin or attn_metadata.dummy_origin:
        return
    stage = "draft" if attn_metadata.is_draft else ("prefill" if is_prefill else "decode")
    if getattr(state, "is_identity_rotation", False):
        emit_opt_once(
            "OPT_MTP_IDENTITY_BYPASS",
            layer=layer_name,
            tokens=tokens,
            draft_index=attn_metadata.draft_index,
            skipped_ops=5,
            direct_output_write=direct_output,
        )
    else:
        emit_opt_once(
            "OPT_GUARD_COPY_ELIM",
            layer=layer_name,
            stage=stage,
            tokens=tokens,
            skipped_query_validate_copy=True,
            skipped_output_validate_copy=True,
            skipped_status_guards=True,
            direct_output_inverse=direct_output,
        )


class OscarAttentionImpl(AttentionImpl):
    def __init__(self, num_heads, head_size, scale, num_kv_heads=None,
                 alibi_slopes=None, sliding_window=None, kv_cache_dtype="auto",
                 logits_soft_cap=None, attn_type="decoder",
                 kv_sharing_target_layer_name=None, **kwargs):
        if attn_type != "decoder" or sliding_window is not None or alibi_slopes is not None:
            raise OscarReadinessError("OSCAR target requires causal FULL decoder attention without ALiBi")
        if logits_soft_cap not in (None, 0) or kv_sharing_target_layer_name is not None:
            raise OscarReadinessError("target OSCAR ABI does not declare softcap or cross-layer KV sharing")
        if self.total_cp_world_size != 1:
            raise OscarReadinessError("target OSCAR configuration requires context parallel world size 1")
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads if num_kv_heads is not None else num_heads
        self.head_size = head_size
        self.scale = scale
        self.kv_cache_dtype = kv_cache_dtype
        self.provider = require_runtime()
        self.provider.ensure_workspace(num_heads, self.num_kv_heads, head_size,
                                       torch.device("npu", torch.npu.current_device()))

    @staticmethod
    def update_graph_params(update_stream, forward_context, num_tokens, vllm_config,
                            speculative_config=None, num_dcp_pcp_tokens=None,
                            draft_attn_metadatas=None):
        """Direct kernels consume native GPU buffers updated before replay.

        FIA's update-stream task rebinding is inapplicable: this implementation
        has no host sequence-length attrs and records no external-event waits.
        The metadata builder checks captured buffer identities on every build.
        GDN's own metadata/kernel capture remains native and independent.
        """
        if draft_attn_metadatas is not None:
            raise OscarReadinessError("target MTP draft is eager; a merged draft graph is not configured")
        require_runtime()

    def forward(self, layer, query, key, value, kv_cache, attn_metadata,
                output=None, output_scale=None, output_block_scale=None):
        if output_scale is not None or output_block_scale is not None:
            raise OscarReadinessError("OSCAR output is BF16; fused output quantization is not declared")
        if output is None:
            raise OscarReadinessError("native OSCAR backend requires its preallocated output buffer")
        if attn_metadata is None:
            # Native memory profiling invokes attention without a cache or
            # real metadata. This is profiling, not a serving attention route.
            return output.zero_()
        if query.shape[0] == 0:
            return output
        if query.dtype != torch.bfloat16 or key.dtype != torch.bfloat16 or value.dtype != torch.bfloat16:
            raise OscarReadinessError("target CV production ABI requires BF16 Q/K/V")
        state = self.provider.layer_state(layer.layer_name)
        striped_cache = self.provider.config.get("experimental_striped_cache", False)
        aligned_math = self.provider.config.get("experimental_aligned_math",False)
        official_math = self.provider.config.get("experimental_official_math",False)
        expected_format = "striped_rotated_fp32_v3" if official_math else "striped_fp32_v2" if aligned_math else "striped_v1" if striped_cache else "canonical_v1"
        from oscar_ascend.integration.cache_storage_ops import (
            REQUEST_FORMAT, REQUEST_CLUSTER_READERS, storage_reader, request_map, store_current)
        if self.provider.config.get("experimental_request_windows", False):
            expected_format = REQUEST_FORMAT
        if getattr(state, "cache_format", "canonical_v1") != expected_format:
            raise OscarReadinessError("FULL layer cache format does not match its selected reader/writer bundle")
        if kv_cache.data_ptr() != state.packed.data_ptr() or kv_cache.stride() != state.packed.stride():
            raise OscarReadinessError("native FULL cache no longer matches its OSCAR physical allocation")
        n, h, hk, d = query.shape[0], self.num_heads, self.num_kv_heads, self.head_size
        if key.shape[0] != n or value.shape[0] != n:
            raise OscarReadinessError("Q/K/V padded token counts disagree")
        if attn_metadata.slot_mapping.shape[0] < n:
            raise OscarReadinessError("native slot_mapping must cover the complete padded query buffer")
        if attn_metadata.slot_mapping.dtype not in (torch.int32, torch.int64):
            raise OscarReadinessError("native slot mapping must be int32 or int64")
        native_current = use_native_current(attn_metadata)
        native_prefill_stage = native_current
        first_draft_suffix = (attn_metadata.is_draft and attn_metadata.draft_index == 0
                              and attn_metadata.first_draft_current_only)
        if (self.provider.config.get("experimental_current_only", False)
                and (native_current or first_draft_suffix)
                and attn_metadata.current_only_plan is not None):
            from .current_only_dispatch import dispatch_current_suffix
            # The suffix prepares into the same arena after its optional
            # historical prefix. No prepared prefix may survive that writer.
            invalidate_prepare_reuse(state.workspace)
            try:
                return dispatch_current_suffix(self, layer, query, key, value, kv_cache,
                                               attn_metadata, output, attn_metadata.current_only_plan)
            finally:
                invalidate_prepare_reuse(state.workspace)
        # Native FIA returns a BF16 current partial. V4 keeps every partial
        # FP32 until the final merge; only the proven single-source suffix
        # above can use its BF16 whole-attention output without an early round.
        if official_math:
            native_current = False
        if self.provider.config.get("experimental_mixed_decode_split", False):
            from .mixed_decode_split import plan_mixed_decode, dispatch_mixed_decode
            reuse_mixed = mixed_prepare_eligible(
                attn_metadata, layer.layer_name,
                enabled=self.provider.config.get("experimental_prepare_reuse", False),
                native_current=native_prefill_stage)
            mixed_plan = plan_mixed_decode(attn_metadata, n,query_heads=h,kv_heads=hk,
                                           immutable_starts=reuse_mixed)
            if mixed_plan is not None:
                if not reuse_mixed:
                    invalidate_prepare_reuse(state.workspace)
                try:
                    return dispatch_mixed_decode(self, layer, query, key, value, kv_cache,
                                                 attn_metadata, output, mixed_plan,prepare_reuse=reuse_mixed)
                except BaseException:
                    invalidate_prepare_reuse(state.workspace)
                    raise
                finally:
                    if not reuse_mixed:
                        invalidate_prepare_reuse(state.workspace)
        timing_on = timing_any_active()
        diag_guard = guard_diag_enabled()
        identity_bypass = official_math and getattr(state, "is_identity_rotation", False) and not diag_guard
        timing_fields = ({"stage": "draft" if attn_metadata.is_draft else
                         ("prefill" if native_prefill_stage else "decode"),
                         "is_draft": attn_metadata.is_draft,
                         "draft_index": attn_metadata.draft_index,
                         "max_seq_len": attn_metadata.max_seq_len,
                         "max_query_len": attn_metadata.max_query_len}
                         if timing_on else None)
        workspace = state.workspace
        if timing_on and getattr(attn_metadata, "mixed_split_segment", None) is not None:
            timing_fields["mixed_segment"] = attn_metadata.mixed_split_segment
        workspace.validate(n, h, hk, d)
        g = workspace.geometry
        split_tokens = attn_metadata.cv_shape_tokens
        if split_tokens is None:
            split_tokens = n
        elif (type(split_tokens) is not int or split_tokens < n or
              not ((attn_metadata.is_draft and attn_metadata.draft_index > 0) or
                   (self.provider.config.get("experimental_mixed_decode_split", False) and
                    getattr(attn_metadata, "mixed_split_segment", None) in {"short_prefix", "long_suffix"}))):
            raise OscarReadinessError("CV split shape requires a qualified partition and original padded capacity")
        elif timing_on:
            timing_fields["cv_shape_tokens"] = split_tokens
        source_splits = g.splits_for_tokens(split_tokens)
        splits = 3 * source_splits
        task_count = n * hk * splits
        statuses = workspace.attention_status[:task_count]
        qr = workspace.query_rot[:n]
        partial, partial_lse = workspace.partial_views(n, source_splits)
        ops = self.provider.ops
        prepare_geometry = (n, h, hk, state.snapshots.sink_tokens,
                            state.snapshots.recent_tokens, official_math, source_splits)
        reuse_prepare = can_reuse_prepare(
            attn_metadata, enabled=self.provider.config.get("experimental_prepare_reuse", False),
            native_current=native_prefill_stage)
        prepare_stream = torch.npu.current_stream() if reuse_prepare else None
        if reuse_prepare:
            # Native creates a new ForwardContext even when tensor buffers or
            # metadata objects are deliberately reused by a later invocation.
            from vllm.forward_context import get_forward_context
            prepare_context = get_forward_context()
            reuse_prepare = (attn_metadata.prepare_region is not None or
                             registered_prepare_owner(attn_metadata, layer.layer_name, prepare_context))
        if reuse_prepare:
            tasks, positions, slot_output = prepare_views(
                workspace, attn_metadata, n, hk, source_splits, layer.layer_name, prepare_context)
            cached_slots = reused_slots(workspace, attn_metadata, layer.layer_name,
                                        prepare_geometry, prepare_stream, prepare_context)
        else:
            invalidate_prepare_reuse(workspace)
            cached_slots = None
            tasks, positions, slot_output = (workspace.tasks[:task_count],
                                            workspace.positions[:n],workspace.slots[:n])
        with (phase("prepare", layer=layer.layer_name, tokens=n, requests=attn_metadata.num_reqs,
                    source_splits=source_splits, **timing_fields) if timing_on else _NOOP_PHASE):
            q, k, v = project_inputs(
                state, attn_metadata, query, key, value, h, hk, d,
                allow_strided=(official_math and not identity_bypass and not native_current
                               and self.provider.config.get("experimental_strided_projection", False)),
                fused_qk=(official_math and not diag_guard and not identity_bypass and not native_current))
            slots = attn_metadata.slot_mapping[:n] if cached_slots is None else cached_slots
            # #157: the metadata builder isolates only explicitly discarded
            # native rows, once per draft step. Invalid live slots must reach
            # the frozen device guard; never infer discard from table failure.
            if cached_slots is None and slots.dtype == torch.int32:
                # Native llm_base_proposer.py:1662 uses int32 draft slot groups.
                slot_output.copy_(slots)
                slots = slot_output
            if cached_slots is None:
                prepare_op = (ops.prepare_official_attention_tasks_out if official_math
                              else ops.prepare_attention_tasks_out)
                prepare_op(
                    attn_metadata.query_start_loc[:attn_metadata.num_reqs + 1],
                    attn_metadata.seq_lens[:attn_metadata.num_reqs],
                    slots, tasks, positions, h, hk,
                    state.snapshots.sink_tokens, state.snapshots.recent_tokens, source_splits,
                    attn_metadata.block_tables[:attn_metadata.num_reqs] if attn_metadata.draft_index > 0 else None,
                    attn_metadata.draft_index > 0)
        if native_current and cached_slots is None:
            # Preserve CV task errors and padding. Only the healthy current
            # source has an empty KV interval; history/window still execute in
            # the same fused INT2 CV kernel. No path restores BF16 history.
            with (phase("current_source_suppress", layer=layer.layer_name, tokens=n,
                        requests=attn_metadata.num_reqs, **timing_fields) if timing_on else _NOOP_PHASE):
                suppress_current_source_tasks(tasks, n, hk, source_splits)
        if reuse_prepare and cached_slots is None:
            remember_prepared(workspace, attn_metadata, layer.layer_name,
                              prepare_geometry, prepare_stream, slots, prepare_context)
        with (phase("rotate", layer=layer.layer_name, tokens=n, hadamard=state.hadamard,
                    requests=attn_metadata.num_reqs, **timing_fields) if timing_on else _NOOP_PHASE):
            # Frozen rotate_out remains the baseline; the shared candidate
            # preset explicitly selects the separately registered vector-Init path.
            rotate_name = ("rotate_vector_init_out" if self.provider.config.get(
                "experimental_quantization_bundle", False) else "rotate_out")
            if official_math:
                from .official_math import rotate_inputs
                attention_q, attention_k, attention_v = rotate_inputs(ops,state,q,k,v,slots)
                qr = attention_q
            elif aligned_math:
                from .aligned_math import rotate_query
                rotate_query(ops,state,q,slots,qr,workspace.rotate_status[:n])
            else:
                getattr(ops, rotate_name)(q, state.rotation_k_transpose, qr, workspace.rotate_status[:n], state.hadamard, slots)
        cluster_size = getattr(g, "history_cluster_size", 1)
        # #150/#154: choose the preset's q4/q1 reader and its cache format.
        # Host shape selection also fixes the op recorded during capture.
        cv_name = select_cv_op(cluster_size, h, hk, n, attn_metadata.max_query_len,
                              q1_draft=attn_metadata.is_draft and attn_metadata.draft_index > 0,
                              fast_unpack=self.provider.config.get("experimental_fast_unpack", False),
                              mixed_cv=self.provider.config.get("experimental_mixed_cv", False),
                              striped_cache=striped_cache,
                              decode_bundle=self.provider.config.get("experimental_decode_bundle", False),
                              c4_member_pipeline=self.provider.config.get("experimental_c4_member_pipeline", False),
                              mdl_decode=self.provider.config.get("experimental_mdl_decode", False),
                              c16_member_pipeline=self.provider.config.get("experimental_c16_member_pipeline", False),
                              c16_l1_reuse=self.provider.config.get("experimental_c16_l1_reuse", False),
                              hybrid_l1_decode=self.provider.config.get("experimental_hybrid_l1_decode", False),
                              bf16_attention=self.provider.config.get("experimental_bf16_attention", False))
        if official_math:
            from ..ops.cv_dispatch import OFFICIAL_CV_MAP, official_cv_operator
            cv_name = official_cv_operator(OFFICIAL_CV_MAP[cv_name], self.provider.config)
        elif aligned_math:
            from ..ops.cv_dispatch import ALIGNED_CV_MAP
            cv_name = ALIGNED_CV_MAP[cv_name]
            if (cv_name == "attention_cv_aligned_cluster16_out"
                    and not self.provider.config.get("experimental_c16_tuned", False)):
                cv_name = "attention_cv_aligned_cluster16_control_out"
        cv_name = storage_reader(state, cv_name)
        from ..ops.cv_dispatch import (HYBRID_L1_DECODE_CV_OP, BF16_CV_OPS, ALIGNED_CV_OPS,
            OFFICIAL_CV_OPS, CLUSTER_FINITE_CV_OPS, CLUSTER_PERF_CV_OPS,
            CLUSTER_PIPELINE_CV_OPS, cluster_optimization_mask)
        rotation_v = state.rotation_v
        if cv_name in BF16_CV_OPS | ALIGNED_CV_OPS | OFFICIAL_CV_OPS | CLUSTER_FINITE_CV_OPS | CLUSTER_PERF_CV_OPS | CLUSTER_PIPELINE_CV_OPS:
            rotation_v = getattr(state, "rotation_v_bf16", None)
            if rotation_v is None or rotation_v.dtype != torch.bfloat16:
                raise OscarReadinessError("BF16 attention requires its preallocated natural BF16 V rotation")
            if official_math:
                from .official_math import reader_rotation
                rotation_v = reader_rotation(state)
        elif cv_name == HYBRID_L1_DECODE_CV_OP:
            rotation_v = getattr(state, "rotation_v_nz", None)
            if rotation_v is None:
                raise OscarReadinessError("hybrid L1 decode requires its preallocated NZ V rotation")
        window_map = request_map(state, attn_metadata)
        request_args = (window_map,) if expected_format == REQUEST_FORMAT else ()
        request_attrs = ((state.snapshots.max_num_seqs, state.snapshots.position_bits)
                         if expected_format == REQUEST_FORMAT else ())
        with (phase("fia", layer=layer.layer_name, tokens=n, splits=source_splits,
                    cube_cores=g.cube_cores, tasks=task_count, requests=attn_metadata.num_reqs,
                    cv_operator=cv_name, **timing_fields) if timing_on else _NOOP_PHASE):
            cv_op = getattr(ops, cv_name)
            if cv_name == "attention_cv_aligned_cluster16_out" and os.environ.get("OSCAR_C16_BREAKDOWN_DIR"):
                from .c16_breakdown import wrap
                cv_op = wrap(cv_op, layer=layer.layer_name, metadata=attn_metadata, tokens=n)
            cv_extra = ((workspace.cluster_stats,)
                        if cv_name in CLUSTER_CV_OPS | REQUEST_CLUSTER_READERS else ())
            mode_args = ()
            if aligned_math:
                from .aligned_math import dequant_mode
                mode_args = (dequant_mode(attn_metadata, self.provider.config),)
            cv_op(
                attention_q if official_math else q, qr,
                attention_k if official_math else k, attention_v if official_math else v,
                rotation_v, state.raw,
                (attn_metadata.block_tables[:attn_metadata.num_reqs] if request_args
                 else attn_metadata.block_tables),
                state.window_key, state.window_value, state.window_tags, *request_args, tasks,
                partial, partial_lse, statuses, workspace.cv, *cv_extra,
                state.spec.block_size, state.num_blocks,
                state.num_blocks * state.spec.conv_bytes, state.spec.ssm_bytes,
                state.snapshots.sink_tokens, state.snapshots.recent_tokens,
                state.snapshots.speculative_tokens, source_splits, self.scale, *mode_args, g.cube_cores,
                *request_attrs, *((cluster_optimization_mask(self.provider.config),)
                                  if cv_name in CLUSTER_PERF_CV_OPS | CLUSTER_PIPELINE_CV_OPS else ()),
                *((self.provider.config.get("experimental_cluster_lazy_acc_init", False),)
                  if cv_name in CLUSTER_PIPELINE_CV_OPS else ()))
        if native_current:
            active = attn_metadata.num_actual_tokens
            if type(active) is not int or not 0 < active <= n:
                raise OscarReadinessError("native current FIA requires exact active tokens within the padded buffer")
            cumulative = attn_metadata.current_cumulative
            if not isinstance(cumulative, tuple) or not cumulative or cumulative[-1] != active:
                raise OscarReadinessError("native CPU current lengths were not prepared for this step")
            with (phase("current_slot_guard", layer=layer.layer_name, tokens=active,
                        requests=attn_metadata.num_reqs, **timing_fields) if timing_on else _NOOP_PHASE):
                guard_current_slots(ops, workspace.merge_status, slots, active)
            with (phase("current_native_fia", layer=layer.layer_name, tokens=active,
                        requests=attn_metadata.num_reqs, source_splits=source_splits, **timing_fields) if timing_on else _NOOP_PHASE):
                current_out, current_lse = native_current_partial(
                    q[:active], k[:active], v[:active], cumulative,
                    heads=h, kv_heads=hk, scale=self.scale)
                write_current_partial(partial, partial_lse, current_out, current_lse,
                                      active, source_splits)
        direct_output_write = False
        with (phase("merge", layer=layer.layer_name, tokens=n, splits=splits,
                    requests=attn_metadata.num_reqs, **timing_fields) if timing_on else _NOOP_PHASE):
            merged_bf16 = official_math and self.provider.config.get("experimental_merge_bf16_output", False)
            out_view = output.view(n, h, d)
            direct_identity_merge = (
                merged_bf16 and identity_bypass and out_view.is_contiguous()
                and _direct_inverse_input(workspace.query_input[:n], out_view, torch)
            )
            if direct_identity_merge:
                ops.merge_lse_bf16_out(
                    partial.view(n * h, splits, d), partial_lse.view(n * h, splits),
                    out_view.view(n * h, d), workspace.lse[:n].view(n * h),
                    workspace.merge_status[:n].view(n * h))
                direct_output_write = True
            else:
                merge_output = workspace.query_input[:n] if merged_bf16 else workspace.output[:n]
                merge_op = ops.merge_lse_bf16_out if merged_bf16 else ops.merge_lse_out
                merge_op(
                    partial.view(n * h, splits, d), partial_lse.view(n * h, splits),
                    merge_output.view(n * h, d), workspace.lse[:n].view(n * h),
                    workspace.merge_status[:n].view(n * h))
                if official_math:
                    from .official_math import finalize_output, finalize_rounded_output
                    if merged_bf16:
                        finalize_rounded_output(ops,state,merge_output,workspace.lse[:n],output)
                    else:
                        finalize_output(ops,state,merge_output,workspace.lse[:n],output,
                                        copy_elision=self.provider.config.get(
                                            "experimental_inverse_copy_elision", False))
                    direct_output_write = not diag_guard and out_view.is_contiguous()
                else:
                    out_view.copy_(workspace.output[:n])
        # Read before write is essential for a chunk longer than the ring:
        # every query sees the previous exact window until attention completes.
        # Current K/V was read directly; only now publish the new physical data.
        with (phase("phase1_stores", layer=layer.layer_name, tokens=n, hadamard=state.hadamard,
                    requests=attn_metadata.num_reqs, **timing_fields) if timing_on else _NOOP_PHASE):
            write_tokens = None
            if official_math and self.provider.config.get("experimental_skip_negative_slots"):
                from .official_math import eager_write_extent
                write_tokens = eager_write_extent(attn_metadata, n, native_prefill_stage)
            store_current(ops, state, k, v, slots, positions,
                          attn_metadata.query_start_loc[:attn_metadata.num_reqs + 1],
                          window_map, self.provider.config,
                          rotated_kv=(attention_k,attention_v) if official_math else None,
                          eager_active_tokens=write_tokens)
        if not official_math or diag_guard:
            with (phase("status_guard", layer=layer.layer_name, tokens=n,
                        requests=attn_metadata.num_reqs, **timing_fields) if timing_on else _NOOP_PHASE):
                run_status_guard(ops, f"forward:{layer.layer_name}",
                                 [("attention", statuses), ("rotate", workspace.rotate_status[:n]),
                                  ("merge", workspace.merge_status[:n]), ("store", workspace.store_status[:n])],
                                 capture=attn_metadata.capture_origin or attn_metadata.dummy_origin)
                if official_math:
                    from .official_math import guard_final_output
                    guard_final_output(ops,state,n,
                        capture=attn_metadata.capture_origin or attn_metadata.dummy_origin)
        else:
            _log_forward_opt_milestones(
                layer.layer_name, state, attn_metadata, n, native_prefill_stage, direct_output_write
            )
        if trace_active():
            emit_once("attention_dispatched", key=(layer.layer_name, n, attn_metadata.max_query_len),
                      layer=layer.layer_name, tokens=n, requests=attn_metadata.num_reqs,
                      max_query_len=attn_metadata.max_query_len,
                      max_seq_len=attn_metadata.max_seq_len,
                      source_splits=source_splits,
                      cv_operator=cv_name, cache_format=expected_format,
                      current_source="native_fia" if native_current else "ascendc_cv",
                      capture_origin=attn_metadata.capture_origin,
                      route="ascendc_int2_cv", device_completion="not_observed_here")
            emit_throttled("attention_progress", key=layer.layer_name,
                           layer=layer.layer_name, tokens=n, requests=attn_metadata.num_reqs,
                           max_query_len=attn_metadata.max_query_len,
                           max_seq_len=attn_metadata.max_seq_len,
                           cv_operator=cv_name, cache_format=expected_format,
                           current_source="native_fia" if native_current else "ascendc_cv",
                           route="ascendc_int2_cv", device_completion="not_observed_here")
        return output
