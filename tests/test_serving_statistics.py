"""Archive #130/#157/#171/#177: native lifecycle and counter semantics."""
import json
from types import SimpleNamespace as NS
from tools.analyze_mtp import analyze
from tools.analyze_cache_reuse import analyze as cache_analyze
from oscar_ascend.integration.serving_stats import ServingStats, install


def request(rid="r", computed=0):
    return NS(request_id=rid, num_prompt_tokens=100, num_tokens=100,
              num_computed_tokens=computed, num_preemptions=0, prompt_token_ids=list(range(100)),
              status=NS(name="RUNNING"))


def batch(rid="r", tokens=4):
    return NS(num_scheduled_tokens={rid:tokens}, scheduled_encoder_inputs={})


def result(rid="r", tokens=1, finish=False):
    return {0:NS(outputs=[NS(request_id=rid, new_token_ids=[5]*tokens,
                            finish_reason="length" if finish else None)])}


def test_weighted_native_mtp(tmp_path):
    path = tmp_path / "baseline.log"
    path.write_text("SpecDecoding metrics: Accepted: 1 tokens, Drafted: 2 tokens\n"
                    "SpecDecoding metrics: Accepted: 90 tokens, Drafted: 100 tokens\n")
    report = analyze(path)
    assert report["acceptance"] == 91/102
    assert report["mean_acceptance_length"] is None


def test_native_rollover_duplicates_truncation(tmp_path):
    path = tmp_path/"native.log"
    text = "(APIServer pid=123) INFO 11-11 23:59:59 SpecDecoding metrics: Mean acceptance length: 2.00, Accepted: 3 tokens, Drafted: 6 tokens, Per-position acceptance rate: 0.667, 0.333, 0.000, Avg Draft acceptance rate: 50.0%"
    path.write_text(text+"\n"+text+"\n"+text.replace("23:59:59","00:00:01")+"\nSpecDecoding metrics: broken\n")
    report=analyze(path)
    assert report["accepted"] == 6
    assert report["samples"][-1]["midnight_rollovers"] == 1
    assert report["samples"][0]["printed_positions"] == [.667,.333,0]
    assert len(report["warnings"]) == 2


def test_real_decode_boundary():
    observer=ServingStats(sink=lambda _:None)
    r=request(computed=96)
    scheduler=NS(requests={"r":r})
    output=batch()
    observer.scheduled(scheduler,output)
    r.num_computed_tokens=100
    observer.completed(output,{0:NS(outputs=[])})
    assert observer.cumulative["decode_only_batches"] == 0
    observer.scheduled(scheduler,output)
    observer.completed(output,{0:NS(outputs=[])})
    assert observer.cumulative["decode_only_batches"] == 1


def test_async_lifecycle_clipping_abort_and_id_reuse():
    rows=[]; now=[0.]
    s=ServingStats(sink=rows.append,clock=lambda:now[0])
    r=request(computed=99); scheduler=NS(requests={"r":r})
    s.registered(r); s.coverage(r,50,49,96)
    now[0]=1; b=batch(); s.scheduled(scheduler,b)
    now[0]=2; s.completed(b,result(tokens=2))
    r.num_computed_tokens=101; r.num_tokens=102
    b=batch(); s.scheduled(scheduler,b); s.context=s.batches[id(b)]
    s.observe_mtp(2,2,3,"r")
    now[0]=5; r.status.name="FINISHED_LENGTH_CAPPED"; s.freed(r)
    assert "r" in s.requests  # native free occurs before returned clipped output
    s.completed(b,result(tokens=1,finish=True))
    rec=next(x for x in rows if x["event"]=="REQUEST_COMPLETE")
    assert rec["output_tokens"]==3 and rec["tpot_s"]==1.5
    assert rec["ttft_s"]==2 and rec["e2e_s"]==5
    assert rec["mtp"]["accepted"]==2  # pre-clipping native counters
    assert rec["cohort"]=="logits_only"
    r2=request(); s.registered(r2); r2.status.name="FINISHED_ABORTED"; s.freed(r2)
    assert not s.requests
    assert s.cumulative["cache_accounted_requests"]==1


def test_tail_and_preemption_are_not_pure_requests():
    rows=[]; s=ServingStats(sink=rows.append)
    r=request(computed=96); s.registered(r); s.coverage(r,0,96,96)
    b=batch(); s.scheduled(NS(requests={"r":r}),b)
    s.completed(b,result(finish=True))
    assert rows[-1]["cohort"]=="full_checkpoint_with_tail"
    r=request("second",99); s.registered(r); b=batch("second")
    s.scheduled(NS(requests={"second":r}),b); r.num_preemptions=1
    s.context=s.batches[id(b)]; r.status.name="FINISHED_STOPPED"; s.freed(r)
    s.completed(b,result("second",finish=True))
    assert rows[-1]["cohort"]=="preempted_or_recomputed"


def test_structured_mtp_zero_width_and_summary_intervals(tmp_path):
    rows=[]; s=ServingStats(sink=rows.append)
    s.observe_mtp(0,0,3,"missing")
    s.observe_mtp(2,1,3,"missing")
    s.report(force=True)
    assert rows[-1]["cumulative"]["mtp"]==dict(events=2, drafted=2, accepted=1, positions=[1,0,0])
    s.report(force=True)
    assert rows[-1]["interval"]["mtp"]["events"]==0
    path=tmp_path/"stats.jsonl"; path.write_text("\n".join(map(json.dumps,rows)))
    report=analyze(path)
    assert report["events"]==2 and report["acceptance"]==.5
    assert report["mean_acceptance_length"]==1.5
    assert report["position_acceptance"]==[.5,0,0]


def test_25_by_10_deduplicated_requests(tmp_path):
    rows=[]; s=ServingStats(sink=rows.append)
    for repeat in range(10):
        for index in range(25):
            r=request(f"{index}-{repeat}",99 if repeat else 0)
            r.prompt_token_ids=[index]*100
            s.registered(r); s.coverage(r,99 if repeat else 0,0,96)
            b=batch(r.request_id); s.scheduled(NS(requests={r.request_id:r}),b)
            s.completed(b,result(r.request_id,finish=True))
    s.report(force=True)
    assert s.cumulative["cache_accounted_requests"]==250
    assert s.cumulative["reused_requests"]==225
    path=tmp_path/"stats.jsonl"; path.write_text("\n".join(map(json.dumps,rows)))
    report=cache_analyze(path)
    assert report["registered_token_groups"]==25
    assert all(len(g["arrivals"])==10 for g in report["groups"])


def test_hook_final_output_and_shutdown():
    # The same base hook is used by native AsyncScheduler.super().
    rows=[]
    class Scheduler:
        num_spec_tokens=3
        def add_request(self,r): self.requests[r.request_id]=r
        def _update_after_schedule(self,o):
            for rid,n in o.num_scheduled_tokens.items(): self.requests[rid].num_computed_tokens+=n
        def _free_request(self,r): del self.requests[r.request_id]
        def make_spec_decoding_stats(self,*args): return object()
        def update_from_output(self,o):
            r=self.requests["r"]; r.status.name="FINISHED_STOPPED"; self._free_request(r)
            return result(tokens=2,finish=True)
        def shutdown(self): pass
    def patch(cls,name,builder): setattr(cls,name,builder(getattr(cls,name)))
    install(NS(Scheduler=Scheduler),patch)
    scheduler=Scheduler(); scheduler.requests={}; scheduler._oscar_serving_stats=ServingStats(sink=rows.append)
    scheduler.add_request(request(computed=99)); o=batch(); scheduler._update_after_schedule(o)
    scheduler.update_from_output(o); scheduler.shutdown()
    completed=[r for r in rows if r["event"]=="REQUEST_COMPLETE"]
    assert len(completed)==1 and completed[0]["output_tokens"]==2
    assert rows[-1]["event"]=="SUMMARY" and not scheduler._oscar_serving_stats.requests


def test_boolean_sort_module_hook_preserves_indices(monkeypatch):
    import torch
    from types import ModuleType
    import oscar_ascend.plugin as plugin
    monkeypatch.setattr(plugin,"_patches",[])
    module=ModuleType("test_gdn")
    class Builder:
        def _fold_spec_sized_prefill_chunks_into_spec(self,*args): pass
    module.AscendGDNAttentionMetadataBuilder=Builder
    calls=[]
    def original(x):
        calls.append(x.dtype)
        return torch.argsort(x,stable=True)
    module._stable_argsort_for_npu=original
    plugin._patch_gdn_prefill_classification(module)
    for values in ([],[True],[False],[True,False,True,False],[True]*10,[False]*10):
        x=torch.tensor(values,dtype=torch.bool)
        assert torch.equal(module._stable_argsort_for_npu(x),torch.argsort(x.to(torch.int32),stable=True))
    assert not calls
    x=torch.tensor([2**54,2**54+1],dtype=torch.int64)
    assert torch.equal(module._stable_argsort_for_npu(x),original(x))
    assert calls==[torch.int64,torch.int64]


def test_statistics_only_excludes_inference_callbacks(monkeypatch):
    import oscar_ascend.plugin as plugin
    import oscar_ascend.integration.serving_stats as stats
    calls=[]
    monkeypatch.setattr(plugin,"_stats_only",True)
    monkeypatch.setattr(stats,"install",lambda module,patch:calls.append(module))
    module=NS()
    plugin._apply_callback(plugin._patch_runner,module)
    plugin._apply_callback(plugin._patch_scheduler,module)
    assert calls==[module]


def test_background_persistence_drains_on_shutdown(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("OSCAR_SERVING_STATS_DIR",str(tmp_path))
    s=ServingStats(background=True)
    s.registered(request())
    s.observe_mtp(3,2,3,"r")
    s.close()
    rows=[json.loads(x) for x in s.writer.path.read_text().splitlines()]
    assert [r["event"] for r in rows]==["REQUEST_REGISTERED","SUMMARY"]
    assert rows[-1]["incomplete_requests"]==1
    assert not s.writer.thread.is_alive()
    summary=rows[-1]
    assert summary["cumulative"]["mtp"]["accepted"]==2
    assert "acceptance" not in summary["cumulative"]["mtp"]
    printed=capsys.readouterr().out
    assert '"mtp"' not in printed and '"decode_mtp"' not in printed
    assert "cache total:" in printed and "decode batches/" in printed
    ServingStats.print_record(summary)
    assert '"mtp"' not in capsys.readouterr().out
    report=analyze(s.writer.path)
    assert report["acceptance"]==2/3
    assert report["mean_acceptance_length"]==3


def test_async_overlap_and_stale_request_identity():
    s=ServingStats(sink=lambda _:None)
    r=request(computed=99); scheduler=NS(requests={"r":r})
    first,second=batch(),batch()
    s.scheduled(scheduler,first)
    r.num_computed_tokens=100
    s.scheduled(scheduler,second)
    s.completed(first,result(tokens=2))
    r.status.name="FINISHED_ABORTED"; s.freed(r)
    replacement=request(computed=99); s.registered(replacement)
    s.completed(second,result(tokens=4,finish=True))
    assert s.requests["r"]["tokens"]==0
    assert s.cumulative["decode_only_batches"]==1
    assert s.cumulative["decode_only_emitted_tokens"]==0


def test_cumulative_reset_is_segmented_once(tmp_path):
    from copy import deepcopy
    rows=[]; s=ServingStats(sink=rows.append)
    s.observe_mtp(3,2,3,"r"); s.report(force=True)
    first=rows[-1]
    reset=deepcopy(first); reset["sequence"]+=1
    reset["cumulative"]["mtp"]={"events":1,"drafted":1,"accepted":0,"positions":[0,0,0]}
    later=deepcopy(reset); later["sequence"]+=1
    later["cumulative"]["mtp"]={"events":2,"drafted":2,"accepted":1,"positions":[1,0,0]}
    path=tmp_path/"reset.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in (first,reset,later)))
    report=analyze(path)
    assert report["drafted"]==5 and report["accepted"]==3
    assert len(report["warnings"])==1


def test_mtp_configuration_propagates_supported_depths():
    from pathlib import Path
    from tools.target_cli import serve_argv
    config=json.loads(Path("configs/target.json").read_text())
    for depth in (1,2,3):
        config["speculative_config"]["num_speculative_tokens"]=depth
        args=serve_argv(config)
        assert json.loads(args[args.index("--speculative_config")+1])["num_speculative_tokens"]==depth
    import pytest
    config["speculative_config"]["num_speculative_tokens"]=True
    with pytest.raises(ValueError,match="depth"):
        serve_argv(config)


def test_bounded_writer_queue_never_blocks():
    import queue
    from oscar_ascend.integration.serving_stats import Writer
    writer=object.__new__(Writer)
    writer.queue=queue.Queue(maxsize=2)
    writer.dropped=0
    writer.emit({"n":1}); writer.emit({"n":2}); writer.emit({"n":3})
    assert writer.queue.qsize()==2 and writer.dropped==1


def test_unwritable_journal_does_not_fail_requests(tmp_path,monkeypatch,capsys):
    target=tmp_path/"not-a-directory"; target.write_text("file")
    monkeypatch.setenv("OSCAR_SERVING_STATS_DIR",str(target))
    s=ServingStats(background=True)
    s.registered(request())
    s.close()
    assert s.writer.error is not None
    assert "persistence unavailable" in capsys.readouterr().err


def test_periodic_interval_is_reset_but_totals_survive():
    rows=[]; now=[0.]
    s=ServingStats(sink=rows.append,clock=lambda:now[0])
    s.observe_mtp(3,1,3,"r")
    now[0]=29; s.report(); assert not rows
    now[0]=30; s.report()
    assert rows[-1]["interval"]["mtp"]["accepted"]==1
    now[0]=60; s.report()
    assert rows[-1]["interval"]["mtp"]["accepted"]==0
    assert rows[-1]["cumulative"]["mtp"]["accepted"]==1


def test_console_empty_partial_populated_and_immutable(monkeypatch):
    from copy import deepcopy
    from oscar_ascend.integration.serving_stats import console_record, totals, cohort
    empty = dict(event="SUMMARY", cumulative=ServingStats.rendered(totals()),
                 interval=ServingStats.rendered(totals()), interval_seconds=30, incomplete_requests=0)
    assert "reuse=0/0 (-)" in console_record(empty)
    assert "TTFT=- E2E=- TPOT=-" in console_record(empty)
    assert "local=- external=- fresh=-" in console_record(empty)
    assert len(console_record({}).splitlines()) == 3
    total = totals()
    total.update(requests=120, cache_accounted_requests=100, reused_requests=90,
                 prompt_tokens=1000, local_tokens=462, external_tokens=238, fresh_tokens=300)
    full = cohort()
    full.update(N=18, ttft_n=10, ttft_sum_s=8, e2e_sum_s=429.3, tpot_n=10, tpot_sum_s=.451)
    total["cohorts"] = {"zero_prompt_compute": full, "logits_only": dict(cohort(), N=7),
                        "full_checkpoint_with_tail": dict(cohort(), N=90)}
    row = dict(empty, cumulative=ServingStats.rendered(total), incomplete_requests=27,
               interval=dict(requests=8, decode_only_batches=145))
    before = deepcopy(row)
    calls = []
    monkeypatch.setattr("builtins.print", lambda *args, **kwargs: calls.append((args, kwargs)))
    ServingStats.print_record(row)
    assert len(calls) == 1 and calls[0][1] == {"flush": True}
    assert calls[0][0][0] == (
        "[oscar-stats] requests: total=120 (+8/30s) pending=27 | reuse=90/100 (90.0%)\n"
        "[oscar-stats] cache total: local=46.2% external=23.8% fresh=30.0% | full-hit=18 logits-only=7\n"
        "[oscar-stats] full-hit total: TTFT=0.80s E2E=23.85s TPOT=45.1ms | decode batches/30s=145")
    assert row == before
    for fields in (dict(dropped_records=2), dict(persistence_error="bad\nerror"),
                   dict(dropped_records=2, persistence_error="bad")):
        lines = console_record(dict(row, **fields)).splitlines()
        assert len(lines) == 4 and lines[-1].startswith("[oscar-stats] warning:")


def test_mixed_stats_count_only_registered_pins_once():
    from oscar_ascend.integration.serving_stats import console_record
    rows = []
    stats = ServingStats(sink=rows.append)
    short, long = request("s"), request("l")
    short._oscar_native = True
    long._oscar_native = False
    for r in (short, long, short, request("unpatched")):
        stats.registered(r)
    assert [r.get("mixed_route") for r in rows] == ["native", "oscar", None]
    stats.report(force=True)
    assert "MIXED_ROUTES registered_native_bf16=1 registered_oscar_int2=1" in console_record(rows[-1])
    stats.report(force=True)
    assert "mixed_routes" not in rows[-1]["interval"]
    assert rows[-1]["cumulative"]["mixed_routes"] == {"native": 1, "oscar": 1}


def test_mixed_latency_includes_each_successful_request_in_its_original_route():
    from oscar_ascend.integration.serving_stats import console_record
    rows = []
    stats = ServingStats(sink=rows.append, clock=lambda: 0.)
    for rid, native, first, last in (("short", True, 1., 2.), ("long", False, 3., 6.)):
        r = request(rid)
        r._oscar_native = native
        stats.registered(r)
        stats.requests[rid].update(first=first, last=last, tokens=11)
        stats.finish(rid, "FINISHED_LENGTH_CAPPED", last)
    stats.report(force=True)
    lines = console_record(rows[-1])
    assert "route=native completed=1 mean_ttft_ms=1000.0 mean_tpot_ms=100.00" in lines
    assert "route=oscar completed=1 mean_ttft_ms=3000.0 mean_tpot_ms=300.00" in lines
