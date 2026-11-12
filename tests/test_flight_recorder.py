import json

from oscar_ascend.integration.flight_recorder import Recorder


def test_bounds_and_incremental_persistence(tmp_path):
    recorder = Recorder(tmp_path)
    for batch in range(70):
        recorder.record("batch_begin", index=batch)
        for _ in range(300):
            recorder.record("guard_submit", site="x" * 500)
    assert len(recorder.batches) == 64
    assert all(len(rows) <= 256 and size <= 65536 for rows, size in recorder.batches)
    recorder.flush()
    size = recorder.path.stat().st_size
    recorder.flush()
    assert recorder.path.stat().st_size == size
    rows = [json.loads(line) for line in recorder.path.read_text().splitlines()]
    assert rows[0]["index"] == 6
    assert rows[-1]["batch"] == 70


def test_rotation_keeps_two_files(tmp_path):
    recorder = Recorder(tmp_path)
    recorder.path.write_bytes(b"x" * (8 << 20))
    recorder.record("batch_begin")
    recorder.flush()
    assert recorder.path.with_suffix(".jsonl.1").stat().st_size == 8 << 20
    assert len(list(tmp_path.iterdir())) == 2


def test_exception_survives_full_batch(tmp_path):
    recorder = Recorder(tmp_path)
    for _ in range(300):
        recorder.record("guard_submit", site="x" * 500)
    recorder.record("exception", error="original error")
    recorder.flush()
    assert json.loads(recorder.path.read_text().splitlines()[-1])["event"] == "exception"


def test_runner_preserves_exception_and_arguments(monkeypatch):
    from types import SimpleNamespace
    from oscar_ascend import plugin
    from oscar_ascend.integration import flight_recorder
    rows = []
    monkeypatch.setenv("OSCAR_FLIGHT_LOG_DIR", "/unused")
    monkeypatch.setattr(plugin, "_observer_requested", lambda: False)
    monkeypatch.setattr(flight_recorder, "record", lambda event, **kw: rows.append((event, kw)))
    error = RuntimeError("original")
    batch = SimpleNamespace(num_scheduled_tokens={"request": 903}, total_num_scheduled_tokens=903)
    class Runner:
        def execute_model(self, scheduler_output):
            assert scheduler_output is batch
            raise error
    try:
        plugin._patch_passive_runner(SimpleNamespace(NPUModelRunner=Runner))
        try:
            Runner().execute_model(batch)
        except RuntimeError as caught:
            assert caught is error
        else:
            raise AssertionError("exception swallowed")
        assert [event for event, _ in rows] == ["batch_begin", "exception"]
    finally:
        plugin.unregister()
