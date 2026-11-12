# Archive #84/#85: bounded startup and native serving pools.
import pytest
from tools import startup_threads as threads
from tools.compile_cache import _config_identity


def test_auto_uses_all_affinity_cpus(monkeypatch):
    monkeypatch.setattr(threads, "available_cpus", lambda: 96)
    assert threads.resolve_workers("auto") == 96
    assert threads.resolve_workers(32) == 32


@pytest.mark.parametrize("value", [0, -1, True, "1.5", "bad"])
def test_invalid_parallelism(value):
    with pytest.raises(ValueError):
        threads.resolve_workers(value)


def test_serving_removes_inherited_tuning():
    original = {key: "96" for key in threads.THREAD_ENV}
    original["ASCEND_RT_VISIBLE_DEVICES"] = "0,1,2,3"
    result = threads.serving_env(original)
    assert result["OMP_NUM_THREADS"] == "1"
    assert all(key not in result for key in threads.THREAD_ENV if key != "OMP_NUM_THREADS")
    assert original["OMP_NUM_THREADS"] == "96"
    assert result["ASCEND_RT_VISIBLE_DEVICES"] == "0,1,2,3"

