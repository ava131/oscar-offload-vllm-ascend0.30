import pytest
import torch

from tools.probe_argsort_engine import cases, main, patched_sort


def test_actual_wrapper_preserves_stability_and_large_integers():
    native, candidate = patched_sort(torch)
    for value in cases(torch, 129).values():
        assert torch.equal(native(value), candidate(value))
    large = cases(torch, 129)["int64"]
    assert not torch.equal(torch.argsort(large, stable=True),
                           torch.argsort(large.float(), stable=True))


@pytest.mark.parametrize("args", [["--size", "0"], ["--repeats", "33"]])
def test_probe_bounds_before_device_import(tmp_path, args):
    with pytest.raises(SystemExit) as error:
        main(["--output", str(tmp_path / "capture"), *args])
    assert error.value.code == 2


def test_existing_output_not_overwritten(tmp_path):
    with pytest.raises(SystemExit) as error:
        main(["--output", str(tmp_path)])
    assert error.value.code == 2
