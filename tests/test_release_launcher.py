"""Parse the production launch plan with the installed vLLM v0.30.0 server CLI."""
from importlib.metadata import PackageNotFoundError, version
import json
import os
import subprocess
import sys

import pytest

from tools import install_serve


def test_candidate_argv_with_release_parser(capsys):
    try:
        installed = version("vllm").split("+")[0]
    except PackageNotFoundError:
        installed = None
    if installed != "0.30.0":
        pytest.skip("requires the installed vLLM v0.30.0 parser")

    assert install_serve.main(["--variant", "candidate", "--plan"]) == 0
    argv = json.loads(capsys.readouterr().out)["vllm_argv"]
    assert argv[0] == "serve"
    # Isolate native platform discovery from other tests and avoid loading
    # device drivers. make_arg_parser is the entry point used by 'vllm serve'.
    script = """
import json, sys
from vllm.entrypoints.launchers.cli_args import make_arg_parser
from vllm.utils.argparse_utils import FlexibleArgumentParser

args = make_arg_parser(FlexibleArgumentParser()).parse_args(json.load(sys.stdin))
assert args.tensor_parallel_size == 4 and args.data_parallel_size == 1
assert args.async_scheduling and args.enable_prefix_caching
assert args.max_num_batched_tokens == 16384 and args.port == 8989
assert args.speculative_config == dict(method="qwen3_5_mtp", num_speculative_tokens=3, enforce_eager=True)
assert args.compilation_config.cudagraph_mode.name == "FULL_DECODE_ONLY"
assert args.mamba_cache_dtype == args.mamba_ssm_cache_dtype == "bfloat16"
"""
    subprocess.run(
        [sys.executable, "-c", script], input=json.dumps(argv[1:]), text=True,
        env={**os.environ, "VLLM_TARGET_DEVICE": "cpu", "VLLM_PLUGINS": "",
             "TORCH_DEVICE_BACKEND_AUTOLOAD": "0"},
        check=True, timeout=120,
    )
