"""Archive #126/#145/#148/#172/#174: source and route protection.

The fixed hashes were read from git show 232b563b:<path> and 34bc2b75:<path>.
They protect the complete decoder and unchanged current-only/C4/routing path,
while retaining the independently changed C16 from 34bc2b75. No context-length
parameter or new threshold is permitted in those pinned dispatch/runtime files.
This does not assert that every 32K stage is original: warm C16 still differs
from 232b563b, and no source/host check proves device or end-to-end speed.
"""
from __future__ import annotations

import hashlib
import inspect
import json
from pathlib import Path

import pytest

from oscar_ascend.integration.current_only_plan import plan_current_suffix
from oscar_ascend.ops.cv_dispatch import OFFICIAL_CV_MAP, select_cv_op
from tools import generate_official_attention as generated
from tools.official_decode_release import transform
from tools import install_serve, observe_serve
from tools.serving_variants import variant_config

ROOT = Path(__file__).resolve().parents[1]
BASE_232B_SHA256 = {
    "csrc/kernels/attention_cv_official_decode.cpp": "817a5cbb7738e9ad572e39796838cd915a902c98301c452e21caefe6ceaebc22",
    "csrc/kernels/attention_cv_official_cluster4.cpp": "5069fa48b89a72d78b269b42c50be833007dd24e3bd05eceda0a62ceec722858",
    "oscar_ascend/integration/current_only_dispatch.py": "14b588f4a86c21660b023f3469cc17ecae84d592698b983cabf1faa7a7b08646",
    "oscar_ascend/integration/current_only_plan.py": "7f5fa1d9ab5a1f48c396eb9978f16b8fe8257a9115df5a4989b45825c4f2d366",
    "oscar_ascend/integration/current_attention.py": "79da9df9abecd6f02f386afac83b9c21e4d347fe02fcfe8376465f54192a823c",
    "oscar_ascend/ops/cv_dispatch.py": "40a27b068cf051a8dee562340c3ea9c2133311de48c422fde9243267c7cbf5b6",
    "oscar_ascend/integration/impl.py": "069ce6aa7038f1b9378efaf42eaaf4b9b8a400257b3304dd537442c7d49ebe3a",
    "oscar_ascend/runtime.py": "4660b4a6c60384528a1c238215618ecb12d38926c0ae80a38da0c42b71accd9f",
}
RETAINED_34BC_SHA256 = {
    "csrc/kernels/attention_cv_official_cluster16.cpp": "1bcf9ccfe0181f3103b255f67589845a9d83b4e232baa9aa11561b61326d8264",
    "csrc/kernels/attention_official_finite.h": "776e507213aba7e7089dcc5c4706944859f4916929e9ad1688a22b90d1abd695",
}


def digest(data):
    return hashlib.sha256(data.encode() if isinstance(data, str) else data).hexdigest()


def without_finite_candidate(path, source):
    """Only the explicitly authorized symbol/config overlay may bypass a pin.

    Removing these exact fragments reconstructs the accepted whole source;
    changes to any old scheduling/validation statement still fail the hash.
    """
    # Static reviewed bundle hunks, not generated during tests. Reverse only
    # these exact context-bound edits, then retain the original whole-source
    # pins below; any unlisted scheduling/math/ABI edit still fails the hash.
    # This round adds separate resident/lazy kernels and an opt-in diagnostic
    # proxy. Reverse reviewed exact hunks before the older pinned overlays.
    if path == 'csrc/kernels/attention_cv_official_decode.cpp':
        source = transform(source, reverse=True)
    for fixture in ("partition_starts_host_overlay", "current_fia_host_overlay",
                    "tensor_parallel_host_overlay", "offload_host_overlay",
                    "attention_port_host_overlay", "attention_pipeline_host_overlay",
                    "attention_bundle_host_overlay"):
        changes = json.loads((ROOT / f"tests/fixtures/{fixture}.json").read_text())
        for new, old in changes.get(path, []):
            assert source.count(new) == 1, path
            source = source.replace(new, old)
    replacements = {
        'oscar_ascend/ops/cv_dispatch.py': [
            ('CLUSTER_FINITE_CV_MAP = {f"attention_cv_official_cluster{size}_out":\n'
             '                       f"attention_cv_official_finite_cluster{size}_out" for size in (4, 16)}\n'
             'CLUSTER_FINITE_CV_OPS = frozenset(CLUSTER_FINITE_CV_MAP.values())\n', ''),
            ('CONTROL_C16_CV_OP}) | CLUSTER_FINITE_CV_OPS', 'CONTROL_C16_CV_OP})')],
        'oscar_ascend/integration/impl.py': [
            ('OFFICIAL_CV_MAP, CLUSTER_FINITE_CV_MAP', 'OFFICIAL_CV_MAP'),
            ('            if self.provider.config.get("experimental_cluster_finite_fastpath", False):\n'
             '                cv_name = CLUSTER_FINITE_CV_MAP.get(cv_name, cv_name)\n', ''),
            ('OFFICIAL_CV_OPS, CLUSTER_FINITE_CV_OPS', 'OFFICIAL_CV_OPS'),
            ('OFFICIAL_CV_OPS | CLUSTER_FINITE_CV_OPS:', 'OFFICIAL_CV_OPS:')],
        'oscar_ascend/runtime.py': [
            (', "experimental_official_math", "experimental_cluster_finite_fastpath"):', ', "experimental_official_math"):'),
            ('        if self.config.get("experimental_cluster_finite_fastpath",False) and not self.config.get("experimental_official_math",False):\n'
             '            raise OscarReadinessError("cluster finite fastpath requires official BF16 math")\n', ''),
            ('        if self.config.get("experimental_cluster_finite_fastpath", False):\n'
             '            from .ops.cv_dispatch import CLUSTER_FINITE_CV_OPS\n'
             '            require_capabilities(CLUSTER_FINITE_CV_OPS)\n', '')],
        'tools/serving_variants.py': [
            ('    "cluster_finite_fastpath": "experimental_cluster_finite_fastpath",\n', ''),
            ('    if selected.get("experimental_cluster_finite_fastpath", False) and not selected.get("experimental_official_math", False):\n'
             '        raise ValueError("cluster finite fastpath requires official BF16 math")\n', ''),
            ('            **({"cluster_finite_operators": ["attention_cv_official_finite_cluster4_out",\n'
             '                                             "attention_cv_official_finite_cluster16_out"]}\n'
             '               if config.get("experimental_cluster_finite_fastpath", False) else {}),\n', ''),
            ('"attention_cv_official_finite_cluster16_out" if config.get("experimental_cluster_finite_fastpath",False) else ', '')],
    }
    for new, old in replacements.get(path, []):
        assert source.count(new) == 1
        source = source.replace(new, old)
    return source


@pytest.mark.parametrize("path,expected", sorted(BASE_232B_SHA256.items()))
def test_restored_and_unchanged_production_bytes_match_232b(path, expected):
    assert digest(without_finite_candidate(path, (ROOT / path).read_text())) == expected


@pytest.mark.parametrize("path,expected", sorted(RETAINED_34BC_SHA256.items()))
def test_complete_c16_and_certificate_remain_34bc(path, expected):
    assert digest((ROOT / path).read_bytes()) == expected


def test_default_and_packaged_generation_cannot_reenable_decode_cast_experiment():
    path = ROOT / "csrc/kernels/attention_cv_official_decode.cpp"
    expected = BASE_232B_SHA256[str(path.relative_to(ROOT))]
    assert inspect.signature(generated.decode).parameters["optimize"].default is False
    assert digest(generated.decode()) == expected
    assert digest(generated.decode(optimize=False)) == expected
    packaged = generated.outputs()[path]
    assert digest(packaged) == "82064d7748487b64e6120833c0ee9b47c6c60fe0d92e9264a78984968c52ad8f"
    assert digest(transform(packaged, reverse=True)) == expected
    assert digest(generated.cluster(16)) == RETAINED_34BC_SHA256[
        "csrc/kernels/attention_cv_official_cluster16.cpp"]
    assert digest(generated.cluster(4)) == BASE_232B_SHA256[
        "csrc/kernels/attention_cv_official_cluster4.cpp"]


def test_variant_source_only_adds_retired_policy_cleanup_to_accepted_source():
    text = (ROOT / 'tools/serving_variants.py').read_text()
    text = without_finite_candidate('tools/serving_variants.py', text)
    cleanup = """    # User withdrew the unsuccessful exact-current delivery. A reused
    # generated config must not carry its retired policy into any variant.
    selected.pop('oscar_current_only_policy', None)
"""
    assert text.count(cleanup) == 1
    assert text.index(cleanup) == text.index('    selected = dict(config)\n') + len(
        '    selected = dict(config)\n')
    # This hash is the accepted 614c source, not a hash of the withdrawal.
    assert digest(text.replace(cleanup, '').replace('    "compact_all_later_mtp": "experimental_compact_all_later_mtp",\n', '')) == '354061eb242f8730ef0326674240b339f4f6539ad563c0924c8c0ceb3e7a5c4f'


@pytest.mark.parametrize('prefix', [False, True])
def test_candidate_configuration_matches_accepted_performance_base(prefix):
    expected = json.loads((ROOT / 'reports/precision_stability_20261028/accepted_candidate_config.json').read_text())
    expected['enable_prefix_caching'] = prefix
    expected['kv_offload'] = {"enabled": True, "backend": "memcache", "load_async": True,
                              "max_batch_objects": 256, "timeout_seconds": 60}
    expected['experimental_compact_all_later_mtp'] = True
    expected['current_fia_mode'] = 'c'
    expected['experimental_cluster_finite_fastpath'] = True
    from oscar_ascend.ops.cv_dispatch import CLUSTER_PERF_FLAGS, OFFICIAL_FUSION_FLAGS, CLUSTER_PIPELINE_FLAGS
    from oscar_ascend.attention_options import FLAGS
    expected.update({flag:True for flag in (*CLUSTER_PERF_FLAGS,*OFFICIAL_FUSION_FLAGS,*CLUSTER_PIPELINE_FLAGS,*FLAGS.values())})
    assert candidate_config(prefix) == expected


@pytest.mark.parametrize('variant', [None, 'candidate', 'native', 'baseline'])
@pytest.mark.parametrize('retired', ['native_exact', 'rotated_v4', 'stale_unknown_value'])
def test_reused_generated_config_cannot_reenable_retired_current_policy(variant, retired):
    clean = candidate_config()
    stale = dict(clean, oscar_current_only_policy=retired)
    assert variant_config(stale, variant) == variant_config(clean, variant)
    assert stale['oscar_current_only_policy'] == retired  # Do not mutate caller input.


def candidate_config(prefix=True):
    config = json.loads((ROOT / "configs/target.json").read_text())
    config["enable_prefix_caching"] = prefix
    return variant_config(config, "candidate")


def selected_operator(tokens, longest, *, later_draft=False):
    config = candidate_config()
    names = ("fast_unpack", "mixed_cv", "striped_cache", "decode_bundle",
             "c4_member_pipeline", "mdl_decode", "c16_member_pipeline",
             "hybrid_l1_decode", "c16_l1_reuse", "bf16_attention")
    flags = {name: config.get("experimental_" + name, False) for name in names}
    selected = select_cv_op(16, 6, 1, tokens, longest,
                            q1_draft=later_draft, **flags)
    assert config["experimental_official_math"] is True
    return OFFICIAL_CV_MAP[selected]


@pytest.mark.parametrize("tokens,longest,later_draft,operator", [
    (128, 4, False, "attention_cv_official_decode_out"),
    (512, 4, False, "attention_cv_official_decode_out"),
    (128, 1, True, "attention_cv_official_decode_q1_out"),
    (16384, 1, True, "attention_cv_official_decode_q1_out"),
    (1536, 1536, False, "attention_cv_official_cluster4_out"),
    (8191, 8191, False, "attention_cv_official_cluster4_out"),
    (8192, 8192, False, "attention_cv_official_cluster16_out"),
    (13824, 13824, False, "attention_cv_official_cluster16_out"),
    (16384, 16384, False, "attention_cv_official_cluster16_out"),
])
def test_actual_candidate_keeps_existing_shape_routes(tokens, longest, later_draft, operator):
    # These are pre-existing query-shape routes. Whole-file pins above reject
    # new context parameters or thresholds without keyword-based false alarms.
    assert selected_operator(tokens, longest, later_draft=later_draft) == operator


@pytest.mark.parametrize("fresh,tails", [
    (3072, (1024,)),
    (4608, (2304, 1280)),
    (13824, (1536, 1024)),
])
def test_short_prefill_current_only_and_c4_paths_are_fully_preserved(fresh, tails):
    # Isolated APC cold-request 4K/8K/16K production-policy replay shapes;
    # these are route fixtures, not a reconstruction of the user's traffic.
    plan = plan_current_suffix([0, fresh], [fresh], actual_tokens=fresh,
                               padded_tokens=fresh)
    assert plan.prefix_requests == 0 and plan.fresh_tokens == fresh
    context = fresh
    for count in tails:
        assert plan_current_suffix([0, count], [context + count], actual_tokens=count,
                                   padded_tokens=count) is None
        assert selected_operator(count, count) == "attention_cv_official_cluster4_out"
        context += count
    # 32K's warm13824 chunk is intentionally NOT described as restored.
    assert selected_operator(13824, 13824) == "attention_cv_official_cluster16_out"


@pytest.mark.parametrize("entry", [install_serve.main, observe_serve.main])
@pytest.mark.parametrize("prefix", [False, True])
def test_candidate_entrypoints_preserve_16k_budget_and_explicit_apc(entry, prefix, capsys):
    option = "--enable-prefix-caching" if prefix else "--no-enable-prefix-caching"
    assert entry(["--variant", "candidate", "--plan", option]) == 0
    report = json.loads(capsys.readouterr().out)
    argv = report["vllm_argv"]
    assert argv[argv.index("--max-num-batched-tokens") + 1] == "16384"
    assert option in argv
    assert ("--no-enable-prefix-caching" if prefix else "--enable-prefix-caching") not in argv
    assert report["runtime_selection"]["prefix_caching"] is prefix
    assert report["runtime_selection"]["aligned_c16_operator"] == "attention_cv_official_pipeline_cluster16_out"
    assert "--scheduler-cls" not in argv
    assert candidate_config(prefix)["max_num_batched_tokens"] == 16384
