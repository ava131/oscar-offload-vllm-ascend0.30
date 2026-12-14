"""Archive #126/#148/#164 and 23ed471 #178: real rows and caller-owned V2 buffers."""
import pytest
import torch

from oscar_ascend.integration import current_fia_v2 as fia


@pytest.mark.parametrize("mode, ends, expected", [
    ("v1", (1, 2), None), ("c", (2, 4), "TND"), ("c", (2, 5), "TND"),
    ("b", (1,), "BSND"), ("b", (3, 6), "BSND"), ("b", (3, 5), None)])
def test_select_layout_on_real_rows(mode, ends, expected):
    assert fia.current_fia_layout(mode, ends) == expected


def test_unknown_mode_is_rejected():
    with pytest.raises(fia.CurrentAttentionError, match="unknown"):
        fia.current_fia_layout("auto", (3,))


def _args(ends, layout, heads=6, kv_heads=1):
    t, d = ends[-1], 256
    return dict(query=torch.empty(t, heads, d, dtype=torch.bfloat16),
                key=torch.empty(t, kv_heads, d, dtype=torch.bfloat16),
                value=torch.empty(t, kv_heads, d, dtype=torch.bfloat16),
                cumulative=ends, heads=heads, kv_heads=kv_heads, scale=d ** -.5, layout=layout,
                output=torch.empty(t, heads, d, dtype=torch.bfloat16),
                lse=torch.empty(t, heads, 1), lse_scratch=torch.empty(t, heads, 1))


@pytest.mark.parametrize("layout,ends,heads,kv_heads", [
    ("TND", (1,), 6, 1), ("TND", (2, 5), 6, 1),
    ("BSND", (3, 6), 6, 1), ("BSND", (1, 2), 6, 1),
    ("TND", (2, 5), 12, 2), ("TND", (2, 5), 3, 1)])
def test_raw_out_schema_mask_lse_order_and_stable_pointers(monkeypatch, layout, ends, heads, kv_heads):
    args = _args(ends, layout, heads, kv_heads)
    batch, size = len(ends), ends[0]
    sequence_head_lse = torch.arange(ends[-1] * heads, dtype=torch.float32).view(-1, heads, 1)
    raw_mask = torch.triu(torch.ones(2048, 2048, dtype=torch.int8), 1)
    fia._causal_mask.cache_clear()
    monkeypatch.setattr(fia, "_v1_mask", lambda dev: raw_mask)
    calls = []

    def kernel(q, k, v, *, input_layout, num_query_heads, num_key_value_heads, softmax_scale,
               atten_mask=None, sparse_mode=0, next_tokens, return_softmax_lse, out, **lengths):
        attention_out, softmax_lse = out
        calls.append(input_layout)
        assert num_query_heads == heads and num_key_value_heads == kv_heads
        assert softmax_scale == 256 ** -.5 and next_tokens == 0 and return_softmax_lse
        mask_required = layout == "TND" or size > 1
        if mask_required:
            assert sparse_mode == 3 and atten_mask.dtype == torch.bool
            assert atten_mask.shape == (2048, 2048) and atten_mask.data_ptr() == raw_mask.data_ptr()
            assert atten_mask[2, 3] and not atten_mask[2, 2]
        else:
            assert sparse_mode == 0 and atten_mask is None
        if layout == "TND":
            assert lengths == {"actual_seq_qlen": list(ends), "actual_seq_kvlen": list(ends)}
            assert q.shape == (ends[-1], heads, 256) and k.shape == (ends[-1], kv_heads, 256)
            assert softmax_lse.data_ptr() == args["lse"].data_ptr()
            softmax_lse.copy_(sequence_head_lse)
        else:
            assert not lengths
            assert q.shape == (batch, size, heads, 256) and k.shape == (batch, size, kv_heads, 256)
            assert softmax_lse.shape == (batch, heads, size, 1)
            assert softmax_lse.data_ptr() == args["lse_scratch" if size > 1 else "lse"].data_ptr()
            softmax_lse.copy_(sequence_head_lse.view(batch, size, heads, 1).transpose(1, 2))
        assert k.shape == v.shape and attention_out.shape == q.shape
        assert attention_out.data_ptr() == args["output"].data_ptr()
        attention_out.fill_(1)
        return attention_out, softmax_lse

    # Exercise PyTorch argument binding against the post7 binary's keyword
    # types and defaults used here, including its single Tensor[] out.
    namespace = f"oscar_fia_abi_{layout.lower()}_{ends[-1]}_{heads}_{kv_heads}"
    lib = torch.library.Library(namespace, "DEF")
    lib.define("fia.out(Tensor query, Tensor key, Tensor value, *, Tensor? atten_mask=None, "
               "SymInt[]? actual_seq_qlen=None, SymInt[]? actual_seq_kvlen=None, "
               "int num_query_heads=1, int num_key_value_heads=0, float softmax_scale=1., "
               "int next_tokens=2147483647, str input_layout=\"BSH\", int sparse_mode=0, "
               "bool return_softmax_lse=False, Tensor? workspace=None, Tensor[] out) -> (Tensor, Tensor)")
    lib.impl("fia.out", kernel, "CPU")
    op = getattr(torch.ops, namespace).fia.out
    with pytest.raises(RuntimeError, match="missing value for argument 'out'"):
        op(args["query"], args["key"], args["value"], attention_out=args["output"], softmax_lse=args["lse"])
    monkeypatch.setattr(fia, "_out_op", lambda _: op)
    try:
        output, lse = fia.current_fia_v2_out(**args)
    finally:
        fia._causal_mask.cache_clear()
    assert calls == [layout]
    assert output is args["output"] and lse is args["lse"]
    assert torch.all(output == 1) and torch.equal(lse, sequence_head_lse)


@pytest.mark.parametrize("fault,expected", [
    ("lengths", "cumulative"), ("alias", "overlap"), ("wrong_dtype", "float32"),
    ("dense_ragged", "equal"), ("no_lse_scratch", "float32")])
def test_rejects_invalid_arguments_before_enqueue(monkeypatch, fault, expected):
    args = _args((2, 5), "TND")
    if fault == "lengths":
        args["cumulative"] = (2, 4)
    elif fault == "alias":
        # Nonzero storage offset must still detect the overlap.
        base = torch.empty(6, 6, 256, dtype=torch.bfloat16)
        args.update(query=base[:-1], output=base[1:])
    elif fault == "wrong_dtype":
        args["lse"] = args["lse"].bfloat16()
    elif fault == "dense_ragged":
        args["layout"] = "BSND"
    else:
        args = _args((2, 4), "BSND")
        args["lse_scratch"] = None
    monkeypatch.setattr(fia, "_out_op", lambda _: lambda *a, **kw: pytest.fail("unexpected enqueue"))
    with pytest.raises(fia.CurrentAttentionError, match=expected):
        fia.current_fia_v2_out(**args)


def test_replacement_of_out_buffer_fails_closed(monkeypatch):
    args = _args((1, 2), "BSND")
    def replace_output(*qkv, out, **kwargs):
        return out[0].clone(), out[1]

    monkeypatch.setattr(fia, "_out_op", lambda _: replace_output)
    with pytest.raises(fia.CurrentAttentionError, match="replaced"):
        fia.current_fia_v2_out(**args)


def test_host_cannot_launch_production_v2_operator():
    with pytest.raises(fia.CurrentAttentionError, match="requires NPU"):
        fia.current_fia_v2_out(**_args((1, 2), "TND"))
