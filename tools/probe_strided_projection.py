"""Archive #34/#69/#111/#164: NPU parity for direct BF16 projection views."""

from types import SimpleNamespace


def stride_rotation_gate(torch, device):
    """Compare the candidate with the existing explicit-copy route on this NPU."""
    from oscar_ascend.integration.current_attention import native_current_partial
    from oscar_ascend.integration.official_math import project_inputs, rotate_inputs
    from oscar_ascend.runtime import GraphWorkspace, WorkspaceGeometry

    if torch.device(device).type != "npu":
        raise ValueError("strided rotation qualification requires NPU")
    n, h, d = 8, 6, 256
    generator = torch.Generator().manual_seed(233)
    geometry = WorkspaceGeometry(n, h, 1, d, aligned_math=True, official_math=True)
    workspace = GraphWorkspace(geometry, device)

    def fixture(*shape):
        return torch.randn(shape, generator=generator).bfloat16().to(device)

    state = SimpleNamespace(workspace=workspace, key_mean_bf16=fixture(d),
                            rotation_k_bf16=fixture(d, d), rotation_v_bf16=fixture(d, d))
    fused = fixture(n + 2, 3584)
    q, k, v = fused[2:, :h * d], fused[2:, 3072:3328], fused[2:, 3328:]
    slots = torch.arange(n, device=device, dtype=torch.int64)
    ops = torch.ops.oscar_ascend_ops

    def execute(enabled):
        projected = project_inputs(state, None, q, k, v, h, 1, d, allow_strided=enabled)
        result = rotate_inputs(ops, state, *projected, slots)
        return (*result, workspace.centered_key_bf16, workspace.rotate_status)

    def snapshot(result):
        torch.npu.synchronize()
        if workspace.rotate_status.ne(0).any().item():
            raise RuntimeError("strided rotation produced invalid query status")
        return [x.cpu().view(torch.uint8) for x in result]

    def verify(output, expected):
        if not all(torch.equal(a, b) for a, b in zip(output, expected)):
            raise RuntimeError("strided and copied projection outputs differ on NPU")

    projected = project_inputs(state, None, q, k, v, h, 1, d, allow_strided=True)
    if (projected[0].data_ptr() != workspace.query_input.data_ptr()
            or projected[1].data_ptr() != k.data_ptr() or projected[2].data_ptr() != v.data_ptr()):
        raise RuntimeError("the split-QKV fixture did not exercise direct strided K and V")

    # The legacy partial consumes original-space Q/K/V. Its real TND FIA
    # checks dense inputs; the zero-history V4 suffix consumes rotated Q/K/V.
    dense = project_inputs(state, None, q, k, v, h, 1, d, allow_strided=False)
    native_current_partial(*dense, (n,), heads=h, kv_heads=1, scale=d ** -0.5)
    exact = rotate_inputs(ops, state, *projected, slots, current_only=True)
    native_current_partial(*exact, (n,), heads=h, kv_heads=1, scale=d ** -0.5)
    torch.npu.synchronize()
    original = snapshot(execute(False))
    verify(snapshot(execute(True)), original)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, capture_error_mode="thread_local", auto_dispatch_capture=True):
        result = execute(True)
    addresses = [x.data_ptr() for x in result]
    for change in (False, True):
        if change:
            fused.copy_(fixture(n + 2, 3584))
        expected = snapshot(execute(False))
        if change and any(torch.equal(a, b) for a, b in zip(expected[:3], original[:3])):
            raise RuntimeError("the changed-input fixture did not change all three projections")
        # Both paths write the same buffers. Poison them to detect a stale or
        # missing graph write even if a previous eager run produced the golden.
        for buffer in result:
            buffer.fill_(-1)
        graph.replay()
        verify(snapshot(result), expected)
    if addresses != [x.data_ptr() for x in result]:
        raise RuntimeError("strided rotation graph moved its output buffers")
    return {"status": "passed", "eager_bitwise": True, "changed_input_replay_bitwise": True,
            "kv_bypass": True, "stable_addresses": True}
