"""Archive #86/#97: preserve global KV identity under native TP sharding.

vLLM v0.30 QKVParallelLinear selects replicated KV weights with
tp_rank // num_kv_head_replicas (references/vllm-v0.30.0, linear.py).
No device imports or inference-time tensor allocations belong here.
"""


def kv_head_indices(global_kv_heads: int, tp_rank: int, tp_size: int) -> tuple[int, ...]:
    if (any(type(x) is not int for x in (global_kv_heads, tp_rank, tp_size))
            or global_kv_heads <= 0 or tp_size <= 0 or not 0 <= tp_rank < tp_size):
        raise ValueError("positive global KV heads/TP size and a valid integer TP rank required")
    if global_kv_heads >= tp_size:
        if global_kv_heads % tp_size:
            raise ValueError("global KV heads must be divisible by TP size")
        local = global_kv_heads // tp_size
        return tuple(range(tp_rank * local, (tp_rank + 1) * local))
    if tp_size % global_kv_heads:
        raise ValueError("TP size must be divisible by global KV heads for KV replication")
    return (tp_rank // (tp_size // global_kv_heads),)
