"""Versioned diagnostic counters; raw ticks are never CPU performance evidence."""
SCHEMA_ID = "oscar_internal_cycles_v1"
CLOCK_HZ = 50_000_000
CLOCK_SOURCE = "csrc/experiments/c16_timer_20261019/clock_contract.json"
MAX_SAMPLES = 8
ACTORS = 96
STATE_WORDS = 8
HEADER_WORDS = 24
RECORD_WORDS = 128
PHASES = (
    "init", "process_other", "task_metadata", "query_load", "history_load",
    "precise_load", "unpack_k", "unpack_v", "publish_kv", "b1_load", "qk",
    "pv", "softmax_load", "softmax_math", "softmax_publish", "state_restore",
    "state_spill", "normalize", "output_publish", "cross_wait", "bf16_cast",
    "task_other", "cluster_other", "finite_mask", "softmax_tiling",
    "softmax_compute", "alpha_update", "quantize", "pack", "metadata_read",
    "raw_store", "tag_commit", "merge_load", "merge_weights", "merge_reduce",
    "prepare_map", "prepare_publish", "copy_validate", "final_inverse", "reserved",
)


def bank_words(samples=MAX_SAMPLES):
    if type(samples) is not int or not 1 <= samples <= MAX_SAMPLES:
        raise ValueError("samples must be in [1,8]")
    # Fixed physical stride is part of the graph ABI; samples only limits writes.
    return ACTORS * (STATE_WORDS + MAX_SAMPLES * RECORD_WORDS)


def decode_bank(raw, samples, epoch):
    if len(raw) != bank_words(samples):
        raise ValueError("diagnostic counter bank size mismatch")
    records, issues = [], []
    stride = STATE_WORDS + MAX_SAMPLES * RECORD_WORDS
    for actor in range(ACTORS):
        base = actor * stride
        if raw[base] != epoch:
            continue
        count = raw[base + 1]
        if not 0 <= count <= samples:
            issues.append(f"actor {actor}: invalid count {count}")
            continue
        for sample in range(count):
            start = base + STATE_WORDS + sample * RECORD_WORDS
            row = raw[start:start + RECORD_WORDS]
            magic, version, identity, engine, core, lane, total, summed, flags, ready = row[:10]
            phases = row[HEADER_WORDS:HEADER_WORDS + 2 * len(PHASES):2]
            calls = row[HEADER_WORDS + 1:HEADER_WORDS + 2 * len(PHASES):2]
            identity_ok = (row[20] == 1 and 0 <= core < 32 and engine in (0,1,2)
                           and actor == core*3+engine and lane == (-1 if engine==0 else engine-1)) or (
                           row[20] == 0 and 0 <= core < ACTORS and actor == core and engine==1 and lane==0)
            valid = (magic == 0x4f534349 and version == 1 and identity == actor and identity_ok
                     and ready == 1 and flags == 0 and row[11] == 0
                     and total > 0 and 0 < sum(phases) == summed <= total
                     and row[13] - row[12] == total and row[14] == epoch
                     and row[15] > 0 and row[16] >= 0 and row[17] == samples
                     and row[18] == len(PHASES) and row[19] == RECORD_WORDS
                     and all(v >= 0 for v in phases + calls))
            if not valid:
                issues.append(f"actor {actor} sample {sample}: invalid accounting/header")
            records.append(dict(actor=actor, sample=sample, core=core, engine=engine,
                node_id=row[15], batch=row[16], total_ticks=total, other_ticks=total-summed,
                begin_ticks=row[12], end_ticks=row[13], valid=valid,
                phase_ticks=dict(zip(PHASES, phases)), phase_counts=dict(zip(PHASES, calls))))
    return dict(actors=records, counters_valid=bool(records) and not issues, issues=issues,
                coverage="observed" if records else "not_observed",
                sample_semantics="first bounded invocations independently per actor; not complete kernel executions")
