"""OSCAR official attention options, numbered as in the 910B4 porting table."""

FLAGS = {
    2: "experimental_strided_projection",
    3: "experimental_skip_negative_slots",
    4: "experimental_coalesce_history_writes",
}


def writer_flags(config):
    return int(config.get(FLAGS[3], False)) | (int(config.get(FLAGS[4], False)) << 1)


def writer_selection(config):
    return "store_aligned_int2_runs_out" if writer_flags(config) else "store_aligned_int2_out"
