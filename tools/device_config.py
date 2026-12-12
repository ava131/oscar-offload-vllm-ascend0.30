"""Archive #123/#94: explicit placement, validated before deployment."""

from collections.abc import Mapping


def validate_devices(devices):
    if (not isinstance(devices, list) or not devices
            or any(type(x) is not int or x < 0 for x in devices)
            or len(set(devices)) != len(devices)):
        raise ValueError("devices must contain unique nonnegative physical NPU IDs")
    return devices


def required_devices(tp, dp):
    if any(type(x) is not int or x <= 0 for x in (tp, dp)):
        raise ValueError("tensor/data parallel sizes must be positive integers")
    return tp * dp


def validate_placement(config):
    devices = validate_devices(config.get("devices"))
    # Resource collectors only have a device list; service configs also bind
    # the required local parallel capacity. Extra visible chips remain legal.
    if "tensor_parallel_size" in config:
        tp, dp = config["tensor_parallel_size"], config.get("data_parallel_size", 1)
        count = required_devices(tp, dp)
        if len(devices) < count:
            raise ValueError(f"devices selects {len(devices)} physical NPUs but TP={tp}, DP={dp} requires at least {count}")
    return devices


def resolve_visible_devices(tp_size: int, dp_size: int, env: Mapping[str, str],
                            device_ids: list[int] | None = None) -> list[int]:
    """Resolve single-host vLLM device selection before it shards dense replicas."""
    visible = env.get("ASCEND_RT_VISIBLE_DEVICES", "").strip()
    if device_ids is not None:
        validate_devices(device_ids)
    if visible:
        parts = [item.strip() for item in visible.split(",")]
        if not all(item.isdecimal() for item in parts):
            raise ValueError(f"ASCEND_RT_VISIBLE_DEVICES must list non-negative device IDs, got {visible!r}")
        devices = validate_devices([int(item) for item in parts])
        # EngineArgs._resolve_device_ids treats numeric IDs as indices only
        # when visibility was explicitly restricted before invoking vllm.
        if device_ids is not None:
            if max(device_ids) >= len(devices):
                raise ValueError(f"--device-ids index {max(device_ids)} is outside ASCEND_RT_VISIBLE_DEVICES={visible}")
            devices = [devices[i] for i in device_ids]
    elif device_ids is not None:
        devices = list(device_ids)
    else:
        return list(range(required_devices(tp_size, dp_size)))

    return validate_placement({"devices": devices, "tensor_parallel_size": tp_size,
                               "data_parallel_size": dp_size})
