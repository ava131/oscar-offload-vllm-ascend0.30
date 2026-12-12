"""Archive #123/#94: explicit placement, validated before deployment."""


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
