from typing import Any


TARGET_TRUE_VALUES = {"yes", "1", "true", "churned"}
TARGET_FALSE_VALUES = {"no", "0", "false", "stayed"}


def normalize_target(value: Any) -> int:
    if isinstance(value, bool):
        return int(value)
    text = str(value).strip().lower()
    if text in TARGET_TRUE_VALUES:
        return 1
    if text in TARGET_FALSE_VALUES:
        return 0
    raise ValueError(f"Unsupported target value: {value!r}")

