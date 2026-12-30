"""Bytecode for an ordered sequence of hybrid language layers. No model-specific IDs."""

from __future__ import annotations

import json
from collections.abc import Sequence

OPS = ("conv", "full_attention", "sliding_attention", "linear_attention")
MAX_CONFIG_BYTES = 65536
MAX_CODE_BYTES = 66


def _fields(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate configuration key")
        result[key] = value
    return result


def _reject(value):
    raise ValueError("Non-finite JSON constant")


def compile_schedule(data: bytes) -> bytes:
    """Read the text schedule only. The runtime must bind it to the exact source separately."""
    if not isinstance(data, bytes) or not 0 < len(data) <= MAX_CONFIG_BYTES:
        raise ValueError("Expected a bounded JSON configuration")
    try:
        cfg = json.loads(data.decode("utf-8"), object_pairs_hook=_fields, parse_constant=_reject)
    except RecursionError as exc:
        raise ValueError("Excessive nesting") from exc
    if isinstance(cfg, dict) and "text_config" in cfg:
        cfg = cfg["text_config"]
    if not isinstance(cfg, dict):
        raise ValueError("Invalid text configuration")  # noqa: TRY004 - malformed input bytes
    layers = cfg.get("layer_types")
    count = cfg.get("num_hidden_layers")
    if type(count) is not int or not isinstance(layers, list) or len(layers) != count:
        raise ValueError("Layer count mismatch")
    return encode(layers)


def encode(layers: Sequence[str]) -> bytes:
    if not isinstance(layers, (list, tuple)) or not 1 <= len(layers) <= 255:
        raise ValueError("Expected 1..255 layers")
    if any(type(x) is not str or x not in OPS for x in layers):
        raise ValueError("Unsupported operator")
    ids = tuple(OPS.index(x) for x in layers)
    n = len(ids)
    # Select the shortest motif. In ties the shorter prefix wins.
    for total in range(1, min(n, 7) + 1):
        for prefix in range(max(0, total - 4), min(3, total - 1) + 1):
            period = total - prefix
            if ids[total:] != ids[prefix : n - period]:
                continue
            header = n | (prefix << 8) | ((period - 1) << 10)
            code = header | sum(i << (12 + 2 * j) for j, i in enumerate(ids[:total]))
            return code.to_bytes((12 + 2 * total + 7) // 8, "little")
    # Zero first byte means literal, then depth and four packed opcodes per byte.
    payload = sum(i << (2 * j) for j, i in enumerate(ids))
    return bytes((0, n)) + payload.to_bytes((n + 3) // 4, "little")


def expand(code: bytes) -> tuple[str, ...]:
    """Reject truncation, trailing data, nonzero padding or alternate encodings."""
    if not isinstance(code, bytes) or not 2 <= len(code) <= MAX_CODE_BYTES:
        raise ValueError("Invalid schedule size")
    if code[0]:
        n = code[0]
        prefix = code[1] & 3
        period = ((code[1] >> 2) & 3) + 1
        total = prefix + period
        if total > n or len(code) != (12 + 2 * total + 7) // 8:
            raise ValueError("Invalid cycle bounds")
        raw = int.from_bytes(code, "little") >> 12
    else:
        n = total = code[1]
        if not n or len(code) != 2 + (n + 3) // 4:
            raise ValueError("Invalid literal bounds")
        prefix, period = 0, n
        raw = int.from_bytes(code[2:], "little")
    items = tuple(OPS[(raw >> (2 * j)) & 3] for j in range(total))
    result = items[:prefix] + (items[prefix:] * ((n - prefix + period - 1) // period))[: n - prefix]
    if encode(result) != code:
        raise ValueError("Non-canonical program or unused bits")
    return result


def bind(code: bytes, config: bytes) -> tuple[str, ...]:
    """An operator schedule alone is never permission to reinterpret another architecture."""
    layers = expand(code)
    if compile_schedule(config) != code:
        raise ValueError("Schedule does not match the text configuration")
    return layers
