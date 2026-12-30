"""Compile four Fun-ASR-Nano stage lengths. Weight and tensor checks belong to the port."""

from __future__ import annotations

import json
import os
import stat
from hashlib import sha256
from pathlib import Path
from typing import BinaryIO

from .schedule import MAX_CONFIG_BYTES, _fields, _reject

# File size -> (checked prefix length, digest, start of the embedded config).
# Prefix checks bind the offsets. No archive paths or executable code are followed.
EXPORTS = {
    1045334432: (
        3967,
        "b6f06c20b9b906e1ebb13c142093d1fbb5bfcc60eab3d8ff1f0a3f36ec4b210b",
        9264,
    ),
    1675708832: (
        3966,
        "7365ce5f2f52b4dd1ff591191489d75b4018f48adfc3878751fe6a2742ba3341",
        9263,
    ),
}
CONFIG_SIZE = 2327
CONFIG_DIGEST = "c7c4a30316929631ac5fabc5fb3c0dd3278dcc9809670720c5920186285d004a"


def encode_audio(stages: tuple[int, int, int, int]) -> bytes:
    if (
        not isinstance(stages, tuple)
        or len(stages) != 4
        or any(type(n) is not int or not 1 <= n <= 63 for n in stages)
    ):
        raise ValueError("Expected four stage lengths in 1..63")
    return sum(n << (6 * i) for i, n in enumerate(stages)).to_bytes(3, "little")


def expand_audio(code: bytes) -> tuple[int, int, int, int]:
    if not isinstance(code, bytes) or len(code) != 3:
        raise ValueError("Expected a three-byte ASR schedule")
    word = int.from_bytes(code, "little")
    a, b, c, d = ((word >> shift) & 63 for shift in (0, 6, 12, 18))
    if not min(a, b, c, d):
        raise ValueError("Empty stage")
    return a, b, c, d


def compile_audio(data: bytes) -> bytes:
    """Lower the ASR schedule fields. A matching depth alone never identifies a model."""
    if not isinstance(data, bytes) or not 0 < len(data) <= MAX_CONFIG_BYTES:
        raise ValueError("Expected a bounded JSON configuration")
    try:
        model = json.loads(data.decode("utf-8"), object_pairs_hook=_fields, parse_constant=_reject)
    except RecursionError as exc:
        raise ValueError("Excessive nesting") from exc
    if not isinstance(model, dict) or model.get("model_type") != "fun_asr_nano":
        raise ValueError("Expected a Fun-ASR-Nano configuration")
    enc = model.get("encoder_config")
    text = model.get("text_config")
    if not isinstance(enc, dict) or enc.get("model_type") != "fun_asr_nano_encoder":
        raise ValueError("Expected a Fun-ASR-Nano encoder")
    if not isinstance(text, dict) or text.get("model_type") != "qwen3":
        raise ValueError("Expected a Qwen3 decoder")
    n = text.get("num_hidden_layers")
    code = encode_audio(
        (
            enc.get("encoder_layers"),
            enc.get("num_timestamp_prediction_blocks"),
            model.get("adaptor_num_hidden_layers"),
            n,
        )
    )
    if text.get("layer_types") != ["full_attention"] * n:
        raise ValueError("Expected one full_attention entry per decoder layer")
    return code


def _read_schedule(f: BinaryIO, size: int) -> bytes:
    if size not in EXPORTS:
        raise ValueError("Unknown standalone GGUF length")
    n, expected, pos = EXPORTS[size]
    f.seek(0)
    if sha256(f.read(n)).hexdigest() != expected:
        raise ValueError("Unrecognized audio.cpp prefix")
    f.seek(pos)
    config = f.read(CONFIG_SIZE)
    if sha256(config).hexdigest() != CONFIG_DIGEST:
        raise ValueError("Unrecognized embedded configuration")
    return compile_audio(config)


def compile_gguf(path: Path) -> bytes:
    """Read only the pinned prefix and embedded JSON. The port must verify the full file."""
    if not path.is_file():
        raise ValueError("A local, regular GGUF file is required")
    with path.open("rb", buffering=0) as f:
        s = os.fstat(f.fileno())
        if not stat.S_ISREG(s.st_mode):
            raise ValueError("A regular file is required")
        return _read_schedule(f, s.st_size)
