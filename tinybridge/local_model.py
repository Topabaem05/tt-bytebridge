"""Read the bundled, pinned Llama checkpoint. No repository code or pickle is loaded."""

import hashlib
import json
import math
import struct
import sys
from pathlib import Path

import torch


def require(ok, message):
    if not ok:
        raise ValueError(message)


def checked(root, source, name):
    path = Path(root) / name
    expected = source["files"][name]
    require(path.is_file() and not path.is_symlink(), f"Missing regular file: {name}")
    require(path.stat().st_size == expected["bytes"] <= 2 * 1024 * 1024, f"Size mismatch: {name}")
    data = path.read_bytes()
    require(hashlib.sha256(data).hexdigest() == expected["sha256"], f"Digest mismatch: {name}")
    return data


def load_config(root, source):
    cfg = json.loads(checked(root, source, "config.json"))
    require(
        cfg["architectures"] == ["LlamaForCausalLM"] and cfg["model_type"] == "llama",
        "Architecture",
    )
    require(
        cfg["hidden_act"] == "silu" and not cfg.get("attention_bias") and not cfg.get("mlp_bias"),
        "Block",
    )
    require(not cfg.get("auto_map") and not cfg.get("rope_scaling"), "Unsupported extension")
    rope = cfg.get("rope_parameters") or {}
    require(rope.get("rope_type", "default") == "default", "RoPE")
    cfg["theta"] = float(rope.get("rope_theta", cfg.get("rope_theta", 10000)))
    cfg["limit"] = min(cfg["max_position_embeddings"], 64)
    require(cfg["limit"] in (32, 64), "Context")
    heads = (cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"])
    require(
        heads == (4, 2, 14) or (heads[1] in (1, heads[0]) and heads[2] in (8, 16, 32)),
        "Head geometry",
    )
    require(cfg["hidden_size"] == cfg["num_attention_heads"] * cfg["head_dim"], "Head width")
    return cfg


def validate_ids(ids, vocab, limit):
    require(isinstance(ids, list) and 0 < len(ids) <= limit, f"Expected 1 to {limit} token IDs")
    require(all(type(i) is int and 0 <= i < vocab for i in ids), "Invalid token ID")


def read_checkpoint(root, source):
    # The simulator environment can read these small files without a safetensors wheel.
    # Only the two uncompressed little-endian scalar types used here are accepted.
    raw = checked(root, source, "model.safetensors")
    require(sys.byteorder == "little", "Little-endian CPU required")
    n = struct.unpack_from("<Q", raw)[0]
    start = 8 + n
    require(8 <= n <= 65536 and start < len(raw), "Header bounds")
    header = json.loads(raw[8:start])
    header.pop("__metadata__", None)
    result = {}
    pos = 0
    for key, meta in sorted(header.items(), key=lambda item: item[1]["data_offsets"][0]):
        dtype = {"BF16": torch.bfloat16, "F32": torch.float32}[meta["dtype"]]
        shape = meta["shape"]
        require(1 <= len(shape) <= 2 and all(type(i) is int and i > 0 for i in shape), "Shape")
        left, right = meta["data_offsets"]
        count = math.prod(shape)
        require(pos == left and start + right <= len(raw), "Tensor range")
        require(right - left == count * torch.empty(0, dtype=dtype).element_size(), "Tensor length")
        data = bytearray(raw[start + left : start + right])
        result[key] = torch.frombuffer(data, dtype=dtype).reshape(shape).float()
        require(torch.isfinite(result[key]).all().item(), f"Nonfinite tensor: {key}")
        pos = right
    require(pos + start == len(raw), "Unused payload")
    return result


def check_shapes(c, state):
    width = c["hidden_size"]
    vocab = c["vocab_size"]
    mid = c["intermediate_size"]
    kv = c["num_key_value_heads"] * c["head_dim"]
    shapes = {"model.embed_tokens.weight": (vocab, width), "model.norm.weight": (width,)}
    if not c["tie_word_embeddings"]:
        shapes["lm_head.weight"] = (vocab, width)
    for i in range(c["num_hidden_layers"]):
        pre = f"model.layers.{i}."
        for key, dims in {
            "self_attn.q_proj": (width, width),
            "self_attn.k_proj": (kv, width),
            "self_attn.v_proj": (kv, width),
            "self_attn.o_proj": (width, width),
            "mlp.up_proj": (mid, width),
            "mlp.gate_proj": (mid, width),
            "mlp.down_proj": (width, mid),
            "input_layernorm": (width,),
            "post_attention_layernorm": (width,),
        }.items():
            shapes[pre + key + ".weight"] = dims
    require(set(shapes) == set(state), "Missing or unexpected weights")
    for name, expected in shapes.items():
        require(tuple(state[name].shape) == expected, f"Wrong shape for {name}")


def pack_heads(c, weights):
    """Pad each seven-lane rotary half independently. Expand fixed shared K/V rows once."""
    import torch.nn.functional as F

    if c["head_dim"] != 14:
        return weights
    require(
        (c["hidden_size"], c["num_attention_heads"], c["num_key_value_heads"]) == (56, 4, 2),
        "Unexpected 14-lane layout",
    )
    packed = {}
    for name, w in weights.items():
        if name.endswith(("q_proj.weight", "k_proj.weight", "v_proj.weight")):
            heads = 4 if name.endswith("q_proj.weight") else 2
            z = F.pad(w.reshape(heads, 2, 7, 56), (0, 8, 0, 1))
            packed[name] = z.repeat_interleave(4 // heads, dim=0).reshape(64, 64)
        elif name.endswith("o_proj.weight"):
            z = F.pad(w.reshape(56, 4, 2, 7), (0, 1)).reshape(56, 64)
            packed[name] = F.pad(z, (0, 0, 0, 8))
        elif name.endswith("down_proj.weight"):
            packed[name] = F.pad(w, (0, 0, 0, 8))
        else:
            require(w.shape[-1] == 56, "Unexpected residual dimension")
            packed[name] = F.pad(w, (0, 8))
    return packed
