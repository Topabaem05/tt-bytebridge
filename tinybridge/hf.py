"""Pin the supported little Llama checkpoints. The compiler never fetches files."""

import json
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from urllib.request import Request, urlopen

from .program import require

MAX_CONFIG = 16384
MAX_MODEL = 2048 * 1024


def catalog():
    return json.loads(Path(__file__).with_name("models.json").read_bytes())


def decode(code, layers):
    require(type(layers) is int and 1 <= layers <= 8, "Invalid block count")
    require(
        isinstance(code, bytes) and code == b"I" + b"L" * layers + b"O",
        "Expected I, L per layer, O",
    )
    return tuple(i for i, op in enumerate(code[1:-1]) if op == ord("L"))


def identify(config):
    require(isinstance(config, bytes) and len(config) <= MAX_CONFIG, "Expected small config bytes")
    info = {"bytes": len(config), "sha256": sha256(config).hexdigest()}
    candidates = []
    for model in catalog().values():
        if info in (model["files"]["config.json"], model.get("packaged_config")):
            item = deepcopy(model)
            item["files"]["config.json"] = info
            candidates.append(item)
    require(len(candidates) == 1, "Unknown config. Check the pinned model and revision.")
    return candidates[0]


def compile_hf(config):
    """Lower a pinned config to embedding, decoder-block and final projection instructions."""
    entry = identify(config)
    layers = json.loads(config)["num_hidden_layers"]
    require(layers == entry["layers"] and 1 <= layers <= 8, "Unexpected layer count")
    return b"I" + b"L" * layers + b"O"


def small_file(path, limit):
    path = Path(path)
    require(path.is_file() and not path.is_symlink(), f"Expected regular file {path.name}")
    with path.open("rb") as f:
        data = f.read(limit + 1)
    require(len(data) <= limit, "Oversize file")
    return data


def bind(root, code=None):
    root = Path(root)
    config = small_file(root / "config.json", MAX_CONFIG)
    spec = identify(config)
    decode(compile_hf(config) if code is None else code, spec["layers"])
    item = spec["files"]["model.safetensors"]
    require(0 < item["bytes"] <= MAX_MODEL, "Model size")
    weights = small_file(root / "model.safetensors", item["bytes"])
    require(
        len(weights) == item["bytes"] and sha256(weights).hexdigest() == item["sha256"],
        "Checkpoint mismatch",
    )
    return spec


def open_files(name, root):
    """Optional, explicit download. Never download a tokenizer, code, or large model."""
    entries = catalog()
    require(name in entries, "Unknown model nickname")
    entry = entries[name]
    root = Path(root)
    root.mkdir(exist_ok=True, parents=True)
    for filename, limit in (("config.json", MAX_CONFIG), ("model.safetensors", MAX_MODEL)):
        target = root / filename
        item = entry["files"][filename]
        n = item["bytes"]
        require(0 < n <= limit, "Unexpected size")
        if target.exists():
            data = small_file(target, n)
        else:
            url = f"https://huggingface.co/{entry['source']}/resolve/{entry['sha']}/{filename}"
            req = Request(url, headers={"Accept-Encoding": "identity"})
            with urlopen(req, timeout=30) as res:
                require(
                    res.status == 200 and res.geturl().startswith("https://"),
                    "Expected a complete HTTPS file",
                )
                data = res.read(n + 1)
        require(len(data) == n and sha256(data).hexdigest() == item["sha256"], f"Wrong {filename}")
        if not target.exists():
            with target.open("xb") as stream:
                stream.write(data)
    return bind(root)


def cpu_logits(root, source, code, ids):
    """FP32 reference. A PyTorch installation is required for text models."""
    import torch
    from torch.nn import functional as F

    from .local_model import check_shapes, load_config, read_checkpoint, validate_ids

    c = load_config(root, source)
    state = read_checkpoint(root, source)
    check_shapes(c, state)
    validate_ids(ids, c["vocab_size"], c["limit"])
    n = len(ids)
    d = c["head_dim"]
    h = c["num_attention_heads"]
    eps = c["rms_norm_eps"]
    phase = torch.outer(torch.arange(n), c["theta"] ** (-torch.arange(0, d, 2).float() / d))
    angle = torch.cat((phase, phase), dim=-1)

    def rotate(v):
        a, b = v.chunk(2, -1)
        return v * angle.cos() + torch.cat((-b, a), dim=-1) * angle.sin()

    def norm(x, name):
        return F.rms_norm(x, (c["hidden_size"],), state[name + ".weight"], eps)

    def linear(x, name):
        return F.linear(x, state[base + name + ".weight"])

    table = state["model.embed_tokens.weight"]
    x = table[ids]
    for i in decode(code, c["num_hidden_layers"]):
        base = f"model.layers.{i}."
        z = norm(x, base + "input_layernorm")
        q, k, v = [
            linear(z, "self_attn." + s + "_proj").reshape(n, -1, d).transpose(0, 1) for s in "qkv"
        ]
        repeats = h // k.shape[0]
        ctx = F.scaled_dot_product_attention(
            rotate(q),
            rotate(k).repeat_interleave(repeats, 0),
            v.repeat_interleave(repeats, 0),
            is_causal=True,
        )
        x = x + linear(ctx.transpose(0, 1).reshape(n, -1), "self_attn.o_proj")
        z = norm(x, base + "post_attention_layernorm")
        x = x + linear(
            F.silu(linear(z, "mlp.gate_proj")) * linear(z, "mlp.up_proj"), "mlp.down_proj"
        )
    return F.linear(norm(x, "model.norm"), state.get("lm_head.weight", table)).numpy()


def generate(root, code, *, ids=None, steps=1, backend="cpu", device_id=0):
    from contextlib import nullcontext

    import numpy as np

    from .device import Device
    from .local_model import load_config, validate_ids

    source = bind(root, code)
    cfg = load_config(root, source)
    prompt = source["demo_ids"] if ids is None else ids
    validate_ids(prompt, cfg["vocab_size"], cfg["limit"])
    require(
        type(steps) is int and 1 <= steps <= cfg["limit"] - len(prompt), "Outside context limit"
    )
    seq = prompt.copy()
    with nullcontext() if backend == "cpu" else Device(backend, device_id) as dev:
        if dev is None:

            def infer(tokens):
                return cpu_logits(root, source, code, tokens)
        else:
            from .p150 import TinyDecoder

            infer = TinyDecoder(dev.handle, root, source, code=code)
        for _ in range(steps):
            logits = infer(seq)
            require(np.isfinite(logits).all(), "Nonfinite logits")
            seq.append(int(logits[-1].argmax()))
    return seq[len(prompt) :]
