"""Single-sequence Llama inference in TT-NN. Only the final logits leave the device."""

import math
from collections import Counter

import torch
import torch.nn.functional as F
import ttnn

from .hf import decode
from .local_model import (
    check_shapes,
    load_config,
    pack_heads,
    read_checkpoint,
    require,
    validate_ids,
)


def tile(n):
    return ((n + 31) // 32) * 32


class TinyDecoder:
    """Pack linear maps once and retain their device tensors across requests."""

    def __init__(self, device, root, source, *, code, fused=True, debug=False):
        self.device = device
        require("BLACKHOLE" in str(device.arch()).upper(), "Expected Blackhole")
        require(ttnn.CONFIG.throw_exception_on_fallback, "Refusing automatic fallback")
        self.debug = debug
        self.fused = fused
        self.stats = Counter()
        c = self.cfg = load_config(root, source)
        state = read_checkpoint(root, source)
        check_shapes(c, state)
        self.h, self.g, self.d = c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"]
        self.logical_d, self.logical_width = self.d, c["hidden_size"]
        state = pack_heads(c, state)
        if self.d == 14:
            self.d, self.g = 16, self.h
        self.width, self.kv = self.h * self.d, self.g * self.d
        self.mid = tile(c["intermediate_size"])
        self.compute = ttnn.init_device_compute_kernel_config(
            device.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=True,
        )
        table = state["model.embed_tokens.weight"]
        self.table = self.pack(table, row_major=True)
        self.norm = self.put(state["model.norm.weight"][None])
        lm_head = state.get("lm_head.weight", table)
        self.output = self.pack(F.pad(lm_head, (0, 0, 0, tile(len(lm_head)) - len(lm_head))).T)
        self.order = decode(code, c["num_hidden_layers"])
        self.layers = []
        for i in range(c["num_hidden_layers"]):

            def w(name, i=i):
                return state[f"model.layers.{i}.{name}.weight"]

            def block(names, pad):
                mats = [w(name).T for name in names]
                if pad:
                    mats = [F.pad(m, (0, self.mid - m.shape[1])) for m in mats]
                if self.fused:
                    return [self.pack(torch.cat(mats, dim=1))]
                return [self.pack(m) for m in mats]

            self.layers.append(
                {
                    "before": self.put(w("input_layernorm")[None]),
                    "qkv": block(["self_attn." + s + "_proj" for s in ("q", "k", "v")], False),
                    "out": self.pack(w("self_attn.o_proj").T),
                    "after": self.put(w("post_attention_layernorm")[None]),
                    "gate_up": block(["mlp.gate_proj", "mlp.up_proj"], True),
                    "down": self.pack(
                        F.pad(w("mlp.down_proj"), (0, self.mid - c["intermediate_size"])).T
                    ),
                }
            )
        self.positions = {s: self.constants(s) for s in range(32, c["limit"] + 1, 32)}

    def put(self, x, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT):
        return ttnn.from_torch(x.contiguous(), dtype=dtype, layout=layout, device=self.device)

    def pack(self, x, row_major=False):
        if self.logical_d == 14 and not row_major:
            return self.put(x)
        # Static packing on the host. Store a correction only if BF16 rounding changed any weight.
        layout = ttnn.ROW_MAJOR_LAYOUT if row_major else ttnn.TILE_LAYOUT
        high = x.bfloat16()
        parts = [self.put(high, ttnn.bfloat16, layout)]
        if not torch.equal(high.float(), x):
            low = (x - high.float()).bfloat16()
            parts.append(self.put(low, ttnn.bfloat16, layout))
        return parts

    def constants(self, size):
        inv = self.cfg["theta"] ** (
            -torch.arange(0, self.logical_d, 2, dtype=torch.float32) / self.logical_d
        )
        inv = F.pad(inv, (0, (self.d - self.logical_d) // 2))
        phase = torch.outer(torch.arange(size, dtype=torch.float32), inv)
        both = torch.cat([phase, phase], dim=-1)[None, None]
        mask = torch.full((size, size), -1e9).triu(diagonal=1)
        return self.put(both.cos()), self.put(both.sin()), self.put(mask[None, None])

    def split(self, x):
        if self.logical_d == 14:
            return x
        high = ttnn.typecast(x, ttnn.bfloat16)
        residual = ttnn.sub(x, ttnn.typecast(high, ttnn.float32))
        return high, ttnn.typecast(residual, ttnn.bfloat16)

    def product(self, x, weights, kind):
        # Reconstruct each product from high and residual BF16 terms into FP32.
        self.stats[kind + "_calls"] += 1
        if self.logical_d == 14:
            # A nearly tied ranking in this small grouped-query model needs FP32 partial products.
            prefix, m, k = tuple(x.shape)[:-2], x.shape[-2], x.shape[-1]
            batch, n = math.prod(prefix), weights.shape[-1]
            require(tuple(weights.shape) == (*prefix, k, n), "Matrix shape mismatch")
            a = ttnn.reshape(x, (batch, m, k, 1))
            b = ttnn.reshape(weights, (batch, 1, k, n))
            result = ttnn.sum(ttnn.mul(a, b), dim=2, keepdim=True)
            self.stats[kind + "_fp32_reductions"] += 1
            return ttnn.reshape(result, (*prefix, m, n))
        parts = self.split(x)
        results = []
        for left in parts:
            for right in weights:
                results.append(
                    ttnn.matmul(left, right, dtype=ttnn.float32, compute_kernel_config=self.compute)
                )
                self.stats[kind + "_matmuls"] += 1
        result = results.pop()
        for term in reversed(results):
            result = ttnn.add(term, result)
        return result

    def projections(self, x, weights, widths):
        packed = [self.product(x, w, "projection") for w in weights]
        if not self.fused:
            return packed
        start = 0
        pieces = []
        for width in widths:
            pieces.append(packed[0][:, start : start + width])
            start += width
        return pieces

    def rms(self, x, gamma):
        power = ttnn.sum(ttnn.mul(x, x), dim=-1, keepdim=True)
        var = ttnn.add(ttnn.mul(power, 1.0 / self.logical_width), self.cfg["rms_norm_eps"])
        inv = ttnn.rsqrt(var, fast_and_approximate_mode=False)
        return ttnn.mul(ttnn.mul(x, inv), gamma)

    def heads(self, x, size, heads):
        return ttnn.permute(ttnn.reshape(x, (1, size, heads, self.d)), (0, 2, 1, 3))

    def rope(self, x, cos, sin):
        # The native rotate_half op requires wider padded heads than these checkpoints have.
        half = self.d // 2
        rotated = ttnn.concat([ttnn.neg(x[:, :, :, half:]), x[:, :, :, :half]], dim=-1)
        return ttnn.add(ttnn.mul(x, cos), ttnn.mul(rotated, sin))

    def attention(self, x, layer, size):
        cos, sin, mask = self.positions[size]
        q, k, v = self.projections(x, layer["qkv"], (self.width, self.kv, self.kv))
        q = self.rope(self.heads(q, size, self.h), cos, sin)
        k = self.rope(self.heads(k, size, self.g), cos, sin)
        v = self.heads(v, size, self.g)
        if self.g == 1 and self.h > 1:
            k = ttnn.concat([k] * self.h, dim=1)
            v = ttnn.concat([v] * self.h, dim=1)
        kt = ttnn.transpose(k, -1, -2)
        scores = self.product(q, self.split(kt), "attention")
        masked = ttnn.add(ttnn.mul(scores, 1.0 / math.sqrt(self.logical_d)), mask)
        probs = ttnn.softmax(
            masked, dim=-1, numeric_stable=True, compute_kernel_config=self.compute
        )
        context = self.product(probs, self.split(v), "attention")
        merged = ttnn.reshape(ttnn.permute(context, (0, 2, 1, 3)), (size, self.width))
        return self.product(merged, layer["out"], "projection")

    def embed(self, ids, size):
        seq = torch.tensor([ids + [0] * (size - len(ids))], dtype=torch.int32)
        tokens = self.put(seq, ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
        x = None
        for table in self.table:
            looked_up = ttnn.embedding(tokens, table, layout=ttnn.TILE_LAYOUT)
            part = ttnn.typecast(looked_up, ttnn.float32)
            x = part if x is None else ttnn.add(x, part)
            self.stats["embedding_calls"] += 1
        return ttnn.reshape(x, (size, self.width))

    @torch.inference_mode()
    def __call__(self, ids):
        validate_ids(ids, self.cfg["vocab_size"], self.cfg["limit"])
        self.stats.clear()
        # Causal masking prevents any valid position from reading the padded suffix.
        size = tile(len(ids))
        x = self.embed(ids, size)
        for index in self.order:
            layer = self.layers[index]
            xn = self.rms(x, layer["before"])
            x = ttnn.add(x, self.attention(xn, layer, size))
            xn = self.rms(x, layer["after"])
            gate, up = self.projections(xn, layer["gate_up"], (self.mid, self.mid))
            ff = ttnn.mul(ttnn.silu(gate), up)
            x = ttnn.add(x, self.product(ff, layer["down"], "projection"))
            self.stats["layers"] += 1
            if self.debug:
                print("layer", index, x.shape, x.storage_type(), flush=True)
        logits = self.product(self.rms(x, self.norm), self.output, "lm_head")
        require("DEVICE" in str(logits.storage_type()).upper(), "Logits are not on device")
        self.stats["logit_transfers"] += 1
        require(self.stats["layers"] == self.cfg["num_hidden_layers"], "Missing decoder block")
        raw = ttnn.to_torch(logits).float().numpy()
        return raw[: len(ids), : self.cfg["vocab_size"]].copy()
