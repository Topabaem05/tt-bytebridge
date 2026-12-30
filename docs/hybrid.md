# Three-byte schedules for hybrid language models

`tb s` packs the order of convolution, dense attention, sliding attention and linear attention layers. It needs only a local JSON configuration. A matching launcher reads the resulting binary program, checks it against the model configuration and constructs the decoder in the decoded order. The runtime still needs the original weights, tokenizer, model dimensions, block implementations, CPU libraries and accelerator kernels.

## Results on a single physical Blackhole P150B

| Port | Layers | Hex bytes | Free greedy agreement | Short prefill | Decode | Loaded DRAM |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| [Triolet 1.7B](https://huggingface.co/Haverbex/Triolet-1.7B-P150/tree/5a192e68a1c161300ba63bc5ffc456408820048d) | 24 | `18 0d 21` | 127/127 | 265.51 | 17.37 | 3.458 GB |
| [DR-Tulu2 4B](https://huggingface.co/Haverbex/DR-Tulu2-4B-P150/tree/bf1d57ce9b716d3cf63e8ff5c65826e39821abb0) | 32 | `20 fc 07` | 76/76 | 109.77 | 10.39 | 8.410 GB |

Both language decoders used TT-NN 0.81.1 for dense projections and gated feed-forward operations. The CPU handled tokenization, embedding lookups, normalization, attention, convolution, recurrence, residuals and greedy selection. Neither runtime executes arbitrary CUDA. DR-Tulu2's vision, retrieval and tool execution are excluded.

Each agreement count covers nine short single-turn prompts independently regenerated in FP32 by Transformers. Stop tokens are counted. One Triolet response reached its 32-token limit. Matching the CPU does not establish answer quality. The throughput columns are tokens per second, measured separately from free generation. They use a 22-token Triolet prompt or a 23-token DR-Tulu2 prompt and six fixed decode steps, with a median of five synchronized warmed repeats. The first prediction belongs to prefill. Device DRAM comes from the TT-NN allocator after loading. The [measurement index](hybrid-port.json) pins the releases and report digests. The linked model cards include the raw data files and the memory trade-offs.

## Reproduce without a large download

Install TT ByteBridge from this checkout. The examples assume the Hugging Face CLI is available. The following commands download only the small public package containing code, configuration, an animation and measurements.

```bash
python3 -m pip install .
hf download Haverbex/Triolet-1.7B-P150 --revision 5a192e68a1c161300ba63bc5ffc456408820048d --local-dir /tmp/port-triolet
tb s < /tmp/port-triolet/stream/triolet.json > /tmp/triolet.tbs
od -An -tx1 /tmp/triolet.tbs
python3 -BS /tmp/port-triolet/entry/launch.py --program /tmp/triolet.tbs --check
python3 -ISB /tmp/port-triolet/verify.py

hf download Haverbex/DR-Tulu2-4B-P150 --revision bf1d57ce9b716d3cf63e8ff5c65826e39821abb0 --local-dir /tmp/port-dr
tb s < /tmp/port-dr/stream/dr.json | python3 -BS /tmp/port-dr/entry/launch.py --program - --check
python3 -ISB /tmp/port-dr/verify.py
```

On a compatible Linux host with an accessible physical Blackhole card, its matched TT-NN and PyTorch environment and the separately obtained pinned files, run one question. The launcher verifies the BF16 shards and tokenizer before use. No disk-format conversion step is required.

```bash
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
tb s < /tmp/port-dr/stream/dr.json | python3 /tmp/port-dr/entry/launch.py --program - \
  --folder /path/to/DR-Tulu2-4B --verify "What is a triangle? Answer in one short sentence."
```

## Encoding

Ordered layer types come from `text_config` when present or the top-level object otherwise. The compiler requires `num_hidden_layers` to equal the length of `layer_types`. Inputs are bounded to 65,536 bytes and 1–255 layers. The four opcodes are `0 conv`, `1 full_attention`, `2 sliding_attention` and `3 linear_attention`. Integers and bit fields are little endian.

| Bits | Meaning |
| --- | --- |
| 0–7 | Total depth. Zero selects literal mode. |
| 8–9 | Number of nonrepeating prefix layers, 0–3 |
| 10–11 | Repeating group length minus one, 0–3 |
| 12 onward | Two bits per prefix layer and per operator in one repeating group |

The decoder repeats the group, cutting the last copy at the requested depth. A Triolet schedule starts with one convolution, then repeats convolution, full attention, convolution and sliding attention. The DR-Tulu2 text schedule repeats three linear attention layers and one full attention layer eight times. There is no per-model identifier in the binary. A schedule can describe several different checkpoints.

The encoder minimizes the number of explicit layers and breaks ties in favor of a shorter prefix. When no supported cycle fits, a zero first byte and one literal depth byte precede four packed operators per byte. Unused bits are zero. Canonical re-encoding rejects extra bytes and alternate representations. A valid program for a different architecture is rejected during binding. File digests and pinned checkpoint verification remain independent requirements.

The test suite exhausts every sequence of up to seven layers, checks longer sequences through depth 255 and exercises malformed configurations, truncation and every single-bit change in both published schedules. Run `python3 -m unittest discover -s tests -p test_schedule.py` without a device.
