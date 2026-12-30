# Test selected layers without downloading a large checkpoint

The [physical P150B results](p150-rows.json) cover four partial projections and seven component checks from Triolet 1.7B and DR-Tulu2 4B. They use original weights and a mixture of selected embedding rows and deterministic synthetic hidden states. The experiment loads no complete large model. It cannot generate text or measure task accuracy.

## What ran

| Model | Check | Coverage |
| --- | --- | --- |
| [Triolet 1.7B](https://huggingface.co/LISNlab/Triolet-1.7B/tree/2ac5dfa876dca2db3d8f6228c27152b13e755bee) | First short convolution | 32 input embeddings, 64 channels of each input projection, seven taps, gated output and history |
| Triolet | Window and projected attention | 255, 256 and 257-token boundaries plus a 128-channel sliding head |
| Triolet | Decode and eviction | Four updates from a 254-token prefix, 256 slots, absolute rotary positions |
| [DR-Tulu2 4B](https://huggingface.co/allenai/DR-Tulu2-4B/tree/bde87918a2252548660c1ed7cdb46bc87fc341d9) | First gated delta block | A key head shared by two value heads, 32 steps, continuation and reset |
| DR-Tulu2 | Full attention and cache | A projected 256-channel head with a gate, rotary embedding on 64 channels and four updates from a 30-token prefix |

CPU references use FP64. TT-NN automatic fallback is disabled. Each stream holds keys and values on the accelerator for the four updates. The host supplies metadata, masks and rotary constants, orchestrates the steps and checks the outputs. The convolution and delta tests use small slices and convenience layouts. There is no claim about production kernel efficiency, a complete decoder, vision inference, search tools or a measured speedup.

## Physical results

The original experiment used two runs on one managed Blackhole P150B with TT-NN 0.81.1. Its record preserves the failed first attempt and the successful correction. Some initial component records have `physical_result_claimed: false` because the first harness left certification to the combined review. The backend, architecture, physical node, fallback state and opening checks describe the actual run. JSON records support inspection and cannot independently attest to hardware identity.

| Projection | K × N | BF16 worst relative L2 | BFP8_B worst relative L2 |
| --- | ---: | ---: | ---: |
| Triolet convolution input | 2048 × 192 | 0.0002944 | 0.0071730 |
| Triolet sliding attention | 2048 × 384 | 0.0002662 | 0.0083486 |
| DR-Tulu2 gated delta input | 2560 × 512 | 0.0002175 | 0.0056741 |
| DR-Tulu2 full attention | 2560 × 1024 | 0.0002504 | 0.0083018 |

Each projection uses the full input width and selected output rows. All 256 row comparisons passed, with 32 inputs, four matrices and two formats. The largest allowed relative L2 was 0.01. The minimum allowed Pearson correlation was 0.999. The four tiled weight payloads totaled 10,223,616 bytes in BF16 and 5,431,296 bytes in BFP8_B, a 46.875% reduction. This counts only the selected matrix tiles. Activations, cache, metadata and allocator overhead are excluded. The component checks use their own precision paths.

At prefix lengths 255 and 257 the initial Triolet softmax sums were 0.99883456 and 0.99899196. Both missed the 0.001 tolerance. Masked entries were zero. Applying a valid-lane mask and renormalizing in FP32 on the device brought the largest mass error over the eight distinct prefix lengths below 0.00000024. The corrected checks require nonnegative probabilities, zero masked mass, correct cache contents and equal repeats. All 44 component comparisons and 56 controls passed across the two models.

## Reproduce from this repository

The single-file wrapper was assembled **after** the physical run. We checked the wrapper separately on [CPU](p150-kit-cpu.json) and in [Blackhole simulation](p150-kit-sim.json). On the simulator, the eight projection output hashes matched the physical run. Component results met the same tolerances. The wrapper itself has not been rerun on physical silicon.

Run the following commands from a checkout with Python 3.10 or newer. The first command only prints the plan. Review the [Triolet license](https://huggingface.co/LISNlab/Triolet-1.7B/blob/2ac5dfa876dca2db3d8f6228c27152b13e755bee/LICENSE) and [DR-Tulu2 model card](https://huggingface.co/allenai/DR-Tulu2-4B/tree/bde87918a2252548660c1ed7cdb46bc87fc341d9) before fetching the samples.

```bash
python -m tools.p150 plan
python -m tools.p150 build rows.pyz --fetch
python rows.pyz info
```

Only `--fetch` requests files. The [pin table](../tools/p150/pins.json) specifies 12 Triolet ranges (2,589,184 bytes), 17 DR-Tulu2 ranges (9,738,944 bytes) and two attribution files (13,003 bytes). An ignored HTTP range, wrong total, wrong length, encoded response or incorrect digest stops the build. The builder never requests a complete weight shard, tokenizer or upstream code. Use `python -m tools.p150 build rows.pyz --local cached` instead if you already have `cached/data/<tag>.bin` and `cached/terms/Triolet-{LICENSE,NOTICE}` with the exact pinned bytes.

The resulting file contains private weight samples. Keep it out of source control. No device allocation, remote installation or paid service is invoked by the script.

### CPU projection check

Use a little-endian host with NumPy and PyTorch. From the same directory, run the commands below. This mode checks four projections only. Each column block uses the ordinary one-byte `@` instruction. The largest matrix takes two blocks because its FP32 copy exceeds the 8 MiB operand cap. A byte selects matrix multiplication. The numerical input, weight bytes, layout and runner remain external.

```bash
python rows.pyz cpu --report rows-cpu.json
python rows.pyz verify rows-cpu.json --expect cpu
```

### TT-NN component checks

Use a compatible Linux TT-Metal environment with NumPy and PyTorch. Copy only your private archive to the allocated host, check its SHA-256 and choose a fresh output file. The device path explicitly packs both formats and runs all seven component checks. It uses the same TT-NN product implementation as the one-byte matrix instruction. The attention, recurrent and cache probes use additional Python and TT-NN code.

```bash
unset TT_METAL_SIMULATOR TT_METAL_SLOW_DISPATCH_MODE TT_METAL_DISABLE_SFPLOADMACRO
python rows.pyz hardware --report rows-board.json
python rows.pyz verify rows-board.json --expect hardware
```

Retrieve the JSON, release any cloud allocation and repeat verification with your original archive. To use a simulator, set the [simulator variables](device.md#in-a-simulator), run `python rows.pyz sim --report rows-sim.json` and verify with `--expect sim`. Execution requires a fresh path. The verifier checks the selected mode, archive hash, shapes, reference digests, operation counts and error limits. Runtime-version differences can affect numerical outputs. Verification makes no network requests and opens no device.
