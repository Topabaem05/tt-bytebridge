# TT ByteBridge

Compile small CUDA kernels, sequential ONNX networks, pinned Llama configurations, hybrid layer schedules or speech stage counts into short instruction streams. Conversion runs offline. Hybrid language models and speech recognition use separate matching TT-NN ports.

**Tested on a physical Tenstorrent Blackhole P150B.** The new [hybrid compiler](docs/hybrid.md) produced three-byte schedules for [Triolet 1.7B](https://huggingface.co/Haverbex/Triolet-1.7B-P150) and [DR-Tulu2 4B](https://huggingface.co/Haverbex/DR-Tulu2-4B-P150). The ports ran all 24 and 32 language layers and matched 203 greedy token decisions across 18 answers against independent Transformers CPU generation. The models, tokenizer files and runtime remain external.

The earlier [offline board check](docs/board-hardware.json) passed all 28 cases. In a [six-checkpoint test](docs/text-hardware.json), the runner matched all 24 greedy decisions and all 308 prefix positions against CPU. These are numerical checks with one short prompt per model. Throughput, latency and power were outside the test.

```bash
python -m pip install .
tb c < examples/add.cu | tb r --x '[2,3]' --y '[5,8]'
# {"backend": "cpu", "result": [7.0, 11.0]}
```

The 137-byte [example](examples/add.cu) becomes a single `+` byte. The command `tb c` takes four ASCII bytes without redirection. Weights, runtime code, library dependencies, memory allocation and compiled device kernels live outside the instruction stream.

## What fits in a few bytes?

| Input | Program | Bytes | Separate inputs |
| --- | --- | ---: | --- |
| Contiguous addition kernel | `+` | 1 | Two equally shaped FP32 arrays |
| Three dense layers with two ELUs | `EEA` | 3 | Matrices, biases and input shape |
| TRON 1 or TRON 2 encoder and policy | `EEA` + `EEEA` | 7 | Two parameter files and prepared features |
| Alpina Micro 2.0-15K | `ILO` | 3 | 61,144-byte checkpoint and 744-byte config |
| Quasar 3.5-100K | `ILLLO` | 5 | 414,928-byte checkpoint and 745-byte config |
| Triolet 1.7B schedule | `18 0d 21` (hex) | 3 | TT-NN port, 3,457,635,616 weight-file bytes, config and tokenizer |
| DR-Tulu2 4B schedule | `20 fc 07` (hex) | 3 | TT-NN language port, 9,078,627,480 weight-file bytes, config and tokenizer |
| [Fun-ASR-Nano-2512](docs/asr.md) schedule | `32 25 70` (hex) | 3 | TT-NN speech port, original Q8_0 or F16 GGUF, mono WAV |

The runtime interprets each instruction as a group of tensor operations. The same instruction stream can use different learned parameters. Program length says nothing about accelerator memory or speed. [Format details and limits](docs/format.md) · [Measured byte counts](docs/sizes.json)

## Convert an ONNX network

Python 3.10 or later is required. Install only the extras you need. The example creates local synthetic data.

```bash
python -m pip install '.[onnx]'
python examples/make_mlp.py sample.onnx
tb o --params sample.tbw < sample.onnx > sample.tbb
wc -c sample.tbb sample.tbw
tb r --params sample.tbw --x '[0.5,-1,0.25]' < sample.tbb
```

The parameter file preserves all source FP32 values. A digest binds it to its instruction sequence. `tb o` alone emits the program and discards the parameters. Output parameter files must be new.

```python
import numpy as np
from tinybridge import run

x = np.array([0.5, -1, 0.25], dtype=np.float32)
print(run("sample.onnx", x))
```

For complete offline examples with frozen references, see [TRON 1 Point-Foot](https://huggingface.co/Haverbex/TRON1-PointFoot-P150) and [TRON 2 Sole-Foot](https://huggingface.co/Haverbex/TRON2-SoleFoot-P150). Neither example sends robot commands.

## Run a small Hugging Face checkpoint

Only the exact configurations and weight digests in [the catalog](tinybridge/models.json) are accepted. Use an existing regular directory or request an explicit, bounded download. The example uses a character-level model to test the decoder. Token IDs avoid a tokenizer dependency.

```bash
python -m pip install '.[text]'
tb fetch alpina-micro-2.0-15k models/alpina
tb h < models/alpina/config.json > alpina.tbb
tb r --model models/alpina --steps 4 < alpina.tbb
# {"backend": "cpu", "result": [49, 8, 73, 85]}
```

Use `--ids 1,2,3` to supply your own prefix. The runner performs exactly `--steps` greedy steps in the tested 32- or 64-token window. The default prompt and reference token IDs are saved in the catalog. It reads local Safetensors with no pickle, remote Python or automatic Hub fetch.

## Test a device

[Device setup and checks](docs/device.md) describe the two execution modes, the smoke test and the report. Use a Linux environment that already has a working TT-NN and PyTorch stack. Use `python -m tinybridge` in place of `tb` to run directly from a checkout.

```bash
# Simulator only. Set TT_METAL_SIMULATOR to the full path of libttsim_bh.so first.
export TT_METAL_SLOW_DISPATCH_MODE=1
export TT_METAL_DISABLE_SFPLOADMACRO=1
tb check --backend sim --model models/alpina --report sim.json
```

On a physical Tenstorrent host, start in a clean shell and explicitly select the device. The text decoder targets Blackhole. The command does not provision, bill, stop or manage any cloud resources.

```bash
unset TT_METAL_SIMULATOR TT_METAL_SLOW_DISPATCH_MODE TT_METAL_DISABLE_SFPLOADMACRO
tb check --backend hardware --model models/alpina --report board.json
```

## Offline checks in VS Code

[Build a single Python file for a remote terminal](docs/device.md#transfer-one-file-to-a-remote-terminal) from the local Alpina files. It supports a device preflight, an offline CPU run, an explicit simulator run and a guarded hardware run. The builder never fetches files. The app needs NumPy, PyTorch and the host's accelerator runtime for device execution.

## Compile a hybrid language model schedule

Run `tb s` with a local text or multimodal configuration. Each matching port provides its own verified schedule reader. This example only checks a configuration, with no inference or weight downloads.

```bash
cd /path/to/Triolet-1.7B-P150
tb s < stream/triolet.json | python3 -BS entry/launch.py --check --program -
```

See the [format, evidence and device commands](docs/hybrid.md). The general schedule compiler accepts four block kinds. Runtime coverage is limited to the two pinned ports.

## Compile an audio schedule

```bash
tb a < examples/fun-asr.json | od -An -tx1
# 32 25 70
```

The [audio compiler](docs/asr.md) can also read two short spans from an existing standalone GGUF with `tb a --gguf FILE`. The [Fun-ASR-Nano-2512 P150 port](https://huggingface.co/Haverbex/Fun-ASR-Nano-2512-P150) verifies the full checkpoint before recognition. Both Q8_0 and F16 use the same stage counts.

## Test small slices from larger models

[Reproduce the Triolet 1.7B and DR-Tulu2 4B checks](docs/p150-rows.md) with 29 pinned byte ranges totaling 12,328,128 weight bytes. The physical P150B trial passed four partial projections in two formats and seven component tests after a softmax normalization fix. The separate private archive builder includes a CPU check and TT-NN runner. It ships no large-model weights or complete decoder.

```bash
# Local inspection only. No download or device required.
python -m tools.p150 plan
```

## Tested ports

- [Quasar 3.5-100K](https://huggingface.co/Haverbex/Quasar-3.5-100K-P150) includes the complete small text decoder, tokenizer and comparison records.
- [TRON 1 Point-Foot](https://huggingface.co/Haverbex/TRON1-PointFoot-P150) and [TRON 2 Sole-Foot](https://huggingface.co/Haverbex/TRON2-SoleFoot-P150) each use two short programs. These packages run numerical checks on prepared arrays only. They do not drive robots.

Each package includes CPU references and separate Blackhole simulator and physical P150B results. Both TRON packages check the encoder, policy and chained path on 64 prepared examples. The broader Quasar suite matches 739 of 740 CPU top choices on the board, including every generated token. The one difference occurred in a synthetic 31-token sequence outside the six-checkpoint smoke test.

## Scope and tests

- CUDA accepts the exact token pattern in `examples/add.cu` with `+`, `-` or `*`. It does not compile PTX, binaries, synchronization, arbitrary indexing, launch configuration or general CUDA C++.
- ONNX supports single-chain FP32 `MatMul + Add` or `Gemm` with optional ELU, ReLU or sigmoid. External tensor files, dynamic dimensions, branches and unsupported operators fail explicitly.
- `tb h` and `tb r --model` cover the tiny Llama catalog. Use `tb s` and the matching external launcher for Triolet or DR-Tulu2. This package does not run MAGI-2.
- CPU is the default for `run` and `tb r`. Device execution requires `sim` or `hardware`. TT-NN automatic fallback is disabled. Command failures have a nonzero exit status.

```bash
python -m pip install '.[test]'
python -m unittest discover -s tests
tb check --backend cpu
```

[P150B report](docs/board-hardware.json) · [Blackhole simulation report](docs/blackhole-sim.json) · [Source models and attribution](NOTICE)
