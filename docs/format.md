# Instruction and parameter format

## Binary operations

A raw instruction is one byte without a trailing newline. The complete program for a binary operation is one of `+`, `-`, `*` or `@`. The first three require equal-shape FP32 vectors or matrices. `@` accepts compatible rank-two matrices. The CUDA recognizer emits only the first three.

The CUDA recognizer tokenizes a maximum of 4,096 ASCII bytes. It accepts the identifiers and one-dimensional indexing expression in [add.cu](../examples/add.cu), optionally changing the final arithmetic operator. It assumes the logical length equals the input size. General launches, race semantics, macros, comments and pointer arithmetic are outside the grammar.

## Affine chains

Each instruction consumes the next matrix and bias, computes `x @ W + b` and optionally applies an activation.

| Byte | Activation |
| --- | --- |
| `A` | Identity |
| `E` | ELU with alpha 1 |
| `R` | ReLU |
| `S` | Sigmoid |

The ONNX frontend recognizes a single sequential path with one FP32 input and one output, standard opsets 13–23, fixed positive dimensions, embedded raw FP32 matrices and vector biases. Every parameter is consumed exactly once. Supported linear forms are `MatMul` then `Add` and `Gemm` with optional weight transpose, unit scale and an untransposed activation. Inputs are vectors or matrices with up to 128 rows and a width up to 4,096. Maximum graph size and packed parameter size are each 8 MiB. A program has at most 32 layers. These are parser bounds. Available device memory may impose smaller limits.

A `.tbw` file is little endian. Its header holds four ASCII bytes `TBW1`, row count and input width as unsigned 32-bit integers. A zero row count denotes a vector. Each instruction has two unsigned 32-bit dimensions `K, N` followed by `K × N` FP32 weights in row-major order and `N` FP32 biases. The final 32 bytes are SHA-256 over the raw program followed by the preceding parameter bytes. This catches accidental mismatches. Verify the file publisher separately.

TT-NN runs the optimized path with three BF16 products for a typical FP32 matrix, accumulating to FP32. It omits the product of both residuals. The four-product variant is available through `Device.prepare(program, exact_terms=True)`. Neither path promises exact IEEE FP32 arithmetic. The host pads partial tiles with zeros and trims the result after a single output transfer per graph.

## Pinned Llama text models

`I` selects an embedding lookup, each `L` selects the next full decoder layer in order, and `O` requests final normalization and vocabulary projection. The interpreter checks the exact layer count and instruction order against a known config and separately verifies the weight digest. The same bytecode can express several models. It does not identify or store their learned weights.

Projection packing merges the Q/K/V projections and the gate/up projections. Most catalog entries use split BF16 matrices with FP32 accumulation. Quasar 3.5 uses an FP32 product followed by an explicit reduction on the device to preserve close token rankings. Its original head has two seven-lane rotary halves. Each is separately padded to eight and the scaling still uses the original dimensions. This variant creates larger temporary tensors and is intended for small models.

## Hybrid schedules

The separate `tb s` command emits [packed schedules](hybrid.md) for compatible language ports. These schedules are binary and use a different interpreter from the tiny Llama path.

## Byte accounting

Run `python examples/sizes.py` from the root to regenerate [sizes.json](sizes.json). Commands count ASCII bytes without a newline or redirection. Source bytes, code bytes, parameters, package Python source and pinned-model metadata are separate quantities. Python itself, NumPy, ONNX, PyTorch, TT-NN, accelerator libraries and generated device kernels are external dependencies.
