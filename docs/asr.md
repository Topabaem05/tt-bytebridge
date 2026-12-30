# A three-byte schedule for Fun-ASR-Nano

Run the compiler against the [short configuration example](../examples/fun-asr.json) from the repository root. The example lists only the schedule fields.

```bash
tb a < examples/fun-asr.json | od -An -tx1
# 32 25 70
```

The same command accepts a complete Fun-ASR-Nano config with a Qwen3 decoder. The four small unsigned integers in the instruction count stages. Each field uses six little-endian bits. For this checkpoint the first count includes the stem.

| Bits | Stage | Count |
| --- | --- | ---: |
| 0–5 | Main audio layers | 50 |
| 6–11 | Timestamp prediction layers | 20 |
| 12–17 | Audio adaptor blocks | 2 |
| 18–23 | Language decoder layers | 28 |

All four counts must be integers from 1 through 63. The JSON front end reads at most 65,537 bytes, including a one-byte overflow check. The decoder must declare full attention in each layer. Stage counts alone say nothing about the shapes or contents of a particular model. The port binds exactly this schedule to the supported files.

## From a local GGUF to a transcript

Obtain the [P150 port](https://huggingface.co/Haverbex/Fun-ASR-Nano-2512-P150/tree/1e86fc098c4dfe5798e29c03e6006a3086bb5386) and one [original standalone GGUF](https://huggingface.co/FunAudioLLM/Fun-ASR-Nano-2512-GGUF/tree/7e2d2983037df4c666c513b4cc58f833a767b6f1) separately. Read the source model terms before using it. In the port folder, compare the compiled program with the installed schedule and run one short, 16 kHz mono PCM16 recording on a single Blackhole P150B.

```bash
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
model=/models/fun-asr-nano-2512-q8_0.gguf
tb a --gguf "$model" | cmp - funasr/nano.tbs &&
  python3 -B funasr/run.py --model "$model" --audio /data/utterance.wav --mode fast
```

The compiler checks the declared file length, prefix digest and embedded JSON digest. It reads two bounded spans without extracting the audio.cpp archive. Each [metadata fixture](asr-metadata.json) produced the same bytes. Eight single-byte corruptions in these spans were rejected. Changing a tensor outside the spans will evade this metadata check. The transcription port separately checks the entire GGUF SHA-256, all tensor entries and embedded configuration before use.

| Export | File size in bytes | Prefix bytes | JSON offset | JSON bytes | Total bytes read by compiler |
| --- | ---: | ---: | ---: | ---: | ---: |
| Q8_0 | 1,045,334,432 | 3,967 | 9,264 | 2,327 | 6,294 |
| F16 | 1,675,708,832 | 3,966 | 9,263 | 2,327 | 6,293 |

These are separate code paths. `tb a` is a metadata compiler. `tb r` cannot interpret the speech schedule. The port runs dense projections on the accelerator and speech features, attention, FSMN filtering and token selection on the CPU. The three bytes exclude all model parameters, the tokenizer, the waveform, Python and compiled kernels. Neither the compiler nor the runner downloads a checkpoint.

The [original model card](https://huggingface.co/FunAudioLLM/Fun-ASR-Nano-2512) lists Chinese, English and Japanese. This checkpoint is unsuitable for Korean speech. The [P150 evaluation](https://huggingface.co/Haverbex/Fun-ASR-Nano-2512-P150/blob/1e86fc098c4dfe5798e29c03e6006a3086bb5386/README.md#physical-evaluation) covers 25 test clips per export and mode. The precision follow-up is incomplete. The compiler has been checked against the published three-byte schedule for both exports.
