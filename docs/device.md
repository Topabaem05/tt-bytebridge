# Run one offline device check

Use a Linux host with a compatible Tenstorrent driver and TT-NN installation. For the complete text check choose a Blackhole host. We ran the workload on one physical Blackhole P150B in a Tenstorrent Cloud managed VS Code environment. The [hardware record](board-hardware.json) and [simulator record](board-sim.json) are distinct runs. Use the mode that matches your host.

## Prepare before allocating a host

Clone this repository locally. Use an existing environment with NumPy, or install the package. An explicit fetch transfers 744 bytes of configuration and 61,144 bytes of weights. You can copy these two files to a host without outbound internet.

```bash
git clone https://github.com/Topabaem05/tt-bytebridge.git
cd tt-bytebridge
python -m tinybridge fetch alpina-micro-2.0-15k models/alpina
python -m tinybridge check --backend cpu --model models/alpina
```

The CPU text check also needs PyTorch. A basic array-only check requires only NumPy. No cloud instance is created by any script in this repository.

Before using a paid service, check which device it offers, whether shell access is included, the minimum charge, any storage costs, and how to release it. An inference-only API cannot run this Python program.

## Transfer one file to a remote terminal

For an offline Linux host, make a Python zip application on your existing machine after fetching Alpina as above. It bundles just the local test code, the two pinned model files and attribution. It excludes your environment, SSH settings, drivers and tokens. Both machines need Python 3.10 or later. Running the checks needs NumPy and PyTorch. Accelerator runs also need TT-NN and a compatible installation on the host.

```bash
python tools/pack_board.py models/alpina tt-board.pyz
python tt-board.pyz cpu
python tt-board.pyz verify cpu.json --expect cpu
```

The builder prints the byte count and SHA-256 of the app. Keep that copy for verification. In a VS Code window connected to the instance, copy just `tt-board.pyz` to a writable directory and use a terminal in that directory. Compare its SHA-256 with the original before executing it.

```bash
sha256sum tt-board.pyz
python tt-board.pyz info
```

The info command checks module availability and access to a device node without opening the device. If it reports missing prerequisites, check the environment selected by the remote terminal. Choose a Blackhole instance with a visible device and the TT software stack. Start in a clean shell with no simulation settings. Then run these commands on the instance.

```bash
unset TT_METAL_SIMULATOR TT_METAL_SLOW_DISPATCH_MODE TT_METAL_DISABLE_SFPLOADMACRO
python tt-board.pyz hardware
python tt-board.pyz verify board.json --expect hardware
```

Each mode writes a new report and refuses to overwrite an existing one. Use `--report new.json` to name a fresh file. Copy the JSON back, release the instance promptly and repeat the last command locally with your original app. This checks internal consistency and correspondence to the exact app you used. A JSON file alone cannot authenticate a physical device or its operator.

The app tests 18 elementwise cases, three matrix products, three small networks and four decoder calls. It checks every top choice over 102 prefix positions. It also checks repeatability on 24 array cases and one full decoder call. The [physical run](board-hardware.json) and the earlier [simulated run](board-sim.json) each passed all 28 checks. Their archives differ because the hardware version supports a nonzero device node on a single-device host. Use the matching archive for verification. The earlier simulator source is available at [5faebbd](https://github.com/Topabaem05/tt-bytebridge/tree/5faebbdf4bf14483bc764bf5f439c2fd97af47f2). To rehearse, set the simulator variables described below and use `python tt-board.pyz sim` followed by `python tt-board.pyz verify sim.json --expect sim`.

## On a physical instance

A browser IDE terminal and a VS Code Remote SSH terminal both work if they run commands on the Linux host with the card. In VS Code, use **Remote-SSH: Connect to Host** with the provider's existing host entry and open the checkout on that host. See the [Tenstorrent connection FAQ](https://docs.tenstorrent.com/tt-vscode-toolkit/faq/). Keep access keys out of the repository, shell history and reports.

Run from the checkout, with the provider's TT-NN environment activated. Use a device allocated to you. No administrator permissions, firmware changes or device resets are part of this check.

```bash
ls -l /dev/tenstorrent
python -c "import importlib.metadata as m; print(m.version('ttnn'))"
unset TT_METAL_SIMULATOR TT_METAL_SLOW_DISPATCH_MODE TT_METAL_DISABLE_SFPLOADMACRO
python -m tinybridge check --backend hardware --model models/alpina --report board.json
```

If the checkpoint was not copied to the host, run the explicit fetch once there or omit `--model models/alpina` for array-only tests. The command requires a new report path. Add `--device N` for a non-default visible index. The guard requires an accessible character node and visible Tenstorrent PCI vendor. A restricted container that masks sysfs may fail this check. Use the device environment provided by the service.

The program requests TT-NN operations with automatic fallback disabled. It compares 18 elementwise cases, three matrix products and three small dense networks with NumPy. With a checkpoint it also checks four full decoder steps against CPU logits and pinned greedy tokens. The first decoder step is repeated. Compare the reported architecture, device environment and numerical results together. A mode label alone does not prove hardware identity.

Copy your report off the host. Shut down and release the instance in the provider's console. Confirm the allocation has ended and check the cost there. Closing the editor or terminal may leave the resource running.

## Physical results

The test host ran Python 3.10.19, TT-NN 0.81.1, PyTorch 2.11.0+cpu and NumPy 1.26.4. The allocated character device was `/dev/tenstorrent/4`. TT-NN exposed one logical device with index 0. A nonmatching node number is accepted for index 0 only when the host exposes exactly one accessible node and TT-NN reports exactly one logical device. The runner checks the PCI vendor and rejects a mapped `libttsim` library after opening the device.

| Full checkpoint | Program | Prefix positions matched | Greedy steps matched |
| --- | --- | ---: | ---: |
| Alpina Micro 2.0-15K | `ILO` | 102/102 | 4/4 |
| LoomNano 100K | `ILLLO` | 46/46 | 4/4 |
| Quasar 3.2-256K | `ILLLO` | 38/38 | 4/4 |
| Quasar 3.2-461K | `ILLLLLLO` | 38/38 | 4/4 |
| SLM Tavenel Story 935K | `ILLLLO` | 34/34 | 4/4 |
| Quasar 3.5-100K | `ILLLO` | 50/50 | 4/4 |

[Full results](text-hardware.json) include logit errors for each step. The largest relative L2 was 0.002208 rounded up. Prefix positions count repeated prefixes during greedy decoding. The four Alpina steps are also part of the 28-case smoke test. A [wider Quasar evaluation](https://huggingface.co/Haverbex/Quasar-3.5-100K-P150) includes different inputs and a single top-choice mismatch on the physical board. No performance or language-quality conclusion follows from these checks.

To run the same six short prompts, place one local checkpoint directory per catalog entry under `models`. Pass only those six directories and use a new report path.

```bash
python -m tools.check_text --backend hardware --report six.json models/*/
```

Keep the model files private to your own workspace. The repository stores the [pins and expected IDs](../tinybridge/models.json) and the validation reports.

## In a simulator

Use the Blackhole library from a compatible [ttsim](https://github.com/tenstorrent/ttsim) build. The simulator path requires the basename `libttsim_bh.so`, slow dispatch and a Blackhole architecture report.

```bash
export TT_METAL_SIMULATOR=/absolute/path/to/libttsim_bh.so
export TT_METAL_SLOW_DISPATCH_MODE=1
export TT_METAL_DISABLE_SFPLOADMACRO=1
python -m tinybridge check --backend sim --model models/alpina --report sim.json
```

The [sample report](blackhole-sim.json) was produced with TT-NN 0.85.0 and PyTorch 2.16.0+cpu. The [six-model check](text-sim.json) records four full next-token decisions per model. All 24 decisions and all 308 prefix positions agreed with the CPU reference in this small test. Each model uses a single fixed prompt. This is a numerical integration check and does not evaluate language quality.

The CPU reference for text uses ordinary PyTorch operations. TT-NN performs lookup, decoder computation and vocabulary projection on the simulated device. The host validates the files, packs static parameters and masks, supplies IDs, reads final logits and chooses greedy tokens. Simulator execution time is not a board benchmark.
