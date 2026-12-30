# Run one offline device check

Use a Linux host with a compatible Tenstorrent driver and TT-NN installation. For the complete text check choose a Blackhole host. The public results here were recorded using **ttsim**, without a physical board.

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
