# Nov23 circuit on Xu’s two-cavity hardware

**Start here for new circuit and hardware work.** The logical circuit is **Nov23**. The hardware reference is **Xu et al.’s measured device B**. The [Nov17 workspace](nov17_circuit/README.md) supplies the hardware model, pulse-control methods, and historical replay fixtures.

This README takes precedence when an older workspace note gives a different ansatz, hardware parameter set, or run command for this project. For reproducing a saved benchmark, use its own manifest and archived inputs.

| Use | Location |
| --- | --- |
| Nov23 ansatz, frozen fits, and benchmark commands | [nov23/](nov23/README.md) |
| Matched transfer results, N=9–27 and L=1–8 | [Mean fidelity and energy error](nov23/comparison_shared_qaoa/summary.csv), [paired differences](nov23/comparison_shared_qaoa/paired_differences.csv) |
| Working hardware settings and Xu’s measured device parameters | [Hardware specification](nov17_circuit/config/xu2020_hardware.json) |
| Hamiltonian and translations from Xu’s notation to the simulator | [Methods PDF](nov17_circuit/docs/nov17_methods.pdf) |
| Physical controls, hardware simulation, and detector models | [nov17_circuit/](nov17_circuit/README.md) |
| Original Nov3 vs QAOA GPU campaign and validation | [Archived GPU campaign guide](docs/LEGACY_NOV3_GPU_CAMPAIGN.md) |

## Run the ideal six-spin circuit and export the hardware targets

From the repository root, use the existing `.venv`. On a fresh checkout, create it with `python3 -m venv .venv` and install the [dependencies](requirements.txt) with `.venv/bin/python -m pip install -r requirements.txt`. The export runs on CPU with the saved Nov23 transfer fit. It needs no local reference archive or GPU.

```bash
mkdir -p runs/nov23_hardware
.venv/bin/python nov23/export_hardware_targets.py \
  --seed 760602000 --field 0.31 --depth 1 \
  > runs/nov23_hardware/N6_seed760602000_L1_targets.json
```

- The seed generates the standard six-spin SK coupling matrix $J$. Give the physical field $B$ with `--field`. The example is a saved Nov23 held-out instance.
- The default fit is the [fidelity-trained transfer winner](nov23/comparison/winners.json). Use `--winners PATH` to select another matched-transfer winner file, such as the energy-trained fit if available locally.
- The JSON contains the shared $8\times8$ joint cost phase table, each layer’s local shell phase vector, the gate order, the two readout branches, and the ideal energy and ground-state fidelity. Phase entries are in radians with the convention $e^{-i\phi}$. Rows and columns are $n_{S_1}$ and $n_{S_2}$, respectively.
- This command produces **ideal targets**. A Xu-based pulse bank for those targets still needs to be compiled and validated.

## Circuit order and hardware convention

1. **Initialize the device in vacuum.** Prepare $S_1,S_2$ in $\lvert0,0\rangle$ and all three transmons $Q_1,Q_2,Q_3$ in $\lvert g\rangle$. $Q_1$ controls $S_1$, $Q_2$ controls $S_2$, and $Q_3$ is the shared bus. In each cavity, the Fock level is $n=b_0+2b_1+4b_2$. The low-to-high logical bit order is $(0,2,4)$ for $S_1$ and $(1,3,5)$ for $S_2$.
2. **Prepare the plus state once.** Compile a vacuum-to-uniform-superposition pulse for each local cavity–transmon pair. The ideal cavity target is $\lvert+\rangle^{\otimes6}=\tfrac18\sum_{n,m=0}^{7}\lvert n,m\rangle$. The preparation pulse only needs to work from vacuum. The coherent Hadamards used inside the circuit must work on all eight logical inputs of each cavity.
3. **Apply the Nov23 cost and mixer for each layer.** The shared cost is the combination $ZZ(J)+a_2ZZ(K_2)+a_3ZZ(K_{3,\mathrm{linked}})+a_4ZZZZ(\mathrm{star})$, normalized by $s_J=\|J\|_F/\sqrt{6}$ and multiplied by the transferred cost angle. All terms are diagonal and enter the same joint Fock phase table. The gate order is **joint cost SNAP → local coherent Hadamards → local shell SNAPs → local coherent Hadamards**. The shell angles vary by layer. The last Hadamards of every interior layer are part of coherent evolution.
4. **Branch for readout after the final shell.** For logical $X$, omit the final Hadamards and measure each cavity’s Fock number. For logical $Z$, apply the final Hadamards or a calibrated measurement basis-change pulse before Fock readout. Use these branches to estimate $E=\sum_{i<j}J_{ij}\langle Z_iZ_j\rangle-B\sum_i\langle X_i\rangle$. The ideal energy in the export uses exact statevector evaluation.

## Compile and validate physical pulses

Use [working_gate_overrides()](nov17_circuit/models/system.py) for the Nov23 gate model. It uses Xu’s local dispersive shifts of **1.599 and 2.670 MHz**, bus shifts of **0.524 and 1.494 MHz**, and storage self-Kerr and cross-Kerr. The working noise settings are **600 µs** cavity $T_1$ for both cavities and **50/30 µs** transmon $T_1/T_2$ for $Q_1,Q_2,Q_3$. Keep the two local waveforms separate. The [hardware specification](nov17_circuit/config/xu2020_hardware.json) also records Xu’s measured lifetimes.

For a new pulse bank, compile the vacuum preparation and coherent Hadamards with the local cavity and transmon I/Q drives. Use the exported phases for the shared-bus cost SNAP and the two local shell SNAPs. For the bus-only pulse, subtract the static storage phase accumulated during the gate from the target sent to the bus optimizer. Use the full two-cavity Hamiltonian to validate the combined waveforms, including cross-Kerr during simultaneous local control. Benchmark coherent accuracy and leakage before adding decoherence and the calibrated detector response. The [methods PDF](nov17_circuit/docs/nov17_methods.pdf) gives the sign and frame conventions.

The [active waveform runner](nov17_circuit/scripts/reoptimize_working.py) compiles and replays one-layer Nov23 targets using the working hardware spec. The verified Nov23 pilot uses **1.91 + 10 + 7.64 + 2 µs** through the last shell SNAP, before readout. The older Nov3 pulse runs serve as historical benchmarks.

## Workspace map

| Folder | What belongs there |
| --- | --- |
| [`nov23/`](nov23/README.md) | **Active ansatz work.** Ideal circuit, training and scoring, and hardware target export. |
| [`nov17_circuit/`](nov17_circuit/README.md) | **Active hardware work.** Xu specification, Hamiltonian, pulse-control and readout tools, and historical Nov17 replays. |
| `runs/nov23_hardware/` | Local outputs for the combined Nov23–Xu workflow. |
| `campaigns/`, `summaries/` | Numerical studies and published summaries. NOV23 reuses the reference and coupling code in `campaigns/nov3_transfer/`. The [standalone entropy scan](campaigns/entropy_parallel/README.md) is also here. |
| `docs/`, `archive/` | Supporting guides and historical records. The archive contains [historical production results](archive/production_snapshots/README.md), the [Nov3 derivation](archive/nov3_ansatz/README.md), [GPU reviews](archive/gpu_reviews/), and [publication snapshot](archive/nov3_gpu_publish_snapshot.json). |
| `src/`, `cpu_oracle/`, `scripts/`, `tests/` | Shared backend, CPU reference, tools, and tests. |
| `GPU_test/`, `protocol/`, `stamps/` | Validation and provenance for the [original GPU production campaign](docs/LEGACY_NOV3_GPU_CAMPAIGN.md). That campaign hashes this README, so a prior PASS stamp must be revalidated before production. |
| `runs/`, `logs/`, `data/` | Local run artifacts, archived datasets, validation backups, and separate CPU checkouts under `runs/local_archive/cpu_checkouts/`. |

Package paths and benchmark data paths are also used by imports and checkpoint resumes. Follow the linked run guide for the workflow you want.
