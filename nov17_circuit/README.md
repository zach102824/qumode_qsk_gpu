# Two-cavity hardware model and historical Nov17 replays

For new work, follow the [root Nov23–Xu workflow](../README.md). This folder supplies the Xu hardware model and the existing pulse-control and readout tools. The saved Nov17 replays in this folder use the earlier Nov3 six-spin ansatz and their original hardware settings. GPU replays default to **GPU 1**.

- [Tutorial PDF](docs/nov17_tutorial.pdf): ten one-page lessons, with core equations and worked examples; start here for the physical picture.
- [Methods PDF](docs/nov17_methods.pdf) gives Xu's device Hamiltonian, its rotating-frame form, the joint SNAP and local GRAPE terms, and the complete device parameter table.
- [Hardware specification](config/xu2020_hardware.json) records the working gate settings and Xu's measured parameters in the paper's notation.
- [Historical noise strengths](historical_noise_strengths.txt) and [historical replay configuration](config/noise_model.json) document the parameters used by the saved pulse bank and results.
- [Current X/Z-only mitigation study](results/xz_mitigation/README.md) covers one-copy symmetry checks, physical H folds and Gaussian SNAP calibration with a common resource budget.
- [Mixed X/Y readout benchmark](results/xy_readout/README.md) covers the optional full spin-flip check, compiled pulses, and the noisy energy forecast.
- [Six-spin, one-layer susceptibility sweep](results/susceptibility_sweep/README.md) compares exact, ideal ansatz, and noisy pulse-level curves across field strength.
- [Earlier GPU-1 noise sweep and mitigation pilot](results/noise_sweep/README.md) includes density matrices, readout correction, and equal-budget extrapolation.
- [Existing hardware comparisons](results/hardware_summary.md): coherent and noisy state fidelities, with pulse durations and uncertainties.

## Historical Nov17 circuit and measurement

Start from cavity vacuum, the encoded Z-basis $|000000\rangle$, with all three transmons in $g$. The local GRAPE pulse prepares $|+\rangle^{\otimes6}$ from that specific input. Each layer then applies the joint ZZ phase and the Hadamard–full shell–Hadamard mixer. Keep all shell terms and use a coherent H inside the mixer.

Use the same preparation through the last shell for every shot. A cavity measured directly in Fock number gives original-spin X information. A cavity measured after the final basis-change pulse gives original-spin Z information. The initial plus preparation and interior mixer H can change the state seen by **both** branches. The Z branch also has the extra basis-change pulse. The native X branch can have its own detector assignment errors.

Calibrate both readout settings at the common boundary after the last shell. A readout response can correct the estimates of observables **of the state that reaches that boundary**. To estimate ideal-circuit observables after preparation and mixer noise requires separate circuit error mitigation. The retained readout benchmark starts at that boundary with ideal ansatz inputs and uses an ideal native detector. For an end-to-end benchmark, include the noisy preparation, the actual state of the auxiliaries and leakage at the branch point, and the readout pulse and detector of each branch.

The variational SK Hamiltonian is an objective, not an extra physical drift during microwave pulses. See the PDF for both definitions and their relation.

## Organization

| Directory | Contents |
| --- | --- |
| `models/` | Physical Hamiltonian, Lindblad generator, quantum-jump propagation, local GRAPE and readout models |
| `scripts/` | Compilation, verification, replay, calibration, estimation, and reports |
| `pulses/` | Retained preparation, coherent Hadamard, phase, and measurement pulses |
| `calibration/` | Measurement-response banks, including optional full banks |
| `results/` | Retained verification, coherent/noisy replays, readout results and optimization records |
| `examples/` | Synthetic 8192-shot samples, expected estimate, and acquisition schedules |
| `tests/` | Circuit equivalence, Hamiltonian units, trace preservation, and T1/T2 conventions |
| `docs/` | LaTeX source, BibTeX references, generated PDF and build helper |

The obsolete Nov13 workspace and unrelated direct-XX searches have been removed. Useful GRAPE calibration and noise results were moved here. No recovery archive is required. The package uses the repository's tracked `cpu_oracle` as its logical reference. The 20 saved state-parameter snapshots are bundled under `results/reference_states/`, with original run paths and SHA-256 provenance, so tests do not depend on untracked local run files.

## Hardware reference and saved simulations

The hardware reference is Xu et al.'s device B. Their storage cavities $S_1,S_2$ map to Nov17 cavities A and B. The local transmons $Q_1,Q_2$ map to local A and B, and $Q_3$ is the shared bus. The methods PDF cross-references Eq. S1 and Tables S1–S2 and shows how the paper's positive Kerr magnitudes enter the simulator with negative signs. [Xu et al., Supplement II](https://arxiv.org/pdf/1810.04690#page=9)

Load the working gate model with Xu's dispersive shifts and Kerr terms:

```python
from nov17_circuit.models.system import hamiltonians, named_collapse_operators, working_gate_overrides

working = working_gate_overrides()
h0, controls = hamiltonians(8, working)
collapse = named_collapse_operators(8, working)
```

Here 8 is the example cavity cutoff. The working model uses cavity $T_1$ of 600 µs for each cavity, transmon $T_1/T_2$ of 50/30 µs for each of the three transmons, and vacuum readout resonators. The 7.063 MHz bus detuning centers the logical spectrum. For a comparison using Xu's measured lifetimes, call `xu2020_gate_overrides()`, which uses the measured transmon Ramsey $T_2^*$ as an effective Markovian $T_2$. The spec also records Xu's measured readout and anharmonicity data and reported thermal population.

The saved pulse bank and replay commands use the historical model. It has a user-supplied cavity $T_1$ of 600 µs for both cavities and assumed transmon $T_1/T_2$ of 50/30 µs for all three transmons. Simulating the Xu-based Nov17 circuit requires recompiling preparation, Hadamard, shell, bus, and readout pulses for that model, with separate local waveforms for the two cavity–transmon pairs.

Existing local preparation runs propagate a density matrix with symmetric unitary/noise splitting. Existing full-circuit runs use finite-step quantum-jump trajectories, an unraveling of the stated Lindblad equation. They are not a full-system dense density-matrix integration. The new `models/system.py` exposes the common Hamiltonian, named collapse operators, and a density-matrix RHS for future integration. Results retained here were generated with the baseline parameters; changing configuration does not regenerate saved results or recalibrate pulse/readout banks.

The local preparation/readout helpers implement cavity T1 and local-transmon T1/T2 using local-A values and the historical 1 MHz, zero-detuning local control model. Optional cavity number dephasing and residual couplings are implemented in the full-system model, not these legacy local helpers. Independent identical-cavity product estimates assume identical local devices. The full-system model supports separate A/B noise and dispersive parameters. Existing pulses must be recompiled if their control model changes. The noise simulation excludes finite-temperature excitation, higher transmon levels, finite detector/reset duration, and uncalibrated residual interactions. See the PDF and TXT for details.

## Commands (from the repository root)

```bash
.venv/bin/python -m unittest discover -s nov17_circuit/tests -t . -v
.venv/bin/python -m nov17_circuit.scripts.verify
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -m nov17_circuit.scripts.audit
.venv/bin/python -m nov17_circuit.scripts.schedule --seed 831106000 --B 0.183 --shots 8192
.venv/bin/python -m nov17_circuit.scripts.estimate --samples nov17_circuit/examples/samples.csv --seed 831106000 --B 0.183
.venv/bin/python -m nov17_circuit.scripts.noise_spec
.venv/bin/python nov17_circuit/docs/build.py
```

The last command needs Tectonic, or TeX Live with REVTeX 4.2 and BibTeX. A first Tectonic build downloads its TeX bundle. LaTeX source and bibliography are included for rebuilding independently.

Optional full-circuit replays (expensive; use GPU 1):

```bash
.venv/bin/python -m nov17_circuit.scripts.hardware_test --device 1 --coherent --local-chi-time 48 --no-reference
.venv/bin/python -m nov17_circuit.scripts.hardware_test --device 1 --samples 512 --local-chi-time 48 --no-reference
.venv/bin/python -m nov17_circuit.scripts.report
```

The shorter tested coherent Hadamard (chi-time 48) gave the best noisy point estimates among the retained comparisons. This is a finite candidate comparison, not a claim of globally optimal control. The stored phase waveforms are representative parameter-specific compilations, not an already calibrated waveform family for every optimizer step.

## Folder audit

[Audit findings and limits](results/folder_audit.md) and [machine-readable checks](results/folder_audit.json) record the review. The audit replays all joint/shell phase targets, both coherent-H candidates at each duration, the selected noisy preparation, and all 20 readout pulses in each of the three calibration scenarios. It also checks stored hardware schedules and runs the regression tests. It does not repeat the expensive historical full hardware simulations.

Independent GPU-1 noise checks can be run explicitly:

```bash
NOV17_RUN_GPU_TESTS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -m unittest nov17_circuit.tests.test_trajectories -v
```

The full-circuit replay now defaults to the shorter tested H (chi-time 48), the configured cavity cutoff and jump step, and GPU 1. New runs record their effective model parameters. The trajectory engine also accepts `device='cpu'` for small checks. PyTorch must be installed in the active environment; this workstation can alternatively use its sibling `pytorch_gpu` environment, or an explicit site-packages path supplied through `NOV17_TORCH_SITE`. The CPU model, pulse and readout code requires NumPy and SciPy.

Ground-state overlaps are checked separately from ideal-ansatz overlaps: see [independent ground-state verification](results/ground_state_verification.md) and `python -m nov17_circuit.scripts.verify_ground_state --noise` (GPU 1).

Rebuild the teaching version with `.venv/bin/python nov17_circuit/docs/build.py --document nov17_tutorial`. Its numerical examples can be checked with `.venv/bin/python -m nov17_circuit.scripts.check_tutorial_examples`.
