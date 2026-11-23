# Echo and additional mitigation on the Nov17 circuit

The ideal six-spin, one-layer ansatz energy is −2.62087. This follow-up separates physical pulse improvements from measurement-level correction. All results use the existing nominal relaxation and dephasing rates, with an explicitly injected static-detuning stress test for the echo comparison.

## Echo and drift-robust local GRAPE

The local test uses the existing 7.64 µs gate duration, one cavity with 24 levels, and the nominal Lindblad model. The echo inserts an ideal, instantaneous transmon X at the midpoint and a second X at the end to close the toggling frame. In the recompiled cases, the drive bins are optimized under the original quadrature bounds at detunings of −100, 0, and +100 kHz. The ±75 kHz points are held out from the optimization. They are illustrative stress conditions and were not measured on the device. Noise is included in the final gate score. The score averages over logical inputs, traces out the transmon, and counts leakage as lost fidelity.

| Local cavity Hadamard | 0 kHz | −75 kHz | +75 kHz |
| --- | ---: | ---: | ---: |
| Original pulse | 83.41% | 68.38% | 68.89% |
| Echo inserted into original pulse | 11.53% | 11.49% | 11.90% |
| Recompiled around ideal echo flips | 72.10% | 67.01% | 67.80% |
| Drift-robust GRAPE without flips | 79.65% | 71.98% | 74.12% |

An ideal echo cancels a static frequency error while a transmon is idle. Inside this driven gate, it also reverses the transmon part of the number-dependent dispersive interaction. Simple pulse insertion can therefore ruin the desired gate. Directly optimizing over detunings is a better candidate in this search if drift is large enough, at the cost of lower fidelity at zero drift. The echo numbers assume unlimited bandwidth for the added flips. A finite-duration broadband flip across the occupied Fock levels may introduce additional error. A transmon echo does not erase relaxation jumps or the baseline Markovian dephasing, for which \(\mathcal{D}[-Z]=\mathcal{D}[Z]\). [Markovian dynamical decoupling](https://arxiv.org/abs/1710.11133)

The full-circuit stress test applies the same +75 kHz offset to both local transmons throughout preparation, SNAP, the mixer, and the shell. The bus frequency is unchanged. It replaces only the local coherent H with the drift-robust candidate. This distinguishes a local gate improvement from the behavior of the complete circuit when the other pulses also experience drift.

The full GPU-1 drift comparison used 1,024 trajectories per waveform. Cavity ground-state fidelity rose from **17.01% ± 0.42 pp to 20.48% ± 0.52 pp** under the common offset. The energy moved from −0.8124 to −0.9104 before readout. Errors are one trajectory standard error. Zero-drift local scores still favor the original pulse.

[Local echo scores and waveforms](local_echo_comparison.json) · [Full circuit drift comparison](drift_comparison.json)

## Ground-auxiliary flag and virtual distillation

The joint auxiliary flag keeps trajectories in the final \(|ggg\rangle\) subspace and discards the other outcomes, in addition to the logical and spin-symmetry projection. This differs from the unconditional reset studied earlier. The projection is exact in simulation and its accepted fraction includes both conditions. A final flag misses errors that return the transmon to ground. On hardware the flag would require auxiliary readout with low cavity disturbance. Calibrate the probability of misclassification and any propagation of backaction into a later basis-change pulse.

Virtual distillation replaces the state used for expectation values by \(\rho^m/\operatorname{Tr}(\rho^m)\). This computation uses the already reconstructed density matrix, first restricted to the desired sector. It shows what the observable would be with ideal multicopy processing. It supplies neither a shot estimate nor a waveform for a hardware implementation. With two copies, the moment before conditioning is 0.233 for symmetry alone and 0.199 with the auxiliary flag. Measuring a small denominator costs shots. A hardware experiment needs two copies with joint measurements or a separately benchmarked randomized-measurement protocol. Neither method has been demonstrated by this simulation. [Virtual distillation](https://arxiv.org/abs/2011.07064)

| Processing at nominal noise | Accepted fraction before distillation | Energy | Overlap with ground state |
| --- | ---: | ---: | ---: |
| Symmetry verification | 67.8% | −1.8833 | 52.7% |
| Symmetry + all transmons in ground | 54.2% | −2.1780 | 61.7% |
| Symmetry + two-copy virtual distillation | 67.8% | −2.5575 | 73.0% |
| Symmetry + ground flag + two-copy virtual distillation | 54.2% | −2.5961 | 74.5% |
| Symmetry + ground flag + three-copy virtual distillation | 54.2% | −2.6044 | 74.8% |

The ideal ansatz score is −2.6209 and its ground-state overlap is 76.5%. The conditional and distilled overlaps above refer to filtered or virtual states. They do not describe the fidelity of an unconditionally delivered physical state.

[Distillation results](distillation.json)

## Single-copy shot forecast

The shot study assumes ideal Pauli settings, leakage flags, and, when enabled, an ideal ground-auxiliary flag. It includes rejected outcomes in the 8192-shot budget. With postprocessed symmetry, each noise scale uses X/X and Z/Z plus 15 mixed X/Y settings. Noise is amplified by changing the simulated Lindblad rates. Estimate the contribution of each setting to the variance of the energy ratio, then allocate shots to settings and scales based on that contribution. The forecast uses simulated setting variances. Hardware would estimate them from pilot data and account for pilot and calibration shots separately.

| Ideal-readout forecast, 8192 attempts total | Mean energy | Shot SD | Energy RMSE |
| --- | ---: | ---: | ---: |
| Symmetry + 1×/2× extrapolation, optimized allocation | −2.524 | 0.205 | **0.227** |
| Symmetry + auxiliary flag at nominal rates | −2.179 | 0.072 | 0.448 |
| Symmetry + auxiliary flag + 1×/2× extrapolation | −2.703 | 0.242 | 0.255 |

With extrapolation, the combined logical, symmetry and auxiliary acceptance drops from 54.2% at nominal noise to 32.5% at twice nominal noise. The combination overshoots the ideal energy and has more variance. Keep the extrapolation without the flag as the benchmark at this budget. The flag merits a hardware test if noise amplification is unavailable.

The optimized allocation moves the ideal readout energy RMSE only from about 0.231 to 0.227. This is smaller than the change from adding symmetry itself. The flag works on one copy and can be combined with existing estimator infrastructure after measuring the joint flag and basis-change response. Its accuracy needs to be compared with the calibrated four-setting protocol under the same actual time and shot budget.

[Forecast results](symmetry_shots_optimized.json)

## Reproduce

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -m nov17_circuit.scripts.echo_pilot
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -m nov17_circuit.scripts.heralding_pilot
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -m nov17_circuit.scripts.heralding_pilot --scale 2
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -m nov17_circuit.scripts.distillation_pilot
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -m nov17_circuit.scripts.symmetry_shots
```

For the full drift check, run noise_sweep with --cases 1 --skip-readout --local-detuning-MHz .075 and seeds 172792 and 172793 for the original and replacement pulse respectively. Pass drift_robust_pulse.json with --h-pulse for the replacement and use separate --output directories.
