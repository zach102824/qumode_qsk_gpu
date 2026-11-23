# Nov17 noise sweep and mitigation pilot

This run uses the saved six-spin, one-layer circuit (seed 831106000, field 0.183), short coherent H and 21.55 microseconds of preparation. It uses GPU 1, 24 Fock levels per cavity and a maximum step of 5 ns. Each nonzero-noise row averages 1,024 quantum trajectories. The zero-noise row uses the same compiled pulses with dissipation off. It retains coherent pulse synthesis error and is distinct from the exact spin circuit.

The scale multiplies the Markovian rates, so a scale of two corresponds to halving the specified lifetimes. The cavity, all-transmon, bus, and local-transmon cases each retain just the named nominal rates. The NPZ files store the full 576-by-576 reduced cavity density matrices, auxiliary populations and run metadata. The two-cavity states keep leakage. For nominal, 1.5 and twice nominal noise, the files also hold the four joint outcome distributions. Those branches run synchronously for 7.64 microseconds, with a GRAPE pulse on each Z-measured cavity and an idle on each X-measured cavity. The full simulated state, including the bus and local transmons, enters every branch. Final Fock detection is ideal in the base comparison. A separate stress case adds an illustrative independent 1% cyclic detector mislabeling on both sides.

The [numerical results](analysis.json) give trace distances, purities, leakage and ground-state overlaps. Trace distance is half the trace norm of the density matrix difference and ranges from zero to one. The output error models fit the nominal observed state starting from the noiseless compiled state. Depolarization mixes into the uniform logical state. The dephasing model damps Fock off-diagonals with a Gaussian function of photon-number separation. The fixed pure-loss model applies loss at the end for the duration of preparation, and the joint fit has independent effective loss and dephasing strengths. Fits minimize squared matrix error and are evaluated using trace distance. These residuals describe how well the proposed maps reproduce this one state and do not validate a channel on unseen inputs.

## Results

| Rates | Distance from noiseless pulses | Distance from ideal ansatz | Purity | Logical leakage | Ground-state fidelity |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0× | 0.000 | 0.158 | 0.935 | 2.1% | 71.8% |
| 0.25× | 0.153 | 0.248 | 0.673 | 4.8% | 60.7% |
| 0.5× | 0.287 | 0.353 | 0.477 | 7.4% | 50.8% |
| 1× nominal | 0.492 | 0.535 | 0.243 | 12.7% | 35.7% |
| 1.5× | 0.640 | 0.675 | 0.124 | 16.3% | 24.7% |
| 2× | 0.739 | 0.770 | 0.069 | 19.9% | 17.4% |
| Cavity only | 0.154 | 0.243 | 0.686 | 5.2% | 61.2% |
| All transmons only | 0.433 | 0.482 | 0.300 | 11.0% | 39.9% |
| Bus only | 0.167 | 0.259 | 0.654 | 7.8% | 59.9% |
| Local transmons only | 0.305 | 0.369 | 0.453 | 5.5% | 49.5% |

The nominal cavity ground-state fidelity is 35.70% ± 0.90 percentage points (one trajectory standard error). Only 66.4% of the nominal population has all three auxiliaries in ground states at the end of preparation. The separate noise-family cases are diagnostic and their effects need not add.

For nominal noise, residual trace distance after fitting global depolarization is 0.264 (mixing fraction 0.505), after fitting number dephasing it is 0.451, after fixed idle loss it is 0.462, and after fitted loss plus number dephasing it is 0.410. In the cavity-only run, idle loss still leaves a residual of 0.148, versus 0.154 without the map. Loss during the driven gates needs a different description from the same loss applied at the end.

The ideal ansatz gives total energy -2.6209 and spin-glass indicator 1.4818. The nominal state before readout gives -1.4029 and 1.1081.

| Readout and mitigation (8192 shots total) | Energy mean ± shot SE | Energy RMSE | Indicator mean ± shot SE | Indicator RMSE |
| --- | ---: | ---: | ---: | ---: |
| Raw two settings | -1.1595 ± 0.0269 | 1.4616 | 1.0583 ± 0.0030 | 0.4235 |
| Calibrated four settings | -1.4075 ± 0.0353 | 1.2139 | 1.1121 ± 0.0070 | 0.3697 |
| Calibrated + linear ZNE (1×, 1.5×) | -2.1109 ± 0.1863 | 0.5429 | 1.2756 ± 0.0609 | 0.2150 |
| Calibrated + linear ZNE (1×, 2×) | -2.0316 ± 0.1161 | 0.6006 | 1.2570 ± 0.0361 | 0.2277 |
| Calibrated + quadratic ZNE (1×, 1.5×, 2×) | -2.3489 ± 0.6678 | 0.7211 | 1.3398 ± 0.3203 | 0.3503 |

Linear extrapolation using 1× and 1.5× gave the smallest estimated equal-budget RMSE for both observables in this pilot. Quadratic extrapolation produced an energy closer to the ideal ansatz in expectation, with larger overall RMSE because it amplified shot noise. The ordering of close candidates still needs independent circuit points and trajectory ensembles. The synthetic 1% assignment test gave energies −1.3868 with a calibration that ignores the mislabeling and −1.4075 when the calibration includes it.

## How the estimators are compared

The reference VQE objective is the ideal ansatz energy. The noiseless compiled energy provides a second reference for isolating dissipation. For leaked labels, each affected observable scores zero on the cavity it needs, so leakage is included without renormalizing logical outcomes. The spin-glass statistic uses the project's convention of one plus the squared distinct-pair correlations divided by three.

The raw estimator uses native/native and rotated/rotated. The four-setting estimator uses the modeled local measurement effects for each branch, including loss during native idle. At each amplified scale it uses its own readout calibration. The calibration assumes logical cavity inputs with auxiliaries in ground states. The replay propagates the actual auxiliary states and leakage, testing sensitivity to that mismatch. No trajectories are discarded.

For each extrapolation fit, the total measurement budget is 8192, shared across scales in proportion to the magnitudes of their coefficients, then divided into settings using the same shot allocator. The analysis combines the sixteen linear observables before forming energy and the squared-correlations statistic. For the latter the variance subtraction used by the existing estimator can be applied to the combined covariance. Reported shot errors are conditional on the simulated probabilities. Finite trajectory sampling and uncertainty in physical parameters are additional sources of uncertainty. One cannot infer sampling improvements by comparing idealized extrapolation curves alone.

## Gaussian references and circuit error

A Gaussian reference can be a displaced vacuum held for a known duration. With pure loss its complex amplitude scales by the square root of the transmissivity. At the nominal cavity lifetime of 600 microseconds and 21.55 microseconds of idle, the transmissivity is 0.96472. A coherent amplitude of 1 would give 0.98220. The same transmissivity predicts a binomial Fock population transition for a stored number state. This is a way to identify the idle loss parameter, whose transfer to the full circuit is tested by the fixed idle-loss column. Coherent probes with a phase reference can also help identify cavity frequency and quadrature response. General claims about efficiently predicting photon counting after multimode squeezing require additional qualifications. Passive coherent-state probes with number detection are sufficient for this proposed baseline.

A physical rotation has Fock phases linear in photon number. The first four components of the actual joint SNAP phase table are 0.694604, 1.054678, 0.192911 and 0.658620 radians in (00,01,10,11) order. The mixed phase difference is 0.105636 radians. Separate Gaussian number rotations have zero mixed difference modulo 2π. Replacing the SNAP block with rotations also removes the shared bus excitation. The GRAPE pulse uses cavity displacements and a dispersively driven transmon. Its first preparation target is a finite, non-vacuum superposition of eight Fock states. A pure Gaussian unitary on vacuum cannot produce that target exactly. Gaussian replacements probe simpler oscillator behavior and change the error exposure of the target controls.

The analogue of Clifford data regression uses easy circuits as training references and applies a learned correction to observables of the original target circuit. The match between target and training noise is an empirical question. The idle Gaussian references should identify oscillator parameters first. To learn gate-specific errors, add pulse-matched references with the same SNAP/GRAPE blocks where possible, known vacuum or low-photon inputs, and the same timing and readout. Small encoded circuits already have inexpensive exact spin labels. Use them first to check how well a learned correction transfers across independently compiled parameter points. Replacing every gate by Gaussian gates would leave this transfer untested.

Useful sources are [Czarnik et al., Clifford data regression](https://arxiv.org/abs/2005.10189), [Giedke and Cirac, Gaussian operations](https://arxiv.org/abs/quant-ph/0204085), [Temme et al., error extrapolation](https://arxiv.org/abs/1612.02058), and [Taylor et al., probabilistic cancellation of bosonic loss](https://arxiv.org/abs/2403.05252). The loss inverse applies to a characterized loss channel. A global inverse for idle loss cannot account for loss interleaved with the non-Gaussian controls, or the transmon channels.

The [transmon protection pilot](transmon_mitigation.md) compares inter-block resets and ranks the retained cavity Hadamards by noisy gate fidelity.

The [qubit-inspired mitigation pilot](qubit_mitigation_pilot.md) tests noise-aware GRAPE refinement and an equal-shot forecast for symmetry verification plus extrapolation.

The [echo and additional mitigation study](echo/README.md) compares drift-robust gates, auxiliary heralding, virtual distillation, and shot allocation.

## Toward a hardware VQE run

1. Measure native and rotated readout responses, including assignment error, leakage outcomes, and sensitivity to the auxiliary state. Interleave these reference shots to track drift.
2. Measure cavity loss with passive Gaussian probes and determine transmon relaxation/dephasing and pulse biases with references that preserve SNAP and GRAPE exposure. Use independently compiled, classically verified low-depth circuits to check any learned correction.
3. Apply readout calibration first. Compare observable-level extrapolation or regression at equal shot cost, with training and calibration budgets accounted for separately. Select corrections on held-out parameter points using energy and correlation error, including variance. Use independent validation of mitigated estimates, which can fall below the physical ground energy due to bias or sampling.
4. To use extrapolation on hardware, demonstrate a repeatable amplification knob that leaves the coherent circuit intact and characterize the resulting rates. The numerical sweep directly scales Lindblad rates. Padding an idle, stretching a drive, or folding a gate may change the error mix and must be validated before using the numerical extrapolation weights as a hardware recipe.
5. Once parameter-dependent pulse compilation and transfer are validated, use the resulting uncertainty in the VQE optimizer and independently remeasure the final point with a fresh shot budget. The current pilot covers a single compiled parameter point.

## Reproduce

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -m nov17_circuit.scripts.noise_sweep
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -m nov17_circuit.scripts.noise_sweep --cases bus local --seed 171919
OPENBLAS_NUM_THREADS=1 .venv/bin/python -m nov17_circuit.scripts.analyze_noise_sweep
```
