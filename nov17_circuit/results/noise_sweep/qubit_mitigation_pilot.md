# Qubit-inspired mitigation for Nov17

This pilot uses the existing six-spin, one-layer example at \(B=0.183\). Its exact ansatz energy is \(-2.62087\). The main preparation error in the modeled device comes from the driven local transmons. Three complementary steps address that error at different points: better pulses reduce its occurrence, symmetry verification reduces its effect on the estimated observables, and readout calibration accounts for the detector and final pulse response.

## Optimize the local Hadamard first

Warm-start bounded GRAPE from the retained 7.64 µs coherent Hadamard. Screen 7.00, 6.37, and 5.73 µs candidates at nominal noise. Also add a penalty for average excited transmon population during the waveform and test 7.64 and 7.32 µs candidates. The penalty is a relaxation exposure proxy. The independent channel score includes the modeled relaxation, dephasing, and loss. The search uses finite restarts and iterations and gives a local comparison of these particular candidates.

The shorter candidates lost considerable coherent fidelity. The best excitation-penalized waveform retained 7.64 µs and reduced the average integrated transmon excitation for the eight input levels from approximately 3.37 to 3.29 µs. Its nominal local cavity average gate fidelity was 83.53%, compared with 83.42% for the old waveform. The selected candidate and retained pulse are both scored with the finer local timestep. This small gain needs a full circuit comparison before changing the production choice. [Waveform trials](grape_refinement.json)

The full GPU-1 replay used 1,024 independent trajectories per pulse. The prior pulse gives 35.70% ± 0.90 pp cavity ground-state fidelity. The refined pulse gives 35.89% ± 0.89 pp. The change is below the combined trajectory uncertainty, so the retained waveform remains the baseline. Neither result includes a postselected state. [GPU comparison](refined_h/comparison.json)

## Verify a symmetry of the intended circuit

The ideal ansatz is in the \(+1\) sector of global spin flip, \(P=X_0X_1X_2X_3X_4X_5\). The initial plus state has this symmetry. The logical ZZ cost commutes with \(P\), and the logical mixer is built from functions of the \(X_i\) and also commutes. In the native output frame, the check is the parity of the six encoded bits, not the parity of the sum of the cavity photon numbers.

For a logical observable \(O\) commuting with \(P\), symmetry verification gives
\[
\langle O\rangle_+=\frac{\langle O\rangle+\langle OP\rangle}
                              {\langle Q\rangle+\langle P\rangle}.
\]
\(Q\) projects onto the whole logical subspace. In this expression all Pauli products, including \(P\), are extended by zero outside that subspace. The formula follows by expanding the projector \((Q+P)/2\). A spin pair \(Z_iZ_j\) needs an extra \(OP\) measurement with \(Y\) on \(i,j\) and \(X\) on all four other spins, with a minus sign. The field corrections are five-spin X products. They can share the native X/X batch with the symmetry denominator. A projective flag measured without resolving the individual logical state is an alternative, provided its backaction is characterized. Simply selecting X/X outcomes cannot supply the missing projected ZZ statistics. [Symmetry verification](https://arxiv.org/abs/1807.10050)

At nominal noise, the logical even sector contains 67.8% of the state. The directly projected energy is −1.8833. Conditional ground-state fidelity is 52.7%, compared with 35.7% unconditionally. The simulation uses the stored GPU trajectory density matrices for this projection. The postprocessed estimator uses leakage flags, two ordinary Pauli settings, and 15 additional Pauli settings per noise scale.

## Compare methods at equal shot cost

The measurement forecast uses 4,000 simulated batches with 8,192 total shots each, ideal Pauli measurement, a leakage flag for either cavity, and setting allocation based on the simulated variances. Shot allocation between scales is proportional to the magnitude of the extrapolation weights. For an experiment, estimate those variances from a separate pilot and account for its shots. The forecast isolates sampling cost from physical readout bias. The joint X/Y setting responses and their pulse overhead have yet to be compiled and calibrated.

| Ideal Pauli-readout forecast | Mean energy | Shot SD | Energy RMSE |
| --- | ---: | ---: | ---: | ---: |
| Two settings | -1.374 | 0.022 | 1.247 |
| Two settings + ZNE (1×, 1.5×) | -2.101 | 0.112 | 0.532 |
| Two settings + ZNE (1×, 2×) | -1.979 | 0.065 | 0.645 |
| Symmetry verification | -1.883 | 0.063 | 0.740 |
| Symmetry + ZNE (1×, 1.5×) | -2.598 | 0.340 | 0.341 |
| Symmetry + ZNE (1×, 2×) | -2.518 | 0.207 | 0.231 |

Linear extrapolation supplies the residual correction after symmetry verification. Its weights for nominal and twice nominal rates are \(2,-1\). In the earlier four-setting physical readout replay, linear extrapolation performed best at \(1\times,1.5\times\) among tested choices. The optimal spacing can change when an estimator amplifies shot noise. Rate scaling in these simulations directly changes the Lindblad rates. A useful hardware implementation needs a measured noise-amplification knob that preserves control and a readout calibration at each required noise scale. [Zero-noise extrapolation and probabilistic cancellation](https://arxiv.org/abs/1612.02058)

For hardware, use the existing calibrated four-setting estimator and linear extrapolation as the near-term baseline. Give symmetry verification priority among new measurement experiments. Validate the extra X/Y settings or a joint parity flag on the cavity readout and evaluate the full correction at equal shots on independently compiled parameter points.

| Other qubit technique | Role in Nov17 |
| --- | --- |
| Echo or dynamical decoupling | Test against measured slow detuning drift. An echo also flips the dispersive interaction, so incorporate it into pulse compilation. The modeled Markovian relaxation and dephasing remain. |
| Randomized compiling | Test only if the encoded frame changes can be made cheaply and the dominant remaining error is coherent. Randomization reshapes coherent errors and leaves relaxation and leakage to be handled separately. [Wallman and Emerson](https://arxiv.org/abs/1512.01098) |
| Clifford data regression | Use classically labeled references that preserve the actual driven GRAPE and SNAP exposure, with Gaussian probes for cavity calibration. Check transfer on held-out parameter points. [Czarnik et al.](https://arxiv.org/abs/2005.10189) |
| Probabilistic error cancellation | Requires a calibrated map and a usable inverse with acceptable shot overhead. Fitting a depolarizing map or end-of-circuit loss alone left large residual state errors in this pilot. [Temme et al.](https://arxiv.org/abs/1612.02058) |

The analysis covers the saved one-layer instance. It uses nominal physical assumptions from the repository and does not establish the error budget of the experiment.

## Reproduce

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -m nov17_circuit.scripts.refine_local_h
OPENBLAS_NUM_THREADS=1 .venv/bin/python -m nov17_circuit.scripts.parity_mitigation
OPENBLAS_NUM_THREADS=1 .venv/bin/python -m nov17_circuit.scripts.symmetry_shots
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -m nov17_circuit.scripts.noise_sweep --cases 1 --seed 172420 --h-pulse nov17_circuit/results/noise_sweep/grape_candidate.json --output nov17_circuit/results/noise_sweep/refined_h
```
