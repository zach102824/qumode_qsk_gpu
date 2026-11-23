# Protect the cavity while using the transmons

The GPU noise sweep identifies the local transmons as the largest isolated noise source in the current model. They drive state preparation, the cavity Hadamard, and the local shell. The bus has a separate role in the two-cavity phase gate. A cavity can hold information while an auxiliary is idle or reset, but noise while the auxiliary is performing a gate can already have changed the stored cavity state.

## When an echo helps

A slowly varying transmon frequency error accumulates opposite phase before and after an ideal refocusing pulse. For a static detuning and equal halves, the two phases cancel. This is useful against slow drift measured in a Ramsey/echo experiment. The Nov17 baseline instead uses memoryless Lindblad channels. A refocusing pulse flips the sign of the dephasing operator, and the Lindblad dissipator satisfies $\mathcal D[-Z]=\mathcal D[Z]$. It also toggles a relaxation operator into an excitation operator in the toggling frame. Neither operation undoes a jump. A bare echo also flips the sign of the useful dispersive $nZ$ term. An echo inside a driven gate must therefore be built into its compilation and evaluated against the target action. See [Gough and Nurdin on Markovian decoupling](https://arxiv.org/abs/1710.11133).

A long cavity energy lifetime is useful, but a Fock state with several photons has a faster first-loss rate. If the cavity holds exactly seven photons, the chance of at least one loss in a 0.75 microsecond idle is $1-e^{-7(0.75)/600}$, or 0.87%. Waiting 115 microseconds for a transmon with $T_1=50$ microseconds to lose 90% of its initial excitation would give about 74% probability of a cavity photon loss from that same Fock input. Any reset needs to be fast and characterized for cavity backaction.

## Control and mitigation design

1. **Compile the local GRAPE pulses for their noisy channel.** Start with the cavity Hadamard. Preserve its action on arbitrary encoded inputs and keep the state-preparation pulse as a separate vacuum-to-plus optimization. Optimize the Lindblad gate fidelity with leakage included, and add a penalty for an excited or entangled transmon at the end. Screen shorter candidates and track integrated transmon excitation $\int P_e(t)\,dt$, with photon-number exposure as a secondary diagnostic. A first-order relaxation event count scales as this integral divided by $T_1$. Use simulated jump impact and noisy gate fidelity to rank candidates, since equal exposure can still give different cavity errors. Include measured quasi-static detuning and drive variation in the optimizer's training ensemble once available.
2. **Keep an auxiliary parked in the ground state when it is idle.** Reset at qualified block boundaries if it prevents a later error or improves readout calibration. The unconditional ideal reset channel used in this pilot prepares the auxiliary in ground while preserving the cavity marginal at the instant of reset. It can't restore cavity coherence already lost. Measure reset duration, imperfect reset probability, photon loss and cavity phase backaction before using it. If adding an auxiliary measurement, account for accepted-shot fraction and any selection bias at fixed total shots.
3. **Use separate protection for the bus SNAP.** In the present two-level model optimize the driven joint phase against sampled faults and reduce their effect on the conditional phases. A stronger hardware option is a three-level, path-independent phase gate. It needs the appropriate dispersive matching and control on the two bus–cavity links, a multilevel simulator, and validation using the actual joint phase table. An error-corrected SNAP based on this idea has been demonstrated for a cavity-encoded qubit. [Reinhold et al.](https://www.nature.com/articles/s41567-020-0931-8)
4. **Recalibrate both readout settings and mitigate the remaining observable bias.** Calibrate the state of the auxiliaries at the readout boundary for each candidate. Reuse the four-setting estimator and test any extrapolation at the same total shot budget using independently compiled VQE points. The previous extrapolation multiplied Lindblad rates directly. A hardware noise-amplification procedure must preserve the ideal waveform action and be checked against calibrated noise channels first.

The first hardware comparison should hold the spin target, allowed waveform amplitudes, and total measurement budget fixed. Compare the existing short H with noise-aware optimized H, with and without a measured reset. Evaluate pre-readout state fidelity in simulation and post-calibration energy and correlation RMSE across held-out compilations. Keep echoes for cases where drift measurements justify them. The current screen evaluates retained H candidates and ideal reset models.

## Pilot results

| Preparation schedule at nominal noise | Cavity ground-state fidelity | All transmons in ground at end |
| --- | ---: | ---: |
| Baseline | 35.70% ± 0.90 pp | 66.4% |
| Instant ideal resets | 35.02% ± 0.96 pp | 93.5% |
| Ideal resets with 0.25 µs of extra idle each | 35.50% ± 0.97 pp | 92.2% |

Each run uses 1,024 trajectories. Uncertainties are one standard error in percentage points (pp). The reset goes on the local transmons after preparation and the interior H, and on the bus after joint SNAP. The delay case inserts a total of 0.75 µs of noisy idle and then applies an ideal reset at each boundary. The actual reset waveform and its backaction are outside this model. Neither variant gives a resolved improvement in cavity fidelity. The higher ground-auxiliary fraction could improve readout calibration and warrants a separate readout comparison.

| Local H candidate | Noiseless average gate fidelity | Noisy cavity average gate fidelity |
| --- | ---: | ---: |
| 7.64 µs, restart 0 | 98.71% | 83.42% |
| 7.64 µs, restart 1 | 98.36% | 82.61% |
| 11.46 µs, restart 0 | 97.52% | 76.51% |
| 11.46 µs, restart 1 | 99.41% | 77.05% |

The local calculation uses one cavity and transmon, a bus in ground, and the nominal dissipators. The noisy score averages over logical inputs and traces out the local transmon. Leakage reduces fidelity. Halving the integration step changes the winning pulse's fidelity by 0.0019 percentage points. This confirms the existing short H as the starting point. A replacement pulse has yet to be optimized.

[Reset data](reset_pilot.json) · [Local H scores](local_h_noise_score.json)

## Reproduce

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -m nov17_circuit.scripts.reset_pilot
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -m nov17_circuit.scripts.local_h_noise_score
```
