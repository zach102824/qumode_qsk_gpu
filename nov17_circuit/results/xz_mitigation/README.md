# Nov17 X/Z-only mitigation comparison

Use one two-cavity state per shot and only the existing native X and basis-change Z readout on each cavity. This study supersedes the earlier Y-setting and two-copy forecasts for the current resource limit. Earlier studies remain available as reference data. The target is the saved six-spin, one-layer circuit with seed 831106000, \(B=0.183\), and ideal ansatz energy −2.62087.

## Ten rounds

Each row states the comparison, what the result showed, and what that motivated next. Energy RMSE includes the simulated measurement-shot variation and bias relative to the ideal ansatz. Full-circuit forecasts use GPU-1 outcome probabilities and repeat independent synthetic 8192-shot batches. The reused four-setting readout response is considered available. The fresh Gaussian calibration shots in round 10 count against the same budget. A new hardware characterization of the existing readout bank would have its own cost.

| Round | Test | Observation and decision |
| --- | --- | --- |
| 1 | Raw X/X and Z/Z with physical readout | Energy −1.160, RMSE 1.461. The raw detector scores are a poor baseline at nominal noise. |
| 2 | Existing four-setting calibrated X/Z readout | Energy −1.408, RMSE 1.214. This recovers the actual prepared state's energy (−1.403), leaving a large preparation error. |
| 3 | Native X parity for the field terms | Energy −1.545, RMSE 1.077. Preserve the calibrated ZZ estimates. This checks the field contribution and creates a hybrid estimator, not a uniformly projected energy. |
| 4 | Physically repeat the mixer H three times and extrapolate with the one-H circuit | Calibration alone gives RMSE 0.908. Adding X-field verification gives 0.785. This motivated a wider fold comparison. |
| 5 | Phase-preserving ideal target with the actual pulse applied five times | The 1/5 linear estimate with X-field verification gives RMSE 0.862. Both long folds also change the coherent output, so the fold factor is an empirical control variable. |
| 6 | Quadratic 1/3/5 extrapolation | X-field verification improves RMSE from 0.782 to 0.682. Correcting native idle loss in the parity estimator increased RMSE to 0.690, so keep the simpler native flag. |
| 7 | Fit saturating energy response and enforce equal baseline pulse time | The three-point saturating fit gives energy −2.127 and RMSE 0.582 at 8192 shots. With the baseline pulse-time cap it gives −2.139 and RMSE 0.585 on 6,735 shots. This is an empirical fit and still needs held-out circuits. |
| 8 | Use passive Gaussian probes to characterize cavity loss | The 10 µs mode-loss model gives transmissivity 0.98347. A passive-loss calibration moves the approximate SNAP-only target energy from −2.005 to −2.143, short of −2.621. Keep actual bus dynamics in the reference. |
| 9 | Send coherent probes through the driven SNAP, and screen shorter SNAP candidates | In the stage-only model, trained pulse-matched calibration lowers held-out coherent-probe RMSE from 0.153 to 0.081 and moves the target energy to −2.532. This calculation uses an ideal subsequent H and shell. Both the 7.5 µs and 8.5 µs candidates perform worse than the retained 10 µs SNAP. |
| 10 | Test transfer with the physical SNAP, 1/3 H, shell and four X/Z readout branches | Use 16 Gaussian probe inputs with 2,048 calibration shots and reserve 6,144 for the target. Additive regression gives target RMSE 0.804 versus 0.787 with the same shot reserve and no correction. Affine regression gives 1.458 and also degrades performance on eight withheld Gaussian inputs. The target ideal energy is outside the training range. Keep Gaussian calibration as a diagnostic for SNAP and cavity loss. |

## What hardware is exercised

The folded GPU runs repeat the **coherent mixer Hadamard** jointly on the two cavities with no resets inserted. SNAP, the state-preparation GRAPE, the shell, and the measurement GRAPE appear once where called for. H durations are 7.64 µs each. Total preparation times are 21.55, 36.83, and 52.11 µs for 1, 3, and 5 H pulses. Noiseless compiled fold outputs differ from the one-H output by trace distances of 0.160 and 0.236, respectively. The ideal encoded H is self-inverse. Repetition of the imperfect physical waveform leaves coherent error and changes leakage. Additional H time exposes both transmons, both cavities, and any residual bus excitation to noise. Extrapolation cannot uniquely remove GRAPE noise while leaving SNAP error as a separate identifiable scalar. [Unitary folding](https://arxiv.org/abs/2005.10921)

The nominal four branch replays couple the existing local X and Z settings. The native branch idles for the same readout window as the rotated branches. The X-field ratio checks even encoded bit parity and logical occupations on that native readout. Cavity loss during the idle can affect this flag. The symmetry verification formula for \(Z_iZ_j\) also needs \(Z_iZ_jP=-Y_iY_j\prod_{k\ne i,j}X_k\), where \(P=\prod_i X_i\). Those products are inaccessible to ideal X/Z-only local measurements. Full symmetry verification of ZZ would require a nondestructive parity flag before Z readout or additional suitable measurements. This benchmark adds neither. [Symmetry verification](https://arxiv.org/abs/1807.10050)

For energy at 8192 shots, the three-fold forecast allocates 4,390/2,925/877 at H repetitions 1/3/5. These runs use 29.9% more preparation-plus-readout pulse time than the one-H baseline. The capped test allocates 4,388/1,919/428, stays at the original modeled pulse-on time, and uses 6,735 shots. Both budgets exclude fixed preparation/digitizer overhead not specified by the model. The saturating fit works on total energy. Use the quadratic correlator estimates if the spin-glass indicator is also required, and validate it separately. The saturating fit clips the fitted decay factor to [0.25, 0.95] to control finite-shot curvature instability. It is an exploratory estimator for this one compiled circuit, and does not provide a formal zero-noise limit.

## Gaussian calibration scope

In the stage test, each coherent reference is represented at a finite Fock cutoff. A number-resolved Lindblad simulation integrates the active SNAP bus, places the modeled pure cavity loss after the SNAP block, and evaluates the energy after an ideal H and shell. The regression sees classically labeled probe outputs and no target label during training. Its control scope differs from the full circuit. The full-circuit probe replay starts from modeled coherent product inputs instead of the non-Gaussian preparation waveform. The subsequent active SNAP, H folds, shell, and readout pulses are all simulated physically on GPU 1, retaining auxiliary dynamics and tails. For labels the ideal gates on the retained logical space are extended by identity on the unused local levels. The ideal probe energy labels spanned −1.778 to 0.807, while the target ideal energy was −2.621. Classical labels and fitted corrections from these probes need not transfer to that target or across GRAPE errors. [Learning from known reference circuits](https://arxiv.org/abs/2005.10189)

## Entry points and reproducibility

- [Fold analysis, uncertainties and shot allocations](fold_analysis.json)
- [Gaussian SNAP diagnostic and shorter-pulse results](gaussian_snap.json)
- [End-to-end Gaussian transfer and calibration budget](gaussian_transfer.json)

Run from the repository root with the existing project environment. The noise tools default to GPU 1.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -m nov17_circuit.scripts.noise_sweep --h-repetitions 3 --cases 0 1 --samples 512 --output nov17_circuit/results/xz_mitigation/fold3
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -m nov17_circuit.scripts.noise_sweep --h-repetitions 5 --cases 0 1 --samples 512 --output nov17_circuit/results/xz_mitigation/fold5
OPENBLAS_NUM_THREADS=1 .venv/bin/python -m nov17_circuit.scripts.xz_fold_analysis
OPENBLAS_NUM_THREADS=1 .venv/bin/python -m nov17_circuit.scripts.snap_gaussian_pilot
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -m nov17_circuit.scripts.gaussian_fold_probes --fold 1
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -m nov17_circuit.scripts.gaussian_fold_probes --fold 3
OPENBLAS_NUM_THREADS=1 .venv/bin/python -m nov17_circuit.scripts.xz_gaussian_transfer
```
