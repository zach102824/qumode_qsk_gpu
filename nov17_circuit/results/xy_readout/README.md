# Mixed X/Y readout benchmark

For the saved six-spin, one-layer Nov17 circuit (seed 831106000), all six local mixed-basis pulses compiled in about four minutes of single-threaded CPU optimization. The best tested end-to-end estimate using physical H folds had energy RMSE **0.445** at 8,192 preparations. The simulated mean was **−2.214**, with shot standard deviation **0.180**, against the ideal ansatz energy **−2.621**.

## What the pulses measure

Full spin-flip verification uses $P=X_0X_1X_2X_3X_4X_5$. A $Z_iZ_j$ term in the energy numerator acquires an extra contribution from $Z_iZ_jP=-Y_iY_j\prod_{k\ne i,j} X_k$. This creates 15 extra paired settings. Six pairs have both Y measurements in one cavity and nine are split across the two cavities. The same six local waveform shapes can be reused in the model because the two local dispersive shifts and controls are identical. Each cavity needs its own hardware validation.

The bit mask selects the encoded bits measured in original-spin Y. The displayed order is local bits 0, 1, 2. The number detector already measures original-spin X on the other bits in the final Nov17 frame. A single GRAPE pulse per active cavity rotates the selected bits. Both cavities fit within the same **7.64 µs** readout window.

| Local basis | Mask | Correct label, coherent | Correct label, nominal noise | Correct label, doubled rates | Parity gain, nominal |
| --- | ---: | ---: | ---: | ---: | ---: |
| YXX | 1 | 99.96% | 91.74% | 84.57% | 0.878 |
| XYX | 2 | 99.77% | 87.51% | 77.30% | 0.843 |
| XXY | 4 | 97.93% | 83.08% | 70.88% | 0.800 |
| YYX | 3 | 99.16% | 85.83% | 74.78% | 0.829 |
| YXY | 5 | 98.16% | 84.04% | 72.35% | 0.815 |
| XYY | 6 | 97.93% | 83.17% | 71.00% | 0.806 |

Correct label averages the probability of reporting the intended Fock label across the eight target basis states, with ground-state ancillas. Parity gain is the coefficient along the intended three-bit sign product in the noisy measured operator. For two ground-ancilla cavities with gains 0.843 and 0.800, the product contributes about $0.843\times0.800=0.67$ of the ideal signal before accounting for offsets, off-axis response, and the state of the bus.

The optimizer used 96 control bins, 16 Fock levels, bounds of 0.25 MHz per cavity quadrature and 1 MHz per transmon quadrature, and two starts with up to 400 L-BFGS-B iterations per target. Each start took 20–22 s on one CPU thread. Validation used 24 Fock levels. The existing Z readout at the same duration gave 99.07% coherent label accuracy and 84.56% with both local noise channels.

At 5.73 µs, the best nominal label accuracy rose from 91.74% to 93.72% for YXX and from 85.83% to 89.34% for YYX. At 9.55 µs it fell to 88.13% and 80.24%. A parity-only objective at 5.73 µs improved YYX parity gain from 0.867 to 0.888, and gave 0.890 for YXX versus 0.906 for the label objective. One parity-only start and one long label start landed in poor local optima. The shorter and parity-only tests cover two of the six masks. The energy forecast uses the full 7.64 µs bank.

## Energy and resource estimate

| Scheme | Mean energy | Shot SD | RMSE |
| --- | ---: | ---: | ---: |
| Earlier ideal-readout symmetry and simulated 1×/2× rates | −2.524 | 0.205 | 0.227 |
| Noisy readout, simulated 1×/2× rates, contrast correction | −2.562 | 0.310 | 0.315 |
| Noisy readout, physical H×1/H×3, raw symmetry | −1.830 | 0.133 | 0.802 |
| Noisy readout, physical H×1/H×3, regularized operator fit | −2.158 | 0.219 | 0.512 |
| Noisy readout, physical H×1/H×3, contrast correction | −2.214 | 0.180 | **0.445** |
| Same contrast correction at the one-H pulse-time cap | −2.207 | 0.191 | **0.456** |
| X/Z only, physical H×1/H×3 and partial verification | — | — | 0.785 |
| X/Z only, best tested physical H×1/H×3/H×5 saturating fit | −2.127 | — | 0.582 |

The practical comparison uses physical H×1/H×3 circuits with nominal dissipators throughout. The simulated 1×/2× rows instead change the Lindblad rates for the entire circuit and readout. They indicate sensitivity to a global change in noise. The contrast correction rescales each term by its modeled signed response and corrects a small offset. The native-X score corrects idle loss in the field and symmetry denominator. A near-unregularized inversion amplified noise and model mismatch, reaching RMSE 3.04 with physical folds. The estimates use 6,000 multinomial batches and allocations optimized from simulator variances at the saved parameters. Single-copy data are split across the settings and folds. See the earlier [ideal-readout pilot](../noise_sweep/echo/README.md) and [X/Z study](../xz_mitigation/README.md).

There are 17 setting pairs per fold and 34 configurations for H×1/H×3. The modeled sequence takes 29.19 µs at H×1 and 44.47 µs at H×3, including the readout pulse window. The contrast estimator spends 5,645 and 2,547 preparations on those folds, totaling 0.278 s of modeled pulse time, about 16% above the one-H baseline. The equal-time forecast uses 7,164 preparations. The best tested X/Z-only fit gives RMSE 0.585 at the same cap. Fixed reset and digitizer time and independent calibration shots are additional. A pulse can be checked with prepared parity eigenstates before testing a larger response model. Full logical POVM characterization would require 64 informationally complete inputs per waveform per cavity before repetitions, and would need to accommodate leakage and residual auxiliary excitation.

## Model and numerical checks

- Both cavities have $T_1=600\,\mu\mathrm{s}$. All three transmons have assumed $T_1=50\,\mu\mathrm{s}$ and $T_2=30\,\mu\mathrm{s}$. The shared bus shifts are 1.0 and 1.3 MHz. For YYX, cavity loss alone drops the correct-label probability from 99.16% to 95.65%, transmon relaxation and dephasing alone drop it to 88.89%, and both together drop it to 85.83%. See the [noise configuration](../../config/noise_model.json) and [local channel comparison](local_noise_channels.json).
- Each preparation ensemble used 1,024 GPU-1 trajectories at a 24-Fock cutoff and a 5 ns jump step. The readout model applies noisy local detector effects to the joint cavity and transmon state, including leakage, the two bus sectors, and bus relaxation during the readout window. The nominal one-H ensemble had 11.3% bus excitation before readout. The fold-three ensemble had 9.2%.
- Increasing the integration from 8 to 16 bus jump-time nodes moved any nominal outcome distribution by at most 0.00062 in total variation. Native X/X and rotated Z/Z distributions agreed with independently sampled readout trajectories to about 0.011 total variation. The ideal score identity and the new GRAPE gradients were checked numerically.
- Main estimates assume ideal terminal Fock assignment. Injecting a 1% synthetic cyclic assignment error per cavity raises the physical-fold contrast RMSE from 0.445 to 0.467. The model uses two-level transmons and ideal commanded waveforms. Hardware bandwidth, transmon higher levels, calibration drift and reset overhead require device data. The benchmarks cover one saved L=1 state. Generalization across optimization iterates, couplings, and L=2 remains untested.

The full numerical results are in [contrast_forecast.json](contrast_forecast.json), [the physical-fold operator-fit forecast](forecast_q8_prepared_1_prepared_fold3.json), [the rate-scaling forecast](forecast_q8_prepared_1_prepared_2.json), and [the time and detector sensitivity runs](budget_sensitivity.json). Each mask JSON retains both optimized waveforms and their local validation metrics.

From the repository root, the benchmark can be reproduced with these commands. The preparation commands use GPU 1.

```bash
OPENBLAS_NUM_THREADS=1 .venv/bin/python -m nov17_circuit.scripts.xy_readout_compile
OPENBLAS_NUM_THREADS=1 .venv/bin/python -m nov17_circuit.scripts.xy_readout_compile --masks 1 3 --times 36 60 --iterations 300
OPENBLAS_NUM_THREADS=1 .venv/bin/python -m nov17_circuit.scripts.xy_readout_compile --masks 1 3 --times 36 48 --iterations 350 --parity-only
.venv/bin/python -m nov17_circuit.scripts.xy_readout_inputs
.venv/bin/python -m nov17_circuit.scripts.xy_readout_inputs --fold3
OPENBLAS_NUM_THREADS=1 .venv/bin/python -m nov17_circuit.scripts.xy_readout_forecast --nodes 8
OPENBLAS_NUM_THREADS=1 .venv/bin/python -m nov17_circuit.scripts.xy_readout_forecast --nodes 8 --snapshot prepared_1 prepared_fold3
OPENBLAS_NUM_THREADS=1 .venv/bin/python -m nov17_circuit.scripts.xy_contrast
OPENBLAS_NUM_THREADS=1 .venv/bin/python -m nov17_circuit.scripts.xy_budget_sensitivity
```
