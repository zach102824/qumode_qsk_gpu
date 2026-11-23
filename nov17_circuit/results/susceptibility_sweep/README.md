# Nov17 susceptibility versus transverse field

This is a pulse-level forecast for six encoded spins, one Nov17 layer and the fixed SK couplings from seed 831106000. The ideal and exact curves use the existing 60 fields from 0.05 to 3.00 in steps of 0.05. The physical model is replayed at 13 fields spanning the same range. Each field uses the independently energy-optimized L=1 Nov3 parameters from the [CPU sweep](../../../summaries/N6_field_sweep/REPORT.md). The replay uses those parameters in the equivalent Nov17 sequence.

[Figure (PDF)](susceptibility_831106000.pdf) · [Figure (PNG)](susceptibility_831106000.png) · [Field-by-field values (CSV)](susceptibility_831106000.csv)

At the lowest field, the exact susceptibility is 5.900, the ideal one-layer circuit gives 1.523, and mitigation brings the raw readout from 1.063 to 1.185. At field 0.50, the exact and ideal values are 1.418 and 1.332, while mitigation brings the raw value from 1.043 to 1.116. Across the 13 replayed fields, the mean absolute error relative to the ideal ansatz goes from 0.237 with raw readout to 0.205 with calibration alone and 0.172 with calibration and physical H folding. The largest low-field discrepancy is already present in the ideal one-layer circuit.

The observable is $\chi_{\mathrm{SG}}=N^{-1}\sum_{i,j}\langle Z_iZ_j\rangle^2=1+\frac13\sum_{i<j}\langle Z_iZ_j\rangle^2$ for $N=6$. First estimate each signed pair correlation, then square it. The diagonal terms contribute exactly one. The uncorrelated high-field limit is one under this normalization.

## How the comparison was made

- Exact uses dense diagonalization of the six-spin model. The ideal ansatz uses the lowest-energy checkpoint at each field. An independent check with 19 BFGS starts at seven fields, including the saved point and 18 random starts, changed the ideal susceptibility by at most 0.0071 at the checked fields. See the [optimization audit](optimization_audit.json).
- Each physical field gets its own 10 µs joint SNAP and local shell pulse fit. The vacuum-to-plus and 7.64 µs mixer-H waveforms are reused. The coherent values in the CSV keep pulse synthesis error with dissipators disabled.
- The noisy state before readout uses 256 GPU-1 quantum trajectories per field and per fold, with a 24-level cavity cutoff and a maximum 5 ns jump step. The replay includes the two local transmons, the shared bus and both cavities throughout. The nominal [noise model](../../config/noise_model.json) uses cavity T1 of 600 µs and transmon T1/T2 of 50/30 µs. Leaked levels give zero score for the affected spins.
- Raw reads the single Z/Z histogram. The calibrated estimators use the compact four-setting X/Z response and an ideal terminal Fock detector. The mitigation applies $(3 C_{ij}^{(1)}-C_{ij}^{(3)})/2$ to each calibrated correlation before squaring, using one or three physical mixer-H pulses. The CSV includes calibration alone. This forecast uses X/Z settings for the ZZ observable and does not use the optional mixed X/Y full symmetry check.
- Each readout estimator has 8,192 total shots per field. For the folded estimator those shots are shared across settings and folds. The allocation uses forecast covariance to prioritize settings. The plotted means use a shot-noise-debiased quadratic estimator, whose expectation is the squared norm of the mean correlation vector. Shading shows approximate one-sigma shot variation from the joint covariance, excluding trajectory Monte Carlo uncertainty, calibration drift and disorder variation.

## Reproduction

From the repository root, with PyTorch/CUDA and Matplotlib available:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -u -m nov17_circuit.scripts.susceptibility_sweep
.venv/bin/python -m nov17_circuit.scripts.plot_susceptibility_sweep
```
