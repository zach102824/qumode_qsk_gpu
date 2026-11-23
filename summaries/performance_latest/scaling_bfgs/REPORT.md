# BFGS-only fidelity versus N

Input: the production snapshot copied to source_snapshot.json, not the experimental noisy readout or Nov12 ansatz variants. Original Nov3 and QAOA each use 16 cold starts; the lowest-energy result is selected and fidelity is evaluated afterward. N6/9 have 70 completed instances; others have 60. All completed pairs are retained, including one entropy-selection flag at N6 and one at N12. The first 10 N6/9 instances use historical refined entropy fields; remaining data use the 61-point grid.

## Figures

fidelity_vs_N_BFGS.png/.pdf: two panels requested, Nov3 and QAOA; six depths, ±1 SEM bands. normalized_decay_BFGS.png/.pdf: one panel per L, F(N)/F(6), paired-bootstrap 95% intervals. These normalizations distinguish a larger fidelity offset from slower relative decay.

## Descriptive decay comparison

Fit log(mean F) = a - kappa*N over the six available sizes. Positive kappa_QAOA-kappa_Nov3 means slower Nov3 decay. Confidence intervals use 4000 paired disorder bootstrap samples, independently resampled at each N, preserving Nov3/QAOA pairing. They quantify sampling uncertainty under this finite-range log-linear description, not model-selection uncertainty or asymptotic scaling.

|L|Nov3 retention N21/N6|QAOA retention N21/N6|kappa_QAOA - kappa_Nov3, 95% interval|
|---|---|---|---|
|1|80.6%|78.2%|+0.00225 [+0.00101, +0.00358]|
|2|73.6%|81.3%|-0.00674 [-0.00782, -0.00566]|
|3|85.7%|83.8%|+0.00090 [-0.00020, +0.00200]|
|4|88.8%|88.2%|+0.00004 [-0.00073, +0.00076]|
|5|89.1%|91.3%|-0.00184 [-0.00243, -0.00120]|
|6|89.6%|93.8%|-0.00309 [-0.00362, -0.00249]|

These six sizes do not establish an asymptotic advantage. Fields are chosen at each instance’s entropy peak, so the Hamiltonian field distribution changes with N. Instances and fields differ across N; no cross-N pairing is assumed. At equal L, Nov3 has 3+3L parameters and QAOA 2L. Both use 16 starts, but this is not a matched energy-query, gradient-cost, parameter-count or hardware-duration comparison. A high fidelity offset alone is not a slower scaling rate.

## Sensitivity checks

Excluding entropy-selection flags, and then additionally excluding the historical refined-grid instances at N6/9, gives:

|Subset|L|kappa_QAOA - kappa_Nov3, 95% interval|
|---|---|---|
|valid_only|1|+0.00235 [+0.00111, +0.00363]|
|valid_only|2|-0.00693 [-0.00796, -0.00594]|
|valid_only|3|+0.00072 [-0.00030, +0.00167]|
|valid_only|4|-0.00014 [-0.00084, +0.00043]|
|valid_only|5|-0.00202 [-0.00250, -0.00158]|
|valid_only|6|-0.00328 [-0.00374, -0.00286]|
|valid_and_uniform_grid|1|+0.00223 [+0.00092, +0.00360]|
|valid_and_uniform_grid|2|-0.00707 [-0.00815, -0.00598]|
|valid_and_uniform_grid|3|+0.00054 [-0.00052, +0.00159]|
|valid_and_uniform_grid|4|-0.00031 [-0.00100, +0.00036]|
|valid_and_uniform_grid|5|-0.00211 [-0.00265, -0.00163]|
|valid_and_uniform_grid|6|-0.00330 [-0.00377, -0.00283]|
