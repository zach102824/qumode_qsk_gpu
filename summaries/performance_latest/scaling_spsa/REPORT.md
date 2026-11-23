# SPSA-only fidelity versus N

Input: the production snapshot copied to source_snapshot.json, not the experimental noisy readout or Nov12 ansatz variants. Original Nov3 and QAOA both use two cold starts and Q=1024L inclusive energy evaluations. N6/9 have 70 completed instances; others have 60. All completed pairs are retained, including one entropy-selection flag at N6 and one at N12. The first 10 N6/9 instances use historical refined entropy fields; remaining data use the 61-point grid.

## Figures

fidelity_vs_N_SPSA.png/.pdf: two panels requested, Nov3 and QAOA; six depths, ±1 SEM bands. normalized_decay_SPSA.png/.pdf: one panel per L, F(N)/F(6), paired-bootstrap 95% intervals. These normalizations distinguish a larger fidelity offset from slower relative decay.

## Descriptive decay comparison

Fit log(mean F) = a - kappa*N over the six available sizes. Positive kappa_QAOA-kappa_Nov3 means slower Nov3 decay. Confidence intervals use 4000 paired disorder bootstrap samples, independently resampled at each N, preserving Nov3/QAOA pairing. They quantify sampling uncertainty under this finite-range log-linear description, not model-selection uncertainty or asymptotic scaling.

|L|Nov3 retention N21/N6|QAOA retention N21/N6|kappa_QAOA - kappa_Nov3, 95% interval|
|---|---|---|---|
|1|81.2%|78.1%|+0.00283 [+0.00156, +0.00414]|
|2|75.6%|80.5%|-0.00390 [-0.00533, -0.00248]|
|3|81.5%|82.4%|-0.00035 [-0.00198, +0.00132]|
|4|82.3%|83.7%|-0.00040 [-0.00185, +0.00103]|
|5|84.4%|84.0%|-0.00059 [-0.00207, +0.00087]|
|6|85.2%|84.8%|+0.00042 [-0.00109, +0.00192]|

These six sizes do not establish an asymptotic advantage. Fields are chosen at each instance’s entropy peak, so the Hamiltonian field distribution changes with N. Instances and fields differ across N; no cross-N pairing is assumed. At equal L, Nov3 has 3+3L parameters and QAOA 2L. This is a matched energy-query-budget comparison, not matched parameter count or hardware duration. A high fidelity offset alone is not a slower scaling rate.

## Sensitivity checks

Excluding entropy-selection flags, and then additionally excluding the historical refined-grid instances at N6/9, gives:

|Subset|L|kappa_QAOA - kappa_Nov3, 95% interval|
|---|---|---|
|valid_only|1|+0.00292 [+0.00167, +0.00420]|
|valid_only|2|-0.00407 [-0.00554, -0.00269]|
|valid_only|3|-0.00051 [-0.00209, +0.00106]|
|valid_only|4|-0.00029 [-0.00175, +0.00113]|
|valid_only|5|-0.00048 [-0.00202, +0.00099]|
|valid_only|6|+0.00022 [-0.00129, +0.00160]|
|valid_and_uniform_grid|1|+0.00282 [+0.00149, +0.00421]|
|valid_and_uniform_grid|2|-0.00395 [-0.00545, -0.00255]|
|valid_and_uniform_grid|3|-0.00040 [-0.00207, +0.00119]|
|valid_and_uniform_grid|4|-0.00030 [-0.00176, +0.00121]|
|valid_and_uniform_grid|5|-0.00050 [-0.00194, +0.00103]|
|valid_and_uniform_grid|6|+0.00005 [-0.00143, +0.00147]|
