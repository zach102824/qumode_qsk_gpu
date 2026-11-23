# Experimental six-spin fidelity predictors

The benchmark uses supplied entropy-peak fields, noiseless Nov3, normalized interactions, and fixed predictors at evaluation time. Every fitted coefficient uses six-spin Hamiltonians and exact six-spin ground states or energies. Model variants were compared on larger sizes. Depths 3, 5 and 6 were tested.

The initial study compared the earlier two-stage energy fit with joint BFGS fits using energy per spin, mean infidelity, an equal-weight combination of these two losses, and mean infidelity with one mixer slope per layer. Analytic loss values were checked against the CPU oracle and directional gradients against central differences. See [initial study](n6_objective_summary.csv).

For spectral conditioning, set s = sqrt(sum(J**2)/N), r = B/s and e = -lambda_min(J)/s. For a stored exponent k and mean six-spin edge m, the predictor's effective field is r*(m/e)**k. Subtract the stored center to obtain delta. In each saved x vector the first 3+3L entries are the shared base schedule, followed by one cost slope and L mixer slopes. Multiply the base gamma by (1+cost_slope*delta)/s. Multiply the three mixer entries at each layer by (1+mixer_slope[layer]*delta). Keep the base alpha1 and alpha2. This corrects the angle formula and uses the Hamiltonian's supplied B during state evolution.

The N=18 mean-fidelity leaders among the tested variants were:

- L=3 uses [expanded-training coefficients](n6_spectral_coverage_fits.json) with the actual e. The 70 original six-spin matrices were supplemented by 70 Gaussian SK samples selected in equal numbers across five spectral-edge bins from 1.65 to 2.05.
- L=5 and L=6 use [original spectral coefficients](n6_spectral_fits.json) and clip e to the empirical six-spin training interval [1.06690839008589, 1.82031847512288] before computing the effective field.

The model family and depth-specific choices are exploratory. N=18 is a selection cohort. All 60 N=21 instances are reported in the [paired comparison](n6_spectral_coverage_summary.csv). Twelve N=21 indices 24 through 35 were reserved from earlier evaluation stages in this study and are separately reported there. This subset is part of the 60. The increased-sample fit changes both training count and spectral coverage.

## Matched mean-fidelity comparison

The [matched-fidelity benchmark](matched_fidelity_summary.csv) uses one spectral predictor family on both sides of each comparison. It adds a fidelity-trained L=4 fit using the same 70 six-spin instances as L=1,2,5,6. The L=3 fit uses the expanded six-spin set and its original spectral rule. Other depths clip the spectral input to the observed six-spin interval. The circuit and clipping conventions are identical within each pair.

The target-size reference starts from the transferred coefficients and adjusts the entire predictor with BFGS to minimize mean infidelity across 12 instances, indices 24 through 35. BFGS has a 35-iteration budget and uses exact overlap gradients. A separate set of matched instances measures fidelity for both methods. Both use the archived entropy-peak field. The six-spin transfer model saw the test coupling matrices at other training fields in the N=6 row.

From the repository root, run the following to reproduce the matched benchmark. The first command prepares the additional six-spin fit. The target scoring commands require the archived ground states.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python summaries/angle_transfer_L3/matched_fidelity_refits.py --prepare
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python summaries/angle_transfer_L3/matched_fidelity_refits.py 6 9 12
.venv/bin/python summaries/angle_transfer_L3/matched_fidelity_refits.py --gpu 15 18 21
.venv/bin/python summaries/angle_transfer_L3/summarize_matched_fidelity.py
```

## Independent constant-angle baseline

The [constant-angle benchmark](constant_fidelity_summary.csv) compares the frozen six-spin spectral predictor with a standalone BFGS fit of 3L+3 circuit angles. Each baseline uses target-size training instances 24 through 35 and one angle vector for every training and test Hamiltonian. It ranks 16 reproducible random initializations by mean training fidelity, runs BFGS for up to 35 iterations on each of the best two, and selects the solution with the highest training fidelity. The baseline uses the supplied entropy-peak Hamiltonian in the objective and receives no per-instance angle corrections.

Both sides use the same evaluation seeds as the matched-fidelity benchmark. The baseline uses the same fixed vector on all of them. The six-spin predictor uses the supplied field and coupling matrix to generate its angles. CPU handled N=6,9,12, GPU 0 handled N=15,18, and GPU 1 handled N=21.

## Full 30-instance refit comparison

The [full-budget comparison](full_budget_refit_summary.csv) reuses the same spectral fits and BFGS objective as the matched mean-fidelity benchmark. Each refit uses archived target indices 24 through 53 and a cap of 100 BFGS iterations. The reported checkpoint minimizes training loss along the optimizer trajectory. The previously computed L=3 and L=6 refits at N=18 and 21 were reused. All six depths are scored on every archived instance among indices 0 through 59 outside the refit set, with ten additional archived instances scored at N=6. The N=6 spectral fit saw those coupling matrices under the wider-field protocol.

The full depth sweep can be regenerated from the repository root with these commands. The fitting script reuses each completed size-and-depth fit when available.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python summaries/angle_transfer_L3/full_budget_refit.py 6 9 12
.venv/bin/python summaries/angle_transfer_L3/full_budget_refit.py --device 0 15 18
.venv/bin/python summaries/angle_transfer_L3/full_budget_refit.py --device 1 21
.venv/bin/python summaries/angle_transfer_L3/summarize_full_budget_refit.py
```
