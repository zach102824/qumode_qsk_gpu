# How fast fidelity decays: SPSA and BFGS

## Recommendation

Use a power law as a compact finite-range curve description for most settings, but report a model-independent average relative decay for cross-method comparison. Six N values do not determine a unique asymptotic law.

Three two-parameter models were compared:

- Linear: F(N)=A-b(N-6), with b in fidelity units per spin.
- Exponential: F(N)=A exp[-kappa(N-6)], with kappa per spin.
- Power: F(N)=A(N/6)^(-p), with dimensionless exponent p.

All minimize squared error of the mean fidelity in its original units, with each N equally weighted. A is fitted, not fixed to the measured N6 value. Leave-one-N-out predictions are scored in fidelity units. All models have two parameters, so curve complexity is comparable. Exponential fits here minimize error in F; earlier preliminary exponential slopes used log(F), so numbers differ slightly.

Lowest leave-one-size-out error: power 21/24, exponential 3/24, linear 0/24. This is a best-score count, not proof of the underlying law. Many pairwise bootstrap intervals for the predictive-error differences overlap zero. There is insufficient information to claim a nonzero plateau or fit more elaborate asymptotic laws.

## Comparable model-independent rate

kappa_eff = -log[F(21)/F(6)] / 15.

Average loss per added spin = 100 * [1-exp(-kappa_eff)] %.

This reproduces the observed endpoint ratio exactly: F(21)/F(6) = exp(-15*kappa_eff). It does not assume the intermediate curve is exponential, and it uses only the two endpoints. Smaller is slower relative decay. Units are relative fidelity percent per added spin, not percentage points of fidelity. An effective 1% relative loss takes fidelity 80% to about 79.2% for one spin under the constant-rate interpretation.

|L|SPSA Nov3|SPSA QAOA|BFGS Nov3|BFGS QAOA|
|---|---|---|---|---|
|1|1.381 +/- 0.186%|1.637 +/- 0.247%|1.430 +/- 0.189%|1.627 +/- 0.252%|
|2|1.850 +/- 0.170%|1.439 +/- 0.191%|2.027 +/- 0.169%|1.371 +/- 0.173%|
|3|1.352 +/- 0.156%|1.282 +/- 0.154%|1.027 +/- 0.152%|1.170 +/- 0.143%|
|4|1.290 +/- 0.128%|1.176 +/- 0.132%|0.788 +/- 0.137%|0.835 +/- 0.123%|
|5|1.127 +/- 0.122%|1.153 +/- 0.127%|0.766 +/- 0.131%|0.604 +/- 0.108%|
|6|1.063 +/- 0.141%|1.092 +/- 0.125%|0.728 +/- 0.130%|0.425 +/- 0.102%|

Uncertainties are one-standard-error disorder bootstrap estimates (4000 replicates). Nov3 and QAOA are resampled as paired observations within each N, and different N cohorts independently. Paired 95% intervals for rate differences are in interval_paired.csv. Individual error bars should not be treated as an unpaired significance test.

## Best curve parameters

P denotes power exponent p; E denotes exponential kappa. Both are positive for decay, but their units differ. P gives local logarithmic decline p/N; E gives constant kappa. Do not compare raw p and kappa numbers across forms. For common units at any N use -dlogF/dN.

|L|SPSA Nov3|SPSA QAOA|BFGS Nov3|BFGS QAOA|
|---|---|---|---|---|
|1|P: 0.157 +/- 0.018|P: 0.187 +/- 0.023|P: 0.164 +/- 0.018|P: 0.185 +/- 0.024|
|2|P: 0.217 +/- 0.016|P: 0.167 +/- 0.018|P: 0.241 +/- 0.017|P: 0.156 +/- 0.017|
|3|P: 0.153 +/- 0.015|P: 0.148 +/- 0.015|P: 0.123 +/- 0.014|P: 0.134 +/- 0.014|
|4|P: 0.141 +/- 0.012|P: 0.137 +/- 0.013|P: 0.095 +/- 0.013|P: 0.097 +/- 0.012|
|5|P: 0.142 +/- 0.012|E: 0.0110 +/- 0.0010|P: 0.093 +/- 0.013|P: 0.071 +/- 0.010|
|6|E: 0.0105 +/- 0.0011|E: 0.0108 +/- 0.0010|P: 0.089 +/- 0.012|P: 0.051 +/- 0.010|

SPSA QAOA L5 and both SPSA L6 curves have the lowest predictive error under an exponential fit. The selection is not decisive given disorder uncertainty and six sizes. All BFGS curves have the lowest predictive error under power fits. Full fitted amplitudes, rates, 95% intervals, R squared, training RMSE, held-out RMSE and predictive-error comparisons are saved in fits.csv.

## Interpretation

Nov3 has modestly slower relative decay at L1. At L2 QAOA decays more slowly with either optimizer. The SPSA L3-L6 rate differences are small compared with their paired uncertainty. At BFGS L5-L6 QAOA retains fidelity better as N increases. BFGS L3 shows a small Nov3 endpoint-retention advantage; its strength depends on whether endpoint retention or an all-size fit is used.

## Scope and limitations

This uses the same frozen production snapshot as the preceding plots: 70 instances at N6/9 and 60 at N12/15/18/21. All completed paired observations are retained, including two entropy-selection flags. N6/9 include 10 historical refined entropy scans each. Fields are selected independently at each instance entropy peak, so this is an entropy-peak benchmark, not a fixed-field scaling experiment.

Original Nov3 and QAOA are compared at equal L. SPSA uses two starts and inclusive Q=1024L; BFGS selects the lowest-energy result among 16 starts. Parameter counts differ (Nov3 3+3L, QAOA 2L). No readout noise or experimental gate compilation enters these fidelities.

The fitted rates describe N=6..21. Neither power-law asymptotics, an exponential asymptote, a nonzero limiting fidelity nor extrapolations to much larger N are established. Statistical intervals reflect disorder-sampling uncertainty conditional on each fit and do not include model misspecification.

## Reproduce

Run analyze.py, interval_rates.py, then report.py and plot.py. test_fits.py checks analytic/vectorized fits against known curves and the scalar nonlinear optimizer. Source metadata are in source_snapshot.json.
