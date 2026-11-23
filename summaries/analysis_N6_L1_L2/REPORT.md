# N=6, L=1 and L=2: observables from saved optimized states

We reconstructed 240 selected states: 30 disorder realizations, two depths,
two circuits, and two optimizers. BFGS selects the lowest-energy state among
16 cold starts; SPSA uses the existing saved winner. No reoptimization or GPU
work was performed. Reconstructed energies match saved GPU results within
1.1e-14 and fidelities within 2.2e-15. Each comparison uses the saved instance's
own entropy-peak field and exact ground state.

## Useful observables

- Transverse magnetization: mx = sum_i <X_i>/6.
- Longitudinal magnetization: mz = sum_i <Z_i>/6.
- Pair correlations: C_ij = <Z_i Z_j>; report RMSE over i<j against the exact GS.
- Equal-time overlap second moment: <q^2> = sum_ij C_ij^2/36. The diagonal
  terms are included; the initial |+> state's value is 1/6. The separate
  `offdiag_Czz_squared` column removes this diagonal baseline.
- Born-overlap distribution: draw two independent Z-basis configurations
  z,zprime from |psi|^2 for the same instance and set q=sum_i z_i zprime_i/6.
  Its support has seven values from -1 to +1. This is not the equilibrium
  pure-state overlap distribution of replica theory. `Pq_TV` is half the L1
  distance to the same-instance exact GS overlap distribution.
- Half-system entanglement entropy: S=-Tr(rho_A ln rho_A), A=lowest three
  spin labels, natural logarithms.
- Energy variance and the finite-size overlap Binder statistic are included
  for exploration, not used to identify a thermodynamic phase.

Global spin-flip parity is preserved by both circuits and the exact GS.
All local <Z_i> are zero to within 1.6e-16. Consequently neither mz nor the
naive sum_i <Z_i>^2/6 distinguishes the optimized states here. Their vanishing
does not demonstrate absence of glassy correlations or spontaneous order.

## Main numerical findings (30 instances, mean +/- SEM)

| State | mx | <q^2> | ZZ correlation RMSE |
|---|---:|---:|---:|
| Exact GS | 0.4585 +/- 0.0168 | 0.5976 +/- 0.0250 | 0 |
| Nov3, L=1, BFGS | 0.6864 +/- 0.0074 | 0.2949 +/- 0.0057 | 0.4039 +/- 0.0132 |
| QAOA, L=1, BFGS | 0.7755 +/- 0.0082 | 0.2234 +/- 0.0030 | 0.5411 +/- 0.0166 |
| Nov3, L=2, BFGS | 0.5373 +/- 0.0188 | 0.4680 +/- 0.0283 | 0.2151 +/- 0.0211 |
| QAOA, L=2, BFGS | 0.6499 +/- 0.0137 | 0.3206 +/- 0.0140 | 0.3754 +/- 0.0150 |

Nov3 has smaller correlation RMSE than QAOA in 30/30 instances at L=1 and
29/30 at L=2. The paired differences (Nov3 minus QAOA) are
-0.1371 +/- 0.0082 and -0.1603 +/- 0.0210, respectively. These are exploratory
same-instance comparisons. The advantage remains in both the first-ten
refined-field cohort and the next-twenty coarse-field cohort.

Nov3's correlation RMSE falls about 47% from L=1 to L=2. Its mean Born-overlap
TV distance to the exact GS falls from 0.3651 to 0.1679, about 54%. In the
averaged P(q), L=2 Nov3 develops off-center peaks, while L=2 QAOA remains
center-peaked. Neither matches the exact GS's outer peaks fully.

Entropy alone is less discriminating: mean exact GS entropy is 0.7800 nats,
versus 0.7889 for L=1 Nov3 BFGS, despite appreciable correlation and fidelity
errors. The mean per-instance absolute entropy error is 0.0566 nats; closeness
of ensemble means should not be confused with exact instance-by-instance
agreement. Moving to L=2 improves Nov3 correlations strongly without reducing
its mean absolute entropy error (0.0575 nats).

This is an equal-depth comparison: Nov3 has 6 and 9 parameters at L=1 and 2,
while QAOA has 2 and 4. It is not a parameter-matched or runtime-matched claim.
All observations concern the selected finite-size fields, not a field sweep.

## Why this is not evidence establishing replica symmetry breaking

Six spins and one selected field per instance do not establish equilibrium
RSB or locate a thermodynamic transition. A symmetric double-peaked finite
P(q) can arise from a simple spin-flip-related pair; it does not establish a
hierarchy of thermodynamic pure states. Independent measurement replicas of
one optimized state and different BFGS optimizer starts must not be treated
as equilibrated pure-state replicas. To investigate RSB seriously requires
a suitable replica/pinning construction, field dependence, larger-size
comparisons, and explicit control of finite-size and ansatz errors.

Primary background: Kiss, Zarand and Lovas, Phys. Rev. B 109, 024431 (2024),
https://arxiv.org/abs/2306.07337 (equilibrium transverse-field SK, full RSB).
Marsh et al., Phys. Rev. X 14, 011026 (2024),
https://doi.org/10.1103/PhysRevX.14.011026 discusses overlaps and entanglement
in a different driven-dissipative setting; it is not direct validation of
our ground-state variational interpretation.

## Artifacts and reproduction

Run `.venv/bin/python summaries/analysis_N6_L1_L2/analyze.py` from the repo.
CPU-only postprocessing uses the pinned NumPy/SciPy/Numba environment.
Matplotlib is optional for figures (installed separately under /tmp here).

- summary.csv: means and SEM, including SPSA and both reference states.
- observables_per_instance.csv: all per-instance observables.
- paired_method_differences.csv: within-instance circuit differences.
- overlap_distributions_per_instance.csv: all seven Born-overlap probabilities.
- BFGS_start_landscape.csv: optimizer-start diagnostics, not physical replicas.
- reconstruction_checks.csv and checks.json: CPU/GPU reconstruction agreement.
- observable_errors.png/.pdf and overlap_distributions.png/.pdf: figures.

The first 10 N=6 instances retain historical refined fields; the next 20 use
the 61 initial fields only. No production files or validation pins changed.
