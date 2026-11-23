# SPSA-only susceptibility field sweep

N=6, 30 fixed disorder instances, B=0.05, 0.10, ..., 3.00, Nov3 and QAOA at
L=1 and L=2. All variational data in this folder were regenerated using the
existing CPU reference SPSA implementation. Earlier optimizer outputs were
deleted rather than retained as an archive.

## Optimization

- SPSA only, two deterministic cold starts per setting (widths 0.16 and 0.6).
- Inclusive total energy-query budget Q=1024*L across both starts: 1024 at
  L=1 and 2048 at L=2, including calibration, monitoring and readouts.
- No warm starts, gradient optimizer, or fidelity-based selection.
- Existing gain calibration, schedules, query ledger and RNG rules unchanged.
- 7,200 variational cells and 11,059,200 charged energy queries were verified.
- Each checkpoint records selected parameters, query counts and roles,
  initial points, direction hashes, readout trace and a full-ledger SHA-256.
- Exact diagonalization is the reference, not a variational optimizer.

## Observable

Paper: https://arxiv.org/pdf/2204.02923, Fig. 2 left.

    chi_sg = (1/N) sum_ij <Zi Zj>^2

The diagonal i=j terms are included, contributing exactly 1. The high-field
limit is chi_sg=1, or chi_sg/N=1/6 for N=6. Expectations are squared within
each disorder instance before averaging. Shaded bands and CSV errors are
sample SEM across 30 instances, not across starts or field points. Fields
within the same instance are correlated. All instances were independently
reoptimized at common fields, so old entropy-peak grid differences do not
enter this experiment.

## Field-averaged absolute susceptibility error versus exact diagonalization

| Circuit | L | Mean absolute error +/- SEM |
|---|---:|---:|
| nov3 | 1 | 0.4775 +/- 0.0328 |
| qaoa | 1 | 0.5761 +/- 0.0395 |
| nov3 | 2 | 0.3388 +/- 0.0204 |
| qaoa | 2 | 0.4476 +/- 0.0258 |

L=2 Nov3 gives the lowest average observable error of these settings, but
substantially underestimates low-field correlations. At N=6 the exact result
is a smooth finite-size crossover; this is not evidence of a thermodynamic
phase transition or an estimate of its critical field. Equal-depth Nov3 and
QAOA have different parameter counts.

## Files

- susceptibility_L2.png/.pdf: SPSA-only L=2 comparison with ED.
- susceptibility_vs_field.png/.pdf: both L=1 and L=2.
- susceptibility_errors.png/.pdf: absolute errors against ED.
- susceptibility_summary.csv: means and SEM, with explicit optimizer column.
- susceptibility_per_instance.csv: all 9,000 exact and variational rows.
- field_error_summary.csv and field_errors_per_instance.csv: errors over fields.
- config.json, checks.json and spsa_budget_audit.json: settings and checks.
- checkpoints/: only the regenerated SPSA results and corresponding ED data.

Reproduce from the repository root:

    .venv/bin/python summaries/N6_field_sweep/run_variational_sweep.py --workers 8 --instances 30
    .venv/bin/python summaries/N6_field_sweep/summarize.py

Numerical work uses the existing CPU NumPy/SciPy/Numba environment. Optional
plotting libraries live separately under /tmp/qsk_observables_plot_deps.
The main production datasets and N=24 CPU scan were not modified.
