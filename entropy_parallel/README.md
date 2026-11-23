# Parallel exact entropy scan

Supports N=6,9,12,15,18,21,24, identical 61 fields and natural-log von Neumann entropy. Two worker processes scan contiguous chunks with warm starts within each chunk. Each process uses up to eight OpenBLAS threads and real-valued Schmidt SVD. The existing even/odd eigensolves and tolerances are preserved. No production-pinned source was edited.

Run from repository root:

```
.venv/bin/python entropy_parallel/scan.py --N 24 --seed 831124000 --workers 2 --threads 8 --reference PATH_TO_OLD_SCAN_JSON --output NEW_OUTPUT_DIRECTORY
```

Outputs: per-worker progress, per-chunk peak state NPZ, final scan.json with full curve and reference comparison. The output directory must be new. The globally selected state is the chunk peak whose entropy matches scan.json peak. This is a standalone validation backend, not yet integrated into GPU production receipts or the CPU cohort launcher. Partial validation scans do not yet resume.

N6 reference validation passed (B*=0.41; entropy error <5e-16). Full N24 validation is running in runs/entropy_parallel_validate_N24 against completed seed831124000 (old B*=0.86). Runtime improvement is unmeasured until it finishes. Old CPU campaign was stopped at user request; completed references retained. GPU comparison rounds continue unchanged.
