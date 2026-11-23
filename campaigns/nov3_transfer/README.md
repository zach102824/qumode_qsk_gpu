# Default Nov3 transfer into larger SK instances

The default uses wider-field training at N=6 and normalizes the coupling matrix and field by the RMS interaction strength sJ. The 70 training matrices cover B/sJ from 0.35 to 1.35. At inference use the supplied operating field and divide the predicted shared cost angle by the target sJ. The default has releases for depths one through three, with depth three selected by default. Each predicts 3L+3 angles. The computation uses the coupling matrix and field without a target-state simulation.

```bash
.venv/bin/python campaigns/nov3_transfer/predict.py instance.npz --depth 2
```

The [default coefficients](default_coefficients.json) are benchmarked with the [depth sweep](../../summaries/angle_transfer_L3/default_transfer_depth_sweep.py). The [per-seed results](../../summaries/angle_transfer_L3/default_transfer_depth_per_seed.csv) record the supplied field and zero-shot fidelity. The target-state simulations here score the already-fixed angles.

## Historical N=12-trained release

Use release `nov3-L3-N12-v1` for the campaign whose objective is ground-state fidelity. The primary comparisons are exact, noiseless circuit simulations. The release uses the symmetric Gaussian SK convention with coupling variance 1/N, the repository's Nov3 generator normalization and triplet grouping, and its positive transverse-field convention. Circuit depth is three throughout.

## Small-system training

The released coefficients are already fitted. To reproduce their training, use the N=12 cohort in [training_sizes.py](../../summaries/angle_transfer_L3/training_sizes.py). Use the first 60 completed 12-spin disorder instances at their archived fields. Score the archived winning schedules from every fifth training instance on the training ensemble. Initialize three BFGS fits from the three schedules with the lowest mean energy per spin. For each fit, first minimize the ensemble energy over 12 shared parameters, then hold the parameters fixed and fit two multiplicative slopes by minimizing the same energy. Choose the complete fit with the lowest training energy. The numerical inputs for inference are in [coefficients.json](coefficients.json).

For a fresh small-system validation, run `.venv/bin/python summaries/angle_transfer_L3/production_validation.py` from the repository root. The script refits three deterministic subsets each at 15 and 30 training instances and reuses the released 60-instance fit. It scores the schedules on 24 new N=12 coupling matrices at three prescribed normalized fields per matrix. These are fixed-field checks. The earlier transfer benchmarks used the archived operating fields.

| N=12 training instances | Mean fidelity at B/sJ = 0.60 | At 0.85 | At 1.10 | Equal-field mean |
|---|---:|---:|---:|---:|
| 15 | 76.31% | 91.72% | 96.25% | 88.09% |
| 30 | 76.10% | 91.47% | 95.96% | 87.84% |
| 60 | 76.30% | 92.03% | 97.13% | 88.48% |
| 60, frozen angles | 76.34% | 86.46% | 80.68% | 81.16% |

## Larger-system inference

Supply the target coupling matrix J and operating field B as problem inputs. For a new fixed-field study one can prescribe B/sJ ahead of time, for example 0.85, where sJ is the square root of the sum of all squared entries of J divided by N. Locating a new target's entropy-peak field would require a separate calculation. The archive examples reuse previously supplied fields.

From the repository root run the predictor with either a square NumPy matrix and explicit field or a NumPy archive containing J and b.

```bash
.venv/bin/python campaigns/nov3_transfer/predict.py couplings.npy --field 0.96
.venv/bin/python campaigns/nov3_transfer/predict.py instance.npz
```

The JSON result contains the release, size, field, normalized field, training-range flag and 12 angles in the repository's flat Nov3 order. Positions 0 through 2 are gamma0, alpha1 and alpha2. The following three triplets are the shell angles in layer order. The predictor needs O(N²) arithmetic and zero target circuit, energy, gradient, or ground-state evaluations. It extrapolates the same linear rule outside the observed normalized-field interval [0.0710, 1.0208].

The [batch of 210 angle sets](../../summaries/angle_transfer_L3/production_angles.jsonl) covers 60 each at N=15,18,21 and 30 at N=24. Regenerate it with `.venv/bin/python summaries/angle_transfer_L3/export_angles.py`. The N=12-only model's existing large-system fidelity evidence covers 60 instances at N=18 and 12 at N=21. Generating further angle sets gives no additional fidelity observations. Earlier large-size comparisons informed the choice of the N=12-only release. Keep the release fixed when using it on new instances.

## Production benchmark with 100 six-spin training instances

The approved driver runs as `.venv/bin/python -u campaigns/nov3_transfer/production.py`. Its default checkpoint directory is `runs/nov3_transfer_production`. Keep the code and manifest fixed when resuming an interrupted campaign. The driver locks the checkpoint directory while it is running. `status.json` records the active stage.

The first stage checks the Hamiltonian, parity, Schmidt cut, circuit, and fidelity gradient and replays a full archived N=24 scan on each GPU. The preflight uses 10 Batch A seeds per size and the assigned N=24 refit references. It verifies mean loss and gradient aggregation and records the timing of a full N=24 depth-six objective evaluation with the assigned training ensemble. Saved references and complete fits are reused when the driver restarts.

The `transfer.json` artifact is trained from new six-spin data and belongs to this benchmark. Fit the 100 assigned refit references at each size and complete Batch A before scoring Batch B. Both batches use the same frozen fits. Open `batch_A.csv`, `batch_B.csv`, and `pooled.csv` in the checkpoint directory for the summaries. Per-seed references and scores are numeric NPZ files. For parity-even states the stored representative has unit norm and expands by concatenating it with its reverse and dividing by the square root of two. The even-sector energy gap is the preparation gap. The odd-sector splitting is stored separately.
