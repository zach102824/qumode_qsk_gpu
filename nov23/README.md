# Nov23 logical circuit and benchmarks

The [root workflow](../README.md) specifies the current six-spin hardware target. Nov23 supplies the ideal ansatz and the trained logical angles. The [working hardware spec](../nov17_circuit/config/xu2020_hardware.json) uses Xu's dispersive shifts and Kerr terms with the project's simulation lifetimes.

| Purpose | Entry point or output |
| --- | --- |
| Export six-spin logical Fock phase targets | [export_hardware_targets.py](export_hardware_targets.py) |
| Main transfer benchmark | [Means by size and depth](comparison_shared_qaoa/summary.csv), [paired 95% intervals](comparison_shared_qaoa/paired_differences.csv), [per-instance scores](comparison_shared_qaoa/scores.csv), [cohort manifest](comparison_shared_qaoa/manifest.json) |
| Training and frozen fits | [Procedure](TRANSFER_BENCHMARK.txt), [original NOV23 and QAOA fits](comparison/winners.json), [shared-angle QAOA fits](comparison_shared_qaoa/winners.json) |
| Reference scans and earlier N=27 pilot | [scan_n27.py](scan_n27.py), [score_n27.py](score_n27.py), [100-instance pilot summary](comparison_n27/combined_summary.csv) |
| Per-instance fidelity optimization | [target_optimization/compare_targets.py](target_optimization/compare_targets.py), [manifest](target_optimization/manifest.json), [partial summary](target_optimization/summary_partial.csv) |
| Initialization and transfer-coefficient studies | `test_initialization.py`, `test_warm_initialization.py`, `test_transfer_restarts.py`, and `test_transfer_coefficients.py` with their corresponding pilot folders |
| Instance-dependent cost-weight studies | [Adaptive weights](adaptive_cost_pilot/summary.csv), [anchored weights](anchored_cost_pilot/summary.csv) |

The matched transfer circuits use the same cost generator at every depth. The three pair components are $J$, normalized $J^2$ with its diagonal removed, and the linked cubic template. The fourth component is the four-spin star template. The transfer rule supplies the instance’s shared cost angle and three shell coefficients per layer. The first mixer base uses the QAOA rotation convention and becomes a shell coefficient of $-2\beta_l$. The exporter shares the generator and angle functions with the fidelity-trained benchmark, which also reports energy error per spin.

## Commands from the repository root

Export targets using a saved fit.

```bash
.venv/bin/python nov23/export_hardware_targets.py --seed 760602000 --field 0.31 --depth 1
```

The main benchmark evaluates all three frozen fits at L=1–8 on 1,000 matched instances per size at N=9–24 and 500 at N=27. It reports mean fidelity and energy error per spin. All fitting uses mean fidelity on the same 100 N=6 training instances.

The published CSVs and fits are available on a fresh checkout. Scoring uses local GPU reference data under `runs/nov3_transfer_production/` and `nov23/n27_reference_pilot/references/`. Generate the N=9–24 prerequisites with the production campaign described in the [legacy GPU guide](../docs/LEGACY_NOV3_GPU_CAMPAIGN.md). The scorer retains per-shard checkpoints locally. Preloaded checkpoints let `run-n27` reuse completed smaller sizes and any earlier N=27 scores.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python nov23/compare_transfer.py train
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python nov23/compare_transfer.py score
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python nov23/compare_shared_qaoa.py train
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python nov23/compare_shared_qaoa.py run-n27 --count 500
```

The target-instance fit is a separate checkpointed benchmark. Use the foreground `run` command to resume it deliberately. Use `summarize` to aggregate available case records. Those per-instance fits use a different parameter layout from the frozen-transfer winner files accepted by the exporter.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python nov23/target_optimization/compare_targets.py run
.venv/bin/python nov23/target_optimization/compare_targets.py summarize
```
