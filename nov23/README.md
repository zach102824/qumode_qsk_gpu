# Nov23 logical circuit and benchmarks

The [root workflow](../README.md) specifies the current six-spin hardware target. Nov23 supplies the ideal ansatz and the trained logical angles. The [working hardware spec](../nov17_circuit/config/xu2020_hardware.json) uses Xu's dispersive shifts and Kerr terms with the project's simulation lifetimes.

| Purpose | Entry point or output |
| --- | --- |
| Export six-spin logical Fock phase targets | [export_hardware_targets.py](export_hardware_targets.py) |
| Fidelity-trained Nov23 vs QAOA transfer | [compare_transfer.py](compare_transfer.py), [procedure](TRANSFER_BENCHMARK.txt), [winners](comparison/winners.json), [summary](comparison/summary.csv) |
| N=27 reference scans and fidelity-trained transfer | [scan_n27.py](scan_n27.py), [score_n27.py](score_n27.py), [combined transfer summary](comparison_n27/combined_summary.csv) |
| Per-instance fidelity optimization | [target_optimization/compare_targets.py](target_optimization/compare_targets.py), [manifest](target_optimization/manifest.json), [partial summary](target_optimization/summary_partial.csv) |
| Initialization and transfer-coefficient studies | `test_initialization.py`, `test_warm_initialization.py`, `test_transfer_restarts.py`, and `test_transfer_coefficients.py` with their corresponding pilot folders |

The matched transfer circuits use the same cost generator at every depth. The three pair components are $J$, normalized $J^2$ with its diagonal removed, and the linked cubic template. The fourth component is the four-spin star template. The transfer rule supplies the instance’s shared cost angle and three shell coefficients per layer. The first mixer base uses the QAOA rotation convention and becomes a shell coefficient of $-2\beta_l$. The exporter shares the generator and angle functions with the fidelity-trained benchmark, which also reports energy error per spin.

## Commands from the repository root

Export targets using a saved fit.

```bash
.venv/bin/python nov23/export_hardware_targets.py --seed 760602000 --field 0.31 --depth 1
```

Reproduce or continue the transfer benchmarks when needed. These jobs use the original local datasets under `runs/nov3_transfer_production/` and write to their corresponding comparison directories. Scoring uses the campaign's two GPU workers.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python nov23/compare_transfer.py train
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python nov23/compare_transfer.py score
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python nov23/score_n27.py run --count 100
```

The target-instance fit is a separate checkpointed benchmark. Use the foreground `run` command to resume it deliberately. Use `summarize` to aggregate available case records. Those per-instance fits use a different parameter layout from the frozen-transfer winner files accepted by the exporter.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python nov23/target_optimization/compare_targets.py run
.venv/bin/python nov23/target_optimization/compare_targets.py summarize
```
