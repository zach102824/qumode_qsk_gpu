# Fidelity decay-rate analysis

Read REPORT.md. `interval_rates.csv` gives a model-independent geometric-average relative loss per extra spin between N6 and N21. `fits.csv` contains linear, exponential and power-law fits (all two parameters, fit in original fidelity units), errors and leave-one-size-out predictions. `paired_rate_comparison.csv` and `interval_paired.csv` preserve Nov3/QAOA disorder pairing.

Figures: decay_rates.png/pdf and best_fit_curves.png/pdf.

Reproduce with the project Python: analyze.py, interval_rates.py, report.py, plot.py. Tests: `python -m unittest discover -s summaries/performance_latest/decay_rates -p 'test_*.py' -v`.

The frozen source snapshot is shared with the previous SPSA/BFGS plots. No live production results or source files are edited. All fits describe N6..21 at per-instance entropy-peak fields, not fixed-field or asymptotic behavior.
