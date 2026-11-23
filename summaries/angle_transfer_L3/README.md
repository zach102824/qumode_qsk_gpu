# Small-size angle transfer at depth three

The training cohort contains the first 70, 70, and 60 completed campaign seeds at 6, 9, and 12 spins. A single ensemble BFGS fit per ansatz minimizes mean energy per spin with equal weight per system size. The full Nov3 and QAOA fits start from one previously selected 9-spin BFGS schedule per ansatz. A separate fit learns two field-dependent slopes while holding the ensemble schedule fixed. All predictors receive the Hamiltonian's operating field.

Let `z = B / sqrt(sum(J**2)/N) - field_center`, with the sum taken over the full symmetric coupling matrix. Multiply the frozen cost time by `1 + slopes[0]*z` and all mixer angles by `1 + slopes[1]*z`. For Nov3, the cost time is gamma0, so the relative J, K and M coefficients retain their fitted values. For QAOA, scale every layer's cost time. The center, schedules and slopes are in [schedules.json](schedules.json).

The [restricted fit](qaoa_like.json) sets Nov3's alpha1 and alpha2 to zero, uses the same cost time in every layer and keeps only the linear shell term with angle minus twice the QAOA beta. Its free parameters are one gamma and three betas. The training script checks state equivalence up to a global phase. The field-conditioned restricted runs use the equivalent QAOA evaluator and preserve the constraint during target BFGS.

GPU0 scored the same 60, 60, 12, and 6 instances at 15, 18, 21, and 24 spins for all three circuits. The 21-spin pilot uses the first 12 archived seeds. The 24-spin pilot uses the six seeds in the November 19 comparison with depth-three references for both ansätze. The transfer fits use only small-size energies. Target reference ground states supply reported fidelity and energy error. The regime is exact, noiseless simulation at each archived operating field.

A zero budget means zero target optimization. Its reported energy and fidelity still require scoring the state. For BFGS, the starting evaluation counts and line-search probes count. Each checkpoint reports the lowest energy evaluated so far and the fidelity of that same state. The cold control uses archived start recipe index 1, a single narrow random start. The archival reference uses energy selection across 16 cold-start BFGS searches.

## Results and reproduction

- [Means](means.csv), [paired differences and 95% bootstrap intervals](paired_intervals.csv) and [figure](transfer.png). Bootstrap samples pair by disorder seed at fixed size.
- [Full Nov3, QAOA and frozen restricted results per seed](per_seed.csv) and [field-dependent restricted results per seed](tied_per_seed.csv).
- Run `transfer.py train` and `qaoa_like.py` for the CPU training fits. Run `transfer.py test` and `test_tied.py` on GPU0 for the held-out scores. The test drivers skip completed results in their output files. Use `summarize.py` to regenerate the tables and `plot.py` with Matplotlib to regenerate the figure.
