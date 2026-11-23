"""Summarize the paired target-ensemble comparison by depth and size."""
import csv
import json

from target_ensemble_bfgs import COUNTS, OUT, TRAIN, np


if __name__ == '__main__':
    rows = []
    rng = np.random.default_rng(687)
    for n, count in COUNTS.items():
        with (OUT/f'target_ensemble_n{n}_scores.csv').open() as f:
            tests = list(csv.DictReader(f))
        fits = json.loads((OUT/f'target_ensemble_n{n}_fit.json').read_text())
        assert len(tests) == 6*len(set(range(count))-set(TRAIN))
        assert len({(r['seed'],r['L']) for r in tests}) == len(tests)
        for depth in range(1,7):
            sample = [r for r in tests if int(r['L'])==depth]
            transfer, refit, err_transfer, err_refit = np.array([
                [float(r[k]) for k in ('transfer_F','refit_F','transfer_error','refit_error')]
                for r in sample
            ]).T
            delta = 100*(refit-transfer)
            ci = np.quantile(rng.choice(delta,(10000,len(sample))).mean(axis=1),(.025,.975))
            rows.append(dict(N=n,L=depth,count=len(sample),transfer_pct=100*transfer.mean(),
                             refit_pct=100*refit.mean(),refit_gain_pp=delta.mean(),
                             ci_low_pp=ci[0],ci_high_pp=ci[1],transfer_error=err_transfer.mean(),
                             refit_error=err_refit.mean(),converged=fits[str(depth)]['converged']))
    with (OUT/'target_ensemble_summary.csv').open('w') as f:
        writer = csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
