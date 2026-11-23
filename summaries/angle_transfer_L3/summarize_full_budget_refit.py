"""Validate the train/test split and summarize the complete depth sweep."""
import csv
import json

from full_budget_refit import COUNTS, DEPTHS, OUT, TRAIN, fit_path, np


def check_known(n, indexed):
    comparisons = {
        f'matched_fidelity_n{n}_scores.csv': ('transfer_F','transfer_F'),
        f'budget_refit_n{n}_scores.csv': ('F_30_100','refit_F'),
        f'budget_refit_n{n}_additional_scores.csv': ('F_30_100','refit_F'),
    }
    for filename,(old_key,new_key) in comparisons.items():
        path=OUT/filename
        if not path.exists():
            continue
        with path.open() as src:
            for row in csv.DictReader(src):
                key=row['seed'],row['L']
                if key in indexed:
                    np.testing.assert_allclose(float(row[old_key]),float(indexed[key][new_key]),
                                               atol=1e-10,rtol=0)


if __name__=='__main__':
    with (OUT/'full_budget_refit_summary.csv').open('w') as dst:
        writer=csv.writer(dst)
        writer.writerow(['N','L','count','transfer_pct','refit_pct','gain_pp','lo95_pp','hi95_pp',
                         'iterations','converged','training_fidelity_pct'])
        for n,count in COUNTS.items():
            with (OUT/f'full_budget_n{n}_scores.csv').open() as src:
                rows=list(csv.DictReader(src))
            indexed={(r['seed'],r['L']):r for r in rows}
            seeds={str(831100000+1000*n+i) for i in range(count) if i not in TRAIN}
            assert len(rows)==len(indexed)==len(seeds)*len(DEPTHS)
            assert set(indexed)=={(s,str(d)) for s in seeds for d in DEPTHS}
            check_known(n,indexed)
            for depth in DEPTHS:
                a,b=100*np.array([[float(indexed[s,str(depth)][k]) for k in ('transfer_F','refit_F')]
                                   for s in sorted(seeds)]).T
                gain=b-a
                draw=np.random.default_rng(993+n).integers(len(seeds),size=(10000,len(seeds)))
                lo,hi=np.quantile(gain[draw].mean(axis=1),(.025,.975))
                status=json.loads(fit_path(n,depth).read_text())
                assert status['final_loss']<=status['initial_loss'] and status['iterations']<=100
                writer.writerow([n,depth,len(seeds),a.mean(),b.mean(),gain.mean(),lo,hi,
                                 status['iterations'],status['converged'],100*(1-status['final_loss'])])
