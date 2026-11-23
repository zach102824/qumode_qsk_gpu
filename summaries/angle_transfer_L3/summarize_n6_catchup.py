"""Summarize six-spin-only transfer experiments with paired test comparisons."""
import csv
from collections import defaultdict

from n6_catchup_study import OUT, np


if __name__=='__main__':
    all_scores=defaultdict(dict)
    for filename in ('n6_catchup_per_seed.csv','n6_field_grid_per_seed.csv','n6_robust_per_seed.csv'):
        with (OUT/filename).open() as f:
            for r in csv.DictReader(f):
                key=int(r['N']),r['trial']
                assert r['seed'] not in all_scores[key]
                all_scores[key][r['seed']]=float(r['F'])
    with (OUT/'n6_catchup_summary.csv').open('w') as dst:
        w=csv.writer(dst)
        w.writerow(['N','count','method','fidelity_pct','gain_pp','lo95_pp','hi95_pp'])
        for n in (9,18,21):
            base=all_scores[n,'default']
            seeds=sorted(base)
            assert len(seeds)==30
            draws=np.random.default_rng(n+6).integers(len(seeds),size=(10000,len(seeds)))
            ref=100*np.array([base[s] for s in seeds])
            with (OUT/f'full_budget_n{n}_scores.csv').open() as src:
                prev={r['seed']:r for r in csv.DictReader(src) if r['L']=='6'}
            for method,key in (('default','transfer_F'),('refit','refit_F')):
                np.testing.assert_allclose([all_scores[n,method][s] for s in seeds],
                                           [float(prev[s][key]) for s in seeds],atol=1e-10,rtol=0)
            for (size,method),scores in all_scores.items():
                if size!=n:
                    continue
                assert sorted(scores)==seeds
                v=100*np.array([scores[s] for s in seeds])
                diff=v-ref
                lo,hi=np.quantile(diff[draws].mean(axis=1),(.025,.975))
                w.writerow([n,len(v),method,v.mean(),diff.mean(),lo,hi])
                print(n,method,*(round(v,3) for v in (v.mean(),diff.mean(),lo,hi)))
