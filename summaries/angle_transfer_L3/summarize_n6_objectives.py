"""Paired comparisons of six-spin predictor objectives by size and depth."""
import csv
from collections import defaultdict

from n6_objective_study import DEPTHS, OUT, RESULTS, TRIALS, np


def main():
    rows = defaultdict(dict)
    for path in (RESULTS,OUT/'n6_spectral_test.csv'):
        with path.open() as f:
            for r in csv.DictReader(f):
                n, seed, depth = map(int,(r['N'],r['seed'],r['depth']))
                for cohort in (r['cohort'],'all'):
                    group = rows[n,cohort,depth,r['trial']]
                    assert seed not in group
                    group[seed] = float(r['F']),float(r['error_per_spin'])
    trials = (*TRIALS, 'spectral')
    expected = {(12,'all'):60,(18,'all'):60,(21,'all'):36,
                (21,'original'):12,(21,'additional'):24}
    with (OUT/'n6_objective_summary.csv').open('w') as dst:
        w = csv.writer(dst)
        w.writerow(['N','cohort','count','L','trial','F_pct','mean_error_per_spin',
                    'delta_default_pp','lo95_pp','hi95_pp','wins','delta_joint_energy_pp'])
        for (n,cohort),num in expected.items():
            rng = np.random.default_rng(n+num)
            draw = rng.integers(num,size=(10000,num))
            for depth in DEPTHS:
                data = [rows[n,cohort,depth,t] for t in trials]
                seeds = sorted(data[0])
                assert len(seeds)==num and all(sorted(d)==seeds for d in data)
                vals = [np.array([d[s] for s in seeds]) for d in data]
                for name,arr in zip(trials,vals):
                    delta = (arr[:,0]-vals[0][:,0])*100
                    lo,hi = np.quantile(delta[draw].mean(axis=1),[.025,.975])
                    w.writerow([n,cohort,num,depth,name,arr[:,0].mean()*100,arr[:,1].mean(),
                                delta.mean(),lo,hi,int((delta>0).sum()),
                                100*(arr[:,0]-vals[1][:,0]).mean()])


if __name__=='__main__':
    main()
