"""Report paired fidelity and energy changes, including the reserved target cohort."""
import csv
from collections import defaultdict

from n6_objective_study import DEPTHS, OUT, np

if __name__ == '__main__':
    groups=defaultdict(dict)
    with (OUT/'n6_spectral_coverage_test.csv').open() as src:
        for r in csv.DictReader(src):
            n,seed,depth=int(r['N']),int(r['seed']),int(r['L'])
            index=seed-(831100000+1000*n)
            cohort='reserved' if n==21 and 24<=index<36 else 'other'
            for pool in ('all',cohort):
                d=groups[n,pool,depth,r['trial']]
                assert seed not in d
                d[seed]=float(r['F']),float(r['error_per_spin'])
    with (OUT/'n6_spectral_coverage_summary.csv').open('w') as dst:
        w=csv.writer(dst)
        w.writerow(['N','cohort','count','depth','trial','F_pct','energy_error_per_spin',
                    'gain_pp','lo95_pp','hi95_pp','wins','worst_change_pp'])
        for n,pool,num in [(12,'all',60),(18,'all',60),(21,'all',60),(21,'reserved',12),(21,'other',48)]:
            draw=np.random.default_rng(n+num).integers(num,size=(10000,num))
            for depth in DEPTHS:
                base=groups[n,pool,depth,'default']
                seeds=sorted(base)
                assert len(seeds)==num
                ref=np.array([base[s] for s in seeds])
                for method in ('default','spectral','clipped','expanded'):
                    data=groups[n,pool,depth,method]
                    assert sorted(data)==seeds
                    arr=np.array([data[s] for s in seeds])
                    delta=100*(arr[:,0]-ref[:,0])
                    lo,hi=np.quantile(delta[draw].mean(axis=1),(.025,.975))
                    w.writerow([n,pool,num,depth,method,100*arr[:,0].mean(),arr[:,1].mean(),
                                delta.mean(),lo,hi,int(sum(delta>0)),delta.min()])
