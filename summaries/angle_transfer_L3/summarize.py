"""Paired seed-bootstrap comparisons of held-out schedules and archived references."""
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

OUT=Path(__file__).resolve().parent
data=defaultdict(dict)
for measurements in ('per_seed.csv','tied_per_seed.csv'):
    with (OUT/measurements).open() as file:
        for r in csv.DictReader(file):
            key=int(r['N']),int(r['seed'])
            group=r['method'],r['schedule'],int(r['budget'])
            if group in data[key]:
                raise ValueError((key,group))
            data[key][group]=np.array([float(r['F']),float(r['error_per_spin'])])
for path in (OUT.parent/'performance_latest/per_instance.csv',
             OUT.parent/'N24_comparison_20261119_094358/per_instance.csv'):
    with path.open() as file:
        for r in csv.DictReader(file):
            key=int(r['N']),int(r['seed'])
            if key in data and r['optimizer']=='BFGS' and r['L']=='3':
                data[key][r['method'],'archive16starts',0]=np.array([float(r['fidelity']),float(r['energy_error_per_spin'])])
rows=[]
comparisons=[]
for n in sorted({n for n,_ in data}):
    ids=sorted(k for k in data if k[0]==n)
    groups=sorted(set.intersection(*(set(data[k]) for k in ids)))
    expected_counts={15:60,18:60,21:12,24:6}
    assert len(ids)==expected_counts[n] and len(groups)==18
    assert all(set(data[k])==set(groups) for k in ids)
    rng=np.random.default_rng(20261119)
    draws=rng.integers(len(ids),size=(10000,len(ids)))
    weights=np.stack([(draws==i).mean(axis=1) for i in range(len(ids))],axis=1)
    def vals(group):
        return np.array([data[k][group] for k in ids])
    for method,schedule,budget in groups:
        f,e=vals((method,schedule,budget)).mean(axis=0)
        rows.append(dict(N=n,count=len(ids),method=method,schedule=schedule,budget=budget,F=f,error_per_spin=e))
    for left in groups:
        for right in groups:
            if left==right:
                continue
            delta=vals(left)-vals(right)
            lo,hi=np.quantile(weights@delta,[.025,.975],axis=0)
            comparisons.append(dict(N=n,count=len(ids),left='/'.join(map(str,left)),right='/'.join(map(str,right)),
                dF=delta[:,0].mean(),F_low=lo[0],F_high=hi[0],dE_per_spin=delta[:,1].mean(),E_low=lo[1],E_high=hi[1]))
for filename,results in [('means.csv',rows),('paired_intervals.csv',comparisons)]:
    with (OUT/filename).open('w') as file:
        w=csv.DictWriter(file,fieldnames=results[0])
        w.writeheader()
        w.writerows(results)
