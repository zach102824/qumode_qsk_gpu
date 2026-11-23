import csv,json
from pathlib import Path
import numpy as np
P=Path(__file__).parent;raw=list(csv.DictReader((P.parent/'per_instance.csv').open()));ns=np.array([6,9,12,15,18,21]);nx=ns-ns.mean();rng=np.random.default_rng(1351);out=[]
for variant in ('valid_only','valid_and_uniform_grid'):
 for L in range(1,7):
  means=[];boots=[]
  for n in ns:
   rs=[r for r in raw if r['optimizer']=='BFGS' and int(r['N'])==n and int(r['L'])==L and r['valid_entropy_peak']=='True']
   if variant=='valid_and_uniform_grid' and n in (6,9):rs=[r for r in rs if int(r['seed'])-831100000-n*1000>=10]
   d={}
   for r in rs:d.setdefault(r['seed'],{})[r['method']]=float(r['fidelity'])
   x=np.array([[r['nov3'],r['qaoa']] for r in d.values()]);means.append(x.mean(axis=0));idx=rng.integers(0,len(x),size=(4000,len(x)));boots.append(x[idx].mean(axis=1))
  mu=np.array(means);br=np.stack(boots,axis=1);rate=-(nx@np.log(mu))/(nx@nx);bs=-np.einsum('n,bnk->bk',nx,np.log(br))/(nx@nx);delta=bs[:,1]-bs[:,0];rec=dict(variant=variant,L=L,difference=float(rate[1]-rate[0]),low=float(np.quantile(delta,.025)),high=float(np.quantile(delta,.975)));out.append(rec)
(P/'scaling_sensitivity.json').write_text(json.dumps(out,indent=2))
for r in out:
 if r['L']<=2:print(r)
with (P/'REPORT.md').open('a') as f:
 f.write('\n## Sensitivity checks\n\nExcluding entropy-selection flags, and then additionally excluding the historical refined-grid instances at N6/9, gives:\n\n|Subset|L|kappa_QAOA - kappa_Nov3, 95% interval|\n|---|---|---|\n')
 for r in out:f.write(f"|{r['variant']}|{r['L']}|{r['difference']:+.5f} [{r['low']:+.5f}, {r['high']:+.5f}]|\n")
