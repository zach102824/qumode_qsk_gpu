"""Read immutable completed production attempts, never active partial instances."""
import json,csv,statistics,datetime
from pathlib import Path
from collections import defaultdict
ROOT=Path(__file__).resolve().parents[2];OUT=Path(__file__).parent;groups=defaultdict(list);counts={};raw=[];policies=defaultdict(lambda:defaultdict(int));invalid=defaultdict(int)
def avg(v):return statistics.mean(v)
def sem(v):return statistics.stdev(v)/len(v)**.5 if len(v)>1 else 0
for n in (6,9,12,15,18,21):
 counts[n]=0
 for idx in range(100):
  seed=831100000+n*1000+idx;base=ROOT/f'runs/dual_gpu/instances/N{n}_seed{seed}';attempts=[p for p in base.glob('attempt-*') if (p/'complete.json').exists()]
  if not attempts:continue
  p=max(attempts,key=lambda p:(p/'complete.json').stat().st_mtime_ns);scan=json.loads(next((p/'ent').glob('*scan.json')).read_text());counts[n]+=1;invalid[n]+=not scan['valid_for_fits'];policies[n][scan.get('scan_policy',{}).get('name','historical_refined')]+=1
  for L in range(1,7):
   for method in ('nov3','qaoa'):
    s=json.loads((p/'runs'/f'spsa_N{n}_seed{seed}_L{L}_{method}.json').read_text());b=json.loads((p/'runs'/f'bfgs_N{n}_seed{seed}_L{L}_{method}_pack.json').read_text());sel=b['selected']
    assert b['selected_by']=='energy_not_F' and b['n_starts']==16
    for opt,F,E,E0 in [('SPSA',s['F'],s['best_E'],s['E0']),('BFGS',sel['selected_F'],sel['selected_E'],b['E0'])]:
     row=dict(N=n,L=L,seed=seed,optimizer=opt,method=method,valid_entropy_peak=bool(scan['valid_for_fits']),fidelity=F,energy_error_per_spin=(E-E0)/n);raw.append(row);groups[(n,L,opt,method)].append(row)
rows=[];md=['# Completed production comparisons','','Mean fidelity in percent +/- standard error across paired disorder instances. SPSA: 2 cold starts, inclusive Q=1024L. BFGS: lowest-energy result among 16 starts. Selection never uses fidelity. Higher fidelity is better.','','|N|L|Instances|SPSA Nov3|SPSA QAOA|BFGS Nov3|BFGS QAOA|','|---|---|---|---|---|---|---|'];wins=defaultdict(int);energywins=defaultdict(int)
for n in counts:
 for L in range(1,7):
  cells=[]
  for opt in ('SPSA','BFGS'):
   a=groups[(n,L,opt,'nov3')];b=groups[(n,L,opt,'qaoa')];assert [r['seed'] for r in a]==[r['seed'] for r in b]
   f=[r['fidelity'] for r in a];q=[r['fidelity'] for r in b];e=[r['energy_error_per_spin'] for r in a];eq=[r['energy_error_per_spin'] for r in b];diff=[x-y for x,y in zip(f,q)];ediff=[x-y for x,y in zip(e,eq)]
   rows.append(dict(N=n,L=L,instances=len(a),optimizer=opt,nov3_fidelity_mean=avg(f),nov3_fidelity_SEM=sem(f),qaoa_fidelity_mean=avg(q),qaoa_fidelity_SEM=sem(q),paired_fidelity_gain=avg(diff),paired_fidelity_gain_SEM=sem(diff),nov3_energy_error_mean=avg(e),qaoa_energy_error_mean=avg(eq),paired_energy_error_difference=avg(ediff),paired_energy_error_difference_SEM=sem(ediff)))
   wins[opt]+=avg(f)>avg(q);energywins[opt]+=avg(e)<avg(eq)
   for v,other in ((f,q),(q,f)):
    cell=f'{100*avg(v):.2f} ± {100*sem(v):.2f}';cells.append('**'+cell+'**' if avg(v)>avg(other) else cell)
  md.append(f'|{n}|{L}|{counts[n]}|'+ '|'.join(cells)+'|')
for name,data in [('summary.csv',rows),('per_instance.csv',raw)]:
 with (OUT/name).open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
metadata=dict(timestamp=datetime.datetime.now().isoformat(),counts=counts,invalid=dict(invalid),policies={k:dict(v) for k,v in policies.items()},nov3_mean_fidelity_wins=dict(wins),nov3_mean_energy_wins=dict(energywins));(OUT/'snapshot.json').write_text(json.dumps(metadata,indent=2));(OUT/'TABLE.md').write_text('\n'.join(md)+'\n');print(json.dumps(metadata));print('\n'.join(md[4:]))
