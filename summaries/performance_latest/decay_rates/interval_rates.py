"""Model-independent geometric average loss per added spin over N=6..21."""
from analyze import P,raw,np,csv,json
rng=np.random.default_rng(1361);rows=[];paired=[]
for opt in ('SPSA','BFGS'):
 for L in range(1,7):
  mu=[];boot=[]
  for n in (6,21):
   d={}
   for r in raw:
    if r['optimizer']==opt and int(r['N'])==n and int(r['L'])==L:d.setdefault(r['seed'],{})[r['method']]=float(r['fidelity'])
   v=np.array([[r['nov3'],r['qaoa']] for r in d.values()]);mu.append(v.mean(axis=0));idx=rng.integers(0,len(v),size=(4000,len(v)));boot.append(v[idx].mean(axis=1))
  rates=[]
  for j,method in enumerate(('nov3','qaoa')):
   k=float(-np.log(mu[1][j]/mu[0][j])/15);kb=-np.log(boot[1][:,j]/boot[0][:,j])/15;g=100*(-np.expm1(-k));gb=100*(-np.expm1(-kb));rates.append(gb)
   rows.append(dict(optimizer=opt,L=L,method=method,F_N6=float(mu[0][j]),F_N21=float(mu[1][j]),effective_kappa=k,kappa_SEM=float(kb.std(ddof=1)),geometric_percent_loss_per_spin=g,loss_SEM=float(gb.std(ddof=1)),loss_95_low=float(np.quantile(gb,.025)),loss_95_high=float(np.quantile(gb,.975))))
  delta=rates[1]-rates[0];paired.append(dict(optimizer=opt,L=L,difference_qaoa_minus_nov3=float(np.mean(delta)),low=float(np.quantile(delta,.025)),high=float(np.quantile(delta,.975))))
for name,data in [('interval_rates.csv',rows),('interval_paired.csv',paired)]:
 with (P/name).open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
(P/'interval_rates.json').write_text(json.dumps(rows,indent=2))
for L in range(1,7):
 print(L,[f"{next(r for r in rows if r['L']==L and r['optimizer']==o and r['method']==m)['geometric_percent_loss_per_spin']:.3f} +/- {next(r for r in rows if r['L']==L and r['optimizer']==o and r['method']==m)['loss_SEM']:.3f}" for o,m in [('SPSA','nov3'),('SPSA','qaoa'),('BFGS','nov3'),('BFGS','qaoa')]])
