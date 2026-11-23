"""BFGS-only fidelity vs N and descriptive finite-range scaling comparison."""
import os,sys,json,csv
from pathlib import Path
os.environ['MPLCONFIGDIR']='/tmp/qsk_bfgs_scaling_mpl';sys.path.insert(0,'/tmp/qsk_observables_plot_deps')
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path(__file__).parent;SRC=P.parent;N=np.array([6,9,12,15,18,21]);rng=np.random.default_rng(1350)
with (SRC/'per_instance.csv').open() as f:raw=[r for r in csv.DictReader(f) if r['optimizer']=='BFGS']
with (SRC/'summary.csv').open() as f:summary=[r for r in csv.DictReader(f) if r['optimizer']=='BFGS']
snapshot=json.loads((SRC/'snapshot.json').read_text());(P/'source_snapshot.json').write_text(json.dumps(snapshot,indent=2))
B=4000;means={};boots={};results=[];counts={};nx=N-N.mean();den=nx@nx
for L in range(1,7):
 mu=[];bm=[]
 for n in N:
  rows=[r for r in raw if int(r['N'])==n and int(r['L'])==L];d={}
  for r in rows:d.setdefault(r['seed'],{})[r['method']]=float(r['fidelity'])
  values=np.array([[d[s]['nov3'],d[s]['qaoa']] for s in sorted(d)]);counts[int(n)]=len(values);mu.append(values.mean(axis=0));idx=rng.integers(0,len(values),size=(B,len(values)));bm.append(values[idx].mean(axis=1))
 means[L]=np.array(mu);boots[L]=np.stack(bm,axis=1)
 rates=-(nx@np.log(means[L]))/den;br=-np.einsum('n,bnk->bk',nx,np.log(boots[L]))/den;diff=br[:,1]-br[:,0];point=rates[1]-rates[0]
 result=dict(L=L,kappa_nov3=float(rates[0]),kappa_qaoa=float(rates[1]),difference_qaoa_minus_nov3=float(point),difference_95_low=float(np.quantile(diff,.025)),difference_95_high=float(np.quantile(diff,.975)),nov3_retention_N21_over_N6=float(means[L][-1,0]/means[L][0,0]),qaoa_retention_N21_over_N6=float(means[L][-1,1]/means[L][0,1]),relative_advantage_at_N6=float(means[L][0,0]/means[L][0,1]),relative_advantage_at_N21=float(means[L][-1,0]/means[L][-1,1]));results.append(result)
with (P/'descriptive_scaling.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=results[0]);w.writeheader();w.writerows(results)
colors=plt.get_cmap('viridis')(np.linspace(.08,.90,6));plt.rcParams.update({'font.size':11})
fig,axes=plt.subplots(1,2,figsize=(11.6,5),sharex=True,sharey=True)
for j,(ax,title) in enumerate(zip(axes,('Nov3 — BFGS','QAOA — BFGS'))):
 for L,c in zip(range(1,7),colors):
  mu=means[L][:,j]*100;se=np.array([float(next(r for r in summary if int(r['N'])==n and int(r['L'])==L)[('nov3' if j==0 else 'qaoa')+'_fidelity_SEM'])*100 for n in N]);ax.plot(N,mu,'o-',color=c,label=f'L={L}',ms=4);ax.fill_between(N,mu-se,mu+se,color=c,alpha=.13,linewidth=0)
 ax.set_title(title);ax.set_xlabel('Number of spins N');ax.set_xticks(N);ax.set_ylim(40,100);ax.grid(alpha=.22)
axes[0].set_ylabel('Mean ground-state fidelity (%)');fig.legend(*axes[0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.5,.93),ncol=6,frameon=False)
fig.suptitle('BFGS fidelity versus system size',y=.995,fontsize=15);fig.text(.5,.012,'Bands: ±1 SEM across paired disorder instances. n=70 for N=6,9; n=60 for N=12–21.',ha='center',fontsize=9);fig.tight_layout(rect=(0,.045,1,.86))
for ext in ('png','pdf'):fig.savefig(P/f'fidelity_vs_N_BFGS.{ext}',dpi=200)
plt.close(fig)
fig,axes=plt.subplots(2,3,figsize=(12,7.4),sharex=True,sharey=True)
for ax,L in zip(axes.flat,range(1,7)):
 for j,(name,color,marker) in enumerate([('Nov3','#156b9b','o'),('QAOA','#c25f2d','s')]):
  y=means[L][:,j]/means[L][0,j];boot=boots[L][:,:,j]/boots[L][:,0,j,None];lo,hi=np.quantile(boot,[.025,.975],axis=0);ax.plot(N,y,marker+'-',label=name,color=color,ms=4);ax.fill_between(N,lo,hi,color=color,alpha=.13,linewidth=0)
 ax.set_title(f'L={L}');ax.set_xticks(N);ax.set_ylim(.68,1.025);ax.grid(alpha=.2)
for ax in axes[-1]:ax.set_xlabel('Number of spins N')
for ax in axes[:,0]:ax.set_ylabel('Fidelity / fidelity at N=6')
fig.suptitle('BFGS: how much fidelity is retained as N grows?',fontsize=15);fig.legend(*axes.flat[0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.5,.95),ncol=2,frameon=False);fig.text(.5,.012,'Bands: paired bootstrap 95% intervals. Normalization removes the N=6 fidelity offset.',ha='center',fontsize=9);fig.tight_layout(rect=(0,.045,1,.90))
for ext in ('png','pdf'):fig.savefig(P/f'normalized_decay_BFGS.{ext}',dpi=200)
plt.close(fig)
lines=['# BFGS-only fidelity versus N','','Input: the production snapshot copied to source_snapshot.json, not the experimental noisy readout or Nov12 ansatz variants. Original Nov3 and QAOA each use 16 cold starts; the lowest-energy result is selected and fidelity is evaluated afterward. N6/9 have 70 completed instances; others have 60. All completed pairs are retained, including one entropy-selection flag at N6 and one at N12. The first 10 N6/9 instances use historical refined entropy fields; remaining data use the 61-point grid.','','## Figures','','fidelity_vs_N_BFGS.png/.pdf: two panels requested, Nov3 and QAOA; six depths, ±1 SEM bands. normalized_decay_BFGS.png/.pdf: one panel per L, F(N)/F(6), paired-bootstrap 95% intervals. These normalizations distinguish a larger fidelity offset from slower relative decay.','','## Descriptive decay comparison','','Fit log(mean F) = a - kappa*N over the six available sizes. Positive kappa_QAOA-kappa_Nov3 means slower Nov3 decay. Confidence intervals use 4000 paired disorder bootstrap samples, independently resampled at each N, preserving Nov3/QAOA pairing. They quantify sampling uncertainty under this finite-range log-linear description, not model-selection uncertainty or asymptotic scaling.','','|L|Nov3 retention N21/N6|QAOA retention N21/N6|kappa_QAOA - kappa_Nov3, 95% interval|','|---|---|---|---|']
for r in results:lines.append(f"|{r['L']}|{100*r['nov3_retention_N21_over_N6']:.1f}%|{100*r['qaoa_retention_N21_over_N6']:.1f}%|{r['difference_qaoa_minus_nov3']:+.5f} [{r['difference_95_low']:+.5f}, {r['difference_95_high']:+.5f}]|")
lines+=['','These six sizes do not establish an asymptotic advantage. Fields are chosen at each instance’s entropy peak, so the Hamiltonian field distribution changes with N. Instances and fields differ across N; no cross-N pairing is assumed. At equal L, Nov3 has 3+3L parameters and QAOA 2L. Both use 16 starts, but this is not a matched energy-query, gradient-cost, parameter-count or hardware-duration comparison. A high fidelity offset alone is not a slower scaling rate.']
(P/'REPORT.md').write_text('\n'.join(lines)+'\n');print(json.dumps(results,indent=2));print(P)
