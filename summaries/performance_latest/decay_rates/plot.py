import os,sys
os.environ['MPLCONFIGDIR']='/tmp/qsk_decay_rates_mpl';sys.path.insert(0,'/tmp/qsk_observables_plot_deps')
from pathlib import Path
import json,csv,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path(__file__).parent;rates=json.loads((P/'interval_rates.json').read_text());fits=json.loads((P/'fits.json').read_text());summary=list(csv.DictReader((P.parent/'summary.csv').open()));colors=plt.get_cmap('viridis')(np.linspace(.08,.9,6));N=np.array([6,9,12,15,18,21]);grid=np.linspace(6,21,200)
fig,axes=plt.subplots(1,2,figsize=(10.6,4.5),sharey=True)
for ax,opt in zip(axes,('SPSA','BFGS')):
 for method,color,marker in [('nov3','#156b9b','o'),('qaoa','#c25f2d','s')]:
  rs=sorted([r for r in rates if r['optimizer']==opt and r['method']==method],key=lambda r:r['L']);ax.errorbar(range(1,7),[r['geometric_percent_loss_per_spin'] for r in rs],yerr=[r['loss_SEM'] for r in rs],color=color,marker=marker,label='Nov3' if method=='nov3' else 'QAOA',capsize=3)
 ax.set_title(opt);ax.set_xlabel('Circuit depth L');ax.set_xticks(range(1,7));ax.set_ylim(0,2.5);ax.grid(alpha=.2);ax.legend()
axes[0].set_ylabel('Average relative fidelity loss per added spin (%)');fig.suptitle('Effective finite-range decay: N=6 to 21 (smaller is slower)');fig.text(.5,.012,'Geometric average of endpoint retention; bars: 1 bootstrap standard error. This does not assume exponential scaling.',ha='center',fontsize=8.5);fig.tight_layout(rect=(0,.04,1,.93))
for ext in ('png','pdf'):fig.savefig(P/f'decay_rates.{ext}',dpi=200)
plt.close(fig)
fig,axes=plt.subplots(2,2,figsize=(11.4,8),sharex=True,sharey=True)
for ax,(opt,method) in zip(axes.flat,[('SPSA','nov3'),('SPSA','qaoa'),('BFGS','nov3'),('BFGS','qaoa')]):
 for L,c in zip(range(1,7),colors):
  r=next(r for r in fits if r['optimizer']==opt and r['L']==L and r['method']==method and r['model']==r['best_LOO_model']);a=r['amplitude_at_N6'];b=r['rate'];y=a*(grid/6)**(-b) if r['model']=='power' else a*np.exp(-b*(grid-6));ax.plot(grid,100*y,color=c,lw=1.4,label=f'L={L}')
  ss=sorted([s for s in summary if s['optimizer']==opt and int(s['L'])==L],key=lambda r:int(r['N']));ax.errorbar(N,[100*float(s[method+'_fidelity_mean']) for s in ss],yerr=[100*float(s[method+'_fidelity_SEM']) for s in ss],fmt='o',color=c,ms=3,capsize=2,lw=.7)
 ax.set_title(f"{opt}: {'Nov3' if method=='nov3' else 'QAOA'}");ax.set_xticks(N);ax.set_ylim(40,100);ax.grid(alpha=.2)
for ax in axes[-1]:ax.set_xlabel('Number of spins N')
for ax in axes[:,0]:ax.set_ylabel('Mean fidelity (%)')
fig.suptitle('Best two-parameter descriptive curves over N=6–21');fig.legend(*axes.flat[0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.5,.955),ncol=6,frameon=False);fig.text(.5,.012,'Points: mean ± SEM. Lines: power law or exponential chosen by leave-one-size-out prediction; no extrapolation.',ha='center',fontsize=9);fig.tight_layout(rect=(0,.04,1,.90))
for ext in ('png','pdf'):fig.savefig(P/f'best_fit_curves.{ext}',dpi=200)
