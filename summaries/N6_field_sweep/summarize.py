"""Summarize complete instance sweeps and plot the paper-defined susceptibility."""
import csv
import json
import os
from pathlib import Path
import sys
from collections import defaultdict

os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import numpy as np

OUT=Path(__file__).resolve().parent
config=json.loads((OUT/'config.json').read_text())
assert config['optimizer']=='SPSA', 'This folder accepts SPSA-only results.'
digest=config['config_sha256']
raw=[]
completed=[]
for directory in sorted((OUT/'checkpoints').glob('seed*')):
    files=sorted(directory.glob('b_*.json'))
    if len(files)!=len(config['fields']):
        continue
    completed.append(directory.name)
    for path in files:
        record=json.loads(path.read_text())
        assert record['config_sha256']==digest
        exact=record['exact']
        raw.append(dict(exact,chi_sg_exact=exact['chi_sg'],chi_abs_error=0.0,chi_signed_error=0.0))
        for r in record['selected']:
            assert r['optimizer']=='SPSA' and r['calls']==1024*r['L']
            clean={k:v for k,v in r.items() if k!='winner'}
            clean.update(chi_sg_exact=exact['chi_sg'],
                         chi_abs_error=abs(r['chi_sg']-exact['chi_sg']),
                         chi_signed_error=r['chi_sg']-exact['chi_sg'])
            raw.append(clean)
if not raw:
    raise SystemExit('No full instance sweep has finished yet.')


def save(name,rows):
    columns=list(dict.fromkeys(k for r in rows for k in r))
    with (OUT/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=columns,lineterminator='\n');w.writeheader();w.writerows(rows)


save('susceptibility_per_instance.csv',raw)
groups=defaultdict(list)
for r in raw:
    groups[(r['b'],r['L'],r['method'])].append(r)
summary=[]
for (b,L,method),rs in sorted(groups.items()):
    row=dict(N=6,b=b,L=L,method=method,optimizer='ED' if method=='ED' else 'SPSA',instances=len(rs))
    for metric in ('chi_sg','chi_sg_per_site','chi_abs_error','chi_signed_error',
                   'fidelity','energy_error_per_spin'):
        vals=np.array([r[metric] for r in rs])
        row[metric+'_mean']=float(vals.mean())
        row[metric+'_SEM']=float(vals.std(ddof=1)/np.sqrt(len(vals))) if len(vals)>1 else None
    summary.append(row)
save('susceptibility_summary.csv',summary)
integrated=[]
for seed in sorted({r['seed'] for r in raw}):
    for L in (1,2):
        for method in ('nov3','qaoa'):
            rs=[r for r in raw if r['seed']==seed and r['L']==L and r['method']==method]
            integrated.append(dict(seed=seed,L=L,method=method,
                field_averaged_absolute_error=float(np.mean([r['chi_abs_error'] for r in rs])),
                field_RMSE=float(np.sqrt(np.mean([r['chi_signed_error']**2 for r in rs])))))
save('field_errors_per_instance.csv',integrated)
comparisons=[]
for L in (1,2):
    for method in ('nov3','qaoa'):
        rows=[r for r in integrated if r['L']==L and r['method']==method]
        vals=np.array([r['field_averaged_absolute_error'] for r in rows])
        comparisons.append(dict(L=L,method=method,instances=len(rows),
            mean_absolute_error_over_fields=float(vals.mean()),
            SEM_over_instances=float(vals.std(ddof=1)/np.sqrt(len(vals))) if len(vals)>1 else None))
save('field_error_summary.csv',comparisons)
checks=dict(complete_instance_sweeps=len(completed),expected_instance_sweeps=config['instances'],
    field_points=len(config['fields']),total_state_field_rows=len(raw),
    max_parity_error=max(abs(r['parity']-1) for r in raw),
    max_abs_local_mz=max(r['max_abs_local_mz'] for r in raw),
    max_ED_residual=max(r['residual'] for r in raw if r['method']=='ED'),
    min_energy_error_per_spin=min(r['energy_error_per_spin'] for r in raw),
    minimum_chi_sg=min(r['chi_sg'] for r in raw),maximum_chi_sg=max(r['chi_sg'] for r in raw),
    normalization='Paper Fig.2 left: chi_sg=(1/N)sum_ij <ZiZj>^2; include i=j; no extra division by N on main plot.',
    paper='https://arxiv.org/pdf/2204.02923',
    optimizer='SPSA only; two cold starts, inclusive Q=1024*L per setting',
    sampling='30 fixed disorder seeds, same J and starts per seed at every field; reoptimized at every field, no warm starts; no statistical independence assumed between fields.',
    finite_size='N=6 has high-field chi_sg floor 1 and chi_sg/N floor 1/6. A smooth crossover alone does not establish a thermodynamic transition.')
(OUT/'checks.json').write_text(json.dumps(checks,indent=2)+'\n')
print('CHECKS',json.dumps(checks))
print('ERRORS',json.dumps(comparisons))
for b in (0.05,0.2,0.5,1.0,1.5,2.0,3.0):
    print('FIELD',b,[(r['L'],r['method'],round(r['chi_sg_mean'],5),round(r['chi_sg_SEM'],5) if r['chi_sg_SEM'] is not None else None) for r in summary if r['b']==b])

sys.path.insert(0,'/tmp/qsk_observables_plot_deps')
os.environ.setdefault('MPLCONFIGDIR','/tmp/qsk_observables_mpl')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
colors=dict(ED='#762a83',nov3='#2166ac',qaoa='#d95f02')
fig,axes=plt.subplots(1,2,figsize=(11,4.5),constrained_layout=True)
for ax,L in zip(axes,(1,2)):
    for method in ('ED','nov3','qaoa'):
        rs=sorted([r for r in summary if r['L']==(0 if method=='ED' else L) and r['method']==method],key=lambda r:r['b'])
        bs=np.array([r['b'] for r in rs]);means=np.array([r['chi_sg_mean'] for r in rs]);errors=np.array([r['chi_sg_SEM'] or 0 for r in rs])
        label={'ED':'Exact diagonalization','nov3':'Nov3, SPSA','qaoa':'QAOA, SPSA'}[method]
        ax.plot(bs,means,color=colors[method],label=label,lw=2,
                marker='o' if method=='ED' else ('s' if method=='nov3' else '^'),markevery=6,ms=4)
        ax.fill_between(bs,means-errors,means+errors,color=colors[method],alpha=.12)
    ax.axhline(1,color='gray',ls=':',lw=1,label='Finite-N high-field limit = 1')
    ax.set_xlabel('Transverse field B / J');ax.set_ylabel(r'$\chi_{\mathrm{sg}}=N^{-1}\sum_{ij}\langle Z_iZ_j\rangle^2$')
    ax.set_title(f'N=6, depth L={L}');ax.set_xlim(.05,3);ax.set_ylim(.85,6.25);ax.grid(alpha=.2)
axes[0].legend(fontsize=8)
fig.suptitle(f'SPSA-only spin-glass susceptibility: {len(completed)} disorder instances, mean ± SEM\nTwo cold starts; Q=1024L energy queries per setting; independently optimized at every field',fontsize=11)
fig.savefig(OUT/'susceptibility_vs_field.png',dpi=200)
fig.savefig(OUT/'susceptibility_vs_field.pdf')
plt.close(fig)
fig,ax=plt.subplots(figsize=(7.4,4.8),constrained_layout=True)
for method in ('ED','nov3','qaoa'):
    rs=sorted([r for r in summary if r['L']==(0 if method=='ED' else 2) and r['method']==method],key=lambda r:r['b'])
    bs=np.array([r['b'] for r in rs]);means=np.array([r['chi_sg_mean'] for r in rs]);errors=np.array([r['chi_sg_SEM'] or 0 for r in rs])
    label={'ED':'Exact diagonalization','nov3':'Nov3, L=2, SPSA','qaoa':'QAOA, L=2, SPSA'}[method]
    ax.plot(bs,means,color=colors[method],label=label,lw=2,
            marker='o' if method=='ED' else ('s' if method=='nov3' else '^'),markevery=6,ms=4)
    ax.fill_between(bs,means-errors,means+errors,color=colors[method],alpha=.15)
ax.axhline(1,color='gray',ls=':',lw=1.3,label='Identity contribution / high-field limit')
ax.set(xlim=(.05,3),ylim=(.85,6.2),xlabel='Transverse field B / J',
       ylabel=r'$\chi_{\mathrm{sg}}=\frac{1}{N}\sum_{i,j}\langle Z_iZ_j\rangle^2$',
       title='N=6, L=2: SPSA-only spin-glass susceptibility')
ax.grid(alpha=.2);ax.legend(fontsize=9)
fig.text(.5,-.025,'30 disorder instances; shaded bands: ± SEM. SPSA: 2 cold starts, 2048 total energy queries per setting.',ha='center',fontsize=8)
fig.savefig(OUT/'susceptibility_L2.png',dpi=190,bbox_inches='tight')
fig.savefig(OUT/'susceptibility_L2.pdf',bbox_inches='tight')
plt.close(fig)
fig,axes=plt.subplots(1,2,figsize=(11,4),constrained_layout=True)
for ax,L in zip(axes,(1,2)):
    for method in ('nov3','qaoa'):
        rs=sorted([r for r in summary if r['L']==L and r['method']==method],key=lambda r:r['b'])
        bs=np.array([r['b'] for r in rs]);means=np.array([r['chi_abs_error_mean'] for r in rs]);errors=np.array([r['chi_abs_error_SEM'] or 0 for r in rs])
        ax.plot(bs,means,color=colors[method],label=method)
        ax.fill_between(bs,means-errors,means+errors,color=colors[method],alpha=.15)
    ax.set_xlabel('Transverse field B / J');ax.set_ylabel(r'Mean $|\chi_{\mathrm{var}}-\chi_{\mathrm{ED}}|$');ax.set_title(f'L={L}');ax.grid(alpha=.2);ax.legend()
fig.suptitle('SPSA-only observable error against exact diagonalization; mean ± SEM')
fig.savefig(OUT/'susceptibility_errors.png',dpi=200)
fig.savefig(OUT/'susceptibility_errors.pdf')
print('Saved CSV tables and figures to',OUT)
