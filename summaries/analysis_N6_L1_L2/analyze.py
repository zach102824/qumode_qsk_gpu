"""Read-only exact postprocessing of 30 saved N=6 optimized instances.

Run from repo root: .venv/bin/python summaries/analysis_N6_L1_L2/analyze.py
Optional plotting dependencies can live in /tmp/qsk_observables_plot_deps.
No optimizations, CUDA, production writes, or new field selections.
"""
import csv
import json
import math
import os
from pathlib import Path
import sys
from collections import defaultdict

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS'):
    os.environ[key] = '1'
import numpy as np
from cpu_oracle.src.hamiltonian import Model
from cpu_oracle.src.entropy import entropy

OUT = Path(__file__).resolve().parent
N = 6
indices = np.arange(1 << N)
z = 1.0 - 2.0 * ((indices[:, None] >> np.arange(N)) & 1)
q_integer = (z @ z.T).astype(int)
q_values = np.arange(-N, N+1, 2) / N
upper = np.triu_indices(N, 1)
metrics, distributions, landscape, reconstruction = [], [], [], []


def observables(psi, model):
    p = np.abs(psi)**2
    C = z.T @ (p[:, None] * z)
    local_z = p @ z
    mx = sum(np.vdot(psi, psi[indices ^ (1 << i)]).real for i in range(N)) / N
    mz2 = float(p @ (z.mean(axis=1)**2))
    weights = p[:, None] * p[None, :]
    pq = np.array([weights[q_integer == k].sum() for k in range(-N, N+1, 2)])
    q2 = float(pq @ q_values**2)
    q4 = float(pq @ q_values**4)
    assert abs(pq.sum()-1) < 1e-10
    assert abs(q2-np.sum(C*C)/N**2) < 1e-10
    hp = model.apply_H(psi)
    E = float(np.vdot(psi, hp).real)
    variance = max(0.0, float(np.vdot(hp, hp).real)-E*E)
    values = dict(mx=float(mx), mz=float(local_z.mean()),
                  max_abs_local_mz=float(np.max(np.abs(local_z))), mz2=mz2,
                  q2=q2, offdiag_Czz_squared=float(np.mean(C[upper]**2)),
                  binder=0.5*(3-q4/q2**2), entropy=entropy(psi, N),
                  parity=float(np.vdot(psi, psi[::-1]).real),
                  energy=E, energy_variance=variance)
    return values, C, pq


def save(name, rows):
    with (OUT / name).open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


for index in range(30):
    seed = 831106000 + index
    base = ROOT / f'runs/dual_gpu/instances/N6_seed{seed}'
    attempt = max([p for p in base.glob('attempt-*') if (p/'complete.json').exists()],
                  key=lambda p:p.stat().st_mtime_ns)
    with np.load(next((attempt/'ref').glob('*.npz')), allow_pickle=False) as ref:
        gs, J, b, e0 = ref['gs'].copy(), ref['J'].copy(), float(ref['b']), float(ref['E0'])
    model = Model(N, seed, b, J=J, compute_gs=False)
    exact, exact_C, exact_pq = observables(gs, model)
    common = dict(N=N, index=index, seed=seed, b=b,
                  scan_policy='historical_refined' if index < 10 else 'initial_61_only')
    for label, psi in (('exact_GS', gs), ('plus', model.plus)):
        values, C, pq = observables(psi, model)
        values.update(fidelity=float(abs(np.vdot(gs, psi))**2),
                      energy_error_per_spin=(values['energy']-e0)/N,
                      Czz_RMSE=float(np.sqrt(np.mean((C[upper]-exact_C[upper])**2))),
                      mx_abs_error=abs(values['mx']-exact['mx']),
                      q2_abs_error=abs(values['q2']-exact['q2']),
                      entropy_abs_error=abs(values['entropy']-exact['entropy']),
                      Pq_TV=float(0.5*np.abs(pq-exact_pq).sum()))
        metrics.append(dict(common, L=0, optimizer='reference', method=label, **values))
        distributions.append(dict(common, L=0, optimizer='reference', method=label,
                                  **{f'q_{q:.6f}':float(v) for q,v in zip(q_values,pq)}))
    for L in (1,2):
        for method in ('nov3','qaoa'):
            starts = [json.loads((attempt/f'runs/bfgs_N6_seed{seed}_L{L}_{method}_start{k}.json').read_text()) for k in range(16)]
            selected = min(starts, key=lambda r:r['best_E'])
            states = [model.state(r['x'], L, method) for r in starts]
            energies = np.array([r['best_E'] for r in starts])
            near = np.where(energies-energies.min() <= 1e-6)[0]
            overlaps = [abs(np.vdot(states[i],states[j]))**2 for k,i in enumerate(near) for j in near[k+1:]]
            landscape.append(dict(common,L=L,method=method,starts=16,
                                  near_best_within_1e_6=int(len(near)),
                                  energy_range=float(energies.max()-energies.min()),
                                  min_near_best_state_fidelity=float(min(overlaps)) if overlaps else 1.0))
            spsa = json.loads((attempt/f'runs/spsa_N6_seed{seed}_L{L}_{method}.json').read_text())
            for opt, record in (('SPSA',spsa),('BFGS_best_of_16',selected)):
                psi = model.state(record['x'], L, method)
                values, C, pq = observables(psi, model)
                F = float(abs(np.vdot(gs,psi))**2)
                deltaE, deltaF = abs(values['energy']-record['best_E']), abs(F-record['F'])
                reconstruction.append(dict(seed=seed,L=L,method=method,optimizer=opt,
                                           energy_abs_difference=deltaE,fidelity_abs_difference=deltaF))
                assert abs(np.linalg.norm(psi)-1) < 1e-10
                assert deltaE < 1e-8 and deltaF < 1e-7, (seed,L,method,opt,deltaE,deltaF)
                values.update(fidelity=F,energy_error_per_spin=(values['energy']-e0)/N,
                              Czz_RMSE=float(np.sqrt(np.mean((C[upper]-exact_C[upper])**2))),
                              mx_abs_error=abs(values['mx']-exact['mx']),
                              q2_abs_error=abs(values['q2']-exact['q2']),
                              entropy_abs_error=abs(values['entropy']-exact['entropy']),
                              Pq_TV=float(0.5*np.abs(pq-exact_pq).sum()))
                metrics.append(dict(common,L=L,optimizer=opt,method=method,**values))
                distributions.append(dict(common,L=L,optimizer=opt,method=method,
                                          **{f'q_{q:.6f}':float(v) for q,v in zip(q_values,pq)}))

save('observables_per_instance.csv',metrics)
save('overlap_distributions_per_instance.csv',distributions)
save('BFGS_start_landscape.csv',landscape)
save('reconstruction_checks.csv',reconstruction)
groups = defaultdict(list)
for row in metrics:
    groups[(row['L'],row['optimizer'],row['method'])].append(row)
summary = []
numeric = list(exact) + ['fidelity','energy_error_per_spin','Czz_RMSE','mx_abs_error',
                        'q2_abs_error','entropy_abs_error','Pq_TV']
for (L,opt,method), rows in sorted(groups.items()):
    r = dict(N=N,L=L,optimizer=opt,method=method,instances=len(rows))
    for metric in numeric:
        values = np.array([row[metric] for row in rows])
        r[metric+'_mean'] = float(values.mean())
        r[metric+'_SEM'] = float(values.std(ddof=1)/np.sqrt(len(values)))
    summary.append(r)
save('summary.csv',summary)
paired = []
for L in (1,2):
    for opt in ('SPSA','BFGS_best_of_16'):
        a = groups[(L,opt,'nov3')]
        b = groups[(L,opt,'qaoa')]
        assert [r['seed'] for r in a] == [r['seed'] for r in b]
        for metric in ('fidelity','Czz_RMSE','mx_abs_error','q2_abs_error','entropy_abs_error','Pq_TV'):
            delta = np.array([x[metric]-y[metric] for x,y in zip(a,b)])
            paired.append(dict(L=L,optimizer=opt,metric=metric,
                               mean_Nov3_minus_QAOA=float(delta.mean()),
                               paired_SEM=float(delta.std(ddof=1)/np.sqrt(30)),
                               Nov3_lower_count=int((delta < 0).sum()),
                               Nov3_higher_count=int((delta > 0).sum())))
save('paired_method_differences.csv',paired)
checks=dict(instances=30,reconstructed_selected_states=len(reconstruction),
            max_reconstruction_energy_error=max(r['energy_abs_difference'] for r in reconstruction),
            max_reconstruction_fidelity_error=max(r['fidelity_abs_difference'] for r in reconstruction),
            max_abs_local_mz=max(r['max_abs_local_mz'] for r in metrics),
            max_parity_error=max(abs(r['parity']-1) for r in metrics),
            overlap_definition='Independent computational-basis Born samples of the same state, q=sum_i z_i zprime_i/N; not equilibrium pure-state replicas.',
            cohort_policy='30 saved instances; first ten historical refined fields, next twenty initial_61_only. Each method compared at the same field within each instance.')
(OUT/'checks.json').write_text(json.dumps(checks,indent=2)+'\n')
print('CHECKS',json.dumps(checks))
for r in summary:
    print(r['L'],r['optimizer'],r['method'],
          ' '.join(f'{k}={r[k+"_mean"]:.5f}+/-{r[k+"_SEM"]:.5f}'
                   for k in ('fidelity','mx','q2','entropy','Czz_RMSE','Pq_TV')))

# Standalone scientific figures. Plotting is optional; all numerical CSVs above
# are complete and reproducible using the pinned scientific environment alone.
deps = Path('/tmp/qsk_observables_plot_deps')
if deps.exists():
    sys.path.insert(0,str(deps))
os.environ.setdefault('MPLCONFIGDIR','/tmp/qsk_observables_mpl')
try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
except ImportError:
    print('Plotting dependencies unavailable; numerical analysis saved.')
    raise SystemExit(0)

colors = dict(nov3='#1565c0',qaoa='#d95f02')
fig, axes = plt.subplots(2,3,figsize=(13,7),constrained_layout=True)
for ax,metric,label in zip(axes.flat,
        ('fidelity','mx_abs_error','Czz_RMSE','q2_abs_error','entropy_abs_error','Pq_TV'),
        ('Ground-state fidelity','Transverse magnetization absolute error',
         'ZZ correlation RMSE','Overlap second-moment absolute error',
         'Half-system entropy absolute error (nats)','Born-overlap distribution TV distance')):
    for opt,style,shift in (('SPSA','--',-0.035),('BFGS_best_of_16','-',0.035)):
        for method,offset in (('nov3',-0.08),('qaoa',0.08)):
            rows=[next(r for r in summary if r['L']==L and r['optimizer']==opt and r['method']==method) for L in (1,2)]
            ax.errorbar(np.array([1,2])+shift+offset,[r[metric+'_mean'] for r in rows],
                        yerr=[r[metric+'_SEM'] for r in rows],color=colors[method],
                        ls=style,marker='o',capsize=3,label=method+' '+('BFGS' if style=='-' else 'SPSA'))
    ax.set_title(label,fontsize=10);ax.set_xticks([1,2]);ax.set_xlabel('Depth L');ax.grid(alpha=0.2)
axes[0,0].legend(fontsize=8)
fig.suptitle('N=6: observables from saved optimized states, 30 disorder instances\nErrors are SEM across instances; BFGS selects minimum energy among 16 starts',fontsize=12)
fig.savefig(OUT/'observable_errors.png',dpi=180)
fig.savefig(OUT/'observable_errors.pdf')
plt.close(fig)
fig,axes=plt.subplots(1,2,figsize=(11,4),constrained_layout=True)
for ax,L in zip(axes,(1,2)):
    for opt,method,label,color,style in (
            ('reference','exact_GS','Exact ground state','black','-'),
            ('reference','plus','Initial |+> state','gray',':'),
            ('BFGS_best_of_16','nov3','Nov3 BFGS',colors['nov3'],'-'),
            ('BFGS_best_of_16','qaoa','QAOA BFGS',colors['qaoa'],'-')):
        rows=[r for r in distributions if r['optimizer']==opt and r['method']==method and r['L']==(0 if opt=='reference' else L)]
        ps=np.array([[r[f'q_{q:.6f}'] for q in q_values] for r in rows])
        ax.errorbar(q_values,ps.mean(axis=0),yerr=ps.std(axis=0,ddof=1)/np.sqrt(30),
                    label=label,color=color,ls=style,marker='o',capsize=2)
    ax.set_title(f'L={L}');ax.set_xlabel('q');ax.set_ylabel('Probability mass P(q)');ax.grid(alpha=.2)
axes[0].legend(fontsize=8)
fig.suptitle('Two independent Z-basis samples of the same state: finite-size overlap distribution\nThis is a Born-sampling diagnostic, not a demonstration of replica symmetry breaking',fontsize=11)
fig.savefig(OUT/'overlap_distributions.png',dpi=180)
fig.savefig(OUT/'overlap_distributions.pdf')
plt.close(fig)
print('Figures saved to',OUT)
