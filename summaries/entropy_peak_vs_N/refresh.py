from pathlib import Path
import json,csv,datetime,os,sys
os.environ['MPLCONFIGDIR']='/tmp/qsk_entropy_peak_plot';sys.path.insert(0,'/tmp/qsk_observables_plot_deps')
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[2];OUT=Path(__file__).parent;rows=[];raw=[]
for n in (6,9,12,15,18,21,24):
 vals=[];flags=0
 for i in range(30 if n==24 else 100):
  seed=831100000+n*1000+i
  if n==24 and i>=6:
   base=ROOT/f'runs/cpu_entropy_parallel_N24/N24_seed{seed}';attempt=max([p for p in base.glob('attempt-*') if (p/'scan.json').exists()],key=lambda p:(p/'scan.json').stat().st_mtime_ns);file=attempt/'scan.json'
  else:
   base=ROOT/(f'runs/cpu_entropy_N24/N24_seed{seed}' if n==24 else f'runs/dual_gpu/instances/N{n}_seed{seed}');attempt=max([p for p in base.glob('attempt-*') if (p/'complete.json').exists()],key=lambda p:(p/'complete.json').stat().st_mtime_ns);file=next((attempt/'ent').glob('*scan.json'))
  d=json.loads(file.read_text());assert d['N']==n and d['seed']==seed;b=d['peak']['b'];vals.append(b);flag=not d.get('valid_for_fits',True)
  if n==24 and 'valid_for_fits' not in d:
   curve=d['scan'];k=max(range(len(curve)),key=lambda j:curve[j]['S']);peak=d['peak'];flag=not (0<k<len(curve)-1 and peak['S']>curve[k-1]['S']+1e-12 and peak['S']>curve[k+1]['S']+1e-12 and min(peak['gap'],peak['even_gap'])>1e-9 and peak['residual']<1e-8 and peak['parity']>1-1e-10 and peak.get('positivity_ok',True))
  flags+=flag;raw.append(dict(N=n,index=i,seed=seed,b_star=b,flagged=flag,source=str(file)))
 a=np.array(vals);row=dict(N=n,instances=len(a),mean_b_star=float(a.mean()),SEM=float(a.std(ddof=1)/np.sqrt(len(a))),SD=float(a.std(ddof=1)),flagged_instances=int(flags));rows.append(row);print(row)
for name,data in [('summary.csv',rows),('per_instance.csv',raw)]:
 with (OUT/name).open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
(OUT/'snapshot.json').write_text(json.dumps(dict(timestamp=datetime.datetime.now().isoformat(),rows=rows),indent=2))
fig,ax=plt.subplots(figsize=(7.8,4.8));ax.errorbar([r['N'] for r in rows],[r['mean_b_star'] for r in rows],yerr=[r['SEM'] for r in rows],fmt='o-',color='#156b9b',capsize=4,lw=1.8);ax.set_xticks([r['N'] for r in rows]);ax.set_xlabel('Number of spins N');ax.set_ylabel(r'Mean entropy-peak field $B^*$');ax.set_title('Entropy-peak field versus system size');ax.grid(alpha=.25);ax.set_ylim(0,1.05)
for r in rows:ax.annotate(f"n={r['instances']}",(r['N'],r['mean_b_star']+.045),ha='center',fontsize=9)
fig.text(.5,.015,'Bars: ±1 standard error across instances. Finite-size entropy peaks; all completed scans included.',ha='center',fontsize=8.5);fig.tight_layout(rect=(0,.04,1,1))
for ext in ('png','pdf'):fig.savefig(OUT/f'b_star_vs_N.{ext}',dpi=180)
(OUT/'README.md').write_text('Mean finite-size entropy-peak field, all completed paired cohort scans retained, including flagged selections. Flags are supplied in per_instance.csv. N6/9 include 10 historical refined scans each; other scans use the 61-point grid. Error bars are standard errors across disorder, not grid-resolution errors. N6..21 have 100 instances each; N24 has 30. These values are not thermodynamic critical-field estimates.\n')
