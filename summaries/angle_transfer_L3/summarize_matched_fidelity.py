"""Verify the matched test sets and summarize paired changes in fidelity."""
import csv
import json

from matched_fidelity_refits import COUNTS, OUT, TRAIN, np


if __name__=='__main__':
    with (OUT/'matched_fidelity_summary.csv').open('w') as dst:
        writer=csv.writer(dst)
        writer.writerow(['N','L','count','transfer_pct','refit_pct','transfer_minus_refit_pp',
                         'lo95_pp','hi95_pp','training_gain_pp','converged'])
        for n,count in COUNTS.items():
            fits=json.loads((OUT/f'matched_fidelity_n{n}_fit.json').read_text())
            with (OUT/f'matched_fidelity_n{n}_scores.csv').open() as src:
                rows=list(csv.DictReader(src))
            with (OUT/f'target_ensemble_n{n}_scores.csv').open() as src:
                expected={(r['seed'],r['L']) for r in csv.DictReader(src)}
            assert {(r['seed'],r['L']) for r in rows}==expected
            assert len(rows)==len(expected)==6*len(set(range(count))-set(TRAIN))
            for depth in range(1,7):
                a,b=100*np.array([[float(r['transfer_F']),float(r['refit_F'])]
                                   for r in rows if int(r['L'])==depth]).T
                delta=a-b
                draws=np.random.default_rng(1321+n).integers(len(delta),size=(10000,len(delta)))
                lo,hi=np.quantile(delta[draws].mean(axis=1),(.025,.975))
                fit=fits[str(depth)]
                gain=100*(fit['initial_loss']-fit['final_loss'])
                writer.writerow([n,depth,len(delta),a.mean(),b.mean(),delta.mean(),lo,hi,gain,
                                 fit['converged']])
