"""Summarize test fidelity for cold-start constant-angle BFGS and spectral transfer."""
import csv
import json

from constant_fidelity_bfgs import COUNTS, OUT, TRAIN, np


if __name__=='__main__':
    with (OUT/'constant_fidelity_summary.csv').open('w') as dst:
        writer=csv.writer(dst)
        writer.writerow(['N','L','count','transfer_pct','constant_pct','transfer_minus_constant_pp',
                         'lo95_pp','hi95_pp','constant_training_pct','converged'])
        for n,count in COUNTS.items():
            fits=json.loads((OUT/f'constant_fidelity_n{n}_fits.json').read_text())
            with (OUT/f'constant_fidelity_n{n}_scores.csv').open() as src:
                rows=list(csv.DictReader(src))
            with (OUT/f'matched_fidelity_n{n}_scores.csv').open() as src:
                transfer={(r['seed'],r['L']):float(r['transfer_F']) for r in csv.DictReader(src)}
            assert {(r['seed'],r['L']) for r in rows}==transfer.keys()
            assert len(rows)==len(transfer)==6*len(set(range(count))-set(TRAIN))
            for row in rows:
                assert float(row['transfer_F'])==transfer[row['seed'],row['L']]
            for depth in range(1,7):
                a,b=100*np.array([[float(r['transfer_F']),float(r['constant_F'])]
                                   for r in rows if int(r['L'])==depth]).T
                delta=a-b
                draws=np.random.default_rng(1321+n).integers(len(delta),size=(10000,len(delta)))
                lo,hi=np.quantile(delta[draws].mean(axis=1),(.025,.975))
                fit=fits[str(depth)]['selected']
                assert len(fit['angles'])==3*depth+3
                writer.writerow([n,depth,len(delta),a.mean(),b.mean(),delta.mean(),lo,hi,
                                 100*(1-fit['loss']),fit['converged']])
