"""Verify untouched test seeds and summarize paired refit-budget differences."""
import csv
import json

from fidelity_refit_budget import COUNTS, DEPTHS, OUT, TRAIN, np

SCENARIOS = ('transfer_F','F_12_35','F_30_35','F_30_100')


if __name__=='__main__':
    with (OUT/'budget_refit_summary.csv').open('w') as dest:
        writer = csv.writer(dest)
        writer.writerow(['N','L','cohort','count','transfer_pct','refit_12_35_pct','refit_30_35_pct',
                         'refit_30_100_pct','extra_data_gain_pp','extra_iterations_gain_pp',
                         'combined_gain_pp','combined_low95_pp','combined_high95_pp',
                         'iterations','converged','grad_inf'])
        for n,cohort in ((18,'matched'),(21,'matched'),(21,'expanded')):
            fits = json.loads((OUT/f'budget_refit_n{n}_fits.json').read_text())
            with (OUT/f'budget_refit_n{n}_scores.csv').open() as src:
                rows = list(csv.DictReader(src))
            seeds={831100000+1000*n+i for i in range(COUNTS[n]) if i not in TRAIN}
            if cohort=='expanded':
                with (OUT/'budget_refit_n21_additional_scores.csv').open() as src:
                    rows.extend(csv.DictReader(src))
                seeds={831121000+i for i in range(60) if i not in TRAIN}
            assert len(rows)==len(seeds)*len(DEPTHS)
            for l in DEPTHS:
                selected=[r for r in rows if int(r['L'])==l]
                assert {int(r['seed']) for r in selected}==seeds
                scores=100*np.array([[float(r[key]) for key in SCENARIOS] for r in selected])
                avg=scores.mean(axis=0)
                gain=scores[:,3]-scores[:,1]
                draws=np.random.default_rng(1106+n).integers(len(gain),size=(10000,len(gain)))
                lo,hi=np.quantile(gain[draws].mean(axis=1),(.025,.975))
                status=fits[str(l)]['status']
                writer.writerow([n,l,cohort,len(seeds),*avg,avg[2]-avg[1],avg[3]-avg[2],gain.mean(),lo,hi,
                                 status['iterations'],status['converged'],status['grad_inf']])
                print(n,l,cohort,len(seeds),avg,'gain',gain.mean(),(lo,hi),status)
