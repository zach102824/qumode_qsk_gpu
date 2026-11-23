"""Measure log-wavefunction sector weights on target cases after six-spin training."""
import csv
import json
from itertools import combinations

from field_star import DEFAULT, OUT, np, quartets, star, templates, valid_cases, walsh


def main():
    plan=json.loads((DEFAULT/'manifest.json').read_text())
    for n,seeds in json.loads((DEFAULT/'top_up_seeds.json').read_text()).items():
        plan['cohorts'][n]['top_up']=seeds
    with (OUT/'target_log_structure.csv').open('w',newline='') as stream:
        writer=csv.writer(stream)
        writer.writerow(['N','seed','positive','pair_share','four_share','higher_share','cubic_pair_capture','star_four_capture'])
        for n in (12,15):
            pairs=np.asarray(list(combinations(range(n),2))).T
            pm=(1<<pairs).sum(axis=0)
            _,qm=quartets(n)
            for _,seed in valid_cases(DEFAULT,n,plan):
                with np.load(DEFAULT/'references'/f'N{n}'/f'{seed}.npz') as ref:
                    gs=ref['gs_even']
                    j=ref['J']
                gs*=np.sign(gs.sum())
                if gs.min()<=0:
                    writer.writerow([n,seed,False,*['']*5])
                    continue
                coeff=walsh(np.log(np.r_[gs,gs[::-1]]))/(1<<n)
                pair,quad=coeff[pm],coeff[qm]
                total=coeff[1:]@coeff[1:]
                p=pair@pair/total
                q=quad@quad/total
                mats=[j,*templates(j)[:2]]
                a=np.column_stack([m[tuple(pairs)] for m in mats])
                residual=pair-a@np.linalg.lstsq(a,pair,rcond=None)[0]
                _,s=star(j)
                writer.writerow([n,seed,True,p,q,1-p-q,1-(residual@residual)/(pair@pair),
                                 (quad@s)**2/(quad@quad)/(s@s)])
            print('diagnostic',n,flush=True)


if __name__=='__main__':
    main()
