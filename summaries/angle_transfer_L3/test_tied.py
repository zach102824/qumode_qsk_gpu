"""Give the shared-gamma QAOA subfamily the same field input and BFGS budget."""
import csv
import json
import sys

from transfer import OUT, records, Model, cpu, np, runtime, field, optimize, BUDGET


def test():
    center=json.loads((OUT/'schedules.json').read_text())['field_center']
    params=json.loads((OUT/'qaoa_like.json').read_text())
    path=OUT/'tied_per_seed.csv'
    existing=set()
    if path.exists():
        with path.open() as src:
            existing={(int(r['N']),int(r['seed'])) for r in csv.DictReader(src) if int(r['budget'])==BUDGET}
    runtime.acquire(0,activate=True)
    with path.open('a') as file:
        writer=csv.DictWriter(file,fieldnames=['N','seed','method','schedule','budget','calls','E','F','error_per_spin'])
        if file.tell()==0:
            writer.writeheader()
        for n,count in ((15,60),(18,60),(21,12),(24,6)):
            if len(sys.argv)>1 and n not in map(int,sys.argv[1:]):
                continue
            for i in range(count):
                seed,_,ref=records(n,i)
                if (n,seed) in existing:
                    continue
                with np.load(ref) as f:
                    b=float(f['b'])
                    host=cpu.Model(n,seed,b,J=f['J'])
                    built=dict(diags=host.diags,shell=host.shell,groups=host.groups)
                    model=Model(n,seed,b,J=host.J,built=built)
                    del host,built
                    e0=float(f['E0'])
                    model.load_gs(f['gs'],e0)
                    assert model.residual<1e-7
                x=np.array(params['theta'])
                slope_cost,slope_mixer=params['slopes']
                delta=field(model)-center
                x[0]*=1+slope_cost*delta
                x[1:]*=1+slope_mixer*delta
                hist=optimize(model,'qaoa',x,tied_gamma=True)
                for budget in (0,5,BUDGET):
                    calls=min(len(hist),max(1,budget))
                    energy,fid=hist[calls-1]
                    writer.writerow(dict(N=n,seed=seed,method='nov3',schedule='qaoa_like_field',
                                         budget=budget,calls=min(calls,budget),E=energy,F=fid,error_per_spin=(energy-e0)/n))
                file.flush()
                del model
            print(n,flush=True)
            runtime.free_memory_pool()


if __name__=='__main__':
    test()
