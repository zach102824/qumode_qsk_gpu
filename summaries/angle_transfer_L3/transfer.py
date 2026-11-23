"""Small-size ensemble BFGS training and a held-out GPU transfer experiment."""
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]
from cpu_oracle.src import hamiltonian as cpu
import numpy as np
from scipy.optimize import minimize
from qumode_qsk_gpu import gradients, runtime
from qumode_qsk_gpu.model import Model
from qumode_qsk_gpu.starts import make_start

L = 3
METHODS = ('nov3', 'qaoa')
BUDGET = 12


def records(n, index):
    seed = 831100000 + 1000*n + index
    base = ROOT / ('runs/cpu_entropy_N24' if n == 24 else 'runs/dual_gpu/instances') / f'N{n}_seed{seed}'
    attempt = max(base.glob('attempt-*/complete.json'), key=lambda p: p.stat().st_mtime_ns).parent
    return seed, attempt, next((attempt / 'ref').glob('*reference.npz'))


def field(m):
    return m.b / np.sqrt(np.sum(m.J**2) / m.n)


def blocks(method, size):
    cost = np.zeros(size, dtype=bool)
    if method == 'nov3':
        cost[0] = True
        mixer = np.arange(size) >= 3
    else:
        cost[::2] = True
        mixer = ~cost
    return cost, mixer


def train():
    models = []
    weights = []
    for n, count in ((6,70),(9,70),(12,60)):
        for i in range(count):
            seed, _, ref = records(n,i)
            with np.load(ref) as f:
                models.append(cpu.Model(n,seed,float(f['b']),J=f['J']))
            weights.append(1/(3*count*n))
    fs = np.array([field(m) for m in models])
    center = float(np.average(fs,weights=[w*m.n for w,m in zip(weights,models)]))
    doc = dict(field_center=center,train_counts=[70,70,60],depth=L)
    for method in METHODS:
        # Previously chosen at N=6,9 using energy only.
        i = 12 if method == 'nov3' else 24
        seed, p, _ = records(9,i)
        stem = p/'runs'/f'bfgs_N9_seed{seed}_L3_{method}'
        k = json.loads(Path(f'{stem}_pack.json').read_text())['selected']['selected_start']
        x = np.array(json.loads(Path(f'{stem}_start{k}.json').read_text())['x'])
        eg = getattr(cpu, f'{method}_energy_grad')
        def mean_energy(x):
            energy, grad = 0., np.zeros_like(x)
            for m,w in zip(models,weights):
                e,g,_ = eg(m,x,L)
                energy += w*e
                grad += w*g
            return energy, grad
        opt = minimize(mean_energy,x,jac=True,method='BFGS',options=dict(maxiter=100,gtol=1e-7))
        frozen = opt.x
        c,mix = blocks(method,len(x))
        def conditional(slopes):
            energy, grad = 0., np.zeros(2)
            for model,w,f in zip(models,weights,fs-center):
                dx = np.stack([f*frozen*c, f*frozen*mix])
                e,g,_ = eg(model,frozen+slopes@dx,L)
                energy += w*e
                grad += w*(dx@g)
            return energy, grad
        adapt = minimize(conditional,np.zeros(2),method='BFGS',jac=True,options=dict(gtol=1e-8))
        doc[method] = dict(frozen=frozen.tolist(),slopes=adapt.x.tolist(),train_energy=opt.fun,
                           conditional_train_energy=adapt.fun,train_seed=seed,
                           freeze_status=opt.message,conditional_status=adapt.message)
        print(method, doc[method],flush=True)
    (OUT/'schedules.json').write_text(json.dumps(doc,indent=2)+'\n')


class BudgetReached(Exception):
    pass


def optimize(m, method, x, tied_gamma=False):
    history = []
    best = None
    def objective(theta):
        nonlocal best
        if len(history) == BUDGET:
            raise BudgetReached
        angles=np.column_stack((np.full(L,theta[0]),theta[1:])).ravel() if tied_gamma else theta
        e,g,v = gradients.energy_grad(m,angles,method,L)
        if tied_gamma:
            g=np.r_[g[::2].sum(),g[1::2]]
        if best is None or e < best[0]:
            best = e,m.fidelity(v)
        history.append(best)
        return e,g
    try:
        minimize(objective,x,method='BFGS',jac=True,options=dict(gtol=1e-10))
    except BudgetReached:
        pass
    return history


def test():
    doc=json.loads((OUT/'schedules.json').read_text())
    runtime.acquire(0,activate=True)
    path=OUT/'per_seed.csv'
    fields=['N','seed','method','schedule','budget','calls','E','F','error_per_spin']
    done=set()
    if path.exists():
        with path.open() as f:
            done={(int(r['N']),int(r['seed']),r['method'],r['schedule'],int(r['budget'])) for r in csv.DictReader(f)}
    with path.open('a') as file:
        writer=csv.DictWriter(file,fieldnames=fields)
        if file.tell()==0:
            writer.writeheader()
        for n,count in ((15,60),(18,60),(21,12),(24,6)):
            for i in range(count):
                seed=831100000+n*1000+i
                expected={(n,seed,method,s,b) for method in METHODS for s,bs in
                          [('frozen',(0,)),('field',(0,5,BUDGET)),('cold',(5,BUDGET))] for b in bs}
                expected.add((n,seed,'nov3','qaoa_like',0))
                if expected <= done:
                    continue
                _,_,ref=records(n,i)
                with np.load(ref) as f:
                    b=float(f['b'])
                    host=cpu.Model(n,seed,b,J=f['J'])
                    built=dict(diags=host.diags,shell=host.shell,groups=host.groups)
                    m=Model(n,seed,b,J=host.J,built=built)
                    del host,built
                    e0=float(f['E0'])
                    m.load_gs(f['gs'],e0)
                    assert m.residual<1e-7 and abs(m.energy(m.gs)-e0)<1e-7
                def save(method,s,b,calls,e,fidelity):
                    if (n,seed,method,s,b) not in done:
                        writer.writerow(dict(N=n,seed=seed,method=method,schedule=s,budget=b,calls=calls,
                                             E=e,F=fidelity,error_per_spin=(e-e0)/n))
                tied=np.array(json.loads((OUT/'qaoa_like.json').read_text())['x'])
                e,v=m.energy_of_params(tied,L,'nov3')
                save('nov3','qaoa_like',0,0,e,m.fidelity(v))
                del v
                for method in METHODS:
                    x=np.array(doc[method]['frozen'])
                    e,v=m.energy_of_params(x,L,method)
                    save(method,'frozen',0,0,e,m.fidelity(v))
                    del v
                    c,mix=blocks(method,len(x))
                    a,b=doc[method]['slopes']
                    pred=x*(1+(field(m)-doc['field_center'])*(a*c+b*mix))
                    for name,start in [('field',pred),('cold',make_start(seed,L,method,1)['x'])]:
                        hist=optimize(m,method,start)
                        if name=='field':
                            save(method,name,0,0,*hist[0])
                        for budget in (5,BUDGET):
                            calls=min(len(hist),budget)
                            save(method,name,budget,calls,*hist[calls-1])
                file.flush()
                del m
                if i%10==0 or n==24:
                    print(n,i,flush=True)
            runtime.free_memory_pool()


if __name__=='__main__':
    {'train':train,'test':test}[sys.argv[1]]()
