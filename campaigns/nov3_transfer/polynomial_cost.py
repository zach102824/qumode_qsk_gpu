"""Exploratory polynomial pair-coupling transfer with the original shared Nov3 shell."""
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

from production import (DEFAULT, Circuits, angles, atomic_npz, covariates, cpu, distributed,
                        load_ref, minimize, np, ref_to_model, runtime, score_file, worker_init, write_json)
from qaoa_matched import valid_cases
from scipy.linalg import hadamard

OUT = DEFAULT.parent / 'nov3_polynomial_cost'
DEPTHS = (1, 3, 6)
SIZES = (6, 12, 15)
VARIANTS = {'K':(0,), 'raw3':(0,1), 'raw4':(0,1,2), 'res3':(0,3), 'res4':(0,3,4)}


def templates(j):
    """Residual directions are orthogonal under the upper-triangle inner product."""
    idx = np.triu_indices(len(j), 1)
    target = np.linalg.norm(j[idx])
    def normalized(mat):
        mat = mat.copy()
        np.fill_diagonal(mat, 0)
        length = np.linalg.norm(mat[idx])
        return mat * (target / length) if length > 1e-12*target else np.zeros_like(mat)
    raw = [normalized(np.linalg.matrix_power(j, p)) for p in (2,3,4)]
    basis = [j]
    residual = []
    for term in raw:
        v = term.copy()
        for prev in basis:
            v -= (v[idx] @ prev[idx]) / target**2 * prev
        basis.append(normalized(v))
        residual.append(basis[-1])
    return raw + residual[1:]


def training_data(plan):
    models, extra = [], []
    for item in plan['training']:
        j = cpu.make_J(6,item['seed'])
        j /= np.linalg.norm(j)/np.sqrt(6)
        m = cpu.Model(6,item['seed'],item['normalized_field'],J=j,compute_gs=True)
        models.append(m)
        extra.append([cpu._zz_diag(t,6) for t in templates(j)])
    return models,np.asarray(extra)


def weight_offset(delta, width):
    return delta if width is None else width * np.tanh(delta / width)


def objective(d, features, models, bundle, *, split_two_layers=False, weight_slopes=(),
              weight_width=None):
    if split_two_layers and d != 2:
        raise ValueError("A pulse split requires exactly two layers")
    rule = bundle['fits'][str(d)]
    j = np.stack([m.diags[0] for m in models])
    gs = np.stack([m.gs.real for m in models])
    r, log_edge = np.array([covariates(m,1.,rule,bundle['edge_bounds']) for m in models]).T
    h = hadamard(64).astype(complex)/8
    shell = models[0].shell
    p = 3+3*d
    coeff_start = p+d+2
    coeff_end = coeff_start + features.shape[1]
    if weight_slopes:
        adaptive = features[:, weight_slopes, :]
    # x uses the archived Nov3 layout with two unused template slots, followed by polynomial weights.
    def loss(x):
        field = r*np.exp(x[p+d+1]*log_edge)
        delta = field-rule['center']
        gamma = x[0]*(1+x[p]*delta)
        base = x[3:p].reshape(d,3)
        mix_slopes = x[p+1:p+1+d]
        coeff = x[coeff_start:coeff_end]
        gen = j + np.einsum('skt,k->st', features, coeff)
        if weight_slopes:
            offset = weight_offset(delta, weight_width)
            shape_response = np.einsum('skt,k->st', adaptive, x[coeff_end:coeff_end+len(weight_slopes)])
            gen += offset[:, None]*shape_response
        phase = np.exp(-1j*gamma[:,None]*gen) if not split_two_layers else None
        psi = np.full(j.shape,.125,dtype=complex)
        cache=[]
        for ell in range(d):
            factor = 1 + (1-2*ell)*x[-1] if split_two_layers else 1.
            if split_two_layers:
                phase = np.exp(-1j*factor*gamma[:,None]*gen)
            b = (1+mix_slopes[ell]*delta[:,None])*base[ell]
            mphase = np.exp(-1j*b@shell.T)
            a = psi*phase
            c = (a@h)*mphase
            cache.append((a,c,mphase,phase,factor))
            psi = c@h
        overlap=(psi*gs).sum(axis=1)
        adj=-overlap[:,None]*gs
        grad=np.zeros_like(x)
        ddelta=np.zeros(len(models))
        for ell in reversed(range(d)):
            a,c,mphase,phase,factor=cache[ell]
            adj=adj@h
            gb=2*(adj.conj()*c).imag@shell
            response=gb@base[ell]
            grad[3+3*ell:6+3*ell]=((1+mix_slopes[ell]*delta[:,None])*gb).mean(axis=0)
            grad[p+1+ell]=(response*delta).mean()
            ddelta+=response*mix_slopes[ell]
            adj=(adj*mphase.conj())@h
            gen_grad=2*(adj.conj()*a).imag
            if split_two_layers:
                grad[-1] += (1-2*ell)*np.mean((gen_grad*gen).sum(axis=1)*gamma)
            gen_grad *= factor
            gg=(gen_grad*gen).sum(axis=1)
            grad[0]+=(gg*(1+x[p]*delta)).mean()
            grad[p]+=(gg*x[0]*delta).mean()
            ddelta+=gg*x[0]*x[p]
            cost_grad = gen_grad*gamma[:, None]
            grad[coeff_start:coeff_end] += np.einsum('st,skt->k', cost_grad, features)/len(models)
            if weight_slopes:
                offset_derivative = 1 if weight_width is None else 1 - (offset / weight_width)**2
                ddelta += offset_derivative * (cost_grad*shape_response).sum(axis=1)
                grad[coeff_end:coeff_end+len(weight_slopes)] += np.einsum(
                    'st,skt->k', cost_grad*offset[:, None], adaptive)/len(models)
            adj*=phase.conj()
        grad[p+d+1]=(ddelta*field*log_edge).mean()
        return 1-(abs(overlap)**2).mean(),grad
    return loss


def train(plan,bundle):
    path=OUT/'fits.json'
    fits=json.loads(path.read_text()) if path.exists() else {}
    models,extra=training_data(plan)
    for d in DEPTHS:
        layer=fits.setdefault(str(d),{})
        src=bundle['fits'][str(d)]
        original=np.r_[src['x'],src['k']]
        for label, ids in VARIANTS.items():
            if label in layer:
                continue
            obj=objective(d,extra[:,ids,:],models,bundle)
            baseline=np.r_[original,original[1],np.zeros(len(ids)-1)]
            baseline[1:3]=0
            parent={'raw3':'K','raw4':'raw3','res3':'K','res4':'res3'}.get(label)
            warm=np.r_[layer[parent]['x'],0.] if parent else baseline
            rng=np.random.default_rng(731+d)
            eps=1e-6
            direction=rng.normal(size=len(warm))
            num=(obj(warm+eps*direction)[0]-obj(warm-eps*direction)[0])/(2*eps)
            np.testing.assert_allclose(obj(warm)[1]@direction,num,atol=2e-7)
            starts=[warm,baseline+.035*rng.normal(size=len(warm)),warm+.09*rng.normal(size=len(warm))]
            results=[minimize(obj,s,jac=True,method='BFGS',options={'maxiter':400,'gtol':1e-7}) for s in starts]
            best=min(results,key=lambda opt:opt.fun)
            x=best.x if best.fun <= obj(warm)[0] else warm
            layer[label]=dict(x=x.tolist(),train_F=1-obj(x)[0],iterations=[int(opt.nit) for opt in results])
            write_json(path,fits)
            print(d,label,layer[label]['train_F'],flush=True)
    return fits


def score(n,cases,bundle,fits):
    circ=Circuits(n)
    xp=runtime.xp()
    for cohort,seed in cases:
        path=OUT/'scores'/f'N{n}'/f'{seed}.npz'
        if path.exists():
            continue
        ref=load_ref(DEFAULT,n,seed)
        model=circ.bind(circ.upload(circ.compact(ref)))
        original_diags=list(model.diags)
        j=ref['J']
        scale=np.linalg.norm(j)/np.sqrt(n)
        features=[]
        for mat in templates(j):
            part=circ.solver.diagonal_for(mat)
            features.append(xp.concatenate((part,part[::-1])))
        with np.load(score_file(DEFAULT,cohort,n,seed)) as data:
            archived_f=data['fidelities'].reshape(6,2)[:,0]
            archived_e=data['error_per_spin'].reshape(6,2)[:,0]*n
        assert bool(xp.allclose(features[0],original_diags[1],atol=1e-10))
        scores=[]
        for d in DEPTHS:
            src=bundle['fits'][str(d)]
            r,le=covariates(ref_to_model(ref),scale,src,bundle['edge_bounds'])
            model.diags=original_diags
            theta=angles(np.r_[src['x'],src['k']],d,scale,r,le,src['center'])[0]
            energy,psi=model.energy_of_params(theta,d)
            np.testing.assert_allclose([model.fidelity(psi),energy-model.e0],[archived_f[d-1],archived_e[d-1]],atol=1e-8)
            row=[[archived_f[d-1],archived_e[d-1]]]
            for label,ids in VARIANTS.items():
                x=np.array(fits[str(d)][label]['x'])
                theta=angles(x[:-len(ids)],d,scale,r,le,src['center'])[0]
                correction=sum(c*features[i] for c,i in zip(x[-len(ids):],ids))
                model.diags=[original_diags[0],correction,original_diags[2]]
                theta[1:3]=[1.,0.]
                energy,psi=model.energy_of_params(theta,d)
                row.append([model.fidelity(psi),energy-model.e0])
            scores.append(row)
        scores=np.asarray(scores)
        assert np.isfinite(scores).all() and scores[:,:,1].min()>-1e-8
        atomic_npz(path,scores=scores)
    runtime.free_memory_pool()


def main():
    OUT.mkdir(exist_ok=True)
    plan=json.loads((DEFAULT/'manifest.json').read_text())
    for n,seeds in json.loads((DEFAULT/'top_up_seeds.json').read_text()).items():
        plan['cohorts'][n]['top_up']=seeds
    bundle=json.loads((DEFAULT/'transfer.json').read_text())
    fits=train(plan,bundle)
    rows=[]
    with (ProcessPoolExecutor(1,mp_context=get_context('spawn'),initializer=worker_init,initargs=(0,)) as a,
          ProcessPoolExecutor(1,mp_context=get_context('spawn'),initializer=worker_init,initargs=(1,)) as b):
        for n in SIZES:
            cases=valid_cases(DEFAULT,n,plan)
            distributed((a,b),score,[(n,cases[i::2],bundle,fits) for i in range(2)])
            values=[]
            for _,seed in cases:
                with np.load(OUT/'scores'/f'N{n}'/f'{seed}.npz') as saved:
                    values.append(saved['scores'])
            values=np.stack(values)
            draws=np.random.default_rng(621+n).integers(len(cases),size=(4000,len(cases)))
            for k,d in enumerate(DEPTHS):
                for i,label in enumerate(('original',*VARIANTS)):
                    f=100*values[:,k,i,0]
                    delta=f-100*values[:,k,1,0]
                    lo,hi=np.quantile(delta[draws].mean(axis=1),[.025,.975])
                    rows.append([n,d,label,len(cases),f.mean(),values[:,k,i,1].mean(),delta.mean(),lo,hi])
            with (OUT/'summary.csv').open('w',newline='') as stream:
                w=csv.writer(stream)
                w.writerow(['N','L','model','cases','fidelity_pct','total_energy_error','gain_vs_K_pp','lower95','upper95'])
                w.writerows(rows)
            print('scored',n,flush=True)


if __name__=='__main__':
    main()
