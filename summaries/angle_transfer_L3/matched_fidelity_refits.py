"""Compare N=6 mean-fidelity training and target-size mean-fidelity refits."""
import argparse
import csv
import json

from shallow_spectral_refit_comparison import fit_shallow
from target_ensemble_bfgs import COUNTS, OUT, TRAIN, cpu, gradients, load_model, minimize, np, runtime

MAXITER = 35
FITS = OUT/'matched_fidelity_transfer_fits.json'


def prepare():
    shallow = json.loads((OUT/'shallow_spectral_fits.json').read_text())
    fits = shallow['fits']
    four, bounds = fit_shallow((4,))
    np.testing.assert_allclose(bounds,shallow['edge_bounds'])
    fits['4'] = four[4]
    spectral = json.loads((OUT/'n6_spectral_fits.json').read_text())
    fits.update({l:spectral[l] for l in ('5','6')})
    expanded = json.loads((OUT/'n6_spectral_coverage_fits.json').read_text())
    fits['3'] = expanded['3']
    FITS.write_text(json.dumps({'fits':fits,'edge_bounds':bounds},indent=2)+'\n')


def covariates(model,scale,fit,bounds):
    edge = -np.linalg.eigvalsh(model.J)[0]/scale
    if bounds is not None:
        edge = np.clip(edge,*bounds)
    return model.b/scale,np.log(fit['edge_mean']/edge)


def angles(x, depth, scale, r, log_edge, center):
    p=3+3*depth
    base=x[:p]
    slopes=np.r_[x[p],0.,0.,np.repeat(x[p+1:-1],3)]
    field=r*np.exp(x[-1]*log_edge)
    delta=field-center
    factors=1+slopes*delta
    factors[0]/=scale
    return base*factors,factors,slopes,field,delta


def optimize(ensemble,depth,fit,bounds,gpu,*,maxiter=MAXITER,callback=None):
    evaluate=gradients.nov3_infidelity_grad if gpu else cpu.nov3_infidelity_grad
    cov=[covariates(m,s,fit,bounds) for m,s in ensemble]
    x0=np.r_[fit['x'],fit['k']]
    p=3+3*depth
    best=(np.inf,x0)

    def objective(x):
        nonlocal best
        loss=0.
        grad=np.zeros_like(x)
        for (model,scale),(r,log_edge) in zip(ensemble,cov,strict=True):
            theta,factors,slopes,field,delta=angles(x,depth,scale,r,log_edge,fit['center'])
            value,g,_=evaluate(model,theta,depth)
            loss+=value
            grad[:p]+=g*factors
            grad[p]+=g[0]*x[0]*delta/scale
            grad[p+1:-1]+=(g[3:]*x[3:p]).reshape(depth,3).sum(axis=1)*delta
            response=x[:p]*slopes
            response[0]/=scale
            grad[-1]+=(g@response)*field*log_edge
        loss/=len(ensemble)
        if loss<best[0]:
            best=(loss,x.copy())
        return loss,grad/len(ensemble)

    initial,gradient=objective(x0)
    v=np.random.default_rng(2029).normal(size=len(x0))
    eps=1e-6
    np.testing.assert_allclose(gradient@v,(objective(x0+eps*v)[0]-objective(x0-eps*v)[0])/(2*eps),atol=2e-7)
    best=(initial,x0)
    result=minimize(objective,x0,jac=True,method='BFGS',callback=callback,
                    options=dict(maxiter=maxiter,gtol=1e-6))
    return best[1],dict(initial_loss=initial,final_loss=best[0],iterations=result.nit,
                        evaluations=result.nfev,grad_inf=float(np.linalg.norm(result.jac,ord=np.inf)),
                        converged=bool(result.success),status=str(result.message))


def test(sizes,gpu):
    if gpu:
        runtime.acquire(0,activate=True)
    catalog=json.loads(FITS.read_text())
    fits=catalog['fits']
    for n in sizes:
        ensemble=[load_model(n,i,gpu,ground=True) for i in TRAIN]
        refits={}
        for depth in range(1,7):
            fit=fits[str(depth)]
            bounds=None if depth==3 else catalog['edge_bounds']
            x,status=optimize(ensemble,depth,fit,bounds,gpu)
            refits[depth]=dict(parameters=x.tolist(),**status)
            print(n,depth,status,flush=True)
        del ensemble
        (OUT/f'matched_fidelity_n{n}_fit.json').write_text(json.dumps(refits,indent=2)+'\n')
        with (OUT/f'matched_fidelity_n{n}_scores.csv').open('w') as dst:
            w=csv.writer(dst)
            w.writerow(['N','L','seed','transfer_F','refit_F'])
            for i in range(COUNTS[n]):
                if i in TRAIN:
                    continue
                model,scale=load_model(n,i,gpu,ground=True)
                for depth,d in refits.items():
                    fit=fits[str(depth)]
                    bounds=None if depth==3 else catalog['edge_bounds']
                    r,edge=covariates(model,scale,fit,bounds)
                    vals=[]
                    for x in (np.r_[fit['x'],fit['k']],np.array(d['parameters'])):
                        theta,*_=angles(x,depth,scale,r,edge,fit['center'])
                        vals.append(model.fidelity(model.state(theta,depth)))
                    w.writerow([n,depth,model.seed,*vals])
                del model
            print('Score complete',n,flush=True)
        if gpu:
            runtime.free_memory_pool()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('sizes',nargs='*',type=int,metavar='N')
    parser.add_argument('--prepare',action='store_true')
    parser.add_argument('--gpu',action='store_true')
    args=parser.parse_args()
    if args.prepare:
        prepare()
    else:
        if not args.sizes or any(n not in COUNTS for n in args.sizes):
            parser.error(f"Supply one or more sizes from {tuple(COUNTS)}")
        test(args.sizes,args.gpu)
