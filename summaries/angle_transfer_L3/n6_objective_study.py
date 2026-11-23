"""Six-spin shared schedule training with exact energy and overlap gradients."""
import argparse
import csv
import json
from pathlib import Path

from scipy.linalg import hadamard
from target_ensemble_bfgs import load_model
from training_sizes import OUT, cpu, load, minimize, np
from transfer import runtime

DEPTHS = (3, 5, 6)
TRIALS = ('default', 'joint_energy', 'fidelity', 'mixed', 'layer_fidelity')
MODEL_FILE = OUT / 'n6_objective_fits.json'
RESULTS = OUT / 'n6_objective_test.csv'


def training_data():
    fields = np.random.default_rng(65124).permutation(np.linspace(.35, 1.35, 70))
    models = []
    for i, field in enumerate(fields):
        m, _, _ = load(6, i)
        scale = np.sqrt(np.sum(m.J**2) / 6)
        g = cpu.Model(6, m.seed, field, J=m.J / scale, compute_gs=True)
        assert g.residual < 1e-8
        models.append(g)
    diags = np.stack([m.diags for m in models], axis=1)
    ground = np.stack([m.gs.real for m in models])
    return fields, diags, ground, models[0].shell, models


def schedule(x, delta, depth, layerwise):
    p = 3+3*depth
    slopes = x[p:]
    slopes = np.repeat(slopes[1:] if layerwise else slopes[1:2], 3 if layerwise else 3*depth)
    factors = np.ones((len(delta), p))
    factors[:,0] += delta*x[p]
    factors[:,3:] += delta[:,None]*slopes
    return x[:p]*factors, factors


def loss_function(data, fit, depth, trial, edge_feature=None, log_fidelity=False, angle_scale=None):
    fields, (d0,d1,d2), gs, shell, _ = data
    delta = fields - fit['field_center']
    layerwise = trial=='layer_fidelity'
    p = 3+3*depth
    walsh = hadamard(64).astype(complex)/8
    xsum = np.stack([np.arange(64) ^ (1<<i) for i in range(6)])
    weight = {'joint_energy':0., 'fidelity':1., 'mixed':.5, 'layer_fidelity':1.}[trial]

    def objective(x):
        offset = delta
        if edge_feature is not None:
            ratio_offset = fields * np.exp(x[-1]*edge_feature)
            offset = ratio_offset - fit['field_center']
            x = x[:-1]
        theta, factors = schedule(x,offset,depth,layerwise)
        if angle_scale is not None:
            theta = theta * angle_scale
        gen = d0 + theta[:,1,None]*d1 + theta[:,2,None]*d2
        phase = np.exp(-1j * theta[:,0,None]*gen)
        psi = np.full(gen.shape, .125, dtype=complex)
        cache = []
        for start in range(3,p,3):
            a = psi*phase
            mixer = np.exp(-1j*(theta[:,start:start+3]@shell.T))
            c = (a@walsh)*mixer
            psi = c@walsh
            cache.append((a,c,mixer))
        hpsi = d0*psi-fields[:,None]*psi[:,xsum].sum(axis=1)
        amplitude = (gs*psi).sum(axis=1)
        energy = (psi.conj()*hpsi).sum(axis=1).real/6
        fidelity = abs(amplitude)**2
        if log_fidelity:
            # The epsilon keeps the log and derivative finite for an orthogonal state.
            stabilized = fidelity + 1e-10
            infidelity = -np.log(stabilized)
            amplitude = amplitude / stabilized
        else:
            infidelity = 1-fidelity
        value = ((1-weight)*energy + weight*infidelity).mean()
        adj = (1-weight)*hpsi/6-weight*amplitude[:,None]*gs
        g = np.zeros_like(theta)
        for ell in reversed(range(depth)):
            a,c,mixer = cache[ell]
            adj = adj@walsh
            start = 3+3*ell
            g[:,start:start+3] = 2*(adj.conj()*c).imag@shell
            adj = (adj*mixer.conj())@walsh
            grad_phase = 2*(adj.conj()*a).imag
            g[:,0] += (grad_phase*gen).sum(axis=1)
            g[:,1] += theta[:,0]*(grad_phase*d1).sum(axis=1)
            g[:,2] += theta[:,0]*(grad_phase*d2).sum(axis=1)
            adj *= phase.conj()
        if angle_scale is not None:
            g = g * angle_scale
        slope_cost = np.mean(g[:,0]*offset*x[0])
        slope_mix = (g[:,3:]*offset[:,None]*x[3:p]).mean(axis=0).reshape(depth,3).sum(axis=1)
        grad = np.r_[(g*factors).mean(axis=0),slope_cost,slope_mix if layerwise else slope_mix.sum()]
        if edge_feature is not None:
            dcost = g[:,0]*x[0]*x[p]
            dmix = (g[:,3:]*x[3:p]) @ np.repeat(x[p+1:],3)
            grad = np.r_[grad, np.mean((dcost+dmix)*ratio_offset*edge_feature)]
        return value, grad
    return objective


def train():
    data = training_data()
    fields, _, _, _, models = data
    base = json.loads((OUT/'n6_comparison_depth_fits.json').read_text())
    result = {}
    for depth in DEPTHS:
        doc = base[str(depth)]
        result[depth] = {}
        for trial in TRIALS:
            x = np.r_[doc['frozen'], doc['slopes']]
            if trial == 'layer_fidelity':
                x = np.r_[x[:-1],np.repeat(x[-1],depth)]
            status = 'frozen'
            if trial != 'default':
                objective = loss_function(data,doc,depth,trial)
                v = np.random.default_rng(402).normal(size=len(x))
                eps = 1e-6
                numeric = (objective(x+eps*v)[0]-objective(x-eps*v)[0])/(2*eps)
                value,grad = objective(x)
                np.testing.assert_allclose(grad@v,numeric,atol=2e-7)
                theta,_ = schedule(x,fields-doc['field_center'],depth,trial=='layer_fidelity')
                oracle = []
                for m,t in zip(models,theta):
                    state = m.state(t,depth)
                    w = {'fidelity':1., 'layer_fidelity':1., 'mixed':.5,'joint_energy':0.}[trial]
                    oracle.append((1-w)*m.energy(state)/6+w*(1-m.fidelity(state)))
                np.testing.assert_allclose(value,np.mean(oracle),atol=1e-12)
                opt = minimize(objective,x,jac=True,method='BFGS',
                               options=dict(maxiter=450,gtol=1e-7))
                x,status = opt.x,opt.message
            result[depth][trial] = dict(x=x.tolist(),center=doc['field_center'],status=status)
            print(depth,trial,status,flush=True)
    MODEL_FILE.write_text(json.dumps(result,indent=2)+'\n')


def test(gpu):
    fits = json.loads(MODEL_FILE.read_text())
    if gpu:
        runtime.acquire(0,activate=True)
    with RESULTS.open('w') as dest:
        writer = csv.writer(dest)
        writer.writerow(['N','seed','cohort','depth','trial','F','error_per_spin'])
        for n,indices in [(12,range(60)),(18,range(60)),(21,[*range(12),*range(36,60)])]:
            for i in indices:
                model,scale = load_model(n,i,gpu,ground=True)
                for depth in DEPTHS:
                    for trial in TRIALS:
                        doc = fits[str(depth)][trial]
                        delta = np.array([model.b/scale-doc['center']])
                        theta,_ = schedule(np.array(doc['x']),delta,depth,trial=='layer_fidelity')
                        theta[0,0] /= scale
                        state = model.state(theta[0],depth)
                        writer.writerow([n,model.seed,'additional' if n==21 and i>=36 else 'original',
                                         depth,trial,model.fidelity(state),(model.energy(state)-model.e0)/n])
                        del state
                del model
                dest.flush()
            print('Scored',n,flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('train','test'))
    parser.add_argument('--gpu',action='store_true')
    args = parser.parse_args()
    if args.action=='train':
        train()
    else:
        test(args.gpu)
