"""Learn layerwise cost directions on six spins and compress them to one fixed gate."""
import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

from fixed_pulse_profile import FITS, linked_cubic, optimize
from field_star import OUT, objective, star, templates, training_data
from production import (DEFAULT, Circuits, angles, atomic_npz, covariates, cpu, load_ref,
                        np, ref_to_model, runtime, worker_init, write_json)
from qaoa_matched import valid_cases
from qumode_qsk_gpu.kernels import walsh_inplace
from scipy.linalg import hadamard

PROFILE = OUT/'learned_cost_profiles.json'
SAMPLES = {6: 1000, 9: 1000, 12: 1000, 15: 1000, 18: 100, 21: 32, 24: 12}


def unpack(p, depth, kind):
    if kind == 'duration':
        gamma = p[:depth]
        direction = np.r_[1.,p[depth:depth+3]]
        cost = gamma[:,None]*direction
        controls = p[depth+3:]
    else:
        cost = p[:4*depth].reshape(depth,4)
        controls = p[4*depth:]
    return cost, controls


def from_tied(x, depth):
    p = 3+3*depth
    return np.r_[np.full(depth,x[0]), x[-3:], x[3:p],x[p:-3]]


def as_tied(q, controls):
    shared = q.mean(axis=0)
    if abs(shared[0]) < 1e-8:
        raise ValueError('Mean cost has a vanishing J coefficient')
    return np.r_[shared[0],0.,0.,controls,shared[1:]/shared[0]]


def make_loss(depth, kind, diags, ground, shell, fields, edges, center):
    h = hadamard(64).astype(complex)/8
    def loss(p):
        q, ctrl = unpack(p,depth,kind)
        base = ctrl[:3*depth].reshape(depth,3)
        gslope = ctrl[3*depth]
        slopes = ctrl[3*depth+1:-1]
        field = fields*np.exp(ctrl[-1]*edges)
        delta = field-center
        action_scale = 1+gslope*delta
        psi = np.full(ground.shape,.125+0j)
        history=[]
        for ell in range(depth):
            diag = np.einsum('stk,t->sk',diags,q[ell])
            phase = np.exp(-1j*action_scale[:,None]*diag)
            a = psi*phase
            b = (1+slopes[ell]*delta[:,None])*base[ell]
            shell_phase = np.exp(-1j*b@shell.T)
            c = (a@h)*shell_phase
            psi = c@h
            history.append((diag,phase,a,shell_phase,c))
        overlap = (psi*ground).sum(axis=1)
        adj = -overlap[:,None]*ground
        dq = np.empty_like(q)
        dbase = np.empty_like(base)
        dslopes = np.empty_like(slopes)
        dgslope = 0.
        ddelta = np.zeros_like(delta)
        for ell in reversed(range(depth)):
            diag,phase,a,shell_phase,c = history[ell]
            adj = adj@h
            db = 2*(adj.conj()*c).imag@shell
            response = db@base[ell]
            dbase[ell] = ((1+slopes[ell]*delta[:,None])*db).mean(axis=0)
            dslopes[ell] = (response*delta).mean()
            ddelta += response*slopes[ell]
            adj = (adj*shell_phase.conj())@h
            da = 2*(adj.conj()*a).imag
            dq[ell] = np.einsum('sk,stk->t',da*action_scale[:,None],diags)/len(delta)
            response = (da*diag).sum(axis=1)
            dgslope += (response*delta).mean()
            ddelta += response*gslope
            adj *= phase.conj()
        if kind == 'duration':
            dcost = np.r_[dq@np.r_[1.,p[depth:depth+3]],p[:depth]@dq[:,1:]]
        else:
            dcost = dq.ravel()
        return 1-(abs(overlap)**2).mean(), np.r_[dcost,dbase.ravel(),dgslope,dslopes,
                                                  (ddelta*field*edges).mean()]
    return loss


def train_depth(depth):
    bundle = json.loads((DEFAULT/'transfer.json').read_text())
    models,powers = training_data(json.loads((DEFAULT/'manifest.json').read_text()))
    rule = bundle['fits'][str(depth)]
    fields,edges = np.array([covariates(m,1.,rule,bundle['edge_bounds']) for m in models]).T
    diags = np.stack([[m.diags[0],pw[0],cpu._zz_diag(linked_cubic(m.J),6),star(m.J)[0]]
                      for m,pw in zip(models,powers)])
    ground = np.stack([m.gs.real for m in models])
    fixed_loss = objective(depth,diags[:,1:,:],models,bundle)
    raw_file = json.loads((OUT/'fits.json').read_text())['fits']
    if depth in (2,3):
        saved = json.loads(FITS.read_text())['fits']
        fixed_x = np.array(saved['trained'+str(depth)+'_linked']['x'])
    else:
        raw = np.array(raw_file[str(depth)]['star']['x'])
        fixed_x = optimize(fixed_loss,raw)
    initial = from_tied(fixed_x,depth)
    rng = np.random.default_rng(701+depth)
    result = {}
    gram = np.einsum('stk,suk->tu',diags,diags)/(len(models)*64)

    def record(kind,q,ctrl,loss):
        overlap = q@gram@q.T
        strength = np.sqrt(np.diag(overlap))
        eig = np.linalg.eigvalsh(overlap)
        result[kind] = dict(q=q.tolist(), controls=ctrl.tolist(), training_F=float(1-loss),
                            relative_strength=(strength/strength.mean()).tolist(),
                            cosines=(overlap/np.outer(strength,strength)).tolist(),
                            rank_one_fraction=float(eig[-1]/eig.sum()))

    q,ctrl = unpack(initial,depth,'duration')
    record('fixed_before',q,ctrl,fixed_loss(fixed_x)[0])
    if depth==1:
        result['fixed'] = result['fixed_before']
        return depth,result

    dur = make_loss(depth,'duration',diags,ground,models[0].shell,fields,edges,rule['center'])
    full = make_loss(depth,'full',diags,ground,models[0].shell,fields,edges,rule['center'])
    def check(loss,x):
        v = rng.normal(size=len(x))
        finite = (loss(x+1e-6*v)[0]-loss(x-1e-6*v)[0])/2e-6
        np.testing.assert_allclose(finite,loss(x)[1]@v,atol=5e-7,rtol=1e-6)
    check(dur,initial)
    np.testing.assert_allclose(dur(initial)[0],fixed_loss(fixed_x)[0],atol=2e-12,rtol=0.)
    ramp = initial.copy()
    ramp[:depth] *= np.linspace(.7,1.3,depth)
    starts = [initial,ramp]
    if depth==2:
        archive = json.loads((OUT/'L2_shallow_fits.json').read_text())['split']
        alt = from_tied(np.array(archive[:-1]),2)
        alt[:2] *= [1+archive[-1],1-archive[-1]]
        starts.append(alt)
    best = min((optimize(dur,x) for x in starts),key=lambda x:dur(x)[0])
    q,ctrl = unpack(best,depth,'duration')
    record('duration',q,ctrl,dur(best)[0])
    initial_full = np.r_[q.ravel(),ctrl]
    np.testing.assert_allclose(full(initial_full)[0],dur(best)[0],atol=1e-12,rtol=0.)
    check(full,initial_full)
    best_full = min((optimize(full,x) for x in (initial_full,initial_full+.035*rng.normal(
        size=len(initial_full)))),key=lambda x:full(x)[0])
    q,ctrl = unpack(best_full,depth,'full')
    record('full',q,ctrl,full(best_full)[0])
    # Compression uses the arithmetic mean of the actual generator coefficients,
    # including duration. Reoptimize every allowed shared parameter on N=6.
    avg = as_tied(q,ctrl)
    q0,ctrl0 = unpack(from_tied(avg,depth),depth,'duration')
    record('flat_full',q0,ctrl0,fixed_loss(avg)[0])
    compressed = optimize(fixed_loss,avg)
    winner = min((fixed_x,compressed),key=lambda x:fixed_loss(x)[0])
    q0,ctrl0 = unpack(from_tied(winner,depth),depth,'duration')
    record('fixed',q0,ctrl0,fixed_loss(winner)[0])
    result['fixed']['compressed_training_F'] = float(1-fixed_loss(compressed)[0])
    result['fixed']['selected_start'] = 'shared' if winner is fixed_x else 'compressed'
    print('Trained N=6',depth,{k: round(v['training_F'],5) for k,v in result.items()},flush=True)
    return depth,result


def test_seeds(n):
    if n in (12,15):
        with np.load(OUT/f'N{n}.npz') as data:
            return data['seeds']
    plan = json.loads((DEFAULT/'manifest.json').read_text())
    plan['cohorts'][str(n)]['top_up'] = json.loads((DEFAULT/'top_up_seeds.json').read_text())[str(n)]
    seeds = [seed for _,seed in valid_cases(DEFAULT,n,plan)]
    return np.sort(np.random.default_rng(48102+n).choice(seeds,SAMPLES[n],replace=False))


def score_size(n, raw_cubic=False):
    cases = test_seeds(n)
    profiles = json.loads(PROFILE.read_text())
    bundle = json.loads((DEFAULT/'transfer.json').read_text())
    if raw_cubic and n in (12,15):
        with (np.load(OUT/f'N{n}.npz') as archive,
              np.load(OUT/f'fixed_profile_N{n}.npz') as two):
            np.testing.assert_array_equal(cases,two['seeds'])
            np.testing.assert_array_equal(cases,archive['seeds'])
            star_id=archive['methods'].tolist().index('star')
            col = {d: archive['scores'][:,i,star_id,0] for i,d in enumerate(archive['depths'])}
            col[2]=two['scores'][:,two['names'].tolist().index('old2')]
            depths=(1,2,3,6)
            atomic_npz(OUT/f'raw_cost_N{n}.npz',seeds=cases,names=[f'L{d}_fixed' for d in depths],
                       scores=np.column_stack([col[d] for d in depths]))
        return
    circ = Circuits(n)
    xp = runtime.xp()
    data = []
    for d in (1,2,3,6):
        if raw_cubic:
            if d==2:
                fit=json.loads((OUT/'L2_shallow_fits.json').read_text())['tied']
            else:
                fit=json.loads((OUT/'fits.json').read_text())['fits'][str(d)]['star']['x']
            q,ctrl = unpack(from_tied(np.array(fit),d),d,'duration')
            data.append((d,'fixed',xp.asarray(q),ctrl))
            continue
        layer = profiles[str(d)]
        if n<=15:
            labels = ['fixed'] if d==1 else ['fixed','duration','full','flat_full']
        else:
            labels = ['fixed'] if d==1 else ['fixed','duration','full'] if d==2 else ['fixed']
        for label in labels:
            row = layer[label]
            if label in ('fixed','flat_full'):
                np.testing.assert_array_equal(row['q'],np.tile(row['q'][0],(d,1)))
            data.append((d,label,xp.asarray(row['q']),np.array(row['controls'])))
    scores = np.empty((len(cases),len(data)))
    for i,seed in enumerate(cases):
        ref = load_ref(DEFAULT,n,int(seed))
        j = ref['J']
        scale = np.linalg.norm(j)/np.sqrt(n)
        k2 = j@j
        np.fill_diagonal(k2,0.)
        k2 *= np.linalg.norm(j)/np.linalg.norm(k2)
        cubic = templates(j)[1] if raw_cubic else linked_cubic(j)
        half = xp.stack([circ.solver.diagonal_for(m) for m in (j,k2,cubic)])
        diags = xp.concatenate((xp.concatenate((half,half[:,::-1]),axis=1),
                                xp.asarray(star(j)[0])[None,:]),axis=0)
        hgs = xp.asarray(ref['gs_even'])
        gs = xp.concatenate((hgs,hgs[::-1]))/np.sqrt(2.)
        for position,(d,label,q,controls) in enumerate(data):
            rule=bundle['fits'][str(d)]
            r,edge = covariates(ref_to_model(ref),scale,rule,bundle['edge_bounds'])
            theta = angles(np.r_[1.,0.,0.,controls],d,scale,r,edge,rule['center'])[0]
            fixed = label in ('fixed','flat_full')
            phase = xp.exp((-1j*theta[0])*(q[0]@diags)) if fixed else None
            psi = circ.model.plus.copy()[None,:]
            for ell,beta in enumerate(theta[3:].reshape(d,3)):
                psi *= phase if fixed else xp.exp((-1j*theta[0])*(q[ell]@diags))
                psi = walsh_inplace(psi,n)
                psi *= xp.exp(-1j*(xp.asarray(beta)@circ.model.shell.T))
                psi = walsh_inplace(psi,n)
            scores[i,position] = float(abs(psi[0]@gs)**2)
            if i==0:
                np.testing.assert_allclose(float(xp.linalg.norm(psi)),1.,atol=1e-10,rtol=0.)
        if (i+1)%250==0:
            print('Scored',n,i+1,'of',len(cases),flush=True)
    names = [f'L{d}_{kind}' for d,kind,*_ in data]
    if not np.isfinite(scores).all() or scores.min()<0 or scores.max()>1+1e-10:
        raise ValueError('Invalid fidelity')
    if n in (12,15) and not raw_cubic:
        with np.load(OUT/f'fixed_profile_N{n}.npz') as ref:
            np.testing.assert_array_equal(cases,ref['seeds'])
            for d in (2,3):
                before = profiles[str(d)]['fixed_before']['training_F']
                if abs(before-profiles[str(d)]['fixed']['training_F'])<1e-12:
                    ix = ref['names'].tolist().index('trained'+str(d)+'_linked')
                    np.testing.assert_allclose(scores[:,names.index(f'L{d}_fixed')],
                                               ref['scores'][:,ix],atol=2e-6,rtol=0.)
    prefix = 'raw_cost' if raw_cubic else 'learned_cost'
    atomic_npz(OUT/f'{prefix}_N{n}.npz',names=names,seeds=cases,scores=scores)
    print('Finished N=',n,len(cases),flush=True)


def summarize():
    with (OUT/'learned_cost_summary.csv').open('w',newline='') as stream:
        w = csv.writer(stream)
        w.writerow(['N','cost_calls','kind','cases','mean_fidelity_pct','paired_gain_vs_fixed_pp',
                    'gain_lo95','gain_hi95'])
        for n in SAMPLES:
            path = OUT/f'learned_cost_N{n}.npz'
            if not path.exists():
                continue
            with np.load(path) as record:
                scores,names,seeds = 100*record['scores'],record['names'].tolist(),record['seeds']
            draws = np.random.default_rng(721+n).integers(len(scores),size=(4000,len(scores)))
            for i,name in enumerate(names):
                prefix,kind = name.split('_',1)
                g = scores[:,i]-scores[:,names.index(prefix+'_fixed')]
                w.writerow([n,int(prefix[1:]),kind,len(scores),scores[:,i].mean(),g.mean(),
                            *np.quantile(g[draws].mean(axis=1),[.025,.975])])
            raw_path=OUT/f'raw_cost_N{n}.npz'
            if raw_path.exists():
                with np.load(raw_path) as raw:
                    np.testing.assert_array_equal(seeds,raw['seeds'])
                    for i,name in enumerate(raw['names'].tolist()):
                        values=100*raw['scores'][:,i]
                        g=values-scores[:,names.index(name)]
                        w.writerow([n,int(name.split('_')[0][1:]),'raw_cubic_fixed',len(values),
                                    values.mean(),g.mean(),*np.quantile(g[draws].mean(axis=1),[.025,.975])])


def profile_geometry():
    """Measure the angle between layer generators using only the supplied couplings."""
    profiles = json.loads(PROFILE.read_text())
    train = json.loads((DEFAULT/'manifest.json').read_text())['training']
    with (OUT/'layer_geometry.csv').open('w',newline='') as stream:
        out = csv.writer(stream)
        out.writerow(['N','instances','L','kind','layer','relative_RMS_action',
                      'shared_direction_fraction','smallest_layer_cosine'])
        for n in SAMPLES:
            seeds = [entry['seed'] for entry in train] if n==6 else test_seeds(n)
            gram = np.zeros((4,4))
            ij = np.triu_indices(n,1)
            for seed in seeds:
                if n==6:
                    j = cpu.make_J(6,seed)
                else:
                    with np.load(DEFAULT/'references'/f'N{n}'/f'{seed}.npz') as record:
                        j = record['J']
                k2 = (j@j)[ij]
                cols = np.column_stack((j[ij],k2,linked_cubic(j)[ij]))
                cols /= np.linalg.norm(cols,axis=0)
                gram[:3,:3] += cols.T@cols
            # Distinct Walsh orders are orthogonal. The star norm matches the pair norm.
            gram[:3,:3] /= len(seeds)
            gram[3,3] = 1.
            for d in (2,3,6):
                for name in ('duration','full'):
                    q = np.array(profiles[str(d)][name]['q'])
                    products = q@gram@q.T
                    strengths = np.sqrt(np.diag(products))
                    eigen = np.linalg.eigvalsh(products)
                    share = eigen[-1]/eigen.sum()
                    cosine = np.min(products/np.outer(strengths,strengths))
                    strengths /= strengths.mean()
                    if n==6:
                        np.testing.assert_allclose(strengths, profiles[str(d)][name]['relative_strength'],
                                                   atol=1e-11)
                    for i,strength in enumerate(strengths):
                        out.writerow([n,len(seeds),d,name,i+1,strength,share,cosine])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['train','score','raw','summarize','geometry'])
    parser.add_argument('--sizes',type=int,nargs='+',choices=list(SAMPLES),default=list(SAMPLES))
    args = parser.parse_args()
    if args.stage=='train':
        with ProcessPoolExecutor(4,mp_context=get_context('spawn')) as pool:
            write_json(PROFILE,dict(pool.map(train_depth,(1,2,3,6))))
    elif args.stage in ('score','raw'):
        with (ProcessPoolExecutor(1,mp_context=get_context('spawn'),initializer=worker_init,
                                  initargs=(0,)) as a,
              ProcessPoolExecutor(1,mp_context=get_context('spawn'),initializer=worker_init,
                                  initargs=(1,)) as b):
            tasks=[(a,b)[i%2].submit(score_size,n,args.stage=='raw') for i,n in enumerate(args.sizes)]
            for task in tasks:
                task.result()
        summarize()
    elif args.stage=='geometry':
        profile_geometry()
    else:
        summarize()
