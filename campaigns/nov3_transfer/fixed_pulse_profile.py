"""Use a six-spin variable-duration fit to initialize strictly identical cost pulses."""
import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

from field_star import OUT, objective, star, templates, training_data
from production import (
    DEFAULT, Circuits, angles, atomic_npz, covariates, cpu, load_ref, minimize, np,
    ref_to_model, runtime, worker_init, write_json,
)
from qumode_qsk_gpu.kernels import walsh_inplace

FITS = OUT / 'fixed_profile_fits.json'


def linked_cubic(j):
    """Connected order-three pair coefficient in the high-field log wavefunction."""
    square = j @ j
    diagonal = np.diag(square)
    cubic = square @ j - j * (diagonal[:, None] + diagonal[None, :]) + (2/3) * j**3
    np.fill_diagonal(cubic, 0)
    norm = np.linalg.norm(cubic)
    return cubic * (np.linalg.norm(j) / norm) if norm else cubic


def embed_three(x):
    """Realize a short then double-length cost using three identical pulses and an idle mixer."""
    mixers = x[3:9].reshape(2, 3)
    gamma_slope, first_slope, last_slope, edge_exponent = x[9:13]
    return np.r_[2*x[0]/3, 0., 0., mixers[0], np.zeros(3), mixers[1],
                 gamma_slope, first_slope, 0., last_slope, edge_exponent, x[-3:]]


def optimize(fun, start):
    result = minimize(fun, start, method='BFGS', jac=True,
                      options={'maxiter': 400, 'gtol': 1e-7})
    return result.x if result.fun <= fun(start)[0] else start.copy()


def train():
    bundle = json.loads((DEFAULT/'transfer.json').read_text())
    models, powers = training_data(json.loads((DEFAULT/'manifest.json').read_text()))
    stars = [star(m.J)[0] for m in models]
    linked = [cpu._zz_diag(linked_cubic(m.J), 6) for m in models]
    previous = json.loads((OUT/'L2_shallow_fits.json').read_text())
    previous_three = json.loads((OUT/'fits.json').read_text())['fits']['3']['star']['x']
    teacher = np.array(previous['split'][:-1])
    imbalance = previous['split'][-1]
    old_two = np.array(previous['tied'])
    rng = np.random.default_rng(27813)
    fits = {}

    def record(name, depth, basis, x, rho, loss):
        fits[name] = dict(depth=depth, basis=basis, x=x.tolist(), imbalance=float(rho),
                          train_F=float(1-loss))
        print(name, round(1-loss, 7), flush=True)

    for basis, cubes in [('raw', powers[:, 1]), ('linked', linked)]:
        features = np.stack((powers[:, 0], cubes, stars), axis=1)
        tied = objective(2, features, models, bundle)
        free = objective(2, features, models, bundle, split_two_layers=True)
        tied_three = objective(3, features, models, bundle)

        def at_ratio(rho):
            def fun(x):
                val, grad = free(np.r_[x, rho])
                return val, grad[:-1]
            return fun

        if basis == 'raw':
            record('old2', 2, basis, old_two, 0., tied(old_two)[0])
            for name, rho in [('teacher', imbalance), ('flatten', 0.),
                              ('reverse', -imbalance), ('shorter_first', -.40),
                              ('nearer_equal', -.15)]:
                record(name, 2, basis, teacher, rho, at_ratio(rho)(teacher)[0])
            record('old3', 3, basis, np.array(previous_three), 0.,
                   tied_three(np.array(previous_three))[0])
        np.testing.assert_allclose(at_ratio(0.)(teacher)[0], tied(teacher)[0], atol=1e-12)
        # With independent initializations, select every deployed model on six spins only.
        halfway = optimize(at_ratio(imbalance/2), teacher)
        starts = {'teacher_direct': teacher, 'teacher_gradual': halfway, 'old_tied': old_two}
        if basis == 'linked':
            starts['raw_tied_winner'] = np.array(fits['trained2_raw']['x'])
        candidates = {name: optimize(tied, x) for name, x in starts.items()}
        best = min(candidates, key=lambda name: tied(candidates[name])[0])
        x = candidates[best]
        record('trained2_'+basis, 2, basis, x, 0., tied(x)[0])
        fits['trained2_'+basis].update(start=best, training_by_start={
            name: float(1-tied(v)[0]) for name, v in candidates.items()})

        # First train the nearest 1:2 duration ratio. Only its integer-pulse
        # realization with all three durations equal is scored under that name.
        one_two = at_ratio(-1/3)
        constrained = optimize(one_two, teacher)
        embedded = embed_three(constrained)
        np.testing.assert_allclose(tied_three(embedded)[0], one_two(constrained)[0],
                                   atol=2e-13, rtol=0.)
        record('integer3_'+basis, 3, basis, embedded, 0., tied_three(embedded)[0])
        starts = {'idle_middle_mixer': embedded, 'old_tied': np.array(previous_three),
                  'small_middle_mixer': embedded.copy()}
        starts['small_middle_mixer'][6:9] += .04*rng.standard_normal(3)
        if basis == 'linked':
            starts['raw_tied_winner'] = np.array(fits['trained3_raw']['x'])
        candidates = {name: optimize(tied_three, x) for name, x in starts.items()}
        best = min(candidates, key=lambda name: tied_three(candidates[name])[0])
        x = candidates[best]
        record('trained3_'+basis, 3, basis, x, 0., tied_three(x)[0])
        fits['trained3_'+basis].update(start=best, training_by_start={
            name: float(1-tied_three(v)[0]) for name, v in candidates.items()})

    selected = {str(d): max(('trained'+str(d)+'_'+b for b in ('raw','linked')),
                            key=lambda name: fits[name]['train_F']) for d in (2,3)}
    write_json(FITS, dict(selected_on_six=selected, training_cases=len(models), fits=fits))


def score_size(n):
    fits = json.loads(FITS.read_text())['fits']
    bundle = json.loads((DEFAULT/'transfer.json').read_text())
    circ = Circuits(n)
    xp = runtime.xp()
    with np.load(OUT/f'N{n}.npz') as data:
        seeds = data['seeds'].copy()
        raw_ref = data['scores'][:, 1, 3, 0].copy()   # archived L=3 raw plus star
    with (OUT/'two_pulses.csv').open() as stream:
        paired = {int(r['seed']): (float(r['tied_F']),float(r['split_F']))
                  for r in csv.DictReader(stream) if int(r['N']) == n}
    names = list(fits)
    batches = []
    for depth in (2, 3):
        for fixed in (True, False):
            positions = [i for i,name in enumerate(names) if fits[name]['depth'] == depth
                         and (fits[name]['imbalance'] == 0.) == fixed]
            if not positions:
                continue
            coeffs, rhos = [], []
            for i in positions:
                fit = fits[names[i]]
                a, b, s = fit['x'][-3:]
                coeffs.append([a, b if fit['basis']=='raw' else 0.,
                               b if fit['basis']=='linked' else 0., s])
                rhos.append(fit['imbalance'])
            batches.append((depth, fixed, positions, xp.asarray(coeffs), xp.asarray(rhos)[:,None]))
    scores = np.empty((len(seeds), len(names)))
    for row, seed in enumerate(seeds):
        ref = load_ref(DEFAULT,n,int(seed))
        j = ref['J']
        scale = np.linalg.norm(j)/np.sqrt(n)
        mats = [j,*templates(j)[:2],linked_cubic(j)]
        halves = xp.stack([circ.solver.diagonal_for(mat) for mat in mats])
        full = xp.concatenate((halves,halves[:,::-1]),axis=1)
        extras = xp.concatenate((full[1:], xp.asarray(star(j)[0])[None,:]),axis=0)
        half_gs = xp.asarray(ref['gs_even'])
        ground = xp.concatenate((half_gs,half_gs[::-1]))/np.sqrt(2.)
        for depth, fixed, positions, coeffs, rhos in batches:
            rule = bundle['fits'][str(depth)]
            r, edge = covariates(ref_to_model(ref),scale,rule,bundle['edge_bounds'])
            theta = xp.asarray(np.stack([angles(np.array(fits[names[i]]['x'][:-3]),depth,
                                                scale,r,edge,rule['center'])[0] for i in positions]))
            # A single phase vector per model, reused verbatim on every fixed layer.
            action = (-1j*theta[:,0,None]) * (full[0]+coeffs@extras)
            phase = xp.exp(action) if fixed else None
            state = xp.broadcast_to(circ.model.plus, action.shape).copy()
            for ell in range(depth):
                state *= phase if fixed else xp.exp((1+(1-2*ell)*rhos)*action)
                state = walsh_inplace(state,n)
                shell_angle = theta[:,3+3*ell:6+3*ell] @ circ.model.shell.T
                state *= xp.exp(-1j*shell_angle)
                state = walsh_inplace(state,n)
            if row==0:
                np.testing.assert_allclose(xp.asnumpy(xp.sum(abs(state)**2,axis=1)),1.,atol=1e-10)
            scores[row,positions] = xp.asnumpy(abs(state @ ground)**2)
        np.testing.assert_allclose(scores[row,names.index('old3')],raw_ref[row],atol=1e-9,rtol=0.)
        if int(seed) in paired:
            np.testing.assert_allclose(scores[row,[names.index('old2'),names.index('teacher')]],
                                       paired[int(seed)],atol=1e-9,rtol=0.)
    if not np.isfinite(scores).all() or scores.min() < 0 or scores.max() > 1+1e-10:
        raise ValueError('Invalid state fidelity')
    atomic_npz(OUT/f'fixed_profile_N{n}.npz',names=names,seeds=seeds,scores=scores)
    print('Scored', n, len(seeds), flush=True)


def summarize():
    fits = json.loads(FITS.read_text())['fits']
    rows = []
    for n in (12,15):
        with np.load(OUT/f'fixed_profile_N{n}.npz') as record:
            scores, names = record['scores'], record['names'].tolist()
        draws = np.random.default_rng(401+n).integers(len(scores),size=(4000,len(scores)))
        for i,name in enumerate(names):
            model = fits[name]
            baseline = 'old'+str(model['depth'])
            diff = 100*(scores[:,i]-scores[:,names.index(baseline)])
            lo,hi = np.quantile(diff[draws].mean(axis=1),[.025,.975])
            rows.append([n,name,model['depth'],len(scores),100*scores[:,i].mean(),baseline,
                         diff.mean(),lo,hi])
    with (OUT/'fixed_profile_summary.csv').open('w',newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['N','method','cost_calls','cases','mean_fidelity_pct','baseline',
                         'paired_gain_pp','lo95','hi95'])
        writer.writerows(rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['train','score'])
    args = parser.parse_args()
    if args.stage == 'train':
        train()
    else:
        with (ProcessPoolExecutor(1,mp_context=get_context('spawn'),initializer=worker_init,
                                  initargs=(0,)) as a,
              ProcessPoolExecutor(1,mp_context=get_context('spawn'),initializer=worker_init,
                                  initargs=(1,)) as b):
            tasks = [a.submit(score_size,12), b.submit(score_size,15)]
            for task in tasks:
                task.result()
        summarize()
