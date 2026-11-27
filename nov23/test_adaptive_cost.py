"""Test instance-dependent relative weights in NOV23's shared cost pulse."""
import argparse
import csv
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

from compare_transfer import DEFAULT, DEST as FROZEN, DEVICES, audit_gradient, basis, best
from compare_transfer import features, linked_cubic, load_ref, nov_angles, np, objective
from compare_transfer import optimize, parameter_adapter, read, scoring_circuits, templates
from compare_transfer import training_data, transfer_slice, worker_init, write_json
from polynomial_cost import weight_offset
from score_n27 import OUT as N27_SCORES, SOURCE as N27_REFERENCE, star_in_even_sector

DEST = Path(__file__).resolve().parent / 'adaptive_cost_pilot'
DEPTHS = (1, 3, 8)
SIZES = (12, 24, 27)
VARIANTS = {'K2': (0,), 'all': (0, 1, 2)}
ANCHORED_DEST = DEST.with_name('anchored_cost_pilot')
ANCHORED_VARIANTS = {'linear': (0, 1, 2), 'bounded': (0, 1, 2)}


def fit(depth, name, starts, plan, config):
    ids = VARIANTS[name]
    models, powers = training_data(plan)
    generators = basis(models, powers)
    bundle = dict(fits={str(depth): config}, edge_bounds=config['edge_bounds'])
    fixed = parameter_adapter(depth)(objective(depth, generators, models, bundle))
    loss = parameter_adapter(depth, len(ids))(
        objective(depth, generators, models, bundle, weight_slopes=ids))
    x0 = np.asarray(starts[0]['x0'])
    x = np.r_[x0, np.zeros(len(ids))]
    f, g = loss(x)
    f0, g0 = fixed(x0)
    np.testing.assert_equal(f, f0)
    np.testing.assert_allclose(g[:len(x0)], g0, atol=1e-13, rtol=0)
    audit_gradient(loss, x)
    runs = [dict(start_id=r['start_id'], **optimize(loss, np.r_[r['x0'], np.zeros(len(ids))]))
            for r in starts]
    winner = best(runs)
    write_json(DEST / f'{name}_L{depth}.json', dict(winner=winner, runs=runs))
    print(name, depth, winner['train_F'], flush=True)


def train():
    plan = read(FROZEN / 'manifest.json')
    config = read(FROZEN / 'winners.json')['config']
    with ProcessPoolExecutor(6) as pool:
        jobs = []
        for depth in DEPTHS:
            starts = [r for r in read(FROZEN / f'training_L{depth}.json') if r['model']=='nov23']
            assert len(starts)==16
            jobs.extend(pool.submit(fit, depth, name, starts, plan, config) for name in VARIANTS)
        for job in jobs:
            job.result()


def train_anchored():
    frozen = read(FROZEN / 'winners.json')
    config = frozen['config']
    models, powers = training_data(read(FROZEN / 'manifest.json'))
    generators = basis(models, powers)
    fields = np.array([features(model.J, model.b, config)[1:] for model in models])
    r, log_edge = fields.T
    for depth in DEPTHS:
        base = np.asarray(frozen['depths'][str(depth)]['nov23']['x'])
        delta = r * np.exp(base[transfer_slice(depth)][-1] * log_edge) - config['center']
        bundle = dict(fits={str(depth): config}, edge_bounds=config['edge_bounds'])
        fixed = parameter_adapter(depth)(objective(depth, generators, models, bundle))
        fixed_loss, _ = fixed(base)
        for name, ids in ANCHORED_VARIANTS.items():
            width = float(np.median(abs(delta))) if name == 'bounded' else None
            loss = parameter_adapter(depth, len(ids))(objective(
                depth, generators, models, bundle, weight_slopes=ids, weight_width=width))

            def slopes_only(slopes):
                value, gradient = loss(np.r_[base, slopes])
                return value, gradient[-len(ids):]

            zero = np.zeros(len(ids))
            np.testing.assert_equal(slopes_only(zero)[0], fixed_loss)
            audit_gradient(loss, np.r_[base, zero])
            winner = optimize(slopes_only, zero)
            winner['x'] = np.r_[base, winner['x']].tolist()
            write_json(ANCHORED_DEST / f'{name}_L{depth}.json',
                       dict(winner=winner, width=width, fixed_train_F=1-fixed_loss))
            print(name, depth, winner['train_F'], width, flush=True)


def archive(n):
    p = (N27_SCORES if n == 27 else FROZEN) / 'scores.csv'
    with p.open(newline='') as stream:
        return {(int(r['seed']), int(r['L'])):
                (float(r['nov23_F_pct'])/100 if n==27 else float(r['nov23_fidelity']),
                 float(r['nov23_energy_error_per_spin']))
                for r in csv.DictReader(stream) if int(r['N'])==n and int(r['L']) in DEPTHS}


def worker(n, seeds, fits, baseline, path, variants):
    physical, qaoa, nov23 = scoring_circuits(n)
    xp = physical.xp
    rows = []
    for i, seed in enumerate(seeds):
        if n == 27:
            with np.load(N27_REFERENCE / 'references' / f'{seed}.npz', allow_pickle=False) as f:
                ref = {key:f[key] for key in ('J', 'B', 'E0', 'gs_even', 'valid_peak')}
        else:
            ref = load_ref(DEFAULT, n, seed)
        assert bool(ref['valid_peak'])
        j, field, e0 = ref['J'], float(ref['B']), float(ref['E0'])
        config = fits['config']
        scale, r, edge = features(j, field, config)
        diag = physical.diagonal_for(j)
        ground = xp.asarray(ref['gs_even'])
        gen = xp.stack((diag/scale, physical.diagonal_for(templates(j)[0]/scale),
                        physical.diagonal_for(linked_cubic(j)/scale),
                        star_in_even_sector(j, xp)/scale))
        for depth in DEPTHS:
            base_f, base_e = baseline[seed, depth]
            for name, ids in (*variants.items(), ('fixed', ())):
                if name == 'fixed' and i != 0:
                    continue
                fit = fits['depths'][str(depth)][name]
                full = np.asarray(fit['x'])
                x = full[:-len(ids)] if ids else full
                theta = nov_angles(x, depth, r, edge, config['center'])
                if ids:
                    response = x[transfer_slice(depth)]
                    delta = r*np.exp(response[-1]*edge) - config['center']
                    theta[np.array(ids)+1] += theta[0]*weight_offset(delta, fit.get('width'))*full[-len(ids):]
                loss, energy = nov23.evaluate(theta, gen, ground, False,
                                              field=field, physical_diag=diag)
                f, e = 1-loss, (energy-e0)/n
                assert np.isfinite([f,e]).all() and e>=-1e-8 and -1e-9<=f<=1+1e-9
                if name == 'fixed':
                    np.testing.assert_allclose([f,e], [base_f,base_e], atol=2e-10, rtol=0)
                else:
                    rows.append([n,seed,depth,name,f,e,base_f,base_e])
        if (i+1)%25==0:
            print(n,path.stem,i+1,len(seeds),flush=True)
    write_json(path, rows)


def score(dest, variants):
    frozen = read(FROZEN / 'winners.json')
    fits = dict(config=frozen['config'], depths={})
    for depth in DEPTHS:
        fit = {'fixed': frozen['depths'][str(depth)]['nov23']}
        for name in variants:
            result = read(dest / f'{name}_L{depth}.json')
            fit[name] = dict(x=result['winner']['x'], width=result.get('width'))
        fits['depths'][str(depth)] = fit
    rows = []
    ctx = get_context('spawn')
    with (ProcessPoolExecutor(1, mp_context=ctx, initializer=worker_init, initargs=(DEVICES[0],)) as a,
          ProcessPoolExecutor(1, mp_context=ctx, initializer=worker_init, initargs=(DEVICES[1],)) as b):
        for n in SIZES:
            baseline = archive(n)
            seeds = sorted({s for s,_ in baseline})
            paths = [dest/f'N{n}_{i}.json' for i in range(2)]
            jobs = [pool.submit(worker, n, seeds[i::2], fits,
                                {key:v for key,v in baseline.items() if key[0] in seeds[i::2]}, paths[i], variants)
                    for i,pool in enumerate((a,b)) if not paths[i].exists()]
            for job in jobs:
                job.result()
            group = [r for p in paths for r in read(p)]
            assert len(group)==len(seeds)*len(DEPTHS)*len(variants)
            rows.extend(group)
            print('Finished',n,len(seeds),flush=True)

    with (dest/'scores.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['N','seed','L','variant','fidelity','energy_error_per_spin',
                    'fixed_fidelity','fixed_energy_error_per_spin'])
        w.writerows(sorted(rows))
    groups=defaultdict(list)
    for n,seed,d,name,*metrics in rows:
        groups[n,d,name].append(metrics)
    with (dest/'summary.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['N','L','variant','cases','fidelity_pct','fixed_fidelity_pct',
                    'delta_fidelity_pp','lo95_pp','hi95_pp','energy_error_per_spin','fixed_energy_error_per_spin'])
        for (n,d,name),values in sorted(groups.items()):
            x=np.asarray(values)
            fidelity,energy,base_f,base_e=x.mean(0)
            delta=100*(x[:,0]-x[:,2])
            draws=np.random.default_rng([231129,n,d]).integers(len(x),size=(10000,len(x)))
            w.writerow([n,d,name,len(x),100*fidelity,100*base_f,delta.mean(),
                        *np.quantile(delta[draws].mean(1),[.025,.975]),energy,base_e])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('train','score'))
    p.add_argument('--anchored', action='store_true')
    args = p.parse_args()
    dest = ANCHORED_DEST if args.anchored else DEST
    dest.mkdir(exist_ok=True)
    if args.stage == 'train':
        (train_anchored if args.anchored else train)()
    else:
        score(dest, ANCHORED_VARIANTS if args.anchored else VARIANTS)
