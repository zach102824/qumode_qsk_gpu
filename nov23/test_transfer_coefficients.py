"""N=6 NOV23 transfer-coefficient training ablations and paired frozen scoring."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

from test_initialization import (
    ROOT, cpu, load_ref, np, objectives, optimize, read, write_json,
)
from extend_depth import DEFAULT, OUT
from expressivity import FixedCost
from field_star import star, templates
from fixed_pulse_profile import linked_cubic
from production import worker_init
from production_reference import ReferenceSolver
from qaoa_matched import EvenQAOA

DEST = Path(__file__).resolve().parent / 'transfer_coefficient_pilot'
BASE = DEST.parent / 'warm_initialization_pilot' / 'mixed_policy_replay.json'
DEPTHS = (1, 3, 6, 8)
SIZES = (6, 12, 24)
RIDGE = .001


def transfer_slice(depth):
    return slice(1 + 3 * depth, -3)


def fit_subset(loss, x, free):
    def partial(v):
        point = x.copy()
        point[free] = v
        value, gradient = loss(point)
        return value, gradient[free]

    run = optimize(partial, x[free])
    point = x.copy()
    point[free] = run['x']
    run.update(x=point.tolist(), train_F=1 - loss(point)[0])
    return run


def fit_depth(depth):
    path = DEST / f'L{depth}.json'
    if path.exists():
        return read(path)
    train, _ = objectives(depth)
    baseline = next(r['winner'] for r in read(BASE) if r['L'] == depth)
    x = np.asarray(baseline['x'])
    ts = transfer_slice(depth)
    np.testing.assert_allclose(1-train(x)[0], baseline['train_F'], atol=2e-10)
    shape_only = np.ones(x.size, dtype=bool)
    shape_only[ts] = False
    zero = x.copy()
    zero[ts] = 0
    fixed = fit_subset(train, zero, shape_only)
    post = fit_subset(train, np.asarray(fixed['x']), ~shape_only)
    staged = optimize(train, np.asarray(post['x']))
    no_kappa_x = x.copy()
    no_kappa_x[-4] = 0
    free = np.ones(x.size, dtype=bool)
    free[-4] = False
    no_kappa = fit_subset(train, no_kappa_x, free)

    def shrink_loss(point):
        value, gradient = train(point)
        response = point[ts]
        gradient[ts] += 2 * RIDGE * response / response.size
        return value + RIDGE * np.mean(response**2), gradient

    shrink = optimize(shrink_loss, x)
    shrink['penalized_objective'] = 1 - shrink['train_F']
    shrink['train_F'] = 1 - train(np.asarray(shrink['x']))[0]
    results = dict(joint=baseline, no_transfer=fixed, transfer_only=post,
                   staged_joint=staged, no_kappa=no_kappa, ridge=shrink)
    write_json(path, results)
    print(f'L={depth}', {k: round(100*v['train_F'], 4) for k, v in results.items()}, flush=True)
    return results


def score_shard(n, seeds, fits, center, edge_stats):
    physical = ReferenceSolver(n)
    xp = physical.xp
    qaoa = EvenQAOA(n, xp)
    nov23 = FixedCost(qaoa, n)
    rows = []
    for seed in seeds:
        ref = load_ref(DEFAULT, n, seed)
        j, field, e0 = ref['J'], float(ref['B']), float(ref['E0'])
        scale = np.linalg.norm(j) / np.sqrt(n)
        mean_edge, low, high = edge_stats
        edge = -np.linalg.eigvalsh(j)[0] / scale
        log_edge = np.log(mean_edge / np.clip(edge, low, high))
        diag = physical.diagonal_for(j)
        generators = xp.stack((diag / scale, physical.diagonal_for(templates(j)[0] / scale),
                               physical.diagonal_for(linked_cubic(j) / scale),
                               xp.asarray(star(j)[0][:qaoa.dim] / scale)))
        gs = xp.asarray(ref['gs_even'])
        for depth, methods in fits.items():
            for name, run in methods.items():
                x = np.asarray(run['x'])
                response = x[transfer_slice(depth)]
                delta = (field / scale) * np.exp(response[-1] * log_edge) - center
                cost = x[0] * (1 + response[0] * delta)
                mixer = x[1:1 + 3 * depth].reshape(depth, 3).copy()
                mixer[:, 0] *= -2
                mixer *= (1 + response[1:-1] * delta)[:, None]
                theta = np.r_[cost * np.r_[1., x[-3:]], mixer.ravel()]
                loss, energy = nov23.evaluate(theta, generators, gs, False,
                                              field=field, physical_diag=diag)
                assert np.isfinite([loss, energy]).all()
                assert -1e-9 <= loss <= 1 + 1e-9 and energy >= e0 - 1e-8
                rows.append([n, seed, depth, name, 1-loss, (energy-e0)/n])
    return rows


def score(fits):
    from field_star import training_data
    models, _ = training_data(read(DEFAULT / 'manifest.json'))
    edges = [-np.linalg.eigvalsh(m.J)[0] for m in models]
    stats = (float(np.mean(edges)), min(edges), max(edges))
    center = float(np.mean([m.b for m in models]))
    ctx = get_context('spawn')
    all_rows = []
    with (ProcessPoolExecutor(1, mp_context=ctx, initializer=worker_init, initargs=(0,)) as a,
          ProcessPoolExecutor(1, mp_context=ctx, initializer=worker_init, initargs=(1,)) as b):
        for n in reversed(SIZES):
            cache = DEST / f'test_N{n}.json'
            if cache.exists():
                rows = read(cache)
            else:
                with np.load(OUT / f'learned_cost_N{n}.npz') as archive:
                    seeds = archive['seeds'].tolist()
                assert len(seeds) == len(set(seeds))
                if n == 6:
                    assert set(seeds).isdisjoint(m.seed for m in models)
                jobs = [p.submit(score_shard, n, seeds[i::2], fits, center, stats)
                        for i, p in enumerate((a, b))]
                rows = sorted(r for job in jobs for r in job.result())
                write_json(cache, rows)
            all_rows.extend(rows)
            print(f'Scored N={n}, {len(rows)} circuit evaluations', flush=True)

    with (DEST / 'summary.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['N', 'L', 'method', 'cases', 'train_F_pct', 'test_F_pct',
                         'error_per_spin', 'gain_vs_joint_pp', 'lo95_pp', 'hi95_pp'])
        for n in SIZES:
            for d, methods in fits.items():
                table = {name: {seed: (f, e) for size, seed, depth, method, f, e in all_rows
                                if (size, depth, method) == (n, d, name)} for name in methods}
                joint = table['joint']
                seeds = sorted(joint)
                ix = np.random.default_rng(231123+n).integers(len(seeds), size=(6000, len(seeds)))
                for name, run in methods.items():
                    assert table[name].keys() == joint.keys()
                    values = np.array([table[name][seed] for seed in seeds])
                    diff = 100 * (values[:, 0] - [joint[seed][0] for seed in seeds])
                    writer.writerow([n, d, name, len(seeds), 100 * run['train_F'],
                                     100 * values[:, 0].mean(), values[:, 1].mean(), diff.mean(),
                                     *np.quantile(diff[ix].mean(1), [.025, .975])])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('train', 'score'))
    args = parser.parse_args()
    DEST.mkdir(exist_ok=True)
    if args.stage == 'train':
        with ProcessPoolExecutor(max_workers=len(DEPTHS)) as pool:
            list(pool.map(fit_depth, DEPTHS))
    else:
        score({d: read(DEST / f'L{d}.json') for d in DEPTHS})


if __name__ == '__main__':
    main()
