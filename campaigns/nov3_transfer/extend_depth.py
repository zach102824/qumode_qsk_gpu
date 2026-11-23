"""Extend the paired four-spin vs QAOA comparison without replacing archived runs."""
import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

from compare_fixed_qaoa import QAOA
from expressivity import DRAW, LARGE_MAXITER, FixedCost, fit, starts
from field_star import OUT, objective, star, templates, training_data
from fixed_pulse_profile import linked_cubic
from fixed_qaoa_energy import fixed_rules
from production import (DEFAULT, SIZES, angles, atomic_npz, covariates, cpu,
                        load_ref, minimize, np, ref_to_model, worker_init, write_json)
from production_reference import ReferenceSolver
from qaoa_matched import EvenQAOA, angles as qaoa_angles, features, train_transfer

DEPTHS = (7, 8)
DEST = OUT / 'depth78'


def read(path):
    return json.loads(path.read_text())


def train():
    plan = read(DEFAULT / 'manifest.json')
    bundle = read(DEFAULT / 'transfer.json')
    config = read(QAOA / 'config.json')
    for depth in DEPTHS:
        bundle['fits'][str(depth)] = bundle['fits']['6']
    path = DEST / 'fixed_fits.json'
    fits = read(path) if path.exists() else {}
    models, powers = training_data(plan)
    basis = np.stack([(p[0], cpu._zz_diag(linked_cubic(m.J), 6), star(m.J)[0])
                      for m, p in zip(models, powers)])
    previous = fixed_rules()[-1]
    for depth in DEPTHS:
        key = str(depth)
        if key not in fits:
            old = (len(previous) - 8) // 4
            p = 3 + 3 * old
            positions = np.linspace(0, old - 1, depth)
            mixes = np.stack([np.interp(positions, np.arange(old), col)
                              for col in previous[3:p].reshape(old, 3).T], axis=1)
            guess = np.r_[previous[:3], mixes.ravel(), previous[p],
                          np.interp(positions, np.arange(old), previous[p+1:-4]), previous[-4:]]
            rng = np.random.default_rng(57001 + depth)
            loss = objective(depth, basis, models, bundle)
            direction = np.random.default_rng(depth).normal(size=guess.size)
            fd = (loss(guess + 1e-6 * direction)[0] - loss(guess - 1e-6 * direction)[0]) / 2e-6
            np.testing.assert_allclose(loss(guess)[1] @ direction, fd, atol=5e-7, rtol=1e-6)
            candidates = [guess, *[guess + sigma * rng.normal(size=guess.size)
                                   for sigma in (.04, .08, .12, .20)]]
            results = [minimize(loss, x, jac=True, method='BFGS',
                                options={'maxiter': 400, 'gtol': 1e-7}) for x in candidates]
            best = min(results, key=lambda x: x.fun)
            fits[key] = {'x': best.x.tolist(), 'train_F': 1 - float(best.fun),
                         'iterations': int(best.nit)}
            write_json(path, fits)
            print('Fixed-cost training', depth, fits[key]['train_F'], flush=True)
        previous = np.asarray(fits[key]['x'])
    qfits = train_transfer(DEST, plan, config, depths=DEPTHS)
    return fits, qfits, bundle, config


def score(n, seeds, fits, qfits, bundle, config, instance_seeds):
    solver = ReferenceSolver(n)
    xp = solver.xp
    qaoa = EvenQAOA(n, xp)
    fixed = FixedCost(qaoa, n)
    rows = []
    for seed in seeds:
        path = DEST / 'cases' / f'N{n}' / f'{seed}.json'
        records = read(path) if path.exists() else {}
        if all(str(d) in records and (seed not in instance_seeds or 'fit' in records[str(d)])
               for d in DEPTHS):
            rows.append(records)
            continue
        ref = load_ref(DEFAULT, n, seed)
        j, b, e0 = ref['J'], float(ref['B']), float(ref['E0'])
        scale = np.linalg.norm(j) / np.sqrt(n)
        ground = xp.asarray(ref['gs_even'])
        diag = solver.diagonal_for(j)
        second = templates(j)[0]
        generators = xp.stack((diag / scale, solver.diagonal_for(second / scale),
                               solver.diagonal_for(linked_cubic(j) / scale),
                               xp.asarray(star(j)[0][:qaoa.dim] / scale)))
        for d in DEPTHS:
            key = str(d)
            if key in records and (seed not in instance_seeds or 'fit' in records[key]):
                continue
            rule = bundle['fits'][key]
            r, edge = covariates(ref_to_model(ref), scale, rule, bundle['edge_bounds'])
            x = np.asarray(fits[key]['x'])
            theta = angles(x[:-3], d, scale, r, edge, rule['center'])[0]
            xf = np.r_[theta[0] * scale * np.r_[1., x[-3:]], theta[3:]]
            xq = qaoa_angles(np.asarray(qfits[key]['x']), d, *features(j, b, config),
                             config['center'])[0]

            def measure(f, q):
                loss, fe = fixed.evaluate(f, generators, ground, False, field=b, physical_diag=diag)
                fq, qe = qaoa.evaluate(q[None], diag, ground, False, transverse_field=b)
                values = [1 - loss, float(fq[0]), fe - e0, float(qe[0]) - e0]
                assert np.isfinite(values).all() and min(values[2:]) > -1e-8
                assert min(values[:2]) >= 0 and max(values[:2]) < 1 + 1e-9
                return values

            record = records.setdefault(key, {})
            record['transfer'] = measure(xf, xq)
            if seed in instance_seeds:
                def fixed_loss(x):
                    return fixed.evaluate(x, generators, ground)

                def qaoa_loss(x):
                    theta = x.copy()
                    theta[::2] /= scale
                    loss, grad = qaoa.evaluate(theta[None], diag, ground, True)
                    grad = xp.asnumpy(grad[0])
                    grad[::2] /= scale
                    return float(loss[0]), grad

                scaled_q = xq.copy()
                scaled_q[::2] *= scale
                if seed == instance_seeds[0]:
                    rng = np.random.default_rng([DRAW, n, d])
                    for loss, base in ((fixed_loss, xf), (qaoa_loss, scaled_q)):
                        point = base + rng.normal(0, .08, base.size)
                        direction = rng.normal(size=base.size)
                        fd = (loss(point + 1e-6 * direction)[0]
                              - loss(point - 1e-6 * direction)[0]) / 2e-6
                        np.testing.assert_allclose(loss(point)[1] @ direction, fd,
                                                   atol=6e-7, rtol=1e-6)
                results = {kind: fit(loss, starts(base, np.random.default_rng([DRAW, seed, d, k]),
                                                 kind, d), LARGE_MAXITER)
                           for k, (kind, loss, base) in enumerate([
                               ('fixed', fixed_loss, xf), ('qaoa', qaoa_loss, scaled_q)])}
                optimized_q = np.asarray(results['qaoa']['best']['x'])
                optimized_q[::2] /= scale
                vals = measure(np.asarray(results['fixed']['best']['x']), optimized_q)
                np.testing.assert_allclose(vals[:2],
                                           [results[k]['best']['F'] for k in ('fixed', 'qaoa')],
                                           atol=2e-8, rtol=0)
                record['fit'] = vals
                record['optimizer'] = results
                print('Per-instance BFGS finished', n, seed, d, flush=True)
            write_json(path, records)
        rows.append(records)
    print('Scored shard', n, len(seeds), flush=True)
    return rows


def summarize(shards):
    with (DEST / 'summary.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['N', 'L', 'mode', 'cases', 'fixed_F_pct', 'qaoa_F_pct',
                         'gain_pp', 'lo95_pp', 'hi95_pp', 'fixed_error_per_spin',
                         'qaoa_error_per_spin'])
        for n, records in sorted(shards.items()):
            for d in DEPTHS:
                for mode in ('transfer', 'fit'):
                    values = np.asarray([r[str(d)][mode] for r in records if mode in r[str(d)]])
                    if len(values) == 0:
                        continue
                    f = 100 * values[:, :2]
                    gain = f[:, 0] - f[:, 1]
                    draws = np.random.default_rng(777+n).integers(len(gain), size=(6000, len(gain)))
                    writer.writerow([n, d, mode, len(f), *f.mean(0), gain.mean(),
                                     *np.quantile(gain[draws].mean(1), [.025, .975]),
                                     *(values[:, 2:].mean(0) / n)])
    combine_tables()


def combine_tables():
    def rows(path):
        with path.open(newline='') as stream:
            return list(csv.DictReader(stream))

    extra = rows(DEST / 'summary.csv')
    fidelity = rows(OUT / 'fixed_vs_qaoa.csv')
    energy = rows(OUT / 'fixed_vs_qaoa_energy.csv')
    instance = rows(OUT / 'per_instance_bfgs' / 'fidelity_energy_summary.csv')
    expansions = {
        'transfer_fidelity_L1-L8.csv': (
            ('N', 'L', 'cases', 'fixed_F_pct', 'qaoa_F_pct'),
            [[r[k] for k in ('N', 'L', 'cases', 'linked_F_pct', 'qaoa_transfer_F_pct')]
             for r in fidelity], 'transfer'),
        'transfer_energy_L1-L8.csv': (
            ('N', 'L', 'cases', 'fixed_error_per_spin', 'qaoa_error_per_spin'),
            [[r[k] for k in ('N', 'L', 'cases', 'fixed_error_per_spin', 'qaoa_error_per_spin')]
             for r in energy], 'transfer'),
        'target_bfgs_through_L8.csv': (
            ('N', 'L', 'cases', 'fixed_F_pct', 'qaoa_F_pct',
             'fixed_error_per_spin', 'qaoa_error_per_spin'),
            [[r[k] for k in ('N', 'L', 'cases', 'fixed_F_pct', 'qaoa_F_pct',
                             'fixed_error_per_spin', 'qaoa_error_per_spin')]
             for r in instance if int(r['N']) in (21, 24)], 'fit'),
    }
    for name, (header, original, mode) in expansions.items():
        added = [[r[k] for k in header] for r in extra if r['mode'] == mode]
        if not added:
            continue
        with (DEST / name).open('w', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(header)
            writer.writerows(sorted(original + added, key=lambda r: (int(r[0]), int(r[1]))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('train', 'transfer', 'instances'))
    stage = parser.parse_args().stage
    DEST.mkdir(exist_ok=True)
    fits, qfits, bundle, config = train()
    if stage == 'train':
        return
    design = read(OUT / 'per_instance_bfgs' / 'large' / 'design.json')['samples']
    datasets = {}
    for n in SIZES:
        with np.load(OUT / f'learned_cost_N{n}.npz') as data:
            datasets[n] = data['seeds'].tolist()
    ctx = get_context('spawn')
    with (ProcessPoolExecutor(1, mp_context=ctx, initializer=worker_init, initargs=(0,)) as first,
          ProcessPoolExecutor(1, mp_context=ctx, initializer=worker_init, initargs=(1,)) as second):
        for n in reversed(SIZES):
            seeds = datasets[n]
            wanted = design.get(str(n), []) if stage == 'instances' else []
            if stage == 'instances' and not wanted:
                continue
            jobs = [pool.submit(score, n, (wanted if wanted else seeds)[i::2],
                                fits, qfits, bundle, config, wanted)
                    for i, pool in enumerate((first, second))]
            for job in jobs:
                job.result()
    summarize({n: [read(DEST / 'cases' / f'N{n}' / f'{seed}.json') for seed in seeds]
               for n, seeds in datasets.items()})


if __name__ == '__main__':
    main()
