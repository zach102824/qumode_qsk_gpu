"""Matched NOV23 and QAOA transfer benchmark on the archived production cohorts."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

from test_initialization import basis, initial, objective, optimize, parameter_adapter, read, training_data
from test_warm_initialization import append_layer, best
from test_transfer_coefficients import transfer_slice
from expressivity import FixedCost
from field_star import OUT, star, templates
from fixed_pulse_profile import linked_cubic
from production import DEFAULT, DEVICES, cpu, load_ref, np, worker_init, write_json
from production_reference import ReferenceSolver
from qaoa_matched import EvenQAOA, angles, features, small_training, valid_cases

DEST = Path(__file__).resolve().parent / 'comparison'
DEPTHS = range(1, 9)
COUNTS = {6: 1000, 9: 1000, 12: 1000, 15: 1000, 18: 100, 21: 100, 24: 100}
MODELS = ('nov23', 'qaoa')


def manifest():
    plan = read(DEFAULT / 'manifest.json')
    top_up = read(DEFAULT / 'top_up_seeds.json')
    seeds = {}
    for n, count in COUNTS.items():
        plan['cohorts'][str(n)]['top_up'] = top_up[str(n)]
        pool = {seed for _, seed in valid_cases(DEFAULT, n, plan)}
        with np.load(OUT / f'learned_cost_N{n}.npz', allow_pickle=False) as record:
            archived = set(record['seeds'].tolist())
        assert archived <= pool and len(archived) <= count
        if len(archived) < count:
            chosen = np.random.default_rng(48102 + n).choice(
                sorted(pool - archived), count - len(archived), replace=False)
            archived.update(chosen.tolist())
        assert all((DEFAULT / 'references' / f'N{n}' / f'{seed}.npz').is_file()
                   for seed in archived)
        seeds[str(n)] = sorted(archived)
    assert set(seeds['6']).isdisjoint(row['seed'] for row in plan['training'])
    return dict(training=plan['training'], test_seeds=seeds, depths=list(DEPTHS),
                models=list(MODELS), starts=16, max_iterations=500, gtol=1e-7,
                tie_tolerance=1e-10, start_seed=23112026, bootstrap_resamples=10000,
                references=str(DEFAULT), archived_seeds=str(OUT))


def start_parameters(depth, start_id, parents):
    if parents is None or start_id < 12:
        mixer_noise = .10 if depth > 1 and start_id in (8, 9) else 0.
        transfer_noise = .10 if depth > 1 and start_id in (10, 11) else 0.
        nov = initial(depth, start_id, (0., mixer_noise, transfer_noise))
        rng = np.random.default_rng(np.random.SeedSequence([23112026, depth, start_id]))
        gamma = rng.normal(0, .40, depth)
        beta = rng.normal(0, .40, depth)
        qaoa = np.r_[np.column_stack((gamma, beta)).ravel(), nov[transfer_slice(depth)]]
        np.testing.assert_array_equal(beta, nov[1:1+3*depth:3])
        assert gamma[0] == nov[0]
        return nov, qaoa

    nov = append_layer(parents['nov23'], depth, start_id, 'mixer' if start_id % 2 else 'zero')
    rng = np.random.default_rng(np.random.SeedSequence([23112026, depth, start_id]))
    beta, gamma = rng.normal(0, .20, 2)
    assert beta == nov[1 + 3*(depth-1)]
    parent = parents['qaoa']
    split = 2 * (depth - 1)
    qaoa = np.r_[parent[:split], gamma, beta, parent[split:-1], 0., parent[-1]]
    return nov, qaoa


def config_from(models):
    edges = [-np.linalg.eigvalsh(m.J)[0] for m in models]
    return dict(center=float(np.mean([m.b for m in models])),
                edge_mean=float(np.mean(edges)), edge_bounds=[min(edges), max(edges)])


def audit_gradient(loss, x):
    rng = np.random.default_rng(722 + len(x))
    x = x + rng.normal(0, .08, len(x))
    eps = 1e-6
    finite = [(loss(x + v)[0] - loss(x - v)[0]) / (2 * eps)
              for v in eps * np.eye(x.size)]
    np.testing.assert_allclose(loss(x)[1], finite, atol=4e-8, rtol=3e-5)


def fit_batch(depth, jobs, plan, config):
    models, powers = training_data(plan)
    bundle = dict(fits={str(depth): config}, edge_bounds=config['edge_bounds'])
    nov_loss = parameter_adapter(depth)(objective(depth, basis(models, powers), models, bundle))
    qaoa_loss = small_training(plan, config)
    losses = {'nov23': nov_loss, 'qaoa': lambda x: qaoa_loss(x, depth)}
    rows = []
    for name, i, x in jobs:
        loss = losses[name]
        if i == 0:
            audit_gradient(loss, x)
        result = optimize(loss, x)
        assert np.isfinite(result['train_F'])
        rows.append(dict(model=name, start_id=i, **result))
    return rows


def train(plan):
    config = config_from(training_data(plan)[0])
    parents = None
    winners = {}
    with ProcessPoolExecutor(max_workers=8) as pool:
        for depth in DEPTHS:
            path = DEST / f'training_L{depth}.json'
            params = [start_parameters(depth, i, parents) for i in range(16)]
            jobs = [(name, i, pair[j]) for i, pair in enumerate(params)
                    for j, name in enumerate(MODELS)]
            if path.exists():
                rows = read(path)
            else:
                futures = [pool.submit(fit_batch, depth, jobs[i::8], plan, config) for i in range(8)]
                rows = sorted((r for task in futures for r in task.result()),
                              key=lambda r: (r['start_id'], r['model']))
                write_json(path, rows)
            by_key = {(r['model'], r['start_id']): r for r in rows}
            assert len(rows) == len(by_key) == len(jobs)
            for name, i, x in jobs:
                np.testing.assert_array_equal(by_key[name, i]['x0'], x)
            winners[str(depth)] = {name: best([by_key[name, i] for i in range(16)])
                                   for name in MODELS}
            parents = {name: np.array(r['x']) for name, r in winners[str(depth)].items()}
            print(f'L={depth} training fidelity',
                  {name: round(r['train_F'], 8) for name, r in winners[str(depth)].items()},
                  flush=True)
    write_json(DEST / 'winners.json', dict(config=config, depths=winners))


def nov_angles(x, depth, r, log_edge, center):
    response = x[transfer_slice(depth)]
    delta = r * np.exp(response[-1] * log_edge) - center
    cost = x[0] * (1 + response[0] * delta)
    mixer = x[1:1+3*depth].reshape(depth, 3).copy()
    mixer[:, 0] *= -2
    mixer *= (1 + response[1:-1] * delta)[:, None]
    return np.r_[cost * np.r_[1., x[-3:]], mixer.ravel()]


def audit_states(qaoa, nov23, diag, generators, ground, ref, scale):
    xp = qaoa.xp
    depth = 3
    a, b = start_parameters(depth, 0, None)
    b[:2*depth:2] = a[0] / scale
    theta = nov_angles(a, depth, 0., 0., 0.)
    qaoa.evaluate(b[None, :2*depth], diag, ground, False)
    qs = qaoa.final_state.copy()
    nov23.evaluate(theta, generators, ground, False)
    ns = qaoa.final_state
    np.testing.assert_allclose(float(abs(xp.vdot(qs, ns))), 1., atol=1e-12)

    model = cpu.Model(6, int(ref['seed']), float(ref['B']), J=ref['J'])
    _, _, full_qaoa = cpu.qaoa_energy_grad(model, b[:2*depth], depth)
    np.testing.assert_allclose(xp.asnumpy(qs[0]), np.sqrt(2) * full_qaoa[:qaoa.dim], atol=1e-12)

    # Compare a nontrivial NOV23 schedule with all extra terms active.
    a = initial(depth, 0, (.15, .1, .1))
    theta = nov_angles(a, depth, .7, .2, .8)
    nov23.evaluate(theta, generators, ground, False)
    full_generators = np.r_[model.diags[0][None, :], basis([model])[0]] / scale
    cost = np.exp(-1j * (theta[:4] @ full_generators))
    from scipy.linalg import hadamard
    walsh = hadamard(64) / 8
    state = np.full(64, .125, dtype=complex)
    for beta in theta[4:].reshape(depth, 3):
        state = (((state * cost) @ walsh) * np.exp(-1j * (model.shell @ beta))) @ walsh
    np.testing.assert_allclose(xp.asnumpy(qaoa.final_state[0]),
                               np.sqrt(2) * state[:qaoa.dim], atol=1e-12)


def scoring_circuits(n):
    physical = ReferenceSolver(n)
    xp = physical.xp
    qaoa = EvenQAOA(n, xp)
    nov23 = FixedCost(qaoa, n)
    original_transform = qaoa.transform

    def capture(state):
        qaoa.final_state = original_transform(state)
        return qaoa.final_state

    qaoa.transform = capture
    return physical, qaoa, nov23


def score_pair(n, depth, qaoa, nov23, ref_data, frozen):
    field, e0, scale, r, log_edge, ground, diag, generators = ref_data
    xp = qaoa.xp
    config = frozen['config']
    schedules = frozen['depths'][str(depth)]
    theta = nov_angles(np.asarray(schedules['nov23']['x']), depth,
                       r, log_edge, config['center'])
    loss, en = nov23.evaluate(theta, generators, ground, False,
                              field=field, physical_diag=diag)
    norm_nov = xp.vdot(qaoa.final_state, qaoa.final_state).real
    theta = angles(np.asarray(schedules['qaoa']['x']), depth, np.asarray(scale),
                   r, log_edge, config['center'])[0]
    fq, eq = qaoa.evaluate(theta[None, :], diag, ground, False, transverse_field=field)
    norm_qaoa = xp.vdot(qaoa.final_state, qaoa.final_state).real
    values = [1-loss, float(fq[0]), (en-e0)/n, (float(eq[0])-e0)/n]
    assert np.isfinite(values).all()
    assert all(-1e-9 <= f <= 1 + 1e-9 for f in values[:2]) and min(values[2:]) >= -1e-8
    np.testing.assert_allclose([float(norm_nov), float(norm_qaoa)], 1., atol=1e-10, rtol=0)
    return values


def score_shard(n, seeds, frozen, path):
    if path.exists():
        return
    physical, qaoa, nov23 = scoring_circuits(n)
    xp = physical.xp
    rows = []
    config = frozen['config']
    for index, seed in enumerate(seeds):
        ref = load_ref(DEFAULT, n, seed)
        assert bool(ref['gpu_verified']) and bool(ref['valid_peak'])
        j, field, e0 = ref['J'], float(ref['B']), float(ref['E0'])
        scale, r, log_edge = features(j, field, config)
        ground = xp.asarray(ref['gs_even'])
        diag = physical.diagonal_for(j)
        generators = xp.stack((diag / scale, physical.diagonal_for(templates(j)[0] / scale),
                               physical.diagonal_for(linked_cubic(j) / scale),
                               xp.asarray(star(j)[0][:qaoa.dim] / scale)))
        if n == 6 and index == 0:
            audit_states(qaoa, nov23, diag, generators, ground, ref, scale)
        ref_data = (field, e0, scale, r, log_edge, ground, diag, generators)
        for depth in DEPTHS:
            values = score_pair(n, depth, qaoa, nov23, ref_data, frozen)
            rows.append([n, seed, depth, *values])
        if (index + 1) % 25 == 0:
            print(f'N={n} {path.stem} scored {index+1}/{len(seeds)}', flush=True)
    write_json(path, rows)


def score(plan):
    frozen = read(DEST / 'winners.json')
    ctx = get_context('spawn')
    rows = []
    with (ProcessPoolExecutor(1, mp_context=ctx, initializer=worker_init, initargs=(DEVICES[0],)) as a,
          ProcessPoolExecutor(1, mp_context=ctx, initializer=worker_init, initargs=(DEVICES[1],)) as b):
        # Complete the N=6 full-state and parity checks before launching larger sizes.
        for n in COUNTS:
            seeds = plan['test_seeds'][str(n)]
            paths = [DEST / 'score_shards' / f'N{n}_{i}.json' for i in range(2)]
            jobs = [pool.submit(score_shard, n, seeds[i::2], frozen, paths[i])
                    for i, pool in enumerate((a, b))]
            for i, job in enumerate(jobs):
                job.result()
                shard = read(paths[i])
                assert [(r[0], r[1], r[2]) for r in shard] == [
                    (n, seed, depth) for seed in seeds[i::2] for depth in DEPTHS]
                rows.extend(shard)
            print(f'N={n} saved {len(seeds)} paired cases', flush=True)

    with (DEST / 'scores.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['N', 'seed', 'L', 'nov23_fidelity', 'qaoa_fidelity',
                         'nov23_energy_error_per_spin', 'qaoa_energy_error_per_spin'])
        writer.writerows(sorted(rows))
    with (DEST / 'summary.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['N', 'L', 'cases', 'nov23_F_pct', 'qaoa_F_pct', 'delta_F_pp',
                         'delta_F_lo95_pp', 'delta_F_hi95_pp', 'nov23_energy_error_per_spin',
                         'qaoa_energy_error_per_spin', 'delta_energy_per_spin',
                         'delta_energy_lo95', 'delta_energy_hi95'])
        for n, count in COUNTS.items():
            draws = np.random.default_rng(23112026 + n).integers(count, size=(10000, count))
            for depth in DEPTHS:
                values = np.array([r[3:] for r in rows if r[0] == n and r[2] == depth])
                assert len(values) == count
                values[:, :2] *= 100
                delta = values[:, ::2] - values[:, 1::2]
                ci = [np.quantile(d[draws].mean(axis=1), (.025, .975)) for d in delta.T]
                f, qf, e, qe = values.mean(axis=0)
                writer.writerow([n, depth, count, f, qf, f-qf, *ci[0], e, qe, e-qe, *ci[1]])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('train', 'score'))
    args = parser.parse_args()
    path = DEST / 'manifest.json'
    if not path.exists():
        write_json(path, manifest())
    plan = read(path)
    if args.stage == 'train':
        train(plan)
    else:
        score(plan)


if __name__ == '__main__':
    main()
