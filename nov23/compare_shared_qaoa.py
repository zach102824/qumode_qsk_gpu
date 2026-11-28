"""Compare shared-cost QAOA, original QAOA and NOV23 on matched transfer cases."""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from fcntl import LOCK_EX, LOCK_NB, flock
from multiprocessing import get_context

from compare_transfer import (
    DEFAULT, DEPTHS, DEST as ARCHIVE, DEVICES, angles, audit_gradient, best, features,
    linked_cubic, load_ref, np, optimize, read, score_pair,
    scoring_circuits, small_training, templates, valid_cases, worker_init, write_json,
)
from scan_n27 import OUT as N27_REFERENCES, scan
from score_n27 import OUT as N27_BASELINE, star_in_even_sector

OUT = ARCHIVE.with_name('comparison_shared_qaoa')
SIZES = tuple(range(9, 25, 3))
MODELS = ('nov23', 'qaoa', 'shared_qaoa')
PAIRS = (('shared_qaoa', 'qaoa'), ('nov23', 'shared_qaoa'), ('nov23', 'qaoa'))
SCORE_FIELDS = [f'{m}_{metric}' for metric in ('fidelity', 'energy_error_per_spin')
                for m in MODELS]


def angle_indices(depth):
    """Map the compact schedule to the original QAOA parameter layout."""
    indices = np.arange(3 * depth + 2)
    indices[:2 * depth:2] = 0
    keep = np.r_[0, np.arange(1, 2 * depth, 2), np.arange(2 * depth, len(indices))]
    indices[keep] = np.arange(len(keep))
    return keep, indices


def fit_batch(depth, starts, plan, config):
    objective = small_training(plan, config)
    keep, indices = angle_indices(depth)

    def loss(x):
        value, grad = objective(x[indices], depth)
        return value, np.bincount(indices, weights=grad, minlength=len(keep))

    rows = []
    for start_id, initial in starts:
        if start_id == 0:
            audit_gradient(loss, initial)
        rows.append(dict(start_id=start_id, **optimize(loss, initial)))
    return rows


def train():
    plan = read(ARCHIVE / 'manifest.json')
    original = read(ARCHIVE / 'winners.json')
    winners = {}
    parent = None
    with ProcessPoolExecutor(max_workers=8) as pool:
        for depth in DEPTHS:
            keep, _ = angle_indices(depth)
            archived = sorted((r for r in read(ARCHIVE / f'training_L{depth}.json')
                               if r['model'] == 'qaoa'), key=lambda r: r['start_id'])
            assert [r['start_id'] for r in archived] == list(range(plan['starts']))
            starts = []
            for r in archived:
                start_id = r['start_id']
                x = np.array(r['x0'])[keep]
                if depth > 1 and start_id >= 12:
                    # Keep the archived new beta and its zero slope.
                    x = np.r_[parent[:depth], x[depth], parent[depth:-1], x[-2], parent[-1]]
                starts.append((start_id, x))
            path = OUT / f'training_L{depth}.json'
            if not path.exists():
                jobs = [pool.submit(fit_batch, depth, starts[i::8], plan, original['config'])
                        for i in range(8)]
                rows = sorted((r for job in jobs for r in job.result()), key=lambda r: r['start_id'])
                if depth == 1:
                    np.testing.assert_allclose([r['train_F'] for r in rows],
                                               [r['train_F'] for r in archived], atol=1e-10, rtol=0)
                write_json(path, rows)
            rows = read(path)
            assert [r['start_id'] for r in rows] == list(range(plan['starts']))
            for row, (_, x) in zip(rows, starts):
                np.testing.assert_array_equal(row['x0'], x)
            winner = best(rows)
            if depth == 1:
                reference = original['depths']['1']['qaoa']
                assert winner['start_id'] == reference['start_id']
                np.testing.assert_allclose(winner['x'], reference['x'], atol=1e-9, rtol=0)
            winners[str(depth)] = winner
            parent = np.asarray(winner['x'])
            print(f'L={depth} shared QAOA training fidelity={winner["train_F"]:.8f}', flush=True)
    write_json(OUT / 'winners.json', dict(config=original['config'], depths=winners))


def cohort():
    reference_plan = read(DEFAULT / 'manifest.json')
    top_up = read(DEFAULT / 'top_up_seeds.json')
    old = read(ARCHIVE / 'manifest.json')
    cohorts = {}
    for n in SIZES:
        key = str(n)
        reference_plan['cohorts'][key]['top_up'] = top_up[key]
        seeds = sorted(seed for _, seed in valid_cases(DEFAULT, n, reference_plan))
        assert set(old['test_seeds'][key]) <= set(seeds)
        assert all((DEFAULT / 'references' / f'N{n}' / f'{seed}.npz').is_file() for seed in seeds)
        cohorts[key] = seeds
    return {**old, 'test_seeds': cohorts, 'models': list(MODELS)}


def score_shard(n, seeds, archived, frozen, shared, path):
    if path.exists():
        return
    physical, qaoa, nov23 = scoring_circuits(n)
    xp = physical.xp
    config = frozen['config']
    rows = []
    for seed in seeds:
        if n == 27:
            with np.load(N27_REFERENCES / 'references' / f'{seed}.npz', allow_pickle=False) as record:
                assert (int(record['N']), int(record['seed'])) == (n, seed)
                ref = {key: record[key] for key in ('J', 'B', 'E0', 'gs_even',
                                                    'gpu_verified', 'valid_peak')}
        else:
            ref = load_ref(DEFAULT, n, seed)
        assert bool(ref['gpu_verified']) and bool(ref['valid_peak'])
        j, field, e0 = ref['J'], float(ref['B']), float(ref['E0'])
        scale, r, log_edge = features(j, field, config)
        ground = xp.asarray(ref['gs_even'])
        diag = physical.diagonal_for(j)
        if seed not in archived:
            generators = xp.stack((diag / scale, physical.diagonal_for(templates(j)[0] / scale),
                                   physical.diagonal_for(linked_cubic(j) / scale),
                                   star_in_even_sector(j, xp) / scale))
            ref_data = (field, e0, scale, r, log_edge, ground, diag, generators)
        for depth in DEPTHS:
            x = shared[depth]
            theta = angles(x, depth, np.asarray(scale), r, log_edge, config['center'])[0]
            fidelity, energy = qaoa.evaluate(theta[None, :], diag, ground, False,
                                             transverse_field=field)
            f, e = float(fidelity[0]), (float(energy[0]) - e0) / n
            assert np.isfinite([f, e]).all() and -1e-9 <= f <= 1 + 1e-9 and e >= -1e-8
            if seed in archived:
                fn, fq, en, eq = archived[seed][depth]
            else:
                fn, fq, en, eq = score_pair(n, depth, qaoa, nov23, ref_data, frozen)
            if depth == 1:
                np.testing.assert_allclose([f, e], [fq, eq], atol=2e-9, rtol=0)
            rows.append([n, seed, depth, fn, fq, f, en, eq, e])
        if seed not in archived:
            del generators, ref_data
        del ref, ground, diag
    write_json(path, rows)
    print(f'N={n} saved {len(seeds)} cases in {path.stem}', flush=True)


def write_csv(path, fields, rows):
    tmp = path.with_suffix('.tmp')
    with tmp.open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(fields)
        writer.writerows(rows)
    tmp.replace(path)


def summarize(rows, plan):
    write_csv(OUT / 'scores.csv', ['N', 'seed', 'L', *SCORE_FIELDS], sorted(rows))
    summaries = []
    differences = []
    for n in sorted({r[0] for r in rows}):
        count = len(plan['test_seeds'][str(n)])
        draws = np.random.default_rng(plan['start_seed'] + n).integers(
            count, size=(plan['bootstrap_resamples'], count))
        for depth in DEPTHS:
            values = np.array([r[3:] for r in rows if r[0] == n and r[2] == depth])
            assert len(values) == count
            values[:, :3] *= 100
            summaries.append([n, depth, count, *values.mean(axis=0)])
            for left, right in PAIRS:
                a, b = MODELS.index(left), MODELS.index(right)
                diffs = values[:, [a, a+3]] - values[:, [b, b+3]]
                ci = [np.quantile(d[draws].mean(axis=1), [.025, .975]) for d in diffs.T]
                fidelity, energy = diffs.mean(axis=0)
                differences.append([n, depth, count, left, right, fidelity, *ci[0], energy, *ci[1]])
    write_csv(OUT / 'summary.csv', ['N', 'L', 'cases', *(f'{m}_F_pct' for m in MODELS),
                                   *SCORE_FIELDS[3:]], summaries)
    write_csv(OUT / 'paired_differences.csv',
              ['N', 'L', 'cases', 'left', 'right', 'delta_F_pp', 'F_lo95_pp', 'F_hi95_pp',
               'delta_energy_per_spin', 'energy_lo95', 'energy_hi95'], differences)


def score(n27_count=None):
    plan = cohort()
    sizes = SIZES
    if n27_count is not None:
        seeds = read(N27_REFERENCES / 'manifest.json')['seeds'][:n27_count]
        assert len(seeds) == len(set(seeds)) == n27_count
        plan['test_seeds']['27'] = seeds
        sizes = (*SIZES, 27)
    else:
        manifest = OUT / 'manifest.json'
        if manifest.exists() and '27' in read(manifest)['test_seeds']:
            raise ValueError('Use run-n27 to refresh the combined results with N=27')
    write_json(OUT / 'manifest.json', plan)
    frozen = read(ARCHIVE / 'winners.json')
    winners = read(OUT / 'winners.json')
    assert winners['config'] == frozen['config']
    shared = {depth: np.asarray(winners['depths'][str(depth)]['x'])[angle_indices(depth)[1]]
              for depth in DEPTHS}
    baseline = {n: {} for n in SIZES}
    with (ARCHIVE / 'scores.csv').open(newline='') as stream:
        for row in csv.DictReader(stream):
            n, seed, depth = (int(row[key]) for key in ('N', 'seed', 'L'))
            if n in baseline:
                baseline[n].setdefault(seed, {})[depth] = [
                    float(row[field]) for field in SCORE_FIELDS if not field.startswith('shared_')]
    if n27_count is not None:
        baseline[27] = {}
        with (N27_BASELINE / 'scores.csv').open(newline='') as stream:
            for row in csv.DictReader(stream):
                seed, depth = int(row['seed']), int(row['L'])
                baseline[27].setdefault(seed, {})[depth] = [
                    float(row[f'{model}_F_pct']) / 100 for model in MODELS[:2]
                ] + [float(row[field]) for field in SCORE_FIELDS[3:5]]
    ctx = get_context('spawn')
    rows = []
    with (ProcessPoolExecutor(1, mp_context=ctx, initializer=worker_init, initargs=(DEVICES[0],)) as a,
          ProcessPoolExecutor(1, mp_context=ctx, initializer=worker_init, initargs=(DEVICES[1],)) as b):
        for n in sizes:
            seeds = plan['test_seeds'][str(n)]
            jobs = []
            for i in range(0, len(seeds), 25):
                group = seeds[i:i+25]
                path = OUT / 'shards' / f'N{n}_{i:04d}.json'
                job = (a, b)[i//25 % 2].submit(score_shard, n, group, baseline[n], frozen, shared, path)
                jobs.append((job, path, group))
            for job, path, group in jobs:
                job.result()
                shard = read(path)
                assert [r[:3] for r in shard] == [[n, s, d] for s in group for d in DEPTHS]
                rows.extend(shard)
            if n27_count is None or n == 27:
                summarize(rows, plan)
            print(f'N={n} complete with {len(seeds)} paired cases', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('train', 'score', 'run', 'run-n27'))
    parser.add_argument('--count', type=int, default=500, help='target instance count for run-n27')
    parser.add_argument('--wait-for-run', action='store_true',
                        help='wait for the active comparison to release its lock')
    args = parser.parse_args()
    if args.count <= 0:
        parser.error('--count must be positive')
    OUT.mkdir(exist_ok=True)
    with (OUT / '.run.lock').open('a') as lock:
        if args.wait_for_run:
            print(f'{args.stage} with count={args.count} waiting for the comparison lock', flush=True)
        flock(lock, LOCK_EX if args.wait_for_run else LOCK_EX | LOCK_NB)
        if args.stage in ('train', 'run'):
            train()
        if args.stage in ('score', 'run'):
            score()
        if args.stage == 'run-n27':
            with (N27_BASELINE / '.run.lock').open('a') as reference_lock:
                flock(reference_lock, LOCK_EX | LOCK_NB)
                scan(args.count)
                score(args.count)
