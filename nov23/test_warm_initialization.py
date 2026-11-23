"""Compare new-layer NOV23 warm starts with a common parent at each depth."""
import csv
from concurrent.futures import ProcessPoolExecutor

from test_initialization import DEST as COLD_PILOT
from test_initialization import STRATEGIES, initial, np, objectives, optimize, read, write_json

DEST = COLD_PILOT.parent / 'warm_initialization_pilot'
STRATEGIES_WARM = ('zero', 'mixer', 'slope', 'mixer_and_slope', 'copy_last')


def append_layer(parent, depth, start_id, strategy):
    rng = np.random.default_rng(np.random.SeedSequence([23112026, depth, start_id]))
    beta = rng.normal(0, .20)
    mix_noise = rng.normal(0, .10, 2)
    slope_noise = rng.normal(0, .10)
    mixer = np.zeros(2)
    slope = 0.
    old_end = 1 + 3 * (depth - 1)
    if strategy in ('mixer', 'mixer_and_slope'):
        mixer = mix_noise
    if strategy in ('slope', 'mixer_and_slope'):
        slope = slope_noise
    if strategy == 'copy_last':
        mixer = parent[old_end - 2:old_end]
        slope = parent[old_end + depth - 1]
    # The last four coordinates contain kappa and the three cost weights.
    return np.r_[parent[:old_end], beta, mixer, parent[old_end:-4], slope, parent[-4:]]


def fit_starts(depth, starts):
    train, test = objectives(depth)
    results = []
    for start_id, x in starts:
        run = optimize(train, x)
        run.update(start_id=start_id, test_F=1 - test(np.asarray(run['x']))[0])
        results.append(run)
    return results


def best(runs):
    top = max(r['train_F'] for r in runs)
    return next(r for r in runs if top - r['train_F'] <= 1e-10)


def cold_runs(pool, depth):
    groups = {'zero': range(16) if depth == 1 else range(8)}
    if depth > 1:
        groups.update(mixer=range(8, 10), transfer=range(10, 12))
    archive = COLD_PILOT / f'L{depth}.json'
    if archive.exists():
        saved = read(archive)
        return sorted((dict(saved[name]['runs'][i], start_id=i)
                       for name, ids in groups.items() for i in ids),
                      key=lambda r: r['start_id'])
    starts = [(i, initial(depth, i, STRATEGIES[name])) for name, ids in groups.items() for i in ids]
    jobs = [pool.submit(fit_starts, depth, starts[i::4]) for i in range(4)]
    return sorted((r for job in jobs for r in job.result()), key=lambda r: r['start_id'])


def replay_mixed_policy():
    """Run the two-zero, two-mixer warm-start allocation through all depths."""
    parent = None
    rows = []
    for depth in range(1, 9):
        record = read(DEST / f'L{depth}.json')
        runs = list(record['cold'])
        if parent is not None:
            for i in range(12, 16):
                name = 'zero' if i % 2 == 0 else 'mixer'
                x = append_layer(parent, depth, i, name)
                saved = record['warm'][name][i - 12]
                if np.array_equal(x, saved['x0']):
                    runs.append(saved)
                else:
                    runs.extend(fit_starts(depth, [(i, x)]))
        winner = best(runs)
        parent = np.asarray(winner['x'])
        rows.append({'L': depth, 'winner': winner, 'baseline': record['baseline_winner']})
        print(f'L={depth} mixed policy train={winner["train_F"]:.7f} '
              f'test={winner["test_F"]:.7f}', flush=True)
    write_json(DEST / 'mixed_policy_replay.json', rows)


def main():
    DEST.mkdir(exist_ok=True)
    summaries = []
    parent = None
    with ProcessPoolExecutor(max_workers=6) as pool:
        for depth in range(1, 9):
            path = DEST / f'L{depth}.json'
            if path.exists():
                record = read(path)
            else:
                cold = cold_runs(pool, depth)
                if parent is None:
                    warm = {}
                else:
                    jobs = {strategy: pool.submit(
                        fit_starts, depth, [(i, append_layer(parent, depth, i, strategy))
                                            for i in range(12, 16)])
                            for strategy in STRATEGIES_WARM}
                    warm = {strategy: job.result() for strategy, job in jobs.items()}
                # The baseline path fixes the common parent for all tested strategies.
                winner = best(cold + warm.get('zero', []))
                record = {'cold': cold, 'warm': warm, 'baseline_winner': winner}
                write_json(path, record)
            parent = np.asarray(record['baseline_winner']['x'])
            cold_best = best(record['cold'])
            for name, group in record['warm'].items():
                b = best(group)
                policy = best(record['cold'] + group)
                summaries.append([depth, name, b['start_id'], 100*b['train_F'], 100*b['test_F'],
                                  100*np.median([r['train_F'] for r in group]),
                                  100*cold_best['train_F'], 100*cold_best['test_F'],
                                  policy['start_id'], 100*policy['train_F'], 100*policy['test_F']])
                print(f'L={depth} {name} warm best train={b["train_F"]:.7f} '
                      f'test={b["test_F"]:.7f} policy={policy["train_F"]:.7f}', flush=True)
    with (DEST / 'summary.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['L', 'strategy', 'warm_winner_id', 'warm_train_pct', 'warm_test_pct',
                         'warm_median_train_pct', 'cold_train_pct', 'cold_test_pct',
                         'combined_winner_id', 'combined_train_pct', 'combined_test_pct'])
        writer.writerows(summaries)


if __name__ == '__main__':
    main()
