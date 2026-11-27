"""Paired NOV23 initialization pilot on the production N=6 cohorts."""
import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'campaigns' / 'nov3_transfer'))

from extend_depth import read
from field_star import OUT, objective, star, templates, training_data
from fixed_pulse_profile import linked_cubic
from production import DEFAULT, cpu, load_ref, minimize, np, write_json

DEST = Path(__file__).resolve().parent / 'initialization_pilot'
DEPTHS = (1, 3, 6, 8)
STARTS = {1: 16, 3: 12, 6: 12, 8: 12}
STRATEGIES = {
    'zero': (0, 0, 0),
    'cost': (.15, 0, 0),
    'mixer': (0, .10, 0),
    'transfer': (0, 0, .10),
    'cost_and_mixer': (.15, .10, 0),
    'all_small': (.15, .10, .10),
    'all_wider': (.35, .25, .25),
}


def basis(models, powers=None):
    seconds = ([p[0] for p in powers] if powers is not None else
               [cpu._zz_diag(templates(m.J)[0], 6) for m in models])
    return np.stack([(second, cpu._zz_diag(linked_cubic(m.J), 6), star(m.J)[0])
                     for m, second in zip(models, seconds)])


def heldout_models():
    with np.load(OUT / 'learned_cost_N6.npz') as archive:
        seeds = archive['seeds'].tolist()
    models = []
    for seed in seeds:
        ref = load_ref(DEFAULT, 6, seed)
        scale = np.linalg.norm(ref['J']) / np.sqrt(6)
        m = cpu.Model(6, seed, float(ref['B']) / scale, J=ref['J'] / scale)
        half = ref['gs_even']
        m.gs = np.r_[half, half[::-1]] / np.sqrt(2)
        models.append(m)
    return models


def parameter_adapter(depth, extra=0):
    # Strip the old unused entries and optimize the one-spin beta in radians.
    active = np.r_[0, np.arange(3, 4 * depth + 8 + extra)]
    scale = np.ones(len(active))
    scale[1:1 + 3 * depth:3] = -2

    def wrap(loss):
        def evaluate(x):
            legacy = np.zeros(4 * depth + 8 + extra)
            legacy[active] = x * scale
            f, g = loss(legacy)
            return float(f), g[active] * scale
        return evaluate
    return wrap


def initial(depth, start_id, sigmas):
    rng = np.random.default_rng(np.random.SeedSequence([23112026, depth, start_id]))
    gamma = rng.normal(0, .4, depth)[0]
    beta = rng.normal(0, .4, depth)
    cost_noise = rng.standard_normal(3)
    mixer_noise = rng.standard_normal((depth, 2))
    transfer_noise = rng.standard_normal(depth + 2)
    cost, mixer, transfer = sigmas
    return np.r_[gamma, np.column_stack((beta, mixer * mixer_noise)).ravel(),
                 transfer * transfer_noise, cost * cost_noise]


def optimize(loss, x):
    best = (np.inf, x.copy())
    calls = 0

    def tracked(params):
        nonlocal best, calls
        f, grad = loss(params)
        calls += 1
        if np.isfinite(f) and f < best[0]:
            best = f, params.copy()
        return f, grad

    result = minimize(tracked, x, jac=True, method='BFGS',
                      options={'gtol': 1e-7, 'maxiter': 500})
    return {'x0': x.tolist(), 'x': best[1].tolist(), 'train_F': 1 - best[0],
            'calls': calls, 'iterations': int(result.nit), 'status': int(result.status)}


@lru_cache(maxsize=1)
def objectives(depth):
    plan = read(DEFAULT / 'manifest.json')
    models, powers = training_data(plan)
    test_models = heldout_models()
    assert {m.seed for m in models}.isdisjoint(m.seed for m in test_models)
    edges = np.array([-np.linalg.eigvalsh(m.J)[0] for m in models])
    fields = np.array([m.b for m in models])
    rule = {'edge_mean': float(edges.mean()), 'center': float(fields.mean())}
    bundle = {'fits': {str(depth): rule}, 'edge_bounds': [float(edges.min()), float(edges.max())]}
    adapter = parameter_adapter(depth)
    train = adapter(objective(depth, basis(models, powers), models, bundle))
    test = adapter(objective(depth, basis(test_models), test_models, bundle))
    return train, test

def run_depth(depth):
    train, test = objectives(depth)
    x = initial(depth, 0, STRATEGIES['all_small'])
    direction = np.random.default_rng(depth).normal(size=len(x))
    fd = (train(x + 1e-6 * direction)[0] - train(x - 1e-6 * direction)[0]) / 2e-6
    np.testing.assert_allclose(train(x)[1] @ direction, fd, atol=5e-7, rtol=1e-6)

    results = {}
    for name, sigmas in STRATEGIES.items():
        runs = [optimize(train, initial(depth, i, sigmas)) for i in range(STARTS[depth])]
        best_fidelity = max(r['train_F'] for r in runs)
        winner = next(i for i, r in enumerate(runs) if best_fidelity - r['train_F'] <= 1e-10)
        for r in runs:
            r['test_F'] = 1 - test(np.asarray(r['x']))[0]
        results[name] = {'winner': winner, 'runs': runs}
        write_json(DEST / f'L{depth}.json', results)
        print(f'L={depth} {name}: train={runs[winner]["train_F"]:.6f} '
              f'test={runs[winner]["test_F"]:.6f}', flush=True)
    return depth, results


def main():
    with ProcessPoolExecutor(max_workers=len(DEPTHS)) as pool:
        results = dict(pool.map(run_depth, DEPTHS))
    with (DEST / 'summary.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['L', 'strategy', 'starts', 'winner_id', 'winner_train_pct',
                         'winner_test_pct', 'median_train_pct', 'median_test_pct',
                         'paired_training_wins_vs_zero', 'median_iterations'])
        for depth, strategies in sorted(results.items()):
            zero = np.array([r['train_F'] for r in strategies['zero']['runs']])
            for name, result in strategies.items():
                runs = result['runs']
                idx = result['winner']
                best = runs[idx]
                train = np.array([r['train_F'] for r in runs])
                writer.writerow([depth, name, len(runs), idx, 100 * best['train_F'], 100 * best['test_F'],
                                 100 * np.median(train), 100 * np.median([r['test_F'] for r in runs]),
                                 int(np.sum(train - zero > 1e-6)),
                                 np.median([r['iterations'] for r in runs])])


if __name__ == '__main__':
    main()
