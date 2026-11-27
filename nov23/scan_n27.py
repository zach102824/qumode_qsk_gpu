"""Extrapolate the entropy-peak field and build N=27 local-scan references."""
import argparse
import csv
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

from compare_transfer import DEFAULT, DEVICES, np, read, valid_cases, worker_init, write_json
from production import cpu
from production_reference import GRID, RES_TOL, ReferenceSolver, atomic_npz

N = 27
SIZES = (15, 18, 21, 24)
FIRST_SEED = 762702000
OUT = Path(__file__).resolve().parent / 'n27_reference_pilot'
QUANTILES = (.05, .5, .95)


def extrapolate():
    plan = read(DEFAULT / 'manifest.json')
    top_up = read(DEFAULT / 'top_up_seeds.json')
    data = []
    for n in SIZES:
        plan['cohorts'][str(n)]['top_up'] = top_up[str(n)]
        values = []
        for _, seed in valid_cases(DEFAULT, n, plan):
            with np.load(DEFAULT / 'references' / f'N{n}' / f'{seed}.npz') as ref:
                values.append(float(ref['B']))
        data.append(np.quantile(values, QUANTILES))
    matrix = np.asarray(data)
    sizes = np.asarray(SIZES)
    linear = np.polyval(np.polyfit(sizes, matrix, 1), N)
    inverse = np.polyval(np.polyfit(1/sizes, matrix, 1), 1/N)
    # Include the outside grid points and a neighbor beyond each rounded bound.
    low = max(0, np.searchsorted(GRID, min(linear[0], inverse[0]), side='right') - 2)
    high = min(len(GRID)-1, np.searchsorted(GRID, max(linear[2], inverse[2])) + 1)
    return dict(source_sizes=list(SIZES), source_counts=[1000]*len(SIZES),
                quantiles=list(QUANTILES), archived_B=matrix.tolist(), linear_B=linear.tolist(),
                inverse_size_B=inverse.tolist(), initial_indices=[int(low), int(high)],
                initial_fields=GRID[low:high+1].tolist(), seeds=[])


class LocalSolver(ReferenceSolver):
    # At N=27 each FP64 Krylov vector uses 512 MiB.
    krylov_sizes = (24, 32, 40)

    def entropy(self, representative):
        xp = self.xp
        width = 1 << (self.n//2)
        matrix = representative.reshape(-1, width)
        half = width // 2
        a, b = matrix[:, :half], matrix[:, half:][:, ::-1]
        entropy, mass = 0., 0.
        # The reduced density commutes with bit complementation. Each
        # block is the Gram matrix of the projected representative.
        for sign in (1, -1):
            projected = (a + sign*b) / np.sqrt(2.)
            weights = xp.linalg.eigvalsh(projected.T @ projected)
            mass += float(weights.sum())
            if float(weights.min()) < -1e-10:
                raise ArithmeticError('Reduced density has a materially negative eigenvalue')
            weights = weights[weights > 1e-15]
            entropy += float(-xp.sum(weights*xp.log(weights)))
        np.testing.assert_allclose(mass, 1., atol=1e-9, rtol=0)
        return entropy


def local_scan(solver, seed, window):
    xp = solver.xp
    rng = xp.random.default_rng(seed)
    j = cpu.make_J(N, seed)
    diag = solver.diagonal_for(j)
    low, high = window
    timings = {}
    values = {}
    best_entropy = -np.inf
    best_index = None
    best_vector = None

    def measure(index, warm):
        nonlocal best_entropy, best_index, best_vector
        start = time.perf_counter()
        field = GRID[index]
        _, vec, residual = solver.solve(diag, field, 1, 1, warm, rng)
        state = vec[:, 0].copy()
        if float(state.sum()) < 0:
            state *= -1
        if float(state.min()) < -1e-9:
            _, vec, residual = solver.solve(diag, field, 1, 1, None, rng)
            state = vec[:, 0].copy()
            if float(state.sum()) < 0:
                state *= -1
            if float(state.min()) < -1e-9:
                raise ArithmeticError(f'Non-positive ground-state representative at B={field}')
        entropy = solver.entropy(state)
        values[index] = (entropy, float(residual[0]))
        timings[index] = time.perf_counter() - start
        if entropy > best_entropy:
            best_entropy, best_index, best_vector = entropy, index, state
        print(f'{seed} B={field:.2f} S={entropy:.6f} {timings[index]:.1f}s', flush=True)
        return state

    # Start at the high-field side, where the even ground state is close to |+>.
    warm = xp.full(solver.half, 1/np.sqrt(solver.half), dtype=xp.float64)
    for index in range(high, low-1, -1):
        warm = measure(index, warm)

    while best_index in (low, high):
        if best_index == low and low > 0:
            low -= 1
            measure(low, best_vector)
        elif best_index == high and high < len(GRID)-1:
            high += 1
            measure(high, best_vector)
        else:
            break

    field = GRID[best_index]
    even, vectors, even_residual = solver.solve(diag, field, 1, 2, None, rng)
    odd, _, odd_residual = solver.solve(diag, field, -1, 1, None, rng)
    winner = vectors[:, 0].copy()
    if float(winner.sum()) < 0:
        winner *= -1
    norm = float(xp.linalg.norm(winner))
    overlap = float(xp.abs(xp.vdot(winner, best_vector))**2)
    even_gap, odd_gap = float(even[1]-even[0]), float(odd[0]-even[0])
    residuals = np.r_[even_residual, odd_residual]
    peak_ok = (low < best_index < high and best_entropy >
               max(values[best_index-1][0], values[best_index+1][0]) + 1e-12)
    verified = (abs(norm-1) < 1e-10 and float(winner.min()) >= -1e-9 and
                overlap > 1-1e-8 and min(even_gap, odd_gap) > -1e-9 and
                residuals.max() < RES_TOL)
    indices = sorted(values)
    curve = np.asarray([values[i] for i in indices])
    return dict(N=N, seed=seed, J=j, B=field, E0=even[0], gs_even=xp.asnumpy(winner),
                fields=GRID[indices], entropy=curve[:, 0], scan_residuals=curve[:, 1],
                field_elapsed_s=[timings[i] for i in indices], gap_residuals=residuals,
                gpu_verified=verified, valid_peak=bool(verified and peak_ok and
                                                        min(even_gap, odd_gap) > 1e-9),
                even_gap=even_gap, odd_gap=odd_gap, norm=norm, ground_overlap_check=overlap)


def scan_worker(seeds, window):
    solver = LocalSolver(N)
    xp = solver.xp
    # Audit the odd-N block decomposition against the original full Gram path.
    small = LocalSolver(9)
    v = xp.random.default_rng(27).standard_normal(small.half)
    v /= xp.linalg.norm(v)
    np.testing.assert_allclose(small.entropy(v), ReferenceSolver.entropy(small, v),
                               atol=2e-12, rtol=0)
    valid = []
    for seed in seeds:
        path = OUT / 'references' / f'{seed}.npz'
        failure = OUT / 'failures' / f'{seed}.json'
        if path.exists():
            with np.load(path, allow_pickle=False) as saved:
                if bool(saved['valid_peak']):
                    valid.append(seed)
            continue
        if failure.exists():
            continue
        start = time.perf_counter()
        try:
            ref = local_scan(solver, seed, window)
        except (ArithmeticError, np.linalg.LinAlgError) as exc:
            write_json(failure, dict(seed=seed, error=str(exc)))
            print(f'{seed} rejected: {exc}', flush=True)
            continue
        ref['elapsed_s'] = time.perf_counter() - start
        atomic_npz(path, **ref)
        if ref['valid_peak']:
            valid.append(seed)
        print(f'{seed} peak={ref["B"]:.2f} valid={ref["valid_peak"]} '
              f'elapsed={ref["elapsed_s"]:.1f}s', flush=True)
    return valid


def summarize(seeds):
    fields = ('seed', 'B', 'peak_entropy', 'grid_points', 'first_B', 'last_B', 'even_gap',
              'odd_gap', 'max_residual', 'gpu_verified', 'valid_peak', 'elapsed_s')
    rows = []
    for seed in seeds:
        with np.load(OUT / 'references' / f'{seed}.npz', allow_pickle=False) as ref:
            grid = ref['fields']
            rows.append([seed, float(ref['B']), float(ref['entropy'].max()), len(grid),
                         grid[0], grid[-1], float(ref['even_gap']), float(ref['odd_gap']),
                         max(ref['scan_residuals'].max(), ref['gap_residuals'].max()),
                         bool(ref['gpu_verified']), bool(ref['valid_peak']), float(ref['elapsed_s'])])
    with (OUT / 'summary.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(fields)
        writer.writerows(rows)
    assert all(row[-2] for row in rows), 'One or more local peaks failed verification'


def scan(count):
    manifest = OUT / 'manifest.json'
    if not manifest.exists():
        write_json(manifest, extrapolate())
    plan = read(manifest)
    count = max(count, len(plan['seeds']))
    plan['requested_count'] = count
    write_json(manifest, plan)
    print('Predicted N=27 medians', plan['linear_B'][1], plan['inverse_size_B'][1],
          'scan fields', plan['initial_fields'], flush=True)
    ctx = get_context('spawn')
    with (ProcessPoolExecutor(1, mp_context=ctx, initializer=worker_init, initargs=(DEVICES[0],)) as a,
          ProcessPoolExecutor(1, mp_context=ctx, initializer=worker_init, initargs=(DEVICES[1],)) as b):
        seeds = []
        next_seed = FIRST_SEED
        while len(seeds) < count:
            stop = next_seed + count - len(seeds)
            jobs = [p.submit(scan_worker, range(next_seed+i, stop, 2), plan['initial_indices'])
                    for i, p in enumerate((a, b))]
            seeds.extend(sorted(seed for job in jobs for seed in job.result()))
            next_seed = stop
    summarize(seeds)
    plan['seeds'] = seeds
    plan['attempted_count'] = next_seed - FIRST_SEED
    write_json(manifest, plan)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--count', type=int, default=10)
    count = parser.parse_args().count
    if count <= 0:
        parser.error('--count must be positive')
    scan(count)


if __name__ == '__main__':
    main()
