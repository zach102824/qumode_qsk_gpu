"""Time paired frozen NOV23 and QAOA at N=27 using verified local peak references."""
import argparse
import csv
import hashlib
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from fcntl import LOCK_EX, LOCK_NB, flock
from multiprocessing import get_context
from pathlib import Path

from compare_transfer import DEPTHS, DEVICES, features, linked_cubic, np, read
from compare_transfer import score_pair, scoring_circuits, star, templates, worker_init, write_json
from field_star import star_coefficients
from production import cpu
from scan_n27 import scan
from qumode_qsk_gpu.kernels import walsh_inplace

N = 27
HERE = Path(__file__).resolve().parent
SOURCE = HERE / 'n27_reference_pilot'
OUT = HERE / 'comparison_n27'
FROZEN = HERE / 'comparison' / 'winners.json'
COLUMNS = ('nov23_F_pct', 'qaoa_F_pct', 'nov23_energy_error_per_spin',
           'qaoa_energy_error_per_spin')


def star_in_even_sector(j, xp):
    # Representatives have their most significant bit fixed at zero.
    # Restrict the full cost diagonal by erasing that bit in each mask.
    n = len(j)
    dim = 1 << (n-1)
    masks, coeff = star_coefficients(j)
    indices = masks & (dim - 1)
    assert len(np.unique(indices)) == len(indices)
    weights = xp.zeros((1, dim), dtype=xp.complex128)
    weights[0, xp.asarray(indices)] = xp.asarray(coeff)
    return walsh_inplace(weights, n-1)[0].real * np.sqrt(dim)


def worker(seeds, frozen):
    start = time.perf_counter()
    physical, qaoa, nov23 = scoring_circuits(N)
    xp = physical.xp
    j_small = cpu.make_J(6, 27001)
    np.testing.assert_allclose(xp.asnumpy(star_in_even_sector(j_small, xp)),
                               star(j_small)[0][:32], atol=1e-12, rtol=0)
    init = time.perf_counter() - start
    rows = []
    for seed in seeds:
        path = OUT / 'cases' / f'{seed}.json'
        if path.exists():
            rows.append(read(path))
            continue
        start = time.perf_counter()
        with np.load(SOURCE / 'references' / f'{seed}.npz', allow_pickle=False) as ref:
            assert int(ref['N']) == N and int(ref['seed']) == seed
            assert bool(ref['gpu_verified']) and bool(ref['valid_peak'])
            j, field, e0 = ref['J'], float(ref['B']), float(ref['E0'])
            ground = xp.asarray(ref['gs_even'])
        scale = np.linalg.norm(j) / np.sqrt(N)
        diag = physical.diagonal_for(j)
        generators = xp.stack((diag / scale,
                               physical.diagonal_for(templates(j)[0] / scale),
                               physical.diagonal_for(linked_cubic(j) / scale),
                               star_in_even_sector(j, xp) / scale))
        xp.cuda.get_current_stream().synchronize()
        prep_sec = time.perf_counter() - start
        _, r, log_edge = features(j, field, frozen['config'])
        data = (field, e0, scale, r, log_edge, ground, diag, generators)
        scores = []
        for depth in DEPTHS:
            t = time.perf_counter()
            f, qf, e, qe = score_pair(N, depth, qaoa, nov23, data, frozen)
            scores.append([depth, 100*f, 100*qf, e, qe, time.perf_counter()-t])
        record = dict(seed=seed, B=field, prep_sec=prep_sec, scores=scores,
                      total_sec=time.perf_counter()-start)
        write_json(path, record)
        rows.append(record)
        print(f'{seed} finished in {record["total_sec"]:.1f}s including prep', flush=True)
        del data, ground, diag, generators
    return rows, init


def summarize(records):
    with (OUT / 'scores.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['N', 'seed', 'B', 'L', *COLUMNS, 'paired_elapsed_s'])
        for row in records:
            writer.writerows([N, row['seed'], row['B'], *score] for score in row['scores'])
    with (FROZEN.parent / 'summary.csv').open(newline='') as stream:
        reader = csv.reader(stream)
        header = next(reader)
        baseline = list(reader)
    indices = np.random.default_rng(23112053).integers(len(records), size=(10000, len(records)))
    payload = np.asarray([row['scores'] for row in records])
    results = []
    for i, depth in enumerate(DEPTHS):
        assert np.all(payload[:, i, 0] == depth)
        metrics = payload[:, i, 1:5]
        fidelity, energy = (metrics[:, k]-metrics[:, k+1] for k in (0, 2))
        fi, ei = [np.quantile(v[indices].mean(1), [.025, .975]) for v in (fidelity, energy)]
        f, qf, e, qe = metrics.mean(0)
        results.append([N, depth, len(records), f, qf, fidelity.mean(), *fi,
                        e, qe, energy.mean(), *ei])
    for name, rows in (('summary.csv', results), ('combined_summary.csv', baseline + results)):
        path = OUT / name
        temp = path.with_suffix('.tmp')
        with temp.open('w', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(header)
            writer.writerows(rows)
        temp.replace(path)


def score():
    start = time.perf_counter()
    seeds = read(SOURCE / 'manifest.json')['seeds']
    frozen = read(FROZEN)
    manifest = dict(N=N, seeds=seeds, depths=list(DEPTHS),
                    objective='mean fidelity',
                    schedule_sha256=hashlib.sha256(FROZEN.read_bytes()).hexdigest())
    path = OUT / 'manifest.json'
    if path.exists():
        previous = read(path)
        assert previous['schedule_sha256'] == manifest['schedule_sha256']
        assert set(previous['seeds']) <= set(seeds)
    write_json(path, manifest)
    cached = sum((OUT / 'cases' / f'{seed}.json').exists() for seed in seeds)
    ctx = get_context('spawn')
    with (ProcessPoolExecutor(1, mp_context=ctx, initializer=worker_init, initargs=(DEVICES[0],)) as a,
          ProcessPoolExecutor(1, mp_context=ctx, initializer=worker_init, initargs=(DEVICES[1],)) as b):
        jobs = [p.submit(worker, seeds[i::2], frozen) for i, p in enumerate((a, b))]
        results = [job.result() for job in jobs]
    records = sorted((r for group, _ in results for r in group), key=lambda r: r['seed'])
    assert [r['seed'] for r in records] == seeds
    summarize(records)
    write_json(OUT / 'timings.json', dict(
        wall_seconds=time.perf_counter()-start, reused_scores=cached,
        setup_seconds=[t for _, t in results],
        per_instance_seconds={str(r['seed']): r['total_sec'] for r in records}))
    print(f'Saved {len(seeds)} paired N={N} cases in {time.perf_counter()-start:.1f}s', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('score', 'run', 'launch'), nargs='?', default='score')
    parser.add_argument('--count', type=int, default=100)
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    if args.mode == 'launch':
        with (OUT / 'run.log').open('a') as log:
            child = subprocess.Popen(
                [sys.executable, '-u', str(Path(__file__).resolve()), 'run', '--count', str(args.count)],
                stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True)
        print(f'Launched N={N} run PID {child.pid}', flush=True)
        return
    with (OUT / '.run.lock').open('a') as lock:
        flock(lock, LOCK_EX | LOCK_NB)
        status = OUT / 'status.json'
        started = time.time()
        try:
            if args.mode == 'run':
                write_json(status, dict(stage='scanning', count=args.count, started_at=started))
                scan(args.count)
            write_json(status, dict(stage='scoring', started_at=started))
            score()
        except Exception as exc:
            write_json(status, dict(stage='failed', error=str(exc), started_at=started))
            raise
        write_json(status, dict(stage='complete', started_at=started, finished_at=time.time()))


if __name__ == '__main__':
    main()
