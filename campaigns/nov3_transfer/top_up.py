"""Extend a completed production campaign to 1,000 valid test cases per size."""
import argparse
import csv
from fcntl import LOCK_EX, LOCK_NB, flock
from pathlib import Path
from tempfile import TemporaryDirectory

from production import (
    DEFAULT, DEPTHS, DEVICES, SIZES, ProcessPoolExecutor, distributed, get_context,
    json, manifest, np, read_scalar, reference_file, scan_shard, score_file,
    score_shard, summarize, worker_init, write_json,
)

TARGET = 1000
COHORTS = ('A', 'B', 'top_up')


def count_valid(out, n, groups):
    valid = 0
    for cohort in COHORTS:
        for seed in groups[cohort]:
            path = score_file(out, cohort, n, seed)
            if path.exists():
                with np.load(path, allow_pickle=False) as score:
                    valid += bool(score['valid_peak'])
    return valid


def publish(out, plan):
    filename = 'pooled_1000_valid.csv'
    path = out / filename
    # The original summarizer expects a fixed 500 assignments per cohort.
    with TemporaryDirectory(dir=out) as directory:
        temp = Path(directory)
        (temp / 'scores').symlink_to(out / 'scores', target_is_directory=True)
        summarize(temp, COHORTS, plan, 'summary')
        with (temp / 'summary.csv').open(newline='') as src:
            reader = csv.DictReader(src)
            rows = list(reader)
        if len(rows) != len(SIZES) * len(DEPTHS) or any(int(row['valid']) != TARGET for row in rows):
            raise RuntimeError('Incomplete top-up table')
        with (temp / filename).open('w', newline='') as dst:
            writer = csv.DictWriter(dst, fieldnames=reader.fieldnames)
            writer.writeheader()
            for row in rows:
                groups = plan['cohorts'][row['N']]
                row['assigned'] = sum(len(groups[cohort]) for cohort in COHORTS)
                writer.writerow(row)
        (temp / filename).replace(path)
    return path


def execute(out):
    with (out / 'campaign.lock').open('a') as lock:
        flock(lock, LOCK_EX | LOCK_NB)
        if json.loads((out / 'status.json').read_text())['stage'] != 'complete':
            raise RuntimeError('The original batches must finish first')
        plan = json.loads((out / 'manifest.json').read_text())
        if plan != json.loads(json.dumps(manifest())):
            raise RuntimeError('The original campaign manifest differs from the current code')
        bundle = json.loads((out / 'transfer.json').read_text())
        refits = {n: json.loads((out / 'refits' / f'N{n}.json').read_text()) for n in SIZES}
        schedule = out / 'top_up_seeds.json'
        added = json.loads(schedule.read_text()) if schedule.exists() else {str(n): [] for n in SIZES}
        for n in SIZES:
            plan['cohorts'][str(n)]['top_up'] = added[str(n)]

        with (
            ProcessPoolExecutor(1, mp_context=get_context('spawn'), initializer=worker_init, initargs=(DEVICES[0],)) as first,
            ProcessPoolExecutor(1, mp_context=get_context('spawn'), initializer=worker_init, initargs=(DEVICES[1],)) as second,
        ):
            pools = (first, second)
            while True:
                tasks = []
                for n in SIZES:
                    groups = plan['cohorts'][str(n)]
                    valid = count_valid(out, n, groups)
                    if valid > TARGET:
                        raise RuntimeError(f'N={n} already exceeds {TARGET} valid cases')
                    print(f'N={n}: {valid}/{TARGET} valid', flush=True)
                    seeds = groups['top_up']
                    pending = []
                    for seed in seeds:
                        ref = reference_file(out, n, seed)
                        if score_file(out, 'top_up', n, seed).exists():
                            continue
                        if ref.exists():
                            if read_scalar(out, n, seed, 'valid_peak'):
                                pending.append(seed)
                        elif not ref.with_suffix('.failure.json').exists():
                            pending.append(seed)
                    extra = range(TARGET - valid - len(pending))
                    new_seeds = [780000000 + n * 10000 + len(seeds) + offset for offset in extra]
                    seeds.extend(new_seeds)
                    tasks.extend((n, seed) for seed in pending + new_seeds)
                if not tasks:
                    break
                write_json(schedule, added)
                print(f'Processing {len(tasks)} replacement candidates', flush=True)
                distributed(pools, scan_shard, [(out, tasks[i::2]) for i in range(2)])
                for n in SIZES:
                    valid_seeds = [
                        seed for size, seed in tasks
                        if size == n and reference_file(out, n, seed).exists()
                        and read_scalar(out, n, seed, 'valid_peak')
                    ]
                    if valid_seeds:
                        distributed(pools, score_shard, [
                            (out, 'top_up', n, valid_seeds[i::2], bundle, refits[n]) for i in range(2)
                        ])
            print(f'Wrote {publish(out, plan)}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=DEFAULT)
    execute(parser.parse_args().out.resolve())
