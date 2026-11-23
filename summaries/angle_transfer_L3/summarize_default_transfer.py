"""Match the depth sweep to archived BFGS results by seed and estimate size slopes."""
import argparse
import csv
from collections import defaultdict

from default_transfer_depth_sweep import COUNTS
from training_sizes import OUT, np


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--deep', action='store_true')
    args = parser.parse_args()
    prefix = 'default_transfer_deep' if args.deep else 'default_transfer_depth'
    depths = (4, 5, 6) if args.deep else (1, 2, 3)
    with (OUT.parent / 'performance_latest/per_instance.csv').open() as src:
        reference = {(r['N'], r['L'], r['seed']): float(r['fidelity'])
                     for r in csv.DictReader(src) if r['optimizer']=='BFGS' and r['method']=='nov3'}
    groups = defaultdict(dict)
    with (OUT / f'{prefix}_per_seed.csv').open() as src:
        for r in csv.DictReader(src):
            key = r['N'], r['L'], r['seed']
            group = groups[int(r['L']), int(r['N'])]
            assert r['seed'] not in group
            group[r['seed']] = float(r['fidelity']), reference[key]
    summary = []
    rng = np.random.default_rng(392124)
    for depth in depths:
        means = {}
        boot = {}
        for n, count in COUNTS.items():
            scores = 100*np.array(list(groups[depth, n].values()))
            assert len(scores)==count
            boot[n] = scores[rng.integers(count, size=(10000, count))].mean(axis=1)
            f, ref = scores.mean(axis=0)
            means[n] = f
            summary.append(dict(N=n,L=depth,count=count,transfer_pct=f,
                                bfgs_pct=ref,gap_pp=ref-f))
            print(depth,n,count,round(f,3),round(ref,3))
        for lower in (9, 12):
            diff = boot[21][:,0] - boot[lower][:,0]
            lo, hi = np.quantile(diff, (.025,.975))
            print('change', depth, lower, 21, means[21]-means[lower], lo, hi)
    with (OUT / f'{prefix}_summary.csv').open('w') as dst:
        writer = csv.DictWriter(dst, fieldnames=summary[0])
        writer.writeheader()
        writer.writerows(summary)
