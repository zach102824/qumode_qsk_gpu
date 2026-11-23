"""Compare selected spectral predictors and target-size ensemble refits on matched seeds."""
import csv
import json
from collections import defaultdict

from n6_spectral_study import DEPTHS, FIT, OUT, load_model, np, score, training_data


if __name__ == '__main__':
    spectral = json.loads(FIT.read_text())
    expanded = json.loads((OUT/'n6_spectral_coverage_fits.json').read_text())
    edge_range = np.array([-np.linalg.eigvalsh(m.J)[0] for m in training_data()[-1]])
    chosen = {3: 'expanded', 5: 'clipped', 6: 'clipped'}
    existing = {}
    with (OUT/'n6_spectral_coverage_test.csv').open() as f:
        for row in csv.DictReader(f):
            n, depth, seed = (int(row[k]) for k in ('N','L','seed'))
            if row['trial'] == chosen[depth]:
                existing[n,seed,depth] = float(row['F'])

    rng = np.random.default_rng(418)
    with (OUT/'spectral_vs_target_ensemble.csv').open('w') as dest:
        writer = csv.writer(dest)
        writer.writerow(['N','count','L','transfer_pct','ensemble_bfgs_pct','transfer_minus_refit_pp','lo95_pp','hi95_pp'])
        for n in (6,9,12,15,18,21):
            by_seed = defaultdict(dict)
            with (OUT/f'target_ensemble_n{n}_scores.csv').open() as f:
                for row in csv.DictReader(f):
                    depth = int(row['L'])
                    if depth in DEPTHS:
                        by_seed[int(row['seed'])][depth] = float(row['refit_F'])
            results = defaultdict(list)
            for seed, depths in sorted(by_seed.items()):
                assert set(depths) == set(DEPTHS)
                if n in (6,9,15):
                    model, scale = load_model(n, seed-(831100000+1000*n), False, ground=True)
                    edge = -np.linalg.eigvalsh(model.J)[0]/scale
                    bounded = np.clip(edge, edge_range.min(), edge_range.max())
                for depth, refit in depths.items():
                    if n in (6,9,15):
                        doc = expanded['3'] if depth==3 else dict(
                            spectral[str(depth)], edge_mean=spectral[str(depth)]['edge_mean']*edge/bounded
                        )
                        transfer, _ = score(model,scale,depth,'spectral',doc)
                    else:
                        transfer = existing[n,seed,depth]
                    results[depth].append((transfer,refit))
            for depth in DEPTHS:
                a,b = 100*np.array(results[depth]).T
                delta = a-b
                lo,hi = np.quantile(rng.choice(delta,(10000,len(a))).mean(axis=1),(.025,.975))
                writer.writerow([n,len(a),depth,a.mean(),b.mean(),delta.mean(),lo,hi])
                print(n,len(a),depth,*[round(x,3) for x in (a.mean(),b.mean(),delta.mean(),lo,hi)])
