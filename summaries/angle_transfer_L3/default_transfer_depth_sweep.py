"""Benchmark normalized six-spin Nov3 transfer at shallow or deep circuit depths."""
import argparse
import csv
import json

from n6_higher_size import fit_normalized, interaction_scale
from training_sizes import OUT, load, np, predict

COUNTS = {9: 60, 12: 60, 15: 60, 18: 60, 21: 12}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--deep', action='store_true', help='Replay trained L=4,5,6 fits')
    args = parser.parse_args()
    if args.deep:
        saved = json.loads((OUT / 'n6_comparison_depth_fits.json').read_text())
        fits = {depth: saved[str(depth)] for depth in (4, 5, 6)}
        filename = 'default_transfer_deep_per_seed.csv'
    else:
        fits = {depth: fit_normalized(depth) for depth in (1, 2)}
        fits[3] = json.loads((OUT / 'n6_unit_scale_fit.json').read_text())
        (OUT / 'default_transfer_depth_fits.json').write_text(json.dumps(fits, indent=2) + '\n')
        filename = 'default_transfer_depth_per_seed.csv'
    with (OUT / filename).open('w') as dst:
        writer = csv.writer(dst)
        writer.writerow(['N', 'L', 'seed', 'B', 'normalized_field', 'fidelity', 'error_per_spin'])
        for n, count in COUNTS.items():
            for i in range(count):
                model, _, ref = load(n, i)
                with np.load(ref) as data:
                    gs, e0 = data['gs'], float(data['E0'])
                scale = interaction_scale(model)
                for depth, fit in fits.items():
                    angles = predict(model, fit)
                    angles[0] /= scale
                    state = model.state(angles, depth)
                    writer.writerow([n, depth, model.seed, model.b, model.b/scale,
                                     abs(np.vdot(gs, state))**2, (model.energy(state)-e0)/n])
                dst.flush()
            print(f'N={n}: finished {count} instances at each depth', flush=True)
