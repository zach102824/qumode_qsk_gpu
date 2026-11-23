"""Compare normalized shared Nov3 schedules and per-instance BFGS at N=6."""
import csv
import json

from n6_higher_size import fit_normalized, interaction_scale
from training_sizes import OUT, load, np, predict


if __name__ == '__main__':
    path = OUT / 'default_transfer_depth_fits.json'
    fits = {int(depth): fit for depth, fit in json.loads(path.read_text()).items()}
    for depth in (4, 5, 6):
        fits[depth] = fit_normalized(depth, maxiter=300)
        print(f'Fitted L={depth}', flush=True)
    (OUT / 'n6_comparison_depth_fits.json').write_text(json.dumps(fits, indent=2) + '\n')

    archive = OUT.parent / 'performance_latest/per_instance.csv'
    with archive.open() as src:
        refs = {(int(r['seed']), int(r['L'])): float(r['fidelity']) for r in csv.DictReader(src)
                if r['N'] == '6' and r['optimizer'] == 'BFGS' and r['method'] == 'nov3'}
    with (OUT / 'n6_comparison_depth_per_seed.csv').open('w') as dst:
        writer = csv.writer(dst)
        writer.writerow(['seed', 'L', 'B', 'shared_fidelity', 'bfgs_fidelity'])
        for i in range(70):
            model, _, ref = load(6, i)
            with np.load(ref) as data:
                gs = data['gs']
            for depth, fit in fits.items():
                angles = predict(model, fit)
                angles[0] /= interaction_scale(model)
                state = model.state(angles, depth)
                fidelity = abs(np.vdot(gs, state))**2
                writer.writerow([model.seed, depth, model.b, fidelity, refs[model.seed, depth]])
