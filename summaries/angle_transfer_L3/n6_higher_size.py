"""Benchmark frozen six-spin transfer on archived 18- and 21-spin targets."""
import csv
import json

from n6_field_transfer import shifted_catalog
from training_sizes import L, OUT, cpu, load, np, predict, train


def interaction_scale(model):
    return np.sqrt(np.sum(model.J**2) / model.n)


def fit_normalized(depth=L, maxiter=100):
    catalog = [load(6, i) for i in range(70)]
    fields = np.random.default_rng(65124).permutation(np.linspace(.35, 1.35, len(catalog)))
    normalized = []
    for model, attempt, ref in shifted_catalog(catalog, fields):
        scale = interaction_scale(model)
        unit_scale = cpu.Model(6, model.seed, model.b / scale, J=model.J / scale)
        normalized.append((unit_scale, attempt, ref))
    return train((6,), {6: normalized}, depth=depth, maxiter=maxiter)


def benchmark(wide, normalized):
    output = OUT / 'n6_higher_size_per_seed.csv'
    with output.open('w') as dst:
        writer = csv.writer(dst)
        writer.writerow(['N', 'seed', 'fit', 'fidelity', 'error_per_spin'])
        for n, count in ((18, 60), (21, 12)):
            for i in range(count):
                model, _, ref = load(n, i)
                with np.load(ref) as data:
                    gs, e0 = data['gs'], float(data['E0'])
                for name, fit in [('wide', wide), ('unit_scale', normalized)]:
                    angles = predict(model, fit)
                    if name == 'unit_scale':
                        angles[0] /= interaction_scale(model)
                    state = model.state(angles, L)
                    writer.writerow([n, model.seed, name, abs(np.vdot(gs, state))**2,
                                     (model.energy(state)-e0)/n])
                dst.flush()
                if (i + 1) % 5 == 0 or i + 1 == count:
                    print(f'N={n}: {i + 1}/{count}', flush=True)


if __name__ == '__main__':
    wide = json.loads((OUT / 'n6_field_transfer_fits.json').read_text())['wide']
    unit_scale = fit_normalized()
    (OUT / 'n6_unit_scale_fit.json').write_text(json.dumps(unit_scale, indent=2) + '\n')
    benchmark(wide, unit_scale)
