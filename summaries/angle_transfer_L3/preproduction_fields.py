"""Matched-budget field-coverage test for depth-three transfer from N=9 to N=12."""
import argparse
import csv
import json
from copy import copy

from training_sizes import OUT, L, cpu, load, np, predict, train


def fit_models(n):
    count = {9: 70, 12: 60}[n]
    catalog = [load(n, i) for i in range(count)]
    ratios = np.random.default_rng(59112).permutation(np.repeat([.45, .65, .85, 1.05, 1.25], count // 5))
    wide = []
    for (model, attempt, ref), ratio in zip(catalog, ratios, strict=True):
        shifted = copy(model)
        shifted.b = float(ratio * np.sqrt(np.sum(model.J**2) / n))
        wide.append((shifted, attempt, ref))
    if n == 12:
        archive_fit = json.loads((OUT / 'training_sizes_schedules.json').read_text())['12']
    else:
        archive_fit = train((n,), {n: catalog})
    return {'archived': archive_fit, 'wide': train((n,), {n: wide})}


def score(model, regime, fits, writer):
    scale = np.sqrt(np.sum(model.J**2) / model.n)
    for name, fit in fits.items():
        state = model.state(predict(model, fit), L)
        writer.writerow([model.seed, regime, model.b / scale, name, model.fidelity(state),
                         (model.energy(state) - model.e0) / model.n, model.fidelity(model.plus)])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train-n', type=int, choices=(9, 12), default=9)
    n = parser.parse_args().train_n
    fits = fit_models(n)
    filename = 'preproduction_fields.csv' if n == 9 else 'preproduction_fields_n12.csv'
    with (OUT / filename).open('w') as dst:
        writer = csv.writer(dst)
        writer.writerow(['seed', 'regime', 'field_ratio', 'fit', 'fidelity', 'error_per_spin', 'plus_fidelity'])
        for i in range(60 if n == 9 else 0):
            model, _, ref = load(12, i)
            with np.load(ref) as data:
                model.load_gs(data['gs'], float(data['E0']))
            score(model, 'archived_peak', fits, writer)
        for seed in range(5812000, 5812024):
            J = cpu.make_J(12, seed)
            scale = np.sqrt(np.sum(J**2) / 12)
            for ratio in (.60, .85, 1.10):
                model = cpu.Model(12, seed, ratio * scale, J=J, compute_gs=True)
                assert model.residual < 1e-8
                score(model, f'fixed_{ratio:.2f}', fits, writer)
