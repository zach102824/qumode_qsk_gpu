"""Train noiseless N=12 subsets and validate on fresh N=12 Hamiltonians."""
import csv
import json
from concurrent.futures import ProcessPoolExecutor

from training_sizes import OUT, L, cpu, load, np, predict, train


def fit_subset(job):
    repeat, size = job
    order = np.random.default_rng(11020 + repeat).permutation(60)
    catalog = [load(12, int(i)) for i in order[:size]]
    result = train((12,), {12: catalog})
    print(f'Finished {size} samples, subset {repeat}', flush=True)
    return f'{size}_{repeat}', result


def validate():
    full = json.loads((OUT / 'training_sizes_schedules.json').read_text())['12']
    jobs = [(rep, size) for rep in range(3) for size in (15, 30)]
    with ProcessPoolExecutor(max_workers=2) as pool:
        fits = dict(pool.map(fit_subset, jobs))
    fits['60'] = full
    fits['60_frozen'] = dict(full, slopes=[0., 0.])
    with (OUT / 'production_small_validation.csv').open('w') as f:
        writer = csv.writer(f)
        writer.writerow(['seed', 'normalized_field', 'fit', 'fidelity', 'energy_error_per_spin'])
        for seed in range(4812000, 4812024):
            J = cpu.make_J(12, seed)
            scale = np.sqrt(np.sum(J**2)/12)
            for field in (.60, .85, 1.10):
                model = cpu.Model(12, seed, field*scale, J=J, compute_gs=True)
                assert model.residual < 1e-8
                for name, doc in fits.items():
                    state = model.state(predict(model, doc), L)
                    writer.writerow([seed, field, name, model.fidelity(state),
                                     (model.energy(state)-model.e0)/12])


if __name__ == '__main__':
    validate()
