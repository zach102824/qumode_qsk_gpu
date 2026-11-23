"""Compare small-size training cohorts with a zero-optimization large-size replay."""
import csv
import json

from transfer import L, OUT, blocks, cpu, field, minimize, np, records

COUNTS = {6: 70, 9: 70, 12: 60}
COHORTS = ((6,), (6, 9), (12,), (6, 9, 12))


def load(n, i):
    seed, attempt, reference = records(n, i)
    with np.load(reference) as ref:
        model = cpu.Model(n, seed, float(ref['b']), J=ref['J'])
    return model, attempt, reference


def train(sizes, catalogs, depth=L, maxiter=100):
    samples = []
    starts = []
    for n in sizes:
        for index, (model, attempt, _) in enumerate(catalogs[n]):
            weight = 1 / (len(sizes) * len(catalogs[n]) * n)
            samples.append((model, weight))
            if attempt is not None and index % 5 == 0:
                stem = attempt / 'runs' / f'bfgs_N{n}_seed{model.seed}_L{depth}_nov3'
                k = json.loads(stem.with_name(stem.name + '_pack.json').read_text())['selected']['selected_start']
                x = json.loads(stem.with_name(stem.name + f'_start{k}.json').read_text())['x']
                starts.append((model.seed, np.array(x)))
    fields = np.array([field(m) for m, _ in samples])
    center = float(np.average(fields, weights=[w * m.n for m, w in samples]))

    def objective(x):
        energy = 0.
        grad = np.zeros_like(x)
        for model, weight in samples:
            e, g, _ = cpu.nov3_energy_grad(model, x, depth)
            energy += weight * e
            grad += weight * g
        return energy, grad

    def score(start):
        return sum(weight * model.energy(model.state(start[1], depth))
                   for model, weight in samples)

    fits = []
    for seed, x in sorted(starts, key=score)[:3]:
        fit = minimize(objective, x, method='BFGS', jac=True,
                       options={'gtol': 1e-7, 'maxiter': maxiter})
        frozen = fit.x
        cost, mixer = blocks('nov3', len(frozen))
        directions = np.stack([frozen * cost, frozen * mixer])

        def conditional(slopes):
            energy = 0.
            grad = np.zeros(2)
            for (model, weight), delta in zip(samples, fields - center):
                e, g, _ = cpu.nov3_energy_grad(model, frozen + delta * (slopes @ directions), depth)
                energy += weight * e
                grad += weight * delta * (directions @ g)
            return energy, grad

        fitted_slopes = minimize(conditional, np.zeros(2), method='BFGS', jac=True,
                                 options={'gtol': 1e-8})
        fits.append(dict(field_center=center, field_range=[float(fields.min()), float(fields.max())],
                         frozen=frozen.tolist(), slopes=fitted_slopes.x.tolist(),
                         conditional_energy=fitted_slopes.fun, frozen_energy=fit.fun,
                         seed=seed, frozen_status=str(fit.message), slope_status=str(fitted_slopes.message)))
    winner = min(fits, key=lambda f: f['conditional_energy'])
    return dict(sizes=sizes, count=sum(len(catalogs[n]) for n in sizes), **winner)


def predict(model, doc):
    x = np.array(doc['frozen'])
    cost, mixer = blocks('nov3', len(x))
    cost_slope, mixer_slope = doc['slopes']
    return x * (1 + (field(model) - doc['field_center']) * (cost_slope * cost + mixer_slope * mixer))


def replay(predictors):
    with (OUT / 'training_sizes_per_seed.csv').open('w') as dst:
        writer = csv.writer(dst)
        writer.writerow(['N', 'seed', 'train_cohort', 'field', 'fidelity', 'energy_error_per_spin'])
        for n, count in ((18, 60), (21, 12)):
            for i in range(count):
                model, _, reference = load(n, i)
                with np.load(reference) as ref:
                    gs, e0 = ref['gs'], float(ref['E0'])
                for name, predictor in predictors.items():
                    state = model.state(predict(model, predictor), L)
                    fidelity = abs(np.vdot(gs, state))**2
                    energy_error = (model.energy(state) - e0) / n
                    writer.writerow([n, model.seed, name, field(model), fidelity, energy_error])
                if i % 10 == 0:
                    dst.flush()
                    print(f'Replay N={n}, seed index {i}', flush=True)


if __name__ == '__main__':
    catalogs = {n: [load(n, i) for i in range(count)] for n, count in COUNTS.items()}
    matched = {}
    for sizes in COHORTS:
        name = '+'.join(map(str, sizes))
        matched[name] = train(sizes, catalogs)
        print(name, matched[name], flush=True)
    original = json.loads((OUT / 'schedules.json').read_text())
    matched['published'] = dict(field_center=original['field_center'], **original['nov3'])
    (OUT / 'training_sizes_schedules.json').write_text(json.dumps(matched, indent=2) + '\n')
    replay(matched)
