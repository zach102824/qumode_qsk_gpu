"""Fit at six spins and compare field-conditioned schedules at twelve spins."""
import csv
import json
from copy import copy

from preproduction_fields import score
from training_sizes import L, OUT, cpu, field, load, minimize, np, train

FIELDS = (.35, .55, .75, .95, 1.15, 1.35)


def shifted_catalog(catalog, ratios):
    shifted = []
    for (model, attempt, ref), ratio in zip(catalog, ratios, strict=True):
        model = copy(model)
        model.b = float(ratio * np.sqrt(np.sum(model.J**2) / 6))
        shifted.append((model, attempt, ref))
    return shifted


def fit():
    catalog = [load(6, index) for index in range(70)]
    archive = json.loads((OUT / 'training_sizes_schedules.json').read_text())['6']
    ratios = np.random.default_rng(65124).permutation(np.linspace(.35, 1.35, len(catalog)))
    wide = train((6,), {6: shifted_catalog(catalog, ratios)})
    anchors = {}
    angles = np.array(wide['frozen'])
    for ratio in FIELDS:
        models = [model for model, _, _ in shifted_catalog(catalog, [ratio]*len(catalog))]

        def objective(theta):
            scores = [cpu.nov3_energy_grad(m, theta, L)[:2] for m in models]
            energy, grad = zip(*scores)
            return np.mean(energy)/6, np.mean(grad, axis=0)/6

        fit = minimize(objective, angles, jac=True, method='BFGS',
                       options={'gtol': 1e-7, 'maxiter': 150})
        angles = fit.x
        anchors[ratio] = dict(angles=angles.tolist(), energy=float(fit.fun),
                              status=str(fit.message))
    return dict(archived=archive, wide=wide, anchors=anchors)


def compare(fits, output=None):
    reference_fit = json.loads((OUT / 'training_sizes_schedules.json').read_text())['12']
    output = output or OUT / 'n6_field_transfer_validation.csv'
    with output.open('w') as dst:
        writer = csv.writer(dst)
        writer.writerow(['seed', 'regime', 'field_ratio', 'fit', 'fidelity', 'error_per_spin', 'plus_fidelity'])

        def evaluate(model, regime):
            anchors = np.array([fits['anchors'][ratio]['angles'] for ratio in FIELDS])
            angles = [np.interp(field(model), FIELDS, column) for column in anchors.T]
            interpolated = dict(frozen=angles, field_center=field(model), slopes=[0., 0.])
            comparators = dict(archived=fits['archived'], wide=fits['wide'],
                               interpolated=interpolated)
            if 'wide280' in fits:
                comparators['wide280'] = fits['wide280']
            if regime != 'archived_peak':
                comparators['n12_reference'] = reference_fit
            score(model, regime, comparators, writer)

        for index in range(60):
            model, _, ref = load(12, index)
            with np.load(ref) as data:
                model.load_gs(data['gs'], float(data['E0']))
            evaluate(model, 'archived_peak')
        for seed in range(6812000, 6812032):
            J = cpu.make_J(12, seed)
            scale = np.sqrt(np.sum(J**2)/12)
            for ratio in (.60, .85, 1.10):
                model = cpu.Model(12, seed, ratio*scale, J=J, compute_gs=True)
                assert model.residual < 1e-8
                evaluate(model, f'fixed_{ratio:.2f}')


if __name__ == '__main__':
    coefficients = fit()
    (OUT / 'n6_field_transfer_fits.json').write_text(json.dumps(coefficients, indent=2) + '\n')
    compare(coefficients)
