"""Compare six-spin transfer with shared BFGS refit on an ensemble at each target size."""
import argparse
import csv
import json

from transfer import Model, gradients, records, runtime
from training_sizes import OUT, cpu, minimize, np


TRAIN = range(24, 36)
COUNTS = {6: 70, 9: 60, 12: 60, 15: 60, 18: 60, 21: 12}
MAXITER = 35


def load_model(n, i, gpu, ground=False):
    seed, _, ref = records(n, i)
    with np.load(ref) as data:
        host = cpu.Model(n, seed, float(data['b']), J=data['J'])
        if gpu:
            built = dict(diags=host.diags, shell=host.shell, groups=host.groups)
            model = Model(n, seed, host.b, J=host.J, built=built)
        else:
            model = host
        if ground:
            model.load_gs(data['gs'], float(data['E0']))
    scale = np.sqrt(np.sum(model.J**2) / n)
    return model, scale


def angles(x, scale, delta):
    theta, slopes = x[:-2], x[-2:]
    factors = np.ones_like(theta)
    factors[0] = (1 + slopes[0]*delta)/scale
    factors[3:] = 1 + slopes[1]*delta
    return theta*factors, factors


def train(models, depth, fit, gpu):
    center = fit['field_center']
    init = np.r_[fit['frozen'], fit['slopes']]
    best = (np.inf, init)

    def objective(x):
        nonlocal best
        grad = np.zeros_like(x)
        energy = 0.
        for model, scale in models:
            delta = model.b/scale - center
            theta, factors = angles(x, scale, delta)
            if gpu:
                e, g, _ = gradients.energy_grad(model, theta, 'nov3', depth)
            else:
                e, g, _ = cpu.nov3_energy_grad(model, theta, depth)
            energy += e
            grad[:-2] += g*factors
            grad[-2] += g[0]*x[0]*delta/scale
            grad[-1] += np.dot(g[3:], x[3:-2])*delta
        norm = len(models)*models[0][0].n
        objective_value = float(energy/norm)
        if objective_value < best[0]:
            best = objective_value, x.copy()
        return objective_value, grad/norm

    result = minimize(objective, init, method='BFGS', jac=True,
                      options=dict(maxiter=MAXITER, gtol=1e-6))
    return best[1], dict(energy=best[0], iterations=result.nit, evaluations=result.nfev,
                         converged=bool(result.success), status=str(result.message))


def scores(model, scale, depth, x, center, gpu):
    theta, _ = angles(x, scale, model.b/scale-center)
    if gpu:
        e, state = model.energy_of_params(theta, depth)
    else:
        state = model.state(theta, depth)
        e = model.energy(state)
    return model.fidelity(state), (e-model.e0)/model.n


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('sizes', nargs='+', type=int, choices=COUNTS)
    parser.add_argument('--gpu', action='store_true')
    args = parser.parse_args()
    if args.gpu:
        runtime.acquire(0, activate=True)
    fits = json.loads((OUT/'n6_comparison_depth_fits.json').read_text())
    for n in args.sizes:
        ensemble = [load_model(n, i, args.gpu) for i in TRAIN]
        refits = {}
        for depth in range(1, 7):
            fit = fits[str(depth)]
            x, status = train(ensemble, depth, fit, args.gpu)
            refits[depth] = dict(parameters=x.tolist(), **status)
            print(n, depth, status, flush=True)
        del ensemble
        (OUT/f'target_ensemble_n{n}_fit.json').write_text(json.dumps(refits, indent=2)+'\n')
        with (OUT/f'target_ensemble_n{n}_scores.csv').open('w') as dst:
            writer = csv.writer(dst)
            writer.writerow(['N', 'L', 'seed', 'transfer_F', 'refit_F', 'transfer_error', 'refit_error'])
            for i in range(COUNTS[n]):
                if i in TRAIN:
                    continue
                model, scale = load_model(n, i, args.gpu, ground=True)
                for depth, refit in refits.items():
                    fit = fits[str(depth)]
                    base = np.r_[fit['frozen'], fit['slopes']]
                    f0,e0 = scores(model, scale, depth, base, fit['field_center'], args.gpu)
                    f1,e1 = scores(model, scale, depth, np.array(refit['parameters']),
                                   fit['field_center'], args.gpu)
                    writer.writerow([n,depth,model.seed,f0,f1,e0,e1])
        print(f'N={n} evaluation complete', flush=True)
        del model
        if args.gpu:
            runtime.free_memory_pool()


if __name__ == '__main__':
    main()
