"""Train and score three QAOA baselines on the Nov3 production cohorts."""
import argparse
import csv
import json
import os
from concurrent.futures import ProcessPoolExecutor
from fcntl import LOCK_EX, LOCK_NB, flock
from multiprocessing import get_context
from pathlib import Path

from production import (
    DEFAULT, DEPTHS, DEVICES, SIZES, atomic_npz, combine, cpu, distributed,
    load_ref, minimize, np, runtime, score_file, worker_init, write_json,
)
from production_reference import ReferenceSolver
from qumode_qsk_gpu import kernels

METHODS = ('transfer', 'fresh', 'warm')
SEED = 75870355


class EvenQAOA:
    """The even spin-flip basis represents a bit string and its complement once."""

    def __init__(self, n, xp):
        self.xp = xp
        self.dim = 1 << (n - 1)
        labels = np.arange(self.dim, dtype=np.uint32)
        weights = np.zeros(self.dim, dtype=np.int8)
        for bit in range(n - 1):
            weights += ((labels >> bit) & 1).astype(np.int8)
        # The last spin flips all representative bits in the even sector.
        self.mixer = xp.asarray(n - 1 - 2 * weights + (1 - 2 * (weights % 2)))
        if xp is np:
            signs = 1 - 2 * (weights[labels[:, None] & labels] % 2)
            matrix = signs.astype(float) / np.sqrt(self.dim)
            self.transform = lambda state: state @ matrix
        else:
            self.transform = lambda state: kernels.walsh_inplace(state, n - 1)

    def evaluate(self, theta, diag, ground, gradient, *, transverse_field=None):
        xp = self.xp
        theta = xp.asarray(theta)
        state = xp.full((len(theta), self.dim), 1 / np.sqrt(self.dim), dtype=xp.complex128)
        history = []
        layers = theta.T.reshape(-1, 2, len(theta))
        for layer, (gamma, beta) in enumerate(layers):
            phase = xp.exp(-1j * gamma[:, None] * diag)
            mixed_phase = xp.exp(-1j * beta[:, None] * self.mixer)
            cost_state = state * phase
            spectral_state = self.transform(cost_state.copy() if gradient else cost_state)
            spectral_state *= mixed_phase
            if gradient:
                history.append((phase, mixed_phase, cost_state, spectral_state.copy()))
            if transverse_field is not None and layer == len(layers) - 1:
                mixer_energy = xp.sum(xp.abs(spectral_state) ** 2 * self.mixer, axis=-1)
            state = self.transform(spectral_state)
        overlap = xp.sum(state * ground, axis=-1)
        fidelity = xp.abs(overlap) ** 2
        if transverse_field is not None:
            cost_energy = xp.sum(xp.abs(state) ** 2 * diag, axis=-1)
            return fidelity, cost_energy - transverse_field * mixer_energy
        if not gradient:
            return fidelity
        adjoint = -overlap[:, None] * ground
        g = xp.empty_like(theta)
        for layer in range(len(history) - 1, -1, -1):
            phase, mixed_phase, cost_state, spectral_state = history[layer]
            adjoint = self.transform(adjoint)
            g[:, 2 * layer + 1] = 2 * xp.sum(
                (adjoint.conj() * spectral_state).imag * self.mixer, axis=-1)
            adjoint *= mixed_phase.conj()
            adjoint = self.transform(adjoint)
            g[:, 2 * layer] = 2 * xp.sum((adjoint.conj() * cost_state).imag * diag, axis=-1)
            adjoint *= phase.conj()
        return 1 - fidelity, g


def features(J, field, config):
    scale = np.linalg.norm(J) / np.sqrt(len(J))
    edge = -np.linalg.eigvalsh(J)[0] / scale
    return scale, field / scale, np.log(config['edge_mean'] / np.clip(edge, *config['edge_bounds']))


def angles(x, depth, scale, r, log_edge, center):
    p = 2 * depth
    field = r * np.exp(x[-1] * log_edge)
    delta = field - center
    slopes = np.empty(p)
    slopes[0::2] = x[p]
    slopes[1::2] = x[p+1:-1]
    factors = 1 + delta[..., None] * slopes
    factors[..., 0::2] /= scale[..., None]
    return factors * x[:p], factors, delta, slopes, field


def pullback(x, g, info, scale, log_edge):
    _, factors, delta, slopes, field = info
    p = g.shape[-1]
    response = x[:p] * slopes
    g_scaled = g.copy()
    g_scaled[..., 0::2] /= scale[..., None]
    sensitivity = g_scaled * x[:p] * delta[..., None]
    base = (g * factors).reshape(-1, p).sum(axis=0)
    beta = sensitivity[..., 1::2].reshape(-1, p // 2).sum(axis=0)
    exponent = np.sum((g_scaled @ response) * field * log_edge)
    return np.r_[base, sensitivity[..., 0::2].sum(), beta, exponent]


def small_training(plan, config):
    models = []
    for sample in plan['training']:
        J = cpu.make_J(6, sample['seed'])
        J /= np.linalg.norm(J) / np.sqrt(6)
        models.append(cpu.Model(6, sample['seed'], sample['normalized_field'], J=J, compute_gs=True))
    sim = EvenQAOA(6, np)
    diag = np.array([m.diags[0][:sim.dim] for m in models])
    ground = np.array([np.sqrt(2) * m.gs.real[:sim.dim] for m in models])
    cov = tuple(np.array(v) for v in zip(*(features(m.J, m.b, config) for m in models)))
    scale, r, log_edge = cov

    def objective(x, depth):
        info = angles(x, depth, *cov, config['center'])
        loss, g = sim.evaluate(info[0], diag, ground, True)
        return loss.mean(), pullback(x, g, info, scale, log_edge) / len(models)

    # Audit against the existing full-space simulator and finite differences.
    rng = np.random.default_rng(SEED)
    theta = rng.normal(0, .2, 6)
    loss, _ = sim.evaluate(theta[None], diag[:1], ground[:1], True)
    _, _, expected_state = cpu.qaoa_energy_grad(models[0], theta, 3)
    np.testing.assert_allclose(loss[0], 1 - abs(np.vdot(models[0].gs, expected_state)) ** 2, atol=1e-12)
    x = rng.normal(0, .15, 11)
    basis = np.eye(len(x)) * 1e-6
    fd = [(objective(x + v, 3)[0] - objective(x - v, 3)[0]) / 2e-6 for v in basis]
    np.testing.assert_allclose(objective(x, 3)[1], fd, rtol=2e-5, atol=2e-8)
    return objective


def start(rng, depth, sigma):
    return np.r_[rng.normal(0, sigma, 2 * depth), np.zeros(depth + 2)]


def optimize(objective, x, iterations, gtol, incumbent=None):
    best = [np.inf, x.copy()] if incumbent is None else list(incumbent)
    calls = 0

    def tracked(params):
        nonlocal calls
        result = objective(params)
        calls += 1
        if result[0] < best[0]:
            best[:] = result[0], params.copy()
        if calls % 25 == 0:
            print(f'  objective calls={calls} best fidelity={1-best[0]:.7f}', flush=True)
        return result

    result = minimize(tracked, x, method='BFGS', jac=True,
                      options={'maxiter': iterations, 'gtol': gtol})
    return dict(x=best[1].tolist(), training_F=1-float(best[0]), evaluations=calls,
                iterations=int(result.nit), message=str(result.message))


def train_transfer(out, plan, config, *, depths=DEPTHS):
    path = out / 'transfer.json'
    fits = json.loads(path.read_text()) if path.exists() else {}
    if all(str(depth) in fits for depth in depths):
        return fits
    objective = small_training(plan, config)
    for depth in depths:
        key = str(depth)
        if key in fits:
            continue
        print(f'QAOA transfer training N=6 L={depth}', flush=True)
        rng = np.random.default_rng(SEED + depth)
        def loss(x):
            return objective(x, depth)
        pilots = [optimize(loss, start(rng, depth, .4), 12, 1e-5) for _ in range(12)]
        finalists = sorted(pilots, key=lambda fit: -fit['training_F'])[:3]
        fitted = [optimize(loss, np.array(fit['x']), 400, 1e-7) for fit in finalists]
        fits[key] = max(fitted, key=lambda fit: fit['training_F'])
        write_json(path, fits)
    return fits


def audit_gpu(n, device):
    xp = runtime.xp()
    rng = np.random.default_rng(SEED)
    models = []
    for _ in range(2):
        vectors = rng.normal(size=(2, 1 << (n - 1)))
        models.append((vectors[0], vectors[1] / np.linalg.norm(vectors[1])))
    diag, ground = (np.array(v) for v in zip(*models))
    theta = rng.normal(0, .2, (2, 8))
    expected = EvenQAOA(n, np).evaluate(theta, diag, ground, True)
    actual = EvenQAOA(n, xp).evaluate(theta, xp.asarray(diag), xp.asarray(ground), True)
    for have, want in zip(actual, expected):
        np.testing.assert_allclose(xp.asnumpy(have), want, atol=2e-12, rtol=2e-11)
    return device


def prepare_sample(solver, ref, config):
    xp = solver.xp
    diag = solver.diagonal_for(ref['J'])
    ground = xp.asarray(ref['gs_even'])
    cov = tuple(np.asarray(v) for v in features(ref['J'], float(ref['B']), config))
    return diag, ground, cov


def prepare_ensemble(source, n, seeds, config):
    global ensemble
    solver = ReferenceSolver(n)
    sim = EvenQAOA(n, solver.xp)
    samples = []
    for i, seed in enumerate(seeds):
        ref = load_ref(source, n, seed)
        if not bool(ref['gpu_verified']):
            raise ValueError(f'Unverified refit reference N={n}, seed={seed}')
        diag, ground, cov = prepare_sample(solver, ref, config)
        if n >= 21 and i >= 32:
            diag, ground = map(solver.xp.asnumpy, (diag, ground))
        samples.append((diag, ground, cov))
    ensemble = sim, samples


def release_ensemble():
    global ensemble
    ensemble = None
    runtime.free_memory_pool()


def shard_loss(x, depth, center):
    sim, samples = ensemble
    xp = sim.xp
    total = 0.
    grad = np.zeros_like(x)
    if sim.dim <= 1 << 14:
        diag, ground, cov = zip(*samples)
        scale, r, log_edge = (np.array(v) for v in zip(*cov))
        info = angles(x, depth, scale, r, log_edge, center)
        loss, g = sim.evaluate(info[0], xp.stack(diag), xp.stack(ground), True)
        return float(loss.sum()), pullback(x, xp.asnumpy(g), info, scale, log_edge), len(samples)
    for diag, ground, cov in samples:
        scale, _, log_edge = cov
        info = angles(x, depth, *cov, center)
        loss, g = sim.evaluate(info[0][None], xp.asarray(diag), xp.asarray(ground), True)
        loss_host, grad_host = runtime.pack_to_host(loss, g)
        total += float(loss_host[0])
        grad += pullback(x, grad_host[0], info, scale, log_edge)
    return total, grad, len(samples)


def fit_size(pools, source, out, n, plan, config):
    path = out / f'fits_N{n}.json'
    fits = json.loads(path.read_text()) if path.exists() else {m: {} for m in METHODS[1:]}
    if sum(map(len, fits.values())) == 2 * len(DEPTHS):
        return fits
    seeds = plan['cohorts'][str(n)]['refit']
    distributed(pools, prepare_ensemble, [(source, n, seeds[i::2], config) for i in range(2)])
    try:
        for depth in DEPTHS:
            key = str(depth)
            def objective(x):
                return combine(distributed(pools, shard_loss, [(x, depth, config['center'])] * 2))
            for method in METHODS[1:]:
                if key in fits[method]:
                    continue
                print(f'QAOA {method} N={n} L={depth}', flush=True)
                rng = np.random.default_rng(SEED + 10 * n + depth)
                incumbent = None
                if method == 'fresh':
                    x = start(rng, depth, .05)
                elif depth == 1:
                    fits[method][key] = fits['fresh'][key]
                    write_json(path, fits)
                    continue
                else:
                    prev = fits[method][str(depth - 1)]
                    before = np.asarray(prev['x'])
                    p = 2 * (depth - 1)
                    x = np.r_[before[:p], 0., 0., before[p:-1], 0., before[-1]]
                    incumbent = (1 - prev['training_F'], x.copy())
                    x[p:p+2] = rng.normal(0, .015, 2)
                fits[method][key] = optimize(objective, x, plan['fit_iterations'], plan['gtol'], incumbent)
                write_json(path, fits)
                print(f'  done N={n} L={depth} {method}: F={fits[method][key]["training_F"]:.7f}', flush=True)
    finally:
        distributed(pools, release_ensemble, [(), ()])
    return fits


def score_shard(source, out, n, cases, transfer, fits, config):
    solver = ReferenceSolver(n)
    xp = solver.xp
    sim = EvenQAOA(n, xp)
    for i, (cohort, seed) in enumerate(cases):
        save = out / 'scores' / f'N{n}' / f'{seed}.npz'
        if save.exists():
            continue
        diag, ground, cov = prepare_sample(solver, load_ref(source, n, seed), config)
        fidelity = []
        for depth in DEPTHS:
            key = str(depth)
            coefficients = [transfer[key]['x'], fits['fresh'][key]['x'], fits['warm'][key]['x']]
            theta = np.stack([angles(np.array(x), depth, *cov, config['center'])[0] for x in coefficients])
            score = xp.asnumpy(sim.evaluate(theta, diag, ground, False))
            if not np.isfinite(score).all() or np.any((score < -1e-10) | (score > 1 + 1e-10)):
                raise ValueError(f'Invalid fidelity N={n}, L={depth}, seed={seed}')
            fidelity.append(np.clip(score, 0, 1))
        atomic_npz(save, seed=seed, cohort=cohort, fidelity=fidelity)
        if (i + 1) % 50 == 0:
            print(f'QAOA N={n}: scored {i + 1}/{len(cases)} on worker {os.getpid()}', flush=True)
    runtime.free_memory_pool()


def valid_cases(source, n, plan):
    groups = plan['cohorts'][str(n)]
    cases = []
    for cohort in ('A', 'B', 'top_up'):
        for seed in groups[cohort]:
            path = score_file(source, cohort, n, seed)
            if path.exists():
                with np.load(path, allow_pickle=False) as record:
                    if bool(record['valid_peak']):
                        cases.append((cohort, seed))
    if len(cases) != 1000 or len({seed for _, seed in cases}) != 1000:
        raise ValueError(f'Expected 1000 unique valid paired cases at N={n}')
    return cases


def summarize_size(source, out, n, cases):
    qaoa, nov3_transfer = [], []
    for cohort, seed in cases:
        with np.load(out / 'scores' / f'N{n}' / f'{seed}.npz', allow_pickle=False) as record:
            qaoa.append(record['fidelity'])
        with np.load(score_file(source, cohort, n, seed), allow_pickle=False) as record:
            nov3_transfer.append(record['fidelities'].reshape(6, 2)[:, 0])
    values = 100 * np.concatenate((np.asarray(nov3_transfer)[..., None], np.stack(qaoa)), axis=-1)
    rng = np.random.default_rng(SEED + n)
    idx = rng.integers(len(cases), size=(6000, len(cases)))
    file = out / f'N{n}.csv'
    with file.with_suffix('.tmp').open('w', newline='') as dst:
        writer = csv.writer(dst)
        writer.writerow(['N', 'L', 'valid', 'nov3_transfer_pct', *[f'qaoa_{m}_pct' for m in METHODS],
                         'nov3_minus_qaoa_transfer_pp', 'lower95_pp', 'upper95_pp',
                         'qaoa_fresh_minus_transfer_pp', 'qaoa_warm_minus_transfer_pp'])
        for depth in DEPTHS:
            m = values[:, depth - 1]
            delta = m[:, 0] - m[:, 1]
            lo, hi = np.quantile(delta[idx].mean(axis=1), [.025, .975])
            writer.writerow([n, depth, len(cases), *m.mean(axis=0), delta.mean(), lo, hi,
                             (m[:, 2] - m[:, 1]).mean(), (m[:, 3] - m[:, 1]).mean()])
    file.with_suffix('.tmp').replace(file)


def execute(source, out):
    out.mkdir(parents=True, exist_ok=True)
    with (out / 'campaign.lock').open('a') as lock:
        flock(lock, LOCK_EX | LOCK_NB)
        plan = json.loads((source / 'manifest.json').read_text())
        top_up = json.loads((source / 'top_up_seeds.json').read_text())
        for n, seeds in top_up.items():
            plan['cohorts'][n]['top_up'] = seeds
        source_fit = json.loads((source / 'transfer.json').read_text())
        config = {key: source_fit['fits']['1'][key] for key in ('edge_mean', 'center')}
        config['edge_bounds'] = source_fit['edge_bounds']
        write_json(out / 'config.json', dict(**config, devices=DEVICES, source=str(source),
                   objective='mean infidelity', target_iterations=plan['fit_iterations'],
                   target_fresh_sigma=.05, warm_new_layer_sigma=.015, seed=SEED,
                   target_training='100 target-size entropy-peak instances, same rule as transfer'))
        try:
            write_json(out / 'status.json', dict(stage='train_transfer'))
            transfer = train_transfer(out, plan, config)
            with (
                ProcessPoolExecutor(1, mp_context=get_context('spawn'), initializer=worker_init,
                                    initargs=(DEVICES[0],)) as first,
                ProcessPoolExecutor(1, mp_context=get_context('spawn'), initializer=worker_init,
                                    initargs=(DEVICES[1],)) as second,
            ):
                pools = (first, second)
                devices = distributed(pools, audit_gpu, [(6, d) for d in DEVICES])
                print(f'CPU/full-space and GPU gradient audits passed on GPUs {devices}', flush=True)
                for n in SIZES:
                    cases = valid_cases(source, n, plan)
                    write_json(out / 'status.json', dict(stage='fit_size', N=n))
                    fits = fit_size(pools, source, out, n, plan, config)
                    write_json(out / 'status.json', dict(stage='score', N=n))
                    distributed(pools, score_shard, [
                        (source, out, n, cases[i::2], transfer, fits, config) for i in range(2)
                    ])
                    summarize_size(source, out, n, cases)
                    print(f'Completed N={n} with {len(cases)} paired test cases', flush=True)
            with (out / 'pooled.tmp').open('w') as dst:
                for i, n in enumerate(SIZES):
                    lines = (out / f'N{n}.csv').read_text().splitlines()
                    dst.write('\n'.join(lines[bool(i):]) + '\n')
            (out / 'pooled.tmp').replace(out / 'pooled.csv')
            write_json(out / 'status.json', dict(stage='complete'))
        except BaseException as exc:
            write_json(out / 'status.json', dict(stage='failed', error=repr(exc)))
            raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=DEFAULT)
    parser.add_argument('--out', type=Path, default=DEFAULT.parent / 'qaoa_matched_transfer')
    args = parser.parse_args()
    execute(args.source.resolve(), args.out.resolve())
