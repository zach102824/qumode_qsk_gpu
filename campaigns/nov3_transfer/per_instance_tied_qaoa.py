"""Paired per-instance QAOA BFGS with one shared gamma or independent gammas."""
import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

from production import DEFAULT, DEPTHS, cpu, load_ref, minimize, np, runtime, worker_init, write_json
from production_reference import ReferenceSolver
from qaoa_matched import EvenQAOA, prepare_sample, angles, valid_cases

DRAW = 20261123


def expand(v):
    theta = np.empty(2 * (len(v) - 1))
    theta[::2], theta[1::2] = v[0], v[1:]
    return theta


def solve(sim, diag, gs, start, tied):
    def objective(v):
        theta = expand(v) if tied else v
        loss, grad = sim.evaluate(theta[None, :], diag, gs, True)
        loss, grad = runtime.pack_to_host(loss, grad)
        g = grad.reshape(-1)
        return float(loss[0]), np.r_[g[::2].sum(), g[1::2]] if tied else g

    v = np.r_[start[0], start[1::2]] if tied else start
    r = minimize(objective, v, jac=True, method='BFGS', options={'maxiter':200, 'gtol':1e-7})
    return dict(F=1-float(r.fun), theta=(expand(r.x) if tied else r.x).tolist(),
                iterations=int(r.nit), calls=int(r.nfev), status=int(r.status))


def run(n, out, seeds, fits, config):
    solver = ReferenceSolver(n)
    sim = EvenQAOA(n, solver.xp)
    for seed in seeds:
        path = out / f'{seed}.json'
        rows = json.loads(path.read_text()) if path.exists() else {}
        ref = load_ref(DEFAULT, n, seed)
        diag, gs, cov = prepare_sample(solver, ref, config)
        for depth in DEPTHS:
            key = str(depth)
            if key in rows:
                continue
            rng = np.random.default_rng([DRAW, seed, depth])
            transfer = angles(np.asarray(fits[key]['x']), depth, *cov, config['center'])[0]
            projected = transfer.copy()
            projected[::2] = transfer[::2].mean()
            starts = [projected]
            for sigma in (.12, .45):
                starts.append(expand(rng.normal(0, sigma, depth + 1)))
            if depth > 1:
                prev = np.asarray(rows[str(depth-1)]['tied']['theta'])
                starts.append(np.r_[prev, prev[0], .02])
            else:
                starts.append(expand(rng.normal(0,.75,2)))
            tied_runs = [solve(sim, diag, gs, x, True) for x in starts]
            tied = max(tied_runs, key=lambda r:r['F'])
            independent_runs = [solve(sim, diag, gs, x, False) for x in starts] if depth > 1 else tied_runs
            independent = max(independent_runs, key=lambda r:r['F'])
            # Keep extra, asymmetric warm starts separate from the four-start comparison.
            candidates = [independent, tied]
            if depth > 1:
                candidates.extend(solve(sim, diag, gs, x, False) for x in (np.array(tied['theta']), transfer))
            best = max(candidates, key=lambda r:r['F'])
            rows[key] = dict(tied=tied, independent=independent, independent_extra=best,
                             tied_runs=tied_runs, independent_runs=independent_runs)
            for result in (tied, independent, best):
                theta = np.array(result['theta'])
                f = float(sim.evaluate(theta[None], diag, gs, False)[0])
                np.testing.assert_allclose(f, result['F'], atol=1e-10,rtol=0)
            if depth == 1:
                model = cpu.Model(n,seed,float(ref['B']),J=ref['J'])
                state = model.state(np.array(tied['theta']),depth,'qaoa')
                full_gs = np.r_[ref['gs_even'],ref['gs_even'][::-1]] / np.sqrt(2.)
                np.testing.assert_allclose(abs(np.vdot(full_gs,state))**2,tied['F'],atol=1e-10)
            write_json(path, rows)
        print(f'Completed seed {seed}',flush=True)


def run_size(n):
    matched = DEFAULT.parent / 'qaoa_matched_transfer'
    out = matched / f'per_instance_tied_N{n}'
    plan = json.loads((DEFAULT/'manifest.json').read_text())
    plan['cohorts'][str(n)]['top_up'] = json.loads((DEFAULT/'top_up_seeds.json').read_text())[str(n)]
    pool = [s for _,s in valid_cases(DEFAULT,n,plan)]
    seeds = np.random.default_rng(DRAW).choice(pool,20,replace=False).tolist()
    out.mkdir(exist_ok=True)
    write_json(out/'sample.json',dict(seed=DRAW,instances=seeds))
    fits = json.loads((matched/'transfer.json').read_text())
    config = json.loads((matched/'config.json').read_text())
    with (ProcessPoolExecutor(1,mp_context=get_context('spawn'),initializer=worker_init,initargs=(0,)) as a,
          ProcessPoolExecutor(1,mp_context=get_context('spawn'),initializer=worker_init,initargs=(1,)) as b):
        jobs = [p.submit(run,n,out,seeds[i::2],fits,config) for i,p in enumerate((a,b))]
        for j in jobs:
            j.result()
    rng = np.random.default_rng(DRAW)
    draws = rng.integers(20,size=(10000,20))
    with (out/'summary.csv').open('w',newline='') as dst:
        writer = csv.writer(dst)
        writer.writerow(['L','tied_F_pct','independent_F_pct','gain_pp','lower95','upper95','extra_starts_F_pct','median_gain_pp','gain_exceeds_1pp'])
        for depth in DEPTHS:
            rows = [json.loads((out/f'{s}.json').read_text())[str(depth)] for s in seeds]
            vals = np.array([[r[k]['F'] for k in ('tied','independent','independent_extra')] for r in rows])*100
            delta = vals[:,1]-vals[:,0]
            writer.writerow([depth,*vals[:,:2].mean(axis=0),delta.mean(),*np.quantile(delta[draws].mean(axis=1),[.025,.975]),vals[:,2].mean(),np.median(delta),int((delta>1).sum())])
    print((out/'summary.csv').read_text(),flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--size', type=int, nargs='+', choices=(6, 9, 12, 15, 18, 21),
                        default=[15])
    for n in parser.parse_args().size:
        run_size(n)


if __name__ == '__main__':
    main()
