"""Refit subsets of one-layer Nov3 controls and evaluate on paired CPU test cases."""
import csv
import json

from production import DEFAULT, ROOT, angles, covariates, cpu, load_ref, loss_function, minimize, np
from qaoa_matched import valid_cases


def main():
    plan = json.loads((DEFAULT / 'manifest.json').read_text())
    for n, extra in json.loads((DEFAULT / 'top_up_seeds.json').read_text()).items():
        plan['cohorts'][n]['top_up'] = extra
    bundle = json.loads((DEFAULT / 'transfer.json').read_text())
    fit = bundle['fits']['1']
    models = []
    for item in plan['training']:
        j = cpu.make_J(6, item['seed'])
        j /= np.linalg.norm(j) / np.sqrt(6)
        models.append(cpu.Model(6, item['seed'], item['normalized_field'], J=j, compute_gs=True))
    fields = np.array([m.b for m in models])
    data = fields, np.stack([m.diags for m in models], axis=1), np.stack([m.gs.real for m in models]), models[0].shell, models
    edges = np.array([-np.linalg.eigvalsh(m.J)[0] for m in models])
    objective = loss_function(data, {'field_center': fit['center']}, 1, 'layer_fidelity', np.log(fit['edge_mean']/edges))
    rng = np.random.default_rng(760600231)
    starts = []
    for _ in range(12):
        base = rng.normal(0, .4, 6)
        base[0] = rng.uniform(.12, .64)
        starts.append(np.r_[base, -.6, 0., 0.])
    controls = {'standard': [], 'K_only': [1], 'M_only': [2], 'K_and_M': [1,2],
                'mixer_only': [4,5], 'full': [1,2,4,5]}
    fitted = {}
    for label, extra in controls.items():
        mask = sorted([0,3,6,7,8] + extra)
        def expand(v):
            x = np.zeros(9)
            x[mask] = v
            return x
        def restricted(v):
            loss, grad = objective(expand(v))
            return loss, grad[mask]
        pilots = [minimize(restricted, x[mask], jac=True, method='BFGS', options={'maxiter':12}) for x in starts]
        finals = [minimize(restricted, r.x, jac=True, method='BFGS', options={'maxiter':400,'gtol':1e-7})
                  for r in sorted(pilots,key=lambda r:r.fun)[:3]]
        fitted[label] = expand(min(finals,key=lambda r:r.fun).x)
    rows = []
    for n in (6,9,12):
        values = []
        errors = []
        for _, seed in valid_cases(DEFAULT,n,plan):
            ref = load_ref(DEFAULT,n,seed)
            m = cpu.Model(n, seed, ref['B'], J=ref['J'])
            m.gs = np.r_[ref['gs_even'],ref['gs_even'][::-1]] / np.sqrt(2.)
            scale = np.linalg.norm(m.J)/np.sqrt(n)
            r, log_edge = covariates(m, scale, fit, bundle['edge_bounds'])
            states = [m.state(angles(x,1,scale,r,log_edge,fit['center'])[0],1) for x in fitted.values()]
            values.append([m.fidelity(state) for state in states])
            errors.append([m.energy(state) - float(ref['E0']) for state in states])
        matrix = 100*np.asarray(values)
        for i,(label,x) in enumerate(fitted.items()):
            rows.append([n,label,len(matrix),100*(1-objective(x)[0]),matrix[:,i].mean(),
                         (matrix[:,i]-matrix[:,0]).mean(),(matrix[:,i]-matrix[:,0]).std(ddof=1)/np.sqrt(len(matrix)),np.mean(errors,axis=0)[i]])
    path = ROOT/'runs/qaoa_matched_transfer/l1_control_ablation.csv'
    with path.open('w',newline='') as stream:
        w=csv.writer(stream)
        w.writerow(['N','controls','cases','train_F_pct','test_F_pct','gain_over_standard_pp','paired_SEM_pp','mean_total_energy_error'])
        w.writerows(rows)
    print(path.read_text())


if __name__ == '__main__':
    main()
