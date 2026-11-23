"""Fit output state diagnostics and compare VQE estimators at equal shot cost."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.special import comb

from ..models.observables import LOCAL, PAIRS, allocate, design_frame, design_raw, moments
from ..models.reconstruction import calibration
from ..models.readout_effects import assignment, effects
from ..models.system import DEFAULT_CONFIG
from ..sequence import P


def loss(rho, eta, axis):
    """Vacuum pure loss on one cavity. Tensor order is (A,B,A',B')."""
    n = rho.shape[0]
    view = rho if axis == 0 else rho.transpose(1, 0, 3, 2)
    out = np.zeros_like(view)
    for lost in range(n):
        k = np.arange(lost, n)
        a = np.sqrt(comb(k, lost) * (1-eta)**lost * eta**(k-lost))
        out[:n-lost, :, :n-lost, :] += (
            a[:, None, None, None] * a[None, None, :, None]
            * view[lost:, :, lost:, :])
    return out if axis == 0 else out.transpose(1, 0, 3, 2)


def trace_distance(a, b):
    return float(np.abs(np.linalg.eigvalsh(a-b)).sum()/2)


def state_models(coherent, observed, duration):
    n = int(round(np.sqrt(coherent.shape[0])))
    delta = observed-coherent
    # Mixing into the uniform logical subspace is a more forgiving depolarizing comparison.
    logical = np.where((np.arange(n*n)//n < 8) & (np.arange(n*n) % n < 8))[0]
    logical_mixed = np.zeros_like(coherent)
    logical_mixed[logical, logical] = 1/64
    depol_axis = logical_mixed-coherent
    p = np.clip(np.vdot(depol_axis, delta).real / np.vdot(depol_axis, depol_axis).real, 0, 1)
    nums = np.column_stack(np.unravel_index(np.arange(n*n), (n,n)))
    distance_sq = np.sum((nums[:, None]-nums[None, :])**2, axis=2)
    fit = least_squares(lambda x: np.abs((coherent*np.exp(-x[0]*distance_sq/2)-observed)).ravel(),
                        [.02], bounds=(0, 10))
    dephase = fit.x[0]
    eta = np.exp(-duration/DEFAULT_CONFIG['T1_cavity_A_us'])
    rho_idle_loss = loss(loss(coherent.reshape((n,)*4),eta,0),eta,1).reshape(n*n,n*n)
    # Fit duration-equivalent loss and number dephasing jointly. This is diagnostic:
    # fitting on this same observed state does not test a transferable inverse.
    def loss_dephase(x):
        result = loss(loss(coherent.reshape((n,)*4),np.exp(-x[0]),0),np.exp(-x[0]),1)
        return result.reshape(n*n,n*n)*np.exp(-x[1]*distance_sq/2)
    both = least_squares(lambda x: np.abs(loss_dephase(x)-observed).ravel(),
                         [.04,.02],bounds=(0,3),max_nfev=30)
    return dict(depolarizing_p=float(p),
                depolarizing_residual=trace_distance(coherent+p*depol_axis,observed),
                dephasing_gamma_time=float(dephase),
                number_dephasing_residual=trace_distance(coherent*np.exp(-dephase*distance_sq/2),observed),
                idle_loss_transmissivity=float(eta),
                idle_loss_residual=trace_distance(rho_idle_loss,observed),
                loss_dephase_residual=trace_distance(loss_dephase(both.x),observed),
                loss_dephase_parameters=both.x.tolist())


def observables(rho):
    """Original ZZ pairs and total X with zero scores on relevant leaked modes."""
    n = int(round(np.sqrt(rho.shape[0])))
    flip = []
    sign = []
    for bit in range(3):
        x = np.zeros((n,n))
        x[np.arange(8),np.arange(8)^(1<<bit)] = 1
        flip.append(x)
        sign.append(np.diag(np.pad(1-2*((np.arange(8)>>bit)&1),(0,n-8))))
    ops = []
    for i,j in PAIRS:
        a,p = LOCAL[i]
        b,q = LOCAL[j]
        if a == b:
            local = flip[p] @ flip[q]
            ops.append(np.kron(local,np.eye(n)) if a == 0 else np.kron(np.eye(n),local))
        else:
            ops.append(np.kron(flip[p],flip[q]) if a == 0 else np.kron(flip[q],flip[p]))
    ops.append(np.kron(sum(sign),np.eye(n))+np.kron(np.eye(n),sum(sign)))
    return np.array([np.sum(op.T*rho).real for op in ops])


def readout_design(full, scale=1., assignment_rate=0.):
    # Pair every setting with an equally long idle on any undriven side.
    # The transfer model assumes the three auxiliary qubits in g at this boundary.
    record = json.loads((P/'pulses/readout.json').read_text())
    eta = np.exp(-scale*record['value']/(2*np.pi*DEFAULT_CONFIG['T1_cavity_A_us']))
    idle = np.zeros((9,8,8))
    for incoming in range(8):
        for outgoing in range(incoming+1):
            idle[outgoing,incoming,incoming] = (comb(incoming,outgoing)*eta**outgoing
                                                *(1-eta)**(incoming-outgoing))
    bank = np.stack([assignment(idle,assignment_rate),assignment(full,assignment_rate)])
    return design_raw(bank),design_frame(bank,calibration(bank,.001,optimize=False))


def summary(v, h, stats=()):
    # U-statistic for squared correlations of the combined independent batches.
    V = sum((cov*weight**2/n for cov,n,weight in stats),np.zeros((16,16)))
    chi_cov = V[:15,:15]
    c = v[:15]
    # Independent batch correction to the quadratic variance using n(n-1).
    chi_var = ((4*c@chi_cov@c + 2*np.sum(chi_cov**2))
               + sum(2*weight**4*np.sum(cov[:15,:15]**2)/(n*n*(n-1))
                     for cov,n,weight in stats))/9
    return dict(energy=float(h@v),chi=float(1+c@c/3),
                energy_shot_se=float(np.sqrt(max(0,h@V@h))),
                chi_shot_se=float(np.sqrt(max(0,chi_var))))


def estimate_combination(cases, designs, h, J, B, weights, shots):
    # Total shot budget is shared across scales. Allocate roughly in proportion
    # to the absolute extrapolation weights before applying the setting allocator.
    fraction = np.abs(weights)/np.abs(weights).sum()
    budgets = np.floor(shots*fraction).astype(int)
    budgets[np.argmax(fraction)] += shots-budgets.sum()
    mean = np.zeros(16)
    terms = []
    counts = []
    for data,design,weight,budget in zip(cases,designs,weights,budgets):
        prob = np.array([data[f'p{a}{b}'] for a,b in design['settings']])
        mu,cov = moments(prob,design['y'])
        allocation = allocate(design,dict(J=J,B=B),budget)
        mean += weight*(design['f']@mu)
        terms.extend((c,int(n),float(weight*f)) for c,n,f in zip(cov,allocation,design['f']))
        counts.append(allocation.tolist())
    return dict(**summary(mean,h,terms),counts=counts,weights=list(weights))


def analyze(cases, shots):
    initial = cases['0']
    coherent = initial['rho'].astype(complex)
    n = int(round(np.sqrt(len(coherent))))
    logical = np.array([a*n+b for a in range(8) for b in range(8)])
    psi = np.zeros(n*n,complex)
    psi[logical] = initial['ideal']
    ideal = np.outer(psi,psi.conj())
    J, B = initial['J'],float(initial['B'])
    h = np.r_[[J[i,j] for i,j in PAIRS],-B]
    ideal_obs = observables(ideal)
    coherent_obs = observables(coherent)
    result = dict(ideal=summary(ideal_obs,h),coherent=summary(coherent_obs,h),states={})
    vals = {}
    for label,data in cases.items():
        rho = data['rho'].astype(complex)
        aux = data['aux_populations']
        meta = json.loads(str(data['metadata']))
        assert abs(np.trace(rho)-1)<1e-5 and abs(aux.sum()-1)<1e-5
        assert np.linalg.eigvalsh(rho)[0]>-1e-6
        vals[label] = observables(rho)
        result['states'][label] = dict(
            **meta, **summary(vals[label],h),
            trace_distance_from_coherent=trace_distance(rho,coherent),
            trace_distance_from_ideal=trace_distance(rho,ideal),
            purity=float(np.vdot(rho,rho).real),logical_survival=float(rho.diagonal()[logical].real.sum()),
            all_aux_ground=float(aux[0,0,0]),
            ground_state_fidelity=float(np.vdot(data['ground_state'],rho[np.ix_(logical,logical)]@data['ground_state']).real))
        if label in ('1','cavity','transmon'):
            result['states'][label]['model_fits'] = state_models(coherent,rho,meta['prep_duration_us'])
    if not all(k in cases and 'p11' in cases[k] for k in ('1','1.5','2')):
        return result
    with np.load(P/'calibration/compact_ancilla.npz') as bank:
        raw, calibrated = readout_design(bank['effects'][1])
    record = json.loads((P/'pulses/readout.json').read_text())
    calibrated_scaled = {1:calibrated}
    for scale in (1.5, 2.):
        scaled, _ = effects(record, T1=DEFAULT_CONFIG['T1_cavity_A_us']/scale,
                            ancilla_noise=True, ancilla_T1=DEFAULT_CONFIG['T1_local_A_us']/scale,
                            ancilla_T2=DEFAULT_CONFIG['T2_local_A_us']/scale)
        calibrated_scaled[scale] = readout_design(scaled, scale)[1]
    strategies = [
        ('raw_two',[1],[1],[raw]),
        ('calibrated_four',[1],[1],[calibrated]),
        ('linear_zne_1_1p5',[1,1.5],[3,-2],[calibrated,calibrated_scaled[1.5]]),
        ('linear_zne_1_2',[1,2],[2,-1],[calibrated,calibrated_scaled[2]]),
        ('quadratic_zne',[1,1.5,2],[6,-8,3],[calibrated,calibrated_scaled[1.5],calibrated_scaled[2]])]
    result['estimators'] = {}
    for label,scales,weights,design in strategies:
        r = estimate_combination([cases[f'{s:g}'] for s in scales],design,h,J,B,weights,shots)
        prep = summary(sum(w*vals[f'{s:g}'] for s,w in zip(scales,weights)),h)
        r['oracle_pre_readout_energy'] = prep['energy']
        r['oracle_pre_readout_chi'] = prep['chi']
        for obs in ('energy','chi'):
            r[f'{obs}_error_ideal'] = r[obs]-result['ideal'][obs]
            r[f'{obs}_error_coherent'] = r[obs]-result['coherent'][obs]
            r[f'{obs}_rmse_ideal'] = float(np.hypot(r[f'{obs}_error_ideal'],r[f'{obs}_shot_se']))
        result['estimators'][label] = r
    # Stress test both branches with a known synthetic, independent 1% assignment error.
    d = cases['1'].copy()
    assignment_rate = .01
    matrix = assignment(np.eye(9),assignment_rate)
    for pair in ('00','01','10','11'):
        d['p'+pair] = (matrix@d['p'+pair].reshape(9,9)@matrix.T).ravel()
    with np.load(P/'calibration/compact_ancilla.npz') as bank:
        _, corrected = readout_design(bank['effects'][1],assignment_rate=assignment_rate)
    result['assignment_stress'] = {
        label:estimate_combination([d],[dsgn],h,J,B,[1],shots)
        for label,dsgn in [('raw',raw),('calibration_ignores_assignment',calibrated),
                           ('calibration_includes_assignment',corrected)]}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,default=P/'results'/'noise_sweep')
    parser.add_argument('--shots',type=int,default=8192)
    args = parser.parse_args()
    data = defaultdict(dict)
    for path in sorted(args.input.glob('L*.npz')):
        with np.load(path) as f:
            info = json.loads(str(f['metadata']))
            data[info['L']][info['case']] = dict(f)
    if not data:
        parser.error('No sweep output found.')
    report = {f'L{depth}':analyze(cases,args.shots) for depth,cases in data.items() if '0' in cases}
    destination = args.input/'analysis.json'
    destination.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(destination)


if __name__ == '__main__':
    main()
