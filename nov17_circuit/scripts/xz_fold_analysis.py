"""Single-copy X/Z-only gate-fold forecasts, including the true shot costs."""
import json
from pathlib import Path

import numpy as np

from ..models.observables import PAIRS, allocate, moments
from ..sequence import P
from .analyze_noise_sweep import observables, readout_design, trace_distance

ROOT = P/'results'/'xz_mitigation'
BASE = P/'results'/'noise_sweep'


def load_fold(fold, scale):
    parent = BASE if fold == 1 else ROOT/f'fold{fold}'
    with np.load(parent/f'L1_{scale}.npz') as data:
        return dict(data)


def target_energy(data):
    ideal = data['ideal']
    v = observables(np.outer(ideal,ideal.conj()))
    return float(energy_vector(data)@v)


def energy_vector(data):
    return np.r_[[data['J'][i,j] for i,j in PAIRS],-float(data['B'])]


def verified_scores(idle_effects=None):
    outcomes = np.arange(81)
    a,b = outcomes//9,outcomes%9
    valid = (a<8)&(b<8)
    bits = np.array([int(i).bit_count() for i in range(9)])
    k = bits[a]+bits[b]
    flag = valid & (k % 2 == 0)
    if idle_effects is None:
        return np.column_stack(((6-2*k)*flag,flag))
    # Solve for scores on the detected outcome that recover pre-readout
    # logical functions, given the model for photon loss during the X idle.
    response = np.diagonal(idle_effects[:8],axis1=1,axis2=2).real
    parity = (-1.)**bits[:8]
    spin = 3-2*bits[:8]
    functions = np.ones((8,4))
    functions[:,1] = parity
    functions[:,2] = spin
    functions[:,3] = parity*spin
    weights = np.vstack([np.linalg.solve(response.T,functions),np.zeros((1,4))])
    ia,pa,sa,spa = weights[a].T
    ib,pb,sb,spb = weights[b].T
    return np.column_stack(((sa*ib+ia*sb+spa*pb+pa*spb)/2,(ia*ib+pa*pb)/2))


def exact_scores(data, design):
    prob = np.array([data[f'p{a}{b}'] for a,b in design['settings']])
    mu,cov = moments(prob,design['y'])
    return prob,mu,cov


def draw_estimator(data, design, budget, rng, count, verify=False):
    h = energy_vector(data)
    p,mu,cov = exact_scores(data,design)
    n = allocate(design,dict(J=data['J'],B=float(data['B'])),budget)
    if verify:
        # Avoid spending only a few shots on the denominator at the small fold.
        # Keeps the same total budget and uses no target-state information.
        top = np.argmax(n[1:])+1
        extra = min(max(0,32-n[0]),n[top]-2)
        n[0] += extra
        n[top] -= extra
    samples = [rng.multinomial(n[k],v,count)/n[k] for k,v in enumerate(p)]
    values = sum(w*(f@y) for w,f,y in zip(design['f'],samples,design['y']))
    actual = design['f']@mu
    parity_acceptance = None
    if verify:
        y = verified_scores(design['E'][0] if verify=='corrected' else None)
        pair = samples[0]@y
        # Fock outcomes flag parity at detection. The synchronized X/X branch
        # idles first, so physical loss during that idle can change the flag.
        # Fall back to the calibrated unconditioned X estimate on an empty
        # batch, or a badly conditioned deconvolved denominator.
        good=pair[:,1]>=.05
        values[good,-1] = pair[good,0]/pair[good,1]
        numerator,parity_acceptance = p[0]@y
        actual[-1] = numerator/parity_acceptance
    return values,actual,n.tolist(),parity_acceptance


def evaluate(folds, weights, data, design, shots=8192, verify=False,
             time_cap=False, calibration_shots=0, bias=0., exponential=False):
    train_free = shots-calibration_shots
    fraction = np.abs(weights)/np.abs(weights).sum()
    budgets = np.floor(train_free*fraction).astype(int)
    if time_cap:
        # Same pulse-on time as the baseline incl synchronized readout, no
        # allowance for fixed initialization/digitizer overhead.
        duration = np.array([json.loads(str(data[s]['metadata']))['prep_duration_us']+48/(2*np.pi)
                             for s in folds])
        budgets = np.floor(budgets*(duration[0]/duration)).astype(int)
    else:
        budgets[0] += train_free-budgets.sum()
    rng = np.random.default_rng(170231)
    h = energy_vector(data[folds[0]])
    ref = target_energy(data[folds[0]])
    estimates=np.zeros((6000,16))
    exact=np.zeros(16)
    plan=[]
    energy_curves=[]
    exact_curve=[]
    for fold,weight,budget in zip(folds,weights,budgets):
        v,m,n,a=draw_estimator(data[fold],design,int(budget),rng,len(estimates),verify)
        energy_curves.append(v@h)
        exact_curve.append(m@h)
        estimates+=weight*v
        exact+=weight*m
        plan.append(dict(fold=fold,count=int(budget),settings=n,parity_acceptance=a))
    energy=estimates@h+bias
    exact_energy=float(h@exact+bias)
    if exponential:
        def extrapolate(curve):
            y1,y3,y5=curve
            step=y3-y1
            # Pre-set bounds on the decay factor regularize the noise in the
            # three-point curvature. Fallback to the 1,3 line for reversed slopes.
            ratio=np.divide(y5-y3,step,out=np.ones_like(step),where=step>0)
            ratio=np.clip(ratio,.25,.95)
            exp=y1+step*(ratio**(-.5)-1)/(ratio-1)
            return np.where(step>0,exp,y1-.5*step)
        energy=extrapolate(np.asarray(energy_curves))+bias
        exact_energy=float(extrapolate(np.asarray(exact_curve))+bias)
    chi_exact=1+float(exact[:15]@exact[:15])/3
    return dict(mean=float(energy.mean()),shot_sd=float(energy.std(ddof=1)),
                exact=exact_energy,rmse=float(np.sqrt(np.mean((energy-ref)**2))),
                chi_from_mean=chi_exact,ideal_energy=ref,plan=plan,
                calibration_shots=calibration_shots,diagnostic_energy_offset=bias)


def run():
    ROOT.mkdir(exist_ok=True)
    data = {f:load_fold(f,1) for f in (1,3,5) if f==1 or (ROOT/f'fold{f}'/'L1_1.npz').is_file()}
    coherent = {f:load_fold(f,0) for f in data}
    with np.load(P/'calibration'/'compact_ancilla.npz') as bank:
        raw,cal = readout_design(bank['effects'][1])
    report = {
        'pulse_diagnostics': {f:{'noiseless_energy':float(energy_vector(c)@observables(c['rho'])),
                                  'distance_noiseless_from_fold1':trace_distance(c['rho'].astype(complex),
                                                                        coherent[1]['rho'].astype(complex)),
                                  'noisy_energy_before_readout':float(energy_vector(c)@observables(data[f]['rho'])),
                                  'duration_us':json.loads(str(c['metadata']))['prep_duration_us']}
                              for f,c in coherent.items()},
        'experiments':{}
    }
    plans = [('01_raw',(1,),(1.,),raw,False,False),
             ('02_calibrate',(1,),(1.,),cal,False,False),
             ('03_native_field_parity',(1,),(1.,),cal,True,False),
             ('04_linear_13',(1,3),(1.5,-.5),cal,False,False),
             ('05_linear_15',(1,5),(1.25,-.25),cal,False,False),
             ('06_quadratic_135',(1,3,5),(1.875,-1.25,.375),cal,False,False),
             ('07_parity_linear_13',(1,3),(1.5,-.5),cal,True,False),
             ('08_parity_linear_15',(1,5),(1.25,-.25),cal,True,False),
             ('09_parity_linear_timecap',(1,3),(1.5,-.5),cal,True,True),
             ('10_parity_quadratic',(1,3,5),(1.875,-1.25,.375),cal,True,False),
             ('11_idle_corrected_parity_linear',(1,3),(1.5,-.5),cal,'corrected',False),
             ('12_idle_corrected_parity_quadratic',(1,3,5),(1.875,-1.25,.375),cal,'corrected',False),
             ('13_parity_quadratic_timecap',(1,3,5),(1.875,-1.25,.375),cal,True,True)]
    for name,folds,weights,design,verify,time_cap in plans:
        if not all(f in data and 'p11' in data[f] for f in folds):
            continue
        result = evaluate(folds,weights,data,design,verify=verify,time_cap=time_cap)
        report['experiments'][name]=result
        print(name,result['mean'],result['rmse'],flush=True)
    if len(data)==3:
        for name,cap in [('14_parity_exponential',False),('15_parity_exponential_timecap',True)]:
            result=evaluate((1,3,5),(1.875,-1.25,.375),data,cal,verify=True,
                            time_cap=cap,exponential=True)
            # The nonlinear fit here targets energy only.
            result.pop('chi_from_mean')
            report['experiments'][name]=result
            print(name,result['mean'],result['rmse'],flush=True)
    (ROOT/'fold_analysis.json').write_text(json.dumps(report,indent=2)+'\n')
    return report


if __name__=='__main__':
    run()
