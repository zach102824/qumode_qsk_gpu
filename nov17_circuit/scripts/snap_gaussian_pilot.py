"""Pulse-matched Gaussian probe diagnostics and shorter-SNAP candidate search."""
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import factorial, comb

from ..models.observables import PAIRS
from ..models.phase_control import bus_detunings, propagate, gate_metrics
from ..models.system import DEFAULT_CONFIG as CFG
from ..sequence import ORDER, P, W8, cost_phases, load_saved, shell_phases
from .analyze_noise_sweep import observables


def bus_kernel(record,n=12,noise=True):
    """Traced bus dynamics with fixed photon numbers in each coherence block."""
    delta = bus_detunings(n).ravel()
    rows = np.array(record['parameters']).reshape(-1,2)
    dt = record['duration_us']/len(rows)
    kernels = np.zeros((n*n,n*n,2,2),complex)
    kernels[:,:,0,0] = 1
    def half_dissipation(x):
        if not noise:
            return x
        survival = np.exp(-dt/(2*CFG['T1_bus_us']))
        coherence = np.exp(-dt/(2*CFG['T2_bus_us']))
        x[:,:,0,0] += (1-survival)*x[:,:,1,1]
        x[:,:,1,1] *= survival
        x[:,:,0,1] *= coherence
        x[:,:,1,0] *= coherence
        return x
    for i,q in rows:
        h = np.zeros((n*n,2,2),complex)
        h[:,1,1] = -delta
        h[:,1,0] = 2*np.pi*(i+1j*q)
        h[:,0,1] = h[:,1,0].conj()
        val,v = np.linalg.eigh(h)
        u = (v*np.exp(-1j*dt*val)[:,None,:])@v.conj().transpose(0,2,1)
        kernels = half_dissipation(kernels)
        kernels = u[:,None]@kernels@u.conj().transpose(0,2,1)[None,:]
        kernels = half_dissipation(kernels)
    return np.trace(kernels,axis1=2,axis2=3)


def loss(rho, eta):
    n = int(round(np.sqrt(len(rho))))
    result = rho.reshape((n,)*4)
    for _ in range(2):
        out = np.zeros_like(result)
        for lost in range(n):
            k = np.arange(lost,n)
            w = np.sqrt(comb(k,lost)*eta**(k-lost)*(1-eta)**lost)
            out[:n-lost,:,:n-lost,:] += w[:,None,None,None]*w[None,None,:,None]*result[lost:,:,lost:,:]
        result = out.transpose(1,0,3,2)
    return result.reshape(n*n,n*n)


def probes(rng,count,n):
    for _ in range(count):
        amplitudes = np.sqrt(rng.uniform(.4,4.2,size=2))*np.exp(1j*rng.uniform(-np.pi,np.pi,size=2))
        coeff = [a**np.arange(n)/np.sqrt(factorial(np.arange(n))) for a in amplitudes]
        yield np.kron(*[v/np.linalg.norm(v) for v in coeff])


def run(output):
    output.mkdir(parents=True,exist_ok=True)
    m,x,_,_=next(r for r in load_saved() if r[0].seed==831106000 and r[2]==1)
    recs=json.loads((P/'pulses'/'all15_phase_search.json').read_text())['records']
    base=next(r for r in recs if r['L']==1 and r['duration_us']==10)
    n=12
    ix=np.array([a*n+b for a in range(8) for b in range(8)])
    phase=cost_phases(m,x)[0][ORDER]
    phi=np.zeros(n*n)
    phi[ix]=phase
    shell=np.zeros(n*n)
    shell[ix]=shell_phases(x[3:])[ORDER]
    local=np.eye(n)
    local[:8,:8]=W8
    decoder=np.exp(-1j*shell)[:,None]*np.kron(local,local)
    h=np.r_[[m.J[i,j] for i,j in PAIRS],-m.b]
    eta=np.exp(-base['duration_us']/CFG['T1_cavity_A_us'])
    target=np.zeros(n*n,complex)
    target[ix]=1/8
    states=[*probes(np.random.default_rng(172990),48,n),target]
    def e(rho):
        return float(h@observables(decoder@rho@decoder.conj().T))
    def responses(record):
        kernel=bus_kernel(record,n)
        active,prior,ideal=[],[],[]
        transmission=np.exp(-record['duration_us']/CFG['T1_cavity_A_us'])
        for v in states:
            exact=v*np.exp(-1j*phi)
            gt=np.outer(exact,exact.conj())
            ideal.append(e(gt))
            prior.append(e(loss(gt,transmission)))
            active.append(e(loss(kernel*np.outer(v,v.conj()),transmission)))
        return np.array(ideal),np.array(prior),np.array(active),kernel
    ideal,passive,active,kernel=responses(base)
    train=np.arange(32)
    valid=np.arange(32,48)
    results={}
    for label,noisy in [('passive_loss',passive),('pulse_matched_gaussian',active)]:
        A=np.c_[noisy[train],np.ones(len(train))]
        coef=np.linalg.lstsq(A,ideal[train],rcond=None)[0]
        raw=active[valid]
        corrected=coef[0]*raw+coef[1]
        results[label]=dict(slope=float(coef[0]),offset=float(coef[1]),
             probe_rmse_raw=float(np.sqrt(np.mean((raw-ideal[valid])**2))),
             probe_rmse_corrected=float(np.sqrt(np.mean((corrected-ideal[valid])**2))),
             target_raw=float(active[-1]),target_corrected=float(coef[0]*active[-1]+coef[1]),
             target_ideal=float(ideal[-1]))
    # Rank pulse changes on the same active probe and encoded targets.
    candidates=[]
    bound=CFG['transmon_drive_quadrature_bound_MHz']
    for duration in (10.,8.5,7.5):
        r=dict(base)
        if duration != 10:
            guess=np.clip(np.array(base['parameters'])*10/duration,-bound,bound)
            def objective(u):
                return propagate(u,duration,bus_detunings().ravel(),True,phase)
            fit=minimize(objective,guess,jac=True,method='L-BFGS-B',
                         bounds=[(-bound,bound)]*len(guess),options={'maxiter':140})
            r.update(duration_us=duration,parameters=fit.x.tolist(),iterations=int(fit.nit))
        v=propagate(np.array(r['parameters']),duration,bus_detunings().ravel())
        r['metrics']=gate_metrics(np.diag(v[:,0]),np.diag(np.exp(-1j*phase)))
        truth,_,measured,_=responses(r) if duration!=10 else (ideal,passive,active,kernel)
        result=dict(duration_us=duration,ideal_coherent=r['metrics']['average_gate_fidelity'],
                    probe_rmse=float(np.sqrt(np.mean((measured[valid]-truth[valid])**2))),
                    target_energy=float(measured[-1]),target_abs_bias=float(abs(measured[-1]-truth[-1])))
        score=abs(result['target_abs_bias'])
        # Check rankings on the held-out coherent probes before using any candidate.
        candidates.append((r,result))
        print(result,flush=True)
        (output/f'bus_{duration:g}.json').write_text(json.dumps(r,indent=2)+'\n')
    assert np.linalg.eigvalsh(kernel)[0]>-1e-7
    assert np.max(abs(np.diag(kernel)-1))<1e-7
    diag=dict(gaussian_idle_eta=float(eta),regression=results,
              candidates=[r for _,r in candidates],
              scope='Projected coherent probes, SNAP bus dynamics with end-lumped cavity loss, followed by an ideal Hadamard and shell. A diagnostic separate from full physical replay.')
    (output/'gaussian_snap.json').write_text(json.dumps(diag,indent=2)+'\n')
    print(json.dumps(diag,indent=2),flush=True)


if __name__ == '__main__':
    run(P/'results'/'xz_mitigation')
