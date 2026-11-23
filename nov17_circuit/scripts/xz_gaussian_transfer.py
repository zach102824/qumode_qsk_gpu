"""Equal-shot transfer test using Gaussian reference waveforms and X/Z data."""
import json

import numpy as np

from ..sequence import P
from .analyze_noise_sweep import readout_design
from .xz_fold_analysis import (ROOT, draw_estimator, energy_vector, load_fold,
                               target_energy)


def load_probes(fold):
    with np.load(ROOT/f'gaussian_fold{fold}.npz') as batch:
        names = ('ideal','J','B','p00','p01','p10','p11')
        return [{key:batch[key][i] for key in names} for i in range(len(batch['ideal']))]


def reported(samples, truth):
    return dict(energy=float(np.mean(samples)), shot_sd=float(np.std(samples,ddof=1)),
                rmse=float(np.sqrt(np.mean((samples-truth)**2))))


def run():
    shots, count = 8192, 4096
    training = 16
    per_probe = (96,32)
    calibration_shots = training*sum(per_probe)
    rng = np.random.default_rng(173101)
    with np.load(P/'calibration/compact_ancilla.npz') as bank:
        _, design = readout_design(bank['effects'][1])
    p1,p3 = load_probes(1),load_probes(3)
    main = [load_fold(f,1) for f in (1,3)]
    energy_h = energy_vector(main[0])
    target_budget = (4608,1536)
    assert sum(target_budget)+calibration_shots == shots
    weights = (1.5,-.5)

    def fold_estimate(pair,budget,verify=False):
        batches = [draw_estimator(d,design,n,rng,count,verify)
                   for d,n in zip(pair,budget)]
        observed=sum(w*(a[0]@energy_h) for w,a in zip(weights,batches))
        exact=sum(w*(a[1]@energy_h) for w,a in zip(weights,batches))
        return observed,exact

    training_pairs = list(zip(p1[:training],p3[:training]))
    train = np.array([fold_estimate(pair,per_probe)[0] for pair in training_pairs]).T
    train_labels = np.array([target_energy(d) for d,_ in training_pairs])
    held = list(zip(p1[training:],p3[training:]))
    held_noisy = np.array([fold_estimate(pair,per_probe)[1] for pair in held])
    held_ideal = np.array([target_energy(d) for d,_ in held])
    # Each repetition spends the calibration shots anew. Validation inputs
    # are used only for diagnostic model selection, not the 8192-shot estimator.
    center = train.mean(axis=1)
    centered = train-center[:,None]
    drifts = train_labels-train_labels.mean()
    v = np.sum(centered**2,axis=1)
    cov = centered@drifts
    slopes = {'no_gaussian_correction':np.ones(count),
              'additive_gaussian':np.ones(count),
              'affine_gaussian':cov/np.maximum(v,1e-9),
              'regularized_gaussian':(cov+.5)/(v+.5)}
    target, noiseless_sampling = fold_estimate(main,target_budget,True)
    unfiltered, unfiltered_exact = fold_estimate(main,target_budget,False)
    # The Gaussian references are generally not in a known parity sector.
    # Learn an unfiltered-energy offset and test transfer on top of X field
    # verification, preserving the latter's measured increment separately.
    parity_increment=target-unfiltered
    probe_range=[float(x) for x in (train_labels.min(),train_labels.max())]
    out={'shots':shots,'target_shots':sum(target_budget),'calibration_shots':calibration_shots,
         'calibration_probes':training,'shots_per_probe_by_fold':list(per_probe),
         'heldout_probe_count':len(held),'training_exact_energy_range':probe_range,
         'target_ideal_energy':target_energy(main[0]),
         'target_filtered_energy':float(noiseless_sampling),
         'target_unfiltered_energy':float(unfiltered_exact),
         'scope':'Shot-level pilot. Gaussian inputs assumed already prepared; actual SNAP, H, shell and X/Z readout simulated. Ideal targets extend logical gates by identity on the unused local levels. Held-out probe values use exact simulated outcome probabilities.',
         'models':{}}
    for label,a in slopes.items():
        b=np.zeros(count) if label=='no_gaussian_correction' else train_labels.mean()-a*center
        validation=a[:,None]*held_noisy[None,:]+b[:,None]
        estimates=a*unfiltered+b+parity_increment
        out['models'][label]=dict(**reported(estimates,out['target_ideal_energy']),
                                  heldout_probe_rmse=float(np.sqrt(np.mean((validation-held_ideal)**2))),
                                  slope=float(a.mean()),intercept=float(b.mean()))
    dest=ROOT/'gaussian_transfer.json'
    dest.write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps({k:v for k,v in out.items() if k!='scope'},indent=2),flush=True)


if __name__ == '__main__':
    run()
