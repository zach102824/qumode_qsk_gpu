"""Plot the pulse-level field sweep, including susceptibility shot statistics."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from .susceptibility_sweep import DEST, checkpoints


def susceptibility(c):
    return 1 + np.dot(c, c)/3


def readout_estimate(cases, method, fold_weights, budget=8192):
    """Propagate joint 15-pair shot covariance through a debiased square."""
    means = []
    covariances = []
    for case, fold in zip(cases, fold_weights):
        data = case[method]
        weight = fold*np.array(data['weights'])
        means.extend(weight[:, None]*data['setting_means'])
        covariances.extend(weight[:, None, None]**2*data['setting_covariances'])
    c = np.sum(means, axis=0)
    cov = np.array(covariances)
    spread = np.sqrt(np.maximum(np.trace(cov, axis1=1, axis2=2), 0))
    # Allocate by total pair-estimation variance. Reserve two shots for active
    # settings so the within-batch diagonal of the squared norm can be debiased.
    active = spread > 1e-14
    n = 2*active + np.floor((budget-2*active.sum())*spread/spread.sum()).astype(int)
    n[np.argmax(spread)] += budget-n.sum()
    assert n.sum() == budget and np.all(n[active] >= 2)
    V = np.sum(cov[active]/n[active, None, None], axis=0)
    # The variance is a Gaussian approximation for the debiased quadratic.
    error = np.sqrt(max(0, 4*c@V@c+2*np.sum(V*V)))/3
    return susceptibility(c), error, c.tolist()


def full_curves(seed):
    dense = []
    for path in sorted(checkpoints(seed).glob('b_*.json')):
        rec = json.loads(path.read_text())
        ideal = next(r for r in rec['selected'] if r['L']==1 and r['method']=='nov3')
        dense.append((ideal['b'], rec['exact']['chi_sg'], ideal['chi_sg']))
    return np.array(dense)


def summarize(rec):
    cases = rec['cases']
    row = {k:rec[k] for k in ('b','seed','exact_chi','ideal_chi',
                             'bus_gate_score','shell_gate_score','samples')}
    for name in ('coherent','nominal','fold3'):
        row[name+'_chi'] = susceptibility(cases[name]['c'])
    for label, method, names, weights in (
        ('raw','raw',('nominal',),(1.,)),
        ('calibrated','calibrated',('nominal',),(1.,)),
        ('mitigated','calibrated',('nominal','fold3'),(1.5,-.5)),
    ):
        value, se, _ = readout_estimate([cases[n] for n in names], method, weights)
        row[label+'_chi'] = value
        row[label+'_shot_se'] = se
    return row


def plot(seed, folder, path):
    series = [summarize(json.loads(f.read_text())) for f in sorted(folder.glob('b_*.json'))]
    if not series:
        raise ValueError(f'No physical replays found in {folder}')
    dense = full_curves(seed)
    field = np.array([r['b'] for r in series])
    values = {k:np.array([r[k] for r in series]) for k in series[0]}
    with path.with_suffix('.csv').open('w',newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(series[0]))
        writer.writeheader()
        writer.writerows(series)

    fig, (top,bottom) = plt.subplots(2,1,figsize=(9,7.2),sharex=True,
                                     gridspec_kw={'height_ratios':[2.25,1]})
    fig.subplots_adjust(top=.86,bottom=.11,left=.105,right=.97,hspace=.17)
    fig.suptitle('How noise changes the spin-glass susceptibility',y=.965,
                 x=.105,ha='left',fontsize=19,fontweight='bold')
    fig.text(.105,.909, f'Nov17  |  6 spins, 1 layer  |  disorder seed {seed}'
             '  |  independent energy optimization at each field',fontsize=10,color='#465365')
    exact, ideal = dense[:,1],dense[:,2]
    top.plot(dense[:,0], exact, color='#1c2639', lw=2.4, label='Exact ground state')
    top.plot(dense[:,0], ideal, color='#23669c', lw=2.1, label='Ideal one-layer ansatz')
    bottom.plot(dense[:,0], ideal-exact, color='#23669c', lw=2.1)
    zoom = top.inset_axes([.5,.16,.48,.43])
    zoom.plot(dense[:,0],exact,color='#1c2639',lw=1.4)
    zoom.plot(dense[:,0],ideal,color='#23669c',lw=1.4)

    styling = [
        ('nominal','#8b4c19','^','Noisy state before readout',''),
        ('raw','#a43e52','v','Raw Z/Z measurements','raw_shot_se'),
        ('mitigated','#007d70','o','Calibrated + 1-H/3-H extrapolation','mitigated_shot_se'),
    ]
    for key,color,marker,label,err in styling:
        curve = values[key+'_chi']
        top.plot(field,curve,marker=marker,ms=4,lw=1.4,color=color,label=label)
        bottom.plot(field,curve-values['exact_chi'],marker=marker,ms=4,lw=1.4,color=color)
        zoom.plot(field,curve,marker=marker,ms=2.6,lw=1.,color=color)
        if err:
            sd = values[err]
            top.fill_between(field,curve-sd,curve+sd,color=color,alpha=.14)
            zoom.fill_between(field,curve-sd,curve+sd,color=color,alpha=.14)
            diff = curve-values['exact_chi']
            bottom.fill_between(field,diff-sd,diff+sd,color=color,alpha=.14)
    top.axhline(1,color='#a3a9af',ls=':',lw=1.)
    bottom.axhline(0,color='#626d80',ls=':',lw=1.)
    top.set_ylabel(r'$\chi_{\mathrm{SG}} = 1 + \frac{1}{3}\sum_{i<j}\langle Z_iZ_j\rangle^2$')
    top.legend(loc='upper right',frameon=False,fontsize=9)
    zoom.set(xlim=(0,3.04),ylim=(.99,1.65),
             xticks=(0,1,2,3),yticks=(1.,1.2,1.4,1.6))
    zoom.set_title('Detail near the uncorrelated limit',loc='left',fontsize=8)
    zoom.tick_params(labelsize=7,length=2)
    zoom.grid(axis='y',color='#e4e8ed',lw=.7)
    bottom.set_ylabel('Estimate − exact')
    bottom.set_xlabel(r'Transverse field $b$')
    bottom.set_xlim(0,3.04)
    for ax in (top,bottom):
        ax.grid(axis='y',color='#e4e8ed',lw=.8)
        ax.set_axisbelow(True)
        ax.spines[['top','right']].set_visible(False)
    fig.text(.105,.025,'Bands show ±1 estimated shot standard deviation at 8,192 shots per '
             'field. Noise curves use nominal Nov17 lifetimes.',fontsize=8,color='#465365')
    fig.savefig(path.with_suffix('.png'),dpi=200,facecolor='white')
    fig.savefig(path.with_suffix('.pdf'),facecolor='white')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=DEST)
    parser.add_argument('--seed', type=int, default=831106000)
    args = parser.parse_args()
    plot(args.seed, args.input/f'seed{args.seed}', args.input/f'susceptibility_{args.seed}')


if __name__ == '__main__':
    main()
