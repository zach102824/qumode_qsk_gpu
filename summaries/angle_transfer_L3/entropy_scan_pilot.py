"""Archived replay and timed test of a guarded coarse-to-fine entropy scan."""
import argparse
import csv
import json
from pathlib import Path
import time

from training_sizes import OUT, load, np
from cpu_oracle.src.entropy import _parity_ops, evaluate_field, schmidt
from scipy.sparse import diags
from scipy.sparse.linalg import eigsh

ROOT = OUT.parents[1]
GRID = np.r_[np.round(.01 + .05*np.arange(60),9),3.]
TRIALS = ((4,0,1),(4,8,1),(5,8,1),(5,8,2),(6,10,2),(5,10,0))


def search(probe, stride, dense, count):
    coarse=sorted(set(range(0,len(GRID),stride)) | set(range(dense)) | {len(GRID)-1})
    values={k:probe(k) for k in coarse}
    peaks=[i for i,k in enumerate(coarse)
           if (i==0 or values[k]>=values[coarse[i-1]]) and
              (i==len(coarse)-1 or values[k]>=values[coarse[i+1]])]
    ranked=sorted(peaks,key=lambda j:(-values[coarse[j]],j))
    for j in (ranked[:count] if count else ranked):
        for k in range(coarse[max(0,j-1)],coarse[min(len(coarse)-1,j+1)]+1):
            if k not in values:
                values[k]=probe(k)
    return min(values,key=lambda k:(-values[k],k)),values


def archives(n):
    runs=ROOT/'runs'
    if n==24:
        candidates=list((runs/'cpu_entropy_parallel_N24').glob('N24_seed*/attempt-*/scan.json'))
        candidates+=list((runs/'cpu_entropy_N24').glob('N24_seed*/attempt-*/ent/*scan.json'))
    else:
        candidates=list((runs/'dual_gpu/instances').glob(f'N{n}_seed*/attempt-*/ent/*scan.json'))
    latest={}
    for path in sorted(candidates,key=lambda p:p.stat().st_mtime_ns):
        record=json.loads(path.read_text())
        if [r['b'] for r in record['scan']]==GRID.tolist():
            latest[record['seed']]=record
    return latest


def replay():
    with (OUT/'entropy_fast_replay.csv').open('w') as f:
        w=csv.writer(f)
        w.writerow(['N','seed','stride','dense_points','maxima_to_refine','peak','full_peak','evaluations','entropy_loss'])
        for n in range(6,25,3):
            docs=archives(n)
            for trial in TRIALS:
                hits=0
                counts=[]
                for seed,record in sorted(docs.items()):
                    entropy=np.array([r['S'] for r in record['scan']])
                    exact=int(entropy.argmax())
                    k,obs=search(entropy.__getitem__,*trial)
                    hits+=k==exact
                    counts.append(len(obs))
                    w.writerow([n,seed,*trial,GRID[k],GRID[exact],len(obs),entropy[exact]-entropy[k]])
                print(n,trial,hits,len(docs),round(float(np.mean(counts)),2),flush=True)


def timed(n,index,trial,device=None):
    xp=None
    if device is not None:
        from transfer import runtime
        runtime.acquire(device,activate=True)
        xp=runtime.xp()
    model,_,ref=load(n,index)
    reps,mask,half,Xp,Xm=_parity_ops(n)
    hz=model.diags[0][:half]
    diag=diags(hz)
    opts=dict(reps=reps,mask=mask,half=half,Xp=Xp,Xm=Xm,hz=hz)
    vectors={}
    start=time.perf_counter()

    def probe(i):
        nearest=min(vectors,key=lambda k:abs(i-k)) if vectors else None
        b=GRID[i]
        v0=vectors[nearest] if nearest is not None else np.ones(half)
        _,vs=eigsh(diag-b*Xp,k=1,which="SA",tol=2e-12,v0=v0)
        v=vs[:,0].copy()
        if v.sum()<0:
            v=-v
        vectors[i]=v
        gs=np.empty(1<<n)
        gs[:half]=v/np.sqrt(2.)
        gs[half:]=gs[:half][::-1]
        matrix=np.ascontiguousarray(schmidt(gs,n))
        if xp is None:
            probs=np.linalg.svd(matrix,compute_uv=False)**2
        else:
            device_matrix=xp.asarray(matrix)
            probs=xp.linalg.eigvalsh(device_matrix@device_matrix.T).get()
        probs=probs[probs>1e-15]
        return float(-np.sum(probs*np.log(probs)))

    peak,observed=search(probe,*trial)
    # Compute the same two parity gaps and validity diagnostics at the selected field.
    opts['v0']=vectors[peak]
    row,gs,_=evaluate_field(model,GRID[peak],cache_ops=opts)
    wall=time.perf_counter()-start
    full=archives(n)[model.seed]
    with np.load(ref) as data:
        overlap=abs(np.vdot(data['gs'],gs))**2
        ref_b=float(data['b'])
        ref_energy=float(data['E0'])
    result=dict(N=n,seed=model.seed,trial=trial,device=device,fields=len(observed),wall_s=wall,
                archived_full_wall_s=full.get('scan_resource',{}).get('wall_s'),
                full_peak_B=ref_b,peak_B=row['b'],ground_state_overlap=overlap,
                energy_difference=row['E0']-ref_energy,residual=row['residual'],
                even_gap=row['even_gap'],gap=row['gap'],
                sampled_fields={str(GRID[i]):s for i,s in sorted(observed.items())})
    (OUT/f'entropy_fast_timing_N{n}_{index}.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--time',nargs=2,type=int,metavar=('N','INDEX'))
    parser.add_argument('--trial',nargs=3,type=int,default=(5,8,2))
    parser.add_argument('--device',type=int)
    args=parser.parse_args()
    if args.time:
        timed(*args.time,args.trial,device=args.device)
    else:
        replay()
