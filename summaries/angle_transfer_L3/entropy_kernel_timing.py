"""Compare CPU real SVD and GPU Gram eigensolve for the same Schmidt matrix."""
import argparse
import json
import time

from entropy_scan_pilot import OUT, ROOT, archives, schmidt
from target_ensemble_bfgs import np, records, runtime


def state_reference(n):
    if n==21:
        return records(n,10)[2], archives(n)[831121010]['peak']['S']
    selected=next((ROOT/'runs/cpu_entropy_parallel_N24/N24_seed831124006').glob('attempt-*/scan.json'))
    doc=json.loads(selected.read_text())
    suffix='peak_0.01.npz' if doc['peak']['b']<1.51 else 'peak_1.51.npz'
    return selected.with_name(suffix), doc['peak']['S']


def entropy(probs):
    v=probs[probs>1e-15]
    return float(-np.sum(v*np.log(v)))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('N',type=int,choices=(21,24))
    p.add_argument('device',type=int,choices=(0,1))
    args=p.parse_args()
    ref,known=state_reference(args.N)
    with np.load(ref) as f:
        matrix=np.ascontiguousarray(schmidt(f['gs'].real,args.N))
    t=time.perf_counter()
    s=entropy(np.linalg.svd(matrix,compute_uv=False)**2)
    cpu_s=time.perf_counter()-t
    runtime.acquire(args.device,activate=True)
    cupy=runtime.xp()
    values=[]
    for _ in range(3):
        runtime.synchronize()
        t=time.perf_counter()
        mat=cupy.asarray(matrix)
        spectrum=cupy.linalg.eigvalsh(mat@mat.T)
        result=entropy(spectrum.get())
        gpu_s=time.perf_counter()-t
        values.append((gpu_s,result))
    doc=dict(N=args.N,device=args.device,cpu_entropy=s,cpu_s=cpu_s,gpu_runs=values,
             archive_entropy=known,max_abs_difference=max(abs(v-s) for _,v in values))
    (OUT/f'entropy_kernel_timing_N{args.N}.json').write_text(json.dumps(doc,indent=2)+'\n')
    print(json.dumps(doc),flush=True)
