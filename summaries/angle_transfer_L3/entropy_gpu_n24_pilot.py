"""Time the guarded N=24 entropy scan with a matrix-free FP64 GPU eigensolver."""
import argparse
import json
import time

from entropy_scan_pilot import GRID, OUT, ROOT, search
from target_ensemble_bfgs import cpu, np, runtime


KERNEL = r"""
extern "C" __global__
void diagonal(const double* J, double* diagonal, int n, int half) {
    int s = blockDim.x * blockIdx.x + threadIdx.x;
    if (s >= half) return;
    double value = 0.0;
    for(int i=0; i<n; ++i)
        for(int j=i+1; j<n; ++j)
            value += ((s >> i ^ s >> j) & 1) ? -J[i*n+j] : J[i*n+j];
    diagonal[s] = value;
}
extern "C" __global__
void parity_apply(const double* v, const double* diagonal, double* out,
                  int n, int half, double field, double parity) {
    int s = blockDim.x * blockIdx.x + threadIdx.x;
    if (s >= half) return;
    double hop = parity*v[s^(half-1)];
    for(int q=0; q<n-1; ++q) hop += v[s^(1<<q)];
    out[s] = diagonal[s]*v[s] - field*hop;
}
"""


def reference(index):
    seed=831124000+index
    parent=ROOT/f'runs/cpu_entropy_parallel_N24/N24_seed{seed}'
    scan=next(parent.glob('attempt-*/scan.json'))
    doc=json.loads(scan.read_text())
    path=scan.with_name('peak_0.01.npz' if doc['peak']['b']<1.51 else 'peak_1.51.npz')
    return seed,doc,path


def run(index,device,full_grid=False):
    start=time.perf_counter()
    runtime.acquire(device,activate=True)
    xp=runtime.xp()
    from cupyx.scipy.sparse.linalg import LinearOperator, eigsh
    n=24
    half=1<<(n-1)
    seed,doc,ref=reference(index)
    J=cpu.make_J(n,seed)
    raw=xp.RawModule(code=KERNEL,options=('--fmad=false',))
    diagonal=raw.get_function('diagonal')
    apply=raw.get_function('parity_apply')
    blocks=((half+255)//256,)
    threads=(256,)
    diag=xp.empty(half,dtype=xp.float64)
    diagonal(blocks,threads,(xp.asarray(J),diag,np.int32(n),np.int32(half)))
    pool={}

    def solve(field,parity,k,v0):
        def mv(v):
            out=xp.empty_like(v)
            apply(blocks,threads,(v,diag,out,np.int32(n),np.int32(half),np.float64(field),np.float64(parity)))
            return out
        operator=LinearOperator((half,half),matvec=mv,dtype=np.float64)
        e,v=eigsh(operator,k=k,which='SA',v0=v0.copy(),ncv=24,maxiter=3000,tol=2e-10)
        residual=float(xp.linalg.norm(mv(xp.ascontiguousarray(v[:,0]))-e[0]*v[:,0]))
        assert residual < 1e-8, (field,parity,residual)
        return e,v,residual

    def probe(i):
        field=GRID[i]
        start_field=time.perf_counter()
        v0=pool[min(pool,key=lambda k:abs(k-i))] if pool else xp.ones(half,dtype=xp.float64)
        e,vs,res=solve(field,1,1,v0)
        v=vs[:,0].copy()
        if float(v.sum())<0:
            v=-v
        pool[i]=v
        gs=xp.concatenate((v,v[::-1]))/np.sqrt(2.)
        schmidt=gs.reshape(1<<12,1<<12)
        prob=xp.linalg.eigvalsh(schmidt@schmidt.T)
        prob=prob[prob>1e-15]
        entropy=float(-xp.sum(prob*xp.log(prob)))
        print(f'B={field:.2f} S={entropy:.9f} residual={res:.2g} wall={time.perf_counter()-start_field:.2f}s',flush=True)
        return entropy

    peak,values=search(probe,*( (1,0,0) if full_grid else (5,8,2) ))
    field=GRID[peak]
    even,vec,res=solve(field,1,2,pool[peak])
    rng=xp.random.default_rng(seed+100)
    odd,_,_=solve(field,-1,1,rng.standard_normal(half))
    runtime.synchronize()
    wall=time.perf_counter()-start
    with np.load(ref) as data:
        archive=xp.asarray(data['gs'][:half].real)*np.sqrt(2.)
    fidelity=float(xp.abs(xp.vdot(archive,vec[:,0]))**2)
    archive_errors=[abs(value-doc['scan'][idx]['S']) for idx,value in values.items()]
    result=dict(full_grid=full_grid,N=n,seed=seed,device=device,fields=len(values),wall_s=wall,peak_B=float(field),
                archive_B=doc['peak']['b'],archive_wall_s=doc.get('scan_resource',{}).get('wall_s') or doc.get('wall_s'),
                ground_fidelity=fidelity,residual=res,energy_delta=float(even[0])-doc['peak']['E0'],
                parity_gap=float(odd[0]-even[0]),even_gap=float(even[1]-even[0]),
                max_sampled_entropy_error=max(archive_errors),peak_entropy=float(values[peak]),archive_entropy=doc['peak']['S'])
    (OUT/f'entropy_gpu_N24_{index}{'_full' if full_grid else ''}.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--index',type=int,default=6)
    p.add_argument('--device',type=int,default=1)
    p.add_argument('--full-grid',action='store_true')
    args=p.parse_args()
    run(args.index,args.device,args.full_grid)
