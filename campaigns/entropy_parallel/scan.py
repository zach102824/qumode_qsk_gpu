"""Two-process exact entropy scan; production source remains untouched."""
import os,sys,json,time,argparse,concurrent.futures,multiprocessing,ctypes
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
def worker(task):
 n,seed,fields,threads,out=task
 from cpu_oracle.src.hamiltonian import Model
 from cpu_oracle.src.entropy import evaluate_field,schmidt
 import cpu_oracle.src.entropy as ent
 import numpy as np
 # Libraries are already loaded; configure OpenBLAS through its public runtime API.
 configured=[]
 for directory in (Path(np.__file__).parent.parent/'numpy.libs',):
  for lib in directory.glob('*openblas*so*'):
   dll=ctypes.CDLL(str(lib))
   for symbol in ('scipy_openblas_set_num_threads64_','openblas_set_num_threads64_','openblas_set_num_threads'):
    try: fn=getattr(dll,symbol)
    except AttributeError: continue
    fn.argtypes=[ctypes.c_int];fn(threads);configured.append(symbol);break
 def real_entropy(gs,n):
  assert np.max(np.abs(gs.imag))<1e-14
  sv=np.linalg.svd(np.ascontiguousarray(schmidt(gs.real,n)),compute_uv=False)**2
  sv=sv[sv>1e-15];return float(-np.sum(sv*np.log(sv)))
 ent.entropy=real_entropy
 m=Model(n,seed,fields[0]);ops=None;rows=[];best=None;peak=None;t=time.time()
 for b in fields:
  row,gs,ops=evaluate_field(m,b,ops)
  ops['v0']=gs[:1<<(n-1)].real.copy()*np.sqrt(2)
  rows.append(row)
  if peak is None or row['S']>peak['S']: peak=row;best=gs.copy()
  Path(out,f'progress_{fields[0]:.2f}.json').write_text(json.dumps(dict(pid=os.getpid(),fields=len(rows),latest=row,wall_s=time.time()-t,blas_api=configured)))
 np.savez_compressed(Path(out,f'peak_{fields[0]:.2f}.npz'),gs=best)
 return rows

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--N',type=int,required=True);ap.add_argument('--seed',type=int,required=True);ap.add_argument('--workers',type=int,default=2);ap.add_argument('--threads',type=int,default=8);ap.add_argument('--reference',type=Path);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
 if a.N not in (6,9,12,15,18,21,24):ap.error('supported N: 6,9,12,15,18,21,24')
 if not 1<=a.workers<=2:ap.error('at most two workers for N24 memory safety')
 a.output.mkdir(parents=True,exist_ok=False)
 fields=[round(.01+.05*k,9) for k in range(60)]+[3.]
 chunks=[fields[len(fields)*i//a.workers:len(fields)*(i+1)//a.workers] for i in range(a.workers)]
 start=time.time(); tasks=[(a.N,a.seed,c,a.threads,str(a.output)) for c in chunks]
 with concurrent.futures.ProcessPoolExecutor(max_workers=a.workers,mp_context=multiprocessing.get_context('spawn')) as pool: rows=sum(pool.map(worker,tasks),[])
 rows.sort(key=lambda r:r['b']);peak=max(rows,key=lambda r:r['S'])
 report=dict(N=a.N,seed=a.seed,scan=rows,peak=peak,wall_s=time.time()-start,workers=a.workers,blas_threads=a.threads)
 if a.reference:
  ref=json.loads(a.reference.read_text());assert ref['N']==a.N and ref['seed']==a.seed
  errors=[abs(x['S']-y['S']) for x,y in zip(rows,ref['scan']) if x['b']==y['b']]
  assert len(errors)==61,'reference grid must match'
  report['comparison']=dict(reference=str(a.reference),old_b=ref['peak']['b'],new_b=peak['b'],max_entropy_error=max(errors),peak_agrees=peak['b']==ref['peak']['b'])
  report['comparison']['passed']=report['comparison']['peak_agrees'] and max(errors)<1e-7
 (a.output/'scan.json').write_text(json.dumps(report,indent=2));print(json.dumps({k:v for k,v in report.items() if k!='scan'}),flush=True)
if __name__=='__main__':main()
