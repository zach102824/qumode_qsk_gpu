"""N24 SPSA Nov3/QAOA extension using frozen core and serial +/- evaluations.
No production source, fixtures, entropy scans, or previous results are edited.
"""
from pathlib import Path
import os,sys,json,hashlib,time,uuid,gc,argparse,subprocess,gzip
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'src'))
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[k]='1'
import numpy as np
from qumode_qsk_gpu.io_util import save_json,sha256_file,sha256_json
from qumode_qsk_gpu.dual import lock,seal,intact
DEFAULT=ROOT/'runs/N24_spsa_dual'

def code_hash():return sha256_file(__file__)

class SerialPairs:
 """Same optimizer queries and ordering; only one state resident per evaluation."""
 def __init__(self,model):self.model=model
 def __getattr__(self,key):return getattr(self.model,key)
 def energy_of_params(self,x,L,method='nov3'):
  x=np.asarray(x)
  if x.ndim==1:
   E,v=self.model.energy_of_params(x,L,method);del v
   return E,None
  values=[]
  for row in x:
   E,v=self.model.energy_of_params(row,L,method);values.append(float(E));del v
  return np.asarray(values,dtype=np.float64),None

def reference(index):
 seed=831124000+index
 if index<6:
  base=ROOT/f'runs/cpu_entropy_N24/N24_seed{seed}';ps=[p for p in base.glob('attempt-*') if (p/'complete.json').exists()];p=max(ps,key=lambda p:(p/'complete.json').stat().st_mtime_ns);scan=next((p/'ent').glob('*scan.json'));state=next((p/'ref').glob('*reference.npz'));kind='original_cpu'
 else:
  base=ROOT/f'runs/cpu_entropy_parallel_N24/N24_seed{seed}';ps=[p for p in base.glob('attempt-*') if (p/'scan.json').exists()];p=max(ps,key=lambda p:(p/'scan.json').stat().st_mtime_ns);scan=p/'scan.json';d=json.loads(scan.read_text());assert d['workers']==2
  state=p/('peak_0.01.npz' if d['peak']['b']<1.51 else 'peak_1.51.npz');kind='parallel_cpu'
 d=json.loads(scan.read_text());assert d['N']==24 and d['seed']==seed
 expected=[round(.01+.05*k,9) for k in range(60)]+[3.]
 assert [r['b'] for r in d['scan']]==expected
 curve=d['scan'];peak=d['peak'];k=max(range(61),key=lambda j:curve[j]['S']);assert curve[k]['b']==peak['b']
 valid=(0<k<60 and peak['S']>curve[k-1]['S']+1e-12 and peak['S']>curve[k+1]['S']+1e-12 and min(peak['gap'],peak['even_gap'])>1e-9 and peak['residual']<1e-8 and peak['parity']>1-1e-10 and peak.get('positivity_ok',True))
 assert valid,('Reference is not an interior valid peak',index)
 return dict(index=index,N=24,seed=seed,b=peak['b'],S=peak['S'],E0=peak['E0'],gap=peak['gap'],even_gap=peak['even_gap'],valid_for_fits=bool(valid),source_kind=kind,scan=str(scan),state=str(state),scan_sha256=sha256_file(scan),state_sha256=sha256_file(state))

def prepare(out):
 out.mkdir(parents=True,exist_ok=True)
 refs=[reference(i) for i in range(30)];doc=dict(N=24,methods=['nov3','qaoa'],depths=list(range(1,7)),optimizer='SPSA',starts=2,budget='1024L inclusive total over both starts',energy='exact statevector, no shot/readout noise',evaluation_batch=1,indices=list(range(30)),campaign_sha256=code_hash(),references=refs)
 path=out/'manifest.json'
 if path.exists():assert json.loads(path.read_text())==doc,'Manifest differs; use a fresh output directory'
 else:save_json(path,doc,fsync=True)
 return doc

def acquire(device):
 os.environ['QSK_VALIDATION_STAMPS']=str(ROOT/f'runs/dual_gpu/validation/gpu{device}')
 from qumode_qsk_gpu import runtime,gate
 runtime.acquire(device_id=device,activate=True);stamp=gate.assert_production_allowed();assert stamp['binding']['device_id']==device
 return runtime,gate

def load_model(ref):
 from qumode_qsk_gpu.model import Model,make_J
 assert sha256_file(ref['scan'])==ref['scan_sha256'] and sha256_file(ref['state'])==ref['state_sha256']
 J=make_J(24,ref['seed'])
 with np.load(ref['state'],allow_pickle=False) as z:
  gs=z['gs']
  if 'J' in z:assert np.array_equal(z['J'],J)
  if 'N' in z:assert int(z['N'])==24 and int(z['seed'])==ref['seed'] and float(z['b'])==ref['b']
 assert gs.shape==(1<<24,) and np.isfinite(gs).all()
 m=Model(24,ref['seed'],ref['b'],J=J,compute_gs=False);m.load_gs(gs,ref['E0'],gap=ref['gap'])
 norm=float(np.vdot(gs,gs).real);energy=float(m.energy(m.gs));parity=float(m.parity_px(m.gs));check=dict(energy_abs_error=abs(energy-ref['E0']),residual=m.residual,norm=norm,parity=parity,gs_sha256=hashlib.sha256(np.ascontiguousarray(gs).tobytes()).hexdigest())
 assert check['energy_abs_error']<1e-8 and check['residual']<1e-8 and abs(norm-1)<1e-10 and parity>1-1e-10,check
 return m,check

def validate(device,out):
 runtime,gate=acquire(device)
 from qumode_qsk_gpu.model import Model
 from qumode_qsk_gpu.spsa import optimize
 from qumode_qsk_gpu.starts import spsa_starts
 from qumode_qsk_gpu import memory,kernels
 binding=gate.current_binding();checks=[]
 with lock(ROOT/f'runs/dual_gpu/gpu{device}.lock'):
  for n,L in [(6,1),(12,2)]:
   for method in ('nov3','qaoa'):
    m=Model(n,831100000+n*1000,.7);old=optimize(m,method,L);new=optimize(SerialPairs(m),method,L)
    assert old['calls']==new['calls']==1024*L and old['query_roles']==new['query_roles'] and old['direction_hashes']==new['direction_hashes']
    assert old['initial_points']==new['initial_points']
    assert [r['kind'] for r in old['query_log']]==[r['kind'] for r in new['query_log']]
    de=max(abs(a['E']-b['E']) for a,b in zip(old['query_log'],new['query_log']));dx=float(np.max(abs(np.array(old['x'])-np.array(new['x']))));assert de<1e-9 and dx<1e-7,(n,L,method,de,dx)
    checks.append(dict(N=n,L=L,method=method,query_max_energy_difference=de,final_x_max_difference=dx,calls=new['calls']));del m;gc.collect();runtime.xp().get_default_memory_pool().free_all_blocks()
  manifest=json.loads((out/'manifest.json').read_text());m,reference_check=load_model(manifest['references'][device]);plans=[]
  for L in range(1,7):
   for method in ('nov3','qaoa'):
    plan=memory.plan(24,L,method,runtime.info().total_bytes,requested_batch=1);assert plan['max_batch']>=1
    x=spsa_starts(m.seed,L,method)[0][0];E,v=m.energy_of_params(x,L,method);norm=float(runtime.to_host(kernels.norms(v)).reshape(-1)[0]);assert np.isfinite(E) and abs(norm-1)<1e-10
    plans.append(dict(L=L,method=method,energy=float(E),norm=norm,plan=plan));del v
  gate.verify_cached_binding()
  doc=dict(verdict='PASS',device=device,campaign_sha256=code_hash(),core_binding_sha256=binding['binding_sha256'],core_equivalence=checks,N24_reference=reference_check,N24_depth_checks=plans)
  save_json(out/f'validation_gpu{device}.json',doc,fsync=True);print(json.dumps(doc),flush=True)
 return 0

def worker(device,out):
 runtime,gate=acquire(device)
 from qumode_qsk_gpu import memory,kernels
 from qumode_qsk_gpu.spsa import optimize
 manifest=json.loads((out/'manifest.json').read_text());extension=code_hash();assert manifest['campaign_sha256']==extension
 certificate=json.loads((out/f'validation_gpu{device}.json').read_text());binding=gate.current_binding();assert certificate['verdict']=='PASS' and certificate['campaign_sha256']==extension and certificate['core_binding_sha256']==binding['binding_sha256']
 done=0;cells=0
 def status(state,**kw):save_json(out/f'gpu{device}.json',dict(state=state,pid=os.getpid(),device=device,completed_instances=done,completed_cells=cells,**kw))
 with lock(ROOT/f'runs/dual_gpu/gpu{device}.lock'):
  for ref in manifest['references']:
   if ref['index']%2!=device:continue
   seed=ref['seed'];base=out/'instances'/f'N24_seed{seed}';base.mkdir(parents=True,exist_ok=True)
   receipt_binding=dict(core_binding_sha256=binding['binding_sha256'],campaign_sha256=extension,scan_sha256=ref['scan_sha256'],state_sha256=ref['state_sha256'],manifest_sha256=sha256_file(out/'manifest.json'))
   attempts=sorted(base.glob('attempt-*'),key=lambda p:p.stat().st_mtime_ns,reverse=True)
   if any(intact(p,'complete.json',receipt_binding) for p in attempts):done+=1;cells+=12;continue
   dest=next((p for p in attempts if not (p/'complete.json').exists() and (p/'started.json').exists() and json.loads((p/'started.json').read_text())['binding']==receipt_binding),None)
   if dest is None:dest=base/('attempt-'+uuid.uuid4().hex);dest.mkdir();save_json(dest/'started.json',dict(binding=receipt_binding,reference=ref))
   status('loading_reference',current_index=ref['index'],seed=seed)
   m,check=load_model(ref);save_json(dest/'reference_check.json',check)
   plus_E=float(m.energy(m.plus));plus_F=float(m.fidelity(m.plus));adapter=SerialPairs(m)
   for L in range(1,7):
    for method in ('nov3','qaoa'):
     name=f'spsa_N24_seed{seed}_L{L}_{method}';result=dest/'runs'/(name+'.json');ledger=dest/'logs'/(name+'.json.gz');receipt=name+'_complete.json'
     if intact(dest,receipt,receipt_binding):cells+=1;continue
     assert code_hash()==extension;gate.verify_cached_binding();plan=memory.plan(24,L,method,runtime.info().total_bytes,requested_batch=1);assert plan['max_batch']>=1
     status('running',current_index=ref['index'],seed=seed,L=L,method=method);t=time.time();rec=optimize(adapter,method,L);querylog=rec.pop('query_log');assert rec['calls']==1024*L==len(querylog)==sum(rec['query_roles'].values())
     rec.update(gate.provenance_fields());rec.update(task='spsa',N=24,seed=seed,index=ref['index'],b=ref['b'],E0=ref['E0'],plus_E=plus_E,plus_F=plus_F,energy_error=rec['best_E']-ref['E0'],energy_error_over_N=(rec['best_E']-ref['E0'])/24,wall_s=time.time()-t,valid_for_fits=ref['valid_for_fits'],coupling_variance='1/N',memory_plan=plan,evaluation_batch=1,campaign_sha256=extension,reference_source=ref,reference_check=check,device_id=device,device_name=runtime.device_name())
     assert abs(rec['norm']-1)<1e-10 and rec['energy_error']>-1e-8
     ledger.parent.mkdir(exist_ok=True);tmp=ledger.with_suffix('.tmp')
     with gzip.open(tmp,'wt') as f:json.dump(querylog,f)
     tmp.replace(ledger);save_json(result,rec,fsync=True);seal(dest,receipt,receipt_binding,[result,ledger]);cells+=1
     print(json.dumps(dict(N=24,seed=seed,L=L,method=method,F=rec['F'],energy=rec['best_E'],calls=rec['calls'],seconds=rec['wall_s'])),flush=True)
   files=[p for sub in ('runs','logs') for p in (dest/sub).glob('*') if p.is_file()]+[dest/'reference_check.json',dest/'started.json'];seal(dest,'complete.json',receipt_binding,files);done+=1
   del adapter,m;gc.collect();runtime.xp().get_default_memory_pool().free_all_blocks();status('instance_finished',current_index=ref['index'],seed=seed)
  status('finished')
 return 0

def launch(out):
 manifest=json.loads((out/'manifest.json').read_text());assert manifest['campaign_sha256']==code_hash();children=[]
 with lock(ROOT/'runs/dual_gpu/campaign.lock'):
  try:
   for device in (0,1):
    handle=(out/f'gpu{device}.log').open('a');p=subprocess.Popen([sys.executable,__file__,'worker','--device',str(device),'--output',str(out)],stdout=handle,stderr=subprocess.STDOUT);handle.close();children.append(p)
   save_json(out/'coordinator.json',dict(state='running',pid=os.getpid(),workers=[p.pid for p in children],target_instances=30,target_cells=360))
   codes=[p.wait() for p in children];save_json(out/'coordinator.json',dict(state='finished' if codes==[0,0] else 'failed',returncodes=codes,target_instances=30,target_cells=360));return int(any(codes))
  finally:
   for p in children:
    if p.poll() is None:p.terminate()

def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('action',choices=['prepare','validate','worker','launch']);ap.add_argument('--device',type=int,choices=[0,1]);ap.add_argument('--output',type=Path,default=DEFAULT);args=ap.parse_args();out=args.output.resolve()
 if args.action=='prepare':
  d=prepare(out);print(json.dumps(dict(references=len(d['references']),N=24,cells=360,optimizer='SPSA',methods=d['methods'],output=str(out))));return 0
 if args.action=='launch':return launch(out)
 if args.device is None:ap.error('--device required')
 try:return validate(args.device,out) if args.action=='validate' else worker(args.device,out)
 except Exception as exc:
  import traceback
  save_json(out/f'gpu{args.device}_failure.json',dict(state='failed',action=args.action,pid=os.getpid(),error=repr(exc),traceback=traceback.format_exc()))
  raise
if __name__=='__main__':raise SystemExit(main())
