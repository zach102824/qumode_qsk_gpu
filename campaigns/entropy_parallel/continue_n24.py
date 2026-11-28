"""Continue N24 cohort only after the active validation passes."""
import json,os,time,subprocess,sys,uuid
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
VALID=ROOT/'runs/entropy_parallel_validate_N24/scan.json'
OUT=ROOT/'runs/cpu_entropy_parallel_N24'
def save(d):
 OUT.mkdir(exist_ok=True);p=OUT/'status.tmp';p.write_text(json.dumps(d,indent=2));p.replace(OUT/'status.json')
def main():
 import fcntl
 OUT.mkdir(exist_ok=True)
 with (OUT/'cohort.lock').open('w') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  save(dict(state='waiting_for_validation',pid=os.getpid(),validation=str(VALID)))
  while not VALID.exists():
   try:os.kill(198881,0)
   except ProcessLookupError:
    save(dict(state='blocked_validation_ended_without_result'));return 1
   time.sleep(10)
  validation=json.loads(VALID.read_text())
  if not validation.get('comparison',{}).get('passed'):
   save(dict(state='blocked_validation_disagrees',comparison=validation.get('comparison')));return 1
  previous=json.loads((ROOT/'runs/cpu_entropy_N24/status.json').read_text())
  done=[]
  for item in previous['completed']:
   seed=item['seed']
   assert any((p/'complete.json').exists() for p in (ROOT/f'runs/cpu_entropy_N24/N24_seed{seed}').glob('attempt-*'))
   done.append(item['index'])
  for index in range(30):
   if index in done:continue
   dest=OUT/f'N24_seed{831124000+index}'/('attempt-'+uuid.uuid4().hex)
   dest.parent.mkdir(exist_ok=True)
   save(dict(state='running',pid=os.getpid(),current_index=index,current_seed=831124000+index,completed_indices=sorted(done),target=30,attempt=str(dest)))
   with (dest.parent/(dest.name+'.log')).open('x') as log:
    code=subprocess.call([sys.executable,str(ROOT/'campaigns/entropy_parallel/scan.py'),'--N','24','--seed',str(831124000+index),'--output',str(dest)],stdout=log,stderr=subprocess.STDOUT,cwd=ROOT)
   if code:
    save(dict(state='failed',index=index,returncode=code,completed_indices=sorted(done)));return code
   report=json.loads((dest/'scan.json').read_text());assert len(report['scan'])==61
   done.append(index)
  save(dict(state='finished',completed_indices=sorted(done),target=30));return 0
if __name__=='__main__':raise SystemExit(main())
