"""Resume both N24 optimizers on physical GPU0, retaining sealed prior cells."""
import campaign as s
import bfgs_campaign as b
from campaign import ROOT, save_json, sha256_file, lock, seal, intact, np
import json,os,time,uuid,gc,gzip
from pathlib import Path
SELF=Path(__file__)
STATE=ROOT/'runs/N24_gpu0_resume'

def read(p):return json.loads(Path(p).read_text())

def binding_for(out,ref,core,opt):
    v=dict(core_binding_sha256=core,manifest_sha256=sha256_file(out/'manifest.json'),scan_sha256=ref['scan_sha256'],state_sha256=ref['state_sha256'])
    v.update(dict(campaign_sha256=s.code_hash()) if opt=='spsa' else b.hashes())
    return v

def find_cell(out,ref,name,opt,core):
    """Reuse only intact receipts under the original certified device bindings."""
    allowed={core}
    if opt=='spsa':
        for d in (0,1):
            cert=read(s.DEFAULT/f'validation_gpu{d}.json')
            assert cert['verdict']=='PASS' and cert['campaign_sha256']==s.code_hash()
            allowed.add(cert['core_binding_sha256'])
    for p in sorted((out/'instances'/f'N24_seed{ref["seed"]}').glob('attempt-*'),reverse=True):
        receipt=p/(name+'_complete.json')
        if not receipt.exists():continue
        rb=read(receipt)['binding']
        if rb.get('core_binding_sha256') not in allowed:continue
        if rb!=binding_for(out,ref,rb['core_binding_sha256'],opt):continue
        if intact(p,receipt.name,rb):
            result=p/'runs'/(name+('_pack' if opt=='bfgs' and '_start' not in name else '')+'.json')
            if result.exists():return result
    return None

def main():
    STATE.mkdir(parents=True,exist_ok=True)
    script_hash=sha256_file(SELF)
    manifest=read(s.DEFAULT/'manifest.json');assert manifest['campaign_sha256']==s.code_hash()
    b.check_manifest(b.DEFAULT)
    runtime,gate=s.acquire(0)
    core=gate.current_binding()['binding_sha256']
    cert=read(s.DEFAULT/'validation_gpu0.json')
    assert cert['verdict']=='PASS' and cert['core_binding_sha256']==core
    from qumode_qsk_gpu import memory
    from qumode_qsk_gpu.spsa import optimize
    from qumode_qsk_gpu.bfgs import run_start,select_by_energy
    from qumode_qsk_gpu.starts import make_start
    owner=dict(pid=os.getpid(),devices=[0],resume_script_sha256=script_hash)
    save_json(STATE/'manifest.json',dict(**owner,spsa_manifest_sha256=sha256_file(s.DEFAULT/'manifest.json'),bfgs_manifest_sha256=sha256_file(b.DEFAULT/'manifest.json')),fsync=True)
    with lock(ROOT/'runs/dual_gpu/campaign.lock'),lock(ROOT/'runs/dual_gpu/gpu0.lock'):
        save_json(b.DEFAULT/'coordinator.json',dict(state='waiting_for_spsa',target_instances=30,target_cells=360,**owner))
        for opt,out in [('spsa',s.DEFAULT),('bfgs',b.DEFAULT)]:
            def status(state,**kw):
                data=dict(state=state,optimizer=opt,**owner,**kw)
                save_json(STATE/'status.json',data)
                save_json(out/'gpu0.json',data)
            save_json(out/'coordinator.json',dict(state='running',target_instances=30,target_cells=360,**owner))
            done=cells=0;validated=False
            for ref in manifest['references']:
                seed=ref['seed'];existing={}
                for L in range(1,7):
                    for method in ('nov3','qaoa'):
                        name=f'{opt}_N24_seed{seed}_L{L}_{method}'
                        existing[L,method]=find_cell(out,ref,name,opt,core)
                if all(existing.values()):done+=1;cells+=12;continue
                status('loading_reference',seed=seed,index=ref['index'],completed_instances=done,completed_cells=cells+sum(p is not None for p in existing.values()))
                m,check=s.load_model(ref)
                if opt=='bfgs' and not validated:
                    status('validating_N24_gradients',seed=seed,completed_instances=done,completed_cells=cells)
                    save_json(out/'validation_gpu0.json',dict(verdict='PASS',core_binding_sha256=core,checks=b.preflight(m,runtime),**owner),fsync=True);validated=True
                dest=out/'instances'/f'N24_seed{seed}'/('attempt-gpu0-'+uuid.uuid4().hex);dest.mkdir(parents=True)
                rb=binding_for(out,ref,core,opt)
                save_json(dest/'started.json',dict(binding=rb,reference=ref,**owner))
                save_json(dest/'reference_check.json',check)
                ledger={}
                plus_E=float(m.energy(m.plus));plus_F=float(m.fidelity(m.plus))
                for L in range(1,7):
                    for method in ('nov3','qaoa'):
                        name=f'{opt}_N24_seed{seed}_L{L}_{method}'
                        if existing[L,method]:
                            ledger[name]=str(existing[L,method]);cells+=1;continue
                        assert sha256_file(SELF)==script_hash
                        assert read(s.DEFAULT/'manifest.json')==manifest
                        b.check_manifest(b.DEFAULT);gate.verify_cached_binding()
                        plan=memory.plan(24,L,method,runtime.info().total_bytes,requested_batch=1);assert plan['max_batch']>=1
                        status('running',seed=seed,index=ref['index'],L=L,method=method,completed_instances=done,completed_cells=cells)
                        common=dict(N=24,seed=seed,index=ref['index'],L=L,method=method,b=ref['b'],E0=ref['E0'],valid_for_fits=ref['valid_for_fits'],reference_source=ref,reference_check=check,coupling_variance='1/N',memory_plan=plan,device_id=0,device_name=runtime.device_name(),resume_script_sha256=script_hash)
                        files=[]
                        if opt=='spsa':
                            t=time.time();rec=optimize(s.SerialPairs(m),method,L);queries=rec.pop('query_log')
                            assert rec['calls']==1024*L==len(queries)==sum(rec['query_roles'].values())
                            rec.update(common);rec.update(gate.provenance_fields());rec.update(task='spsa',plus_E=plus_E,plus_F=plus_F,wall_s=time.time()-t,evaluation_batch=1,campaign_sha256=s.code_hash(),energy_error=rec['best_E']-ref['E0'],energy_error_over_N=(rec['best_E']-ref['E0'])/24)
                            log=dest/'logs'/(name+'.json.gz');log.parent.mkdir(exist_ok=True)
                            with gzip.open(log,'wt') as f:json.dump(queries,f)
                            files.append(log)
                        else:
                            rows=[]
                            for k in range(16):
                                start_name=name+f'_start{k}'
                                previous=find_cell(out,ref,start_name,opt,core)
                                if previous:rec=read(previous);path=previous
                                else:
                                    gate.verify_cached_binding();t=time.time()
                                    status('running',seed=seed,L=L,method=method,start=k,completed_instances=done,completed_cells=cells)
                                    rec=run_start(m,method,L,make_start(seed,L,method,k));rec.update(common);rec.update(gate.provenance_fields());rec.update(task='bfgs',wall_s=time.time()-t,**b.hashes())
                                    assert abs(rec['norm']-1)<1e-10 and rec['energy_error']>-1e-8 and rec['E_vs_driver']<1e-8 and rec['state_max_abs_err_vs_driver']<1e-8
                                    path=dest/'runs'/(start_name+'.json');save_json(path,rec,fsync=True);seal(dest,start_name+'_complete.json',rb,[path])
                                rows.append(dict(rec,result_file=str(path)))
                            rec=dict(common,task='bfgs_pack',n_starts=16,selected=select_by_energy(rows),selected_by='energy_not_F',start_files=[r['result_file'] for r in rows],**b.hashes());rec.update(gate.provenance_fields())
                            # Previous starts are sealed in their original attempts; record their receipts by path.
                            save_json(dest/(name+'_start_sources.json'),dict(files=rec['start_files'],sha256={p:sha256_file(p) for p in rec['start_files']}))
                            files.extend([dest/(name+'_start_sources.json')]+[Path(p) for p in rec['start_files'] if Path(p).parent.parent==dest])
                        result=dest/'runs'/(name+('_pack' if opt=='bfgs' else '')+'.json')
                        if opt=='spsa':assert abs(rec['norm']-1)<1e-10 and rec['energy_error']>-1e-8
                        save_json(result,rec,fsync=True);seal(dest,name+'_complete.json',rb,[result]+files)
                        cells+=1;ledger[name]=str(result)
                        print(json.dumps(dict(optimizer=opt,seed=seed,L=L,method=method,completed_cells=cells)),flush=True)
                save_json(dest/'instance_cell_sources.json',ledger,fsync=True)
                # This is a split-attempt resume: complete.json does not imply all cells live in this attempt.
                seal(dest,'resume_complete.json',rb,[dest/'instance_cell_sources.json',dest/'started.json',dest/'reference_check.json']+list((dest/'runs').glob('*.json')))
                done+=1;del m;gc.collect();runtime.xp().get_default_memory_pool().free_all_blocks()
                status('instance_finished',seed=seed,completed_instances=done,completed_cells=cells)
            status('finished',completed_instances=done,completed_cells=cells)
            save_json(out/'coordinator.json',dict(state='finished',returncodes=[0],target_instances=30,target_cells=360,**owner))

if __name__=='__main__':
    try:main()
    except Exception as exc:
        import traceback
        save_json(STATE/'failure.json',dict(state='failed',pid=os.getpid(),error=repr(exc),traceback=traceback.format_exc()))
        raise
