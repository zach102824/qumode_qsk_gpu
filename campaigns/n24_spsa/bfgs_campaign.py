"""Original N24 BFGS comparisons, automatically queued after the SPSA campaign."""
import argparse
import gc
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid
import campaign as shared
from campaign import ROOT, save_json, sha256_file, lock, seal, intact, np

DEFAULT = ROOT / 'runs/N24_bfgs_dual'

def hashes():
    return dict(bfgs_campaign_sha256=sha256_file(__file__), spsa_campaign_sha256=shared.code_hash())

def prepare(out, source):
    source = source.resolve()
    manifest = json.loads((source / 'manifest.json').read_text())
    assert manifest['campaign_sha256'] == shared.code_hash()
    from qumode_qsk_gpu.protocol import BFGS_STARTS, BFGS_MAXITER, BFGS_GTOL
    doc = dict(N=24, optimizer='BFGS', methods=['nov3', 'qaoa'], depths=list(range(1, 7)),
               starts=BFGS_STARTS, maxiter=BFGS_MAXITER, gtol=BFGS_GTOL,
               selection='lowest_energy', initialization='16 independent cold starts, no warm starts',
               source=str(source), source_manifest_sha256=sha256_file(source / 'manifest.json'),
               references=manifest['references'], **hashes())
    assert len(doc['references']) == 30 and BFGS_STARTS == 16
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'manifest.json').exists():
        assert json.loads((out / 'manifest.json').read_text()) == doc
    else:
        save_json(out / 'manifest.json', doc, fsync=True)
    return doc

def check_manifest(out):
    doc = json.loads((out / 'manifest.json').read_text())
    assert all(doc[k] == v for k, v in hashes().items())
    assert sha256_file(Path(doc['source']) / 'manifest.json') == doc['source_manifest_sha256']
    return doc

def preflight(m, runtime):
    from qumode_qsk_gpu import memory
    from qumode_qsk_gpu.gradients import energy_grad
    from qumode_qsk_gpu.starts import make_start
    checks = []
    for L in (1, 6):
        for method in ('nov3', 'qaoa'):
            plan = memory.plan(24, L, method, runtime.info().total_bytes, requested_batch=1)
            assert plan['max_batch'] >= 1
            x = make_start(m.seed, L, method, 0)['x']
            direction = np.random.default_rng(24 + L).normal(size=x.size)
            direction /= np.linalg.norm(direction)
            E, g, state = energy_grad(m, x, method, L)
            del state
            ep, state = m.energy_of_params(x + 1e-6 * direction, L, method)
            del state
            em, state = m.energy_of_params(x - 1e-6 * direction, L, method)
            del state
            analytic = float(g @ direction)
            fd = float((ep - em) / 2e-6)
            err = abs(analytic - fd)
            assert np.isfinite(E) and err < 2e-6, (L, method, analytic, fd, err)
            checks.append(dict(L=L, method=method, analytic=analytic, finite_difference=fd,
                               abs_error=err, memory_plan=plan))
    return checks

def worker(device, out):
    doc = check_manifest(out)
    runtime, gate = shared.acquire(device)
    from qumode_qsk_gpu import memory
    from qumode_qsk_gpu.bfgs import run_start, select_by_energy
    from qumode_qsk_gpu.starts import make_start
    binding = dict(core_binding_sha256=gate.current_binding()['binding_sha256'],
                   manifest_sha256=sha256_file(out / 'manifest.json'), **hashes())
    done = cells = starts = 0
    validated = False
    def status(state, **kw):
        save_json(out / f'gpu{device}.json', dict(state=state, pid=os.getpid(), device=device,
                  completed_instances=done, completed_cells=cells, completed_starts=starts, **kw))
    with lock(ROOT / f'runs/dual_gpu/gpu{device}.lock'):
        for ref in doc['references']:
            if ref['index'] % 2 != device:
                continue
            seed = ref['seed']
            base = out / 'instances' / f'N24_seed{seed}'
            base.mkdir(parents=True, exist_ok=True)
            rb = dict(binding, scan_sha256=ref['scan_sha256'], state_sha256=ref['state_sha256'])
            attempts = sorted(base.glob('attempt-*'), key=lambda p: p.stat().st_mtime_ns, reverse=True)
            if any(intact(p, 'complete.json', rb) for p in attempts):
                done += 1; cells += 12; starts += 192
                continue
            dest = next((p for p in attempts if not (p/'complete.json').exists() and
                         (p/'started.json').exists() and json.loads((p/'started.json').read_text())['binding'] == rb), None)
            if dest is None:
                dest = base / ('attempt-' + uuid.uuid4().hex)
                dest.mkdir()
                save_json(dest / 'started.json', dict(binding=rb, reference=ref))
            status('loading_reference', seed=seed, index=ref['index'])
            m, check = shared.load_model(ref)
            save_json(dest / 'reference_check.json', check)
            if not validated:
                status('validating_N24_gradients', seed=seed)
                checks = preflight(m, runtime)
                save_json(out / f'validation_gpu{device}.json', dict(verdict='PASS', binding=binding, checks=checks), fsync=True)
                validated = True
            for L in doc['depths']:
                for method in doc['methods']:
                    name = f'bfgs_N24_seed{seed}_L{L}_{method}'
                    receipt = name + '_complete.json'
                    if intact(dest, receipt, rb):
                        cells += 1; starts += 16
                        continue
                    plan = memory.plan(24, L, method, runtime.info().total_bytes, requested_batch=1)
                    assert plan['max_batch'] >= 1
                    rows = []
                    for k in range(doc['starts']):
                        result = dest / 'runs' / f'{name}_start{k}.json'
                        start_receipt = f'{name}_start{k}_complete.json'
                        if intact(dest, start_receipt, rb):
                            rec = json.loads(result.read_text())
                        else:
                            check_manifest(out); gate.verify_cached_binding()
                            status('running', seed=seed, index=ref['index'], L=L, method=method, start=k)
                            t = time.time()
                            rec = run_start(m, method, L, make_start(seed, L, method, k))
                            rec.update(gate.provenance_fields())
                            rec.update(task='bfgs', N=24, seed=seed, index=ref['index'], L=L, method=method,
                                       b=ref['b'], wall_s=time.time()-t, valid_for_fits=ref['valid_for_fits'],
                                       reference_source=ref, reference_check=check, coupling_variance='1/N',
                                       memory_plan=plan, device_id=device, device_name=runtime.device_name(), **hashes())
                            assert abs(rec['norm']-1) < 1e-10 and rec['energy_error'] > -1e-8
                            assert rec['E_vs_driver'] < 1e-8 and rec['state_max_abs_err_vs_driver'] < 1e-8
                            save_json(result, rec, fsync=True)
                            seal(dest, start_receipt, rb, [result])
                        rows.append(dict(rec, result_file=str(result)))
                        starts += 1
                    pack = dict(task='bfgs_pack', N=24, seed=seed, index=ref['index'], L=L, method=method,
                                b=ref['b'], E0=ref['E0'], n_starts=16, selected=select_by_energy(rows),
                                selected_by='energy_not_F', start_files=[r['result_file'] for r in rows],
                                valid_for_fits=ref['valid_for_fits'], reference_source=ref, **hashes())
                    pack.update(gate.provenance_fields())
                    result = dest / 'runs' / (name + '_pack.json')
                    save_json(result, pack, fsync=True)
                    seal(dest, receipt, rb, [result] + [Path(r['result_file']) for r in rows])
                    cells += 1
                    print(json.dumps(dict(seed=seed, L=L, method=method, selected=pack['selected'])), flush=True)
            seal(dest, 'complete.json', rb, [dest/'started.json', dest/'reference_check.json'] + list((dest/'runs').glob('*.json')))
            done += 1
            del m
            gc.collect(); runtime.xp().get_default_memory_pool().free_all_blocks()
            status('instance_finished', seed=seed)
        status('finished')

def launch(out):
    doc = check_manifest(out)
    source = Path(doc['source'])
    def state(value, **kw):
        save_json(out/'coordinator.json', dict(state=value, pid=os.getpid(), target_instances=30,
                  target_cells=360, target_starts=5760, **kw))
    with lock(out/'queue.lock'):
        state('waiting_for_spsa', predecessor=str(source))
        while True:
            prior = json.loads((source/'coordinator.json').read_text())
            if prior['state'] == 'finished':
                assert prior['returncodes'] == [0, 0]
                for device in (0, 1):
                    completed = json.loads((source/f'gpu{device}.json').read_text())
                    assert completed['state'] == 'finished' and completed['completed_instances'] == 15 and completed['completed_cells'] == 180
                break
            assert prior['state'] == 'running', prior
            os.kill(prior['pid'], 0)
            time.sleep(10)
        children = []
        with lock(ROOT/'runs/dual_gpu/campaign.lock', blocking=True):
            try:
                for device in (0, 1):
                    handle = (out/f'gpu{device}.log').open('a')
                    p = subprocess.Popen([sys.executable, __file__, 'worker', '--device', str(device), '--output', str(out)], stdout=handle, stderr=subprocess.STDOUT)
                    handle.close(); children.append(p)
                state('running', workers=[p.pid for p in children])
                codes = [p.wait() for p in children]
                state('finished' if codes == [0, 0] else 'failed', returncodes=codes)
                return int(any(codes))
            finally:
                for p in children:
                    if p.poll() is None:
                        p.terminate()

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('action', choices=['prepare', 'launch', 'worker'])
    ap.add_argument('--device', type=int, choices=[0, 1])
    ap.add_argument('--output', type=Path, default=DEFAULT)
    ap.add_argument('--source', type=Path, default=shared.DEFAULT)
    args = ap.parse_args(); out = args.output.resolve()
    try:
        if args.action == 'prepare':
            doc = prepare(out, args.source)
            print(json.dumps(dict(output=str(out), cells=360, starts=5760, methods=doc['methods'])))
        elif args.action == 'launch':
            return launch(out)
        else:
            assert args.device is not None
            worker(args.device, out)
    except Exception as exc:
        import traceback
        save_json(out / ('coordinator.json' if args.action == 'launch' else f'{args.action}_failure_gpu{args.device}.json'),
                  dict(state='failed', pid=os.getpid(), error=repr(exc), traceback=traceback.format_exc()))
        raise
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
