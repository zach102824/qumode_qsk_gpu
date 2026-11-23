# N24 SPSA comparison on two GPUs

Thirty saved entropy instances, seeds 831124000..831124029, original Nov3 and QAOA, L=1..6. Each cell uses two unchanged cold starts and the original inclusive Q=1024L energy budget. Total: 360 cells and 1,290,240 charged energy evaluations. This is exact statevector optimization; the noisy readout experiments are separate.

`campaign.py` reuses the original GPU Model, CUDA kernels, starts and SPSA optimizer. `SerialPairs` evaluates each +/- pair as two consecutive scalar calls to avoid the conservative batch-two memory restriction at N24. Query order, count, calibration, RNG, padding and selection are unchanged. No gate, protocol, source pin or memory threshold is overridden.

The original validated core is checked with its existing device-specific PASS stamps. An additional extension certificate compares complete SPSA runs using stock batching versus scalar execution at N6 L1 and N12 L2, for both circuits, then checks N24 memory and normalized state evolution at every depth/method. Each of the 30 ground-state references is checked for matching seed, couplings (where stored), scan/state SHA256, reference energy, norm, parity and residual before optimization. Parallel-scan peak states are reused, not recomputed.

Run from repository root:

```
.venv/bin/python campaigns/n24_spsa/campaign.py prepare
.venv/bin/python campaigns/n24_spsa/campaign.py validate --device 0
.venv/bin/python campaigns/n24_spsa/campaign.py validate --device 1
.venv/bin/python campaigns/n24_spsa/campaign.py launch
```

The default output is `runs/N24_spsa_dual/`. `manifest.json` pins the extension and source references; validation_gpu0/1.json contain extension checks. GPU0 owns even indices, GPU1 odd indices (15 instances each). Both take the existing per-device locks to prevent overlap with other production jobs. Status files are gpu0.json/gpu1.json and coordinator.json, with logs in the same directory. Each instance has attempts with result JSON, compressed full query ledgers, per-cell receipts, reference checks and an instance completion receipt. Intact cells resume only under the same core/extension/reference binding. Completed attempts are not overwritten.

The extension source is separately hashed because it is outside the core's pinned source roots. Changing it invalidates extension certificates and receipts. This does not assert that the original core PASS stamp validated this extension by itself; the new equivalence and N24 checks are additional requirements.

Test adapter ordering/delegation without CUDA:

```
.venv/bin/python -m unittest discover -s campaigns/n24_spsa -p 'test_*.py' -v
```

## BFGS follow-up

`bfgs_campaign.py` queues the original BFGS protocol after the SPSA coordinator finishes successfully on both GPUs. It uses the same 30 frozen references and both circuits at every L=1..6: 360 packs, each with 16 independent cold starts (8 narrow and 8 broad), totaling 5760 starts. It calls the original `bfgs.run_start` with unchanged defaults (maxiter=2000, gtol=1e-10), analytic gradients, and selects the lowest energy among starts. SPSA results are never used as warm starts. Optimization uses exact statevectors.

The follow-up is separately hashed and stored in `runs/N24_bfgs_dual/`. Its manifest pins both extension files and the SPSA source manifest. Before optimization, each GPU checks N24 directional gradients against finite differences at L=1 and L=6 for both circuits, checks the original memory plan, and verifies the loaded reference. Original validated-core production checks remain required. Each completed start is sealed and resumable, with separate pack and instance receipts. The coordinator waits without using GPU resources; predecessor failure prevents BFGS launch. It uses the original campaign and per-GPU locks.

```
.venv/bin/python campaigns/n24_spsa/bfgs_campaign.py prepare
.venv/bin/python campaigns/n24_spsa/bfgs_campaign.py launch
```

`runs/N24_bfgs_dual/coordinator.json` distinguishes `waiting_for_spsa`, `running`, `finished`, and `failed`. BFGS GPU validation is pending while SPSA runs. The complete N24 comparison consists of 360 SPSA cells plus 360 BFGS packs, covering both optimizers, both circuits, all six depths and all 30 instances.

## GPU0-only recovery after restart

`resume_gpu0.py` runs all remaining instance indices on physical GPU0, then all BFGS cells on GPU0. It checks the unchanged original manifests and core certificate, and reuses intact cell receipts from either original certified device. New work uses GPU0 provenance and records the separately hashed recovery script. Original files are preserved; new work lives in additional `attempt-gpu0-*` directories. A recovered instance can span several attempts, so `instance_cell_sources.json` records the source of each cell and `resume_complete.json` seals this index; consumers must aggregate sealed cells across attempts rather than require one original-style `complete.json` per instance. The status file is `runs/N24_gpu0_resume/status.json`. Its completion counter counts traversed instances/cells; later indices can already contain retained results and are counted when visited. GPU1 status files from the earlier dual run are historical. No new recovery work uses GPU1. Failure details, if any, are saved in `runs/N24_gpu0_resume/failure.json`.
