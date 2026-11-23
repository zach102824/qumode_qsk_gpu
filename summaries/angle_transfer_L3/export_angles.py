"""Export inference-only schedules for the archived large-N input Hamiltonians."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from campaigns.nov3_transfer.predict import LEGACY_MODEL, predict_angles
from cpu_oracle.src.hamiltonian import make_J
import numpy as np


def inputs():
    for n in (15, 18, 21):
        for i in range(60):
            seed = 831100000 + n*1000 + i
            base = ROOT / f'runs/dual_gpu/instances/N{n}_seed{seed}'
            attempt = max(base.glob('attempt-*/complete.json'), key=lambda p: p.stat().st_mtime_ns).parent
            with np.load(next((attempt/'ref').glob('*reference.npz'))) as ref:
                yield seed, ref['J'], float(ref['b'])
    manifest = json.loads((ROOT/'runs/N24_spsa_dual/manifest.json').read_text())
    for record in manifest['references']:
        yield record['seed'], make_J(24, record['seed']), record['b']


if __name__ == '__main__':
    path = Path(__file__).with_name('production_angles.jsonl')
    with path.open('w') as dst:
        for seed, J, field in inputs():
            dst.write(json.dumps(dict(seed=seed, **predict_angles(J, field, model=LEGACY_MODEL)), allow_nan=False) + '\n')
