"""Predict Nov3 parameters from a supplied SK coupling matrix and field."""
import argparse
import json
from pathlib import Path

import numpy as np

LEGACY_MODEL = json.loads(Path(__file__).with_name('coefficients.json').read_text())
DEFAULT_MODELS = json.loads(Path(__file__).with_name('default_coefficients.json').read_text())


def predict_angles(J, B, *, depth=3, model=None):
    if model is None:
        try:
            model = DEFAULT_MODELS[str(depth)]
        except KeyError as exc:
            raise ValueError("Supported Nov3 transfer depths are 1, 2 and 3") from exc
    J = np.asarray(J, dtype=np.float64)
    if J.ndim != 2 or J.shape[0] != J.shape[1]:
        raise ValueError('J must be a square coupling matrix')
    n = len(J)
    if n < 3 or n % 3:
        raise ValueError('Nov3 requires a positive multiple of three spins')
    if not np.all(np.isfinite(J)) or not np.isfinite(B):
        raise ValueError('J and B must be finite')
    if not np.allclose(J, J.T, atol=1e-12, rtol=0) or not np.allclose(J.diagonal(), 0, atol=1e-12):
        raise ValueError('Supply the full symmetric SK matrix with zero diagonal')
    scale = np.sqrt(np.sum(J**2) / n)
    if scale == 0:
        raise ValueError('The normalized field requires nonzero couplings')
    ratio = float(B / scale)
    delta = ratio - model['field_center']
    angles = np.array(model['frozen'])
    cost_slope, mixer_slope = model['slopes']
    angles[0] *= 1 + delta*cost_slope
    if model.get('unit_scale'):
        angles[0] /= scale
    angles[3:] *= 1 + delta*mixer_slope
    low, high = model['field_range']
    return dict(version=model['version'], N=n, B=float(B), normalized_field=ratio,
                within_training_range=low <= ratio <= high, angles=angles.tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('couplings', type=Path, help='A .npy matrix or an .npz with J and optional b.')
    parser.add_argument('--field', type=float, help='Operating field B. Overrides b in an .npz.')
    parser.add_argument('--depth', type=int, choices=(1, 2, 3), default=3)
    args = parser.parse_args()
    field = args.field
    loaded = np.load(args.couplings, allow_pickle=False)
    if isinstance(loaded, np.lib.npyio.NpzFile):
        with loaded as archive:
            J = archive['J']
            if field is None and 'b' in archive:
                field = float(archive['b'])
    else:
        J = loaded
    if field is None:
        parser.error('Supply --field or an .npz containing b')
    print(json.dumps(predict_angles(J, field, depth=args.depth), allow_nan=False))


if __name__ == '__main__':
    main()
