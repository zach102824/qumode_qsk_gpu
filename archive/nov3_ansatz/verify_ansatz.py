"""Independent dense Pauli checks against the actual repository implementation.

Run from any directory: /path/to/repo/.venv/bin/python archive/nov3_ansatz/verify_ansatz.py
Only small systems are used. No CUDA initialization or production jobs.
"""
import os
for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS',
             'NUMBA_NUM_THREADS', 'NUMBA_DEFAULT_NUM_THREADS'):
    os.environ[name] = '1'
os.environ['QSK_NUMBA_CACHE'] = '0'
import sys
import json
import hashlib
from pathlib import Path
from itertools import combinations
import numpy as np
from scipy.linalg import expm

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]
from cpu_oracle.src.hamiltonian import Model, make_J
from qumode_qsk_gpu.model import build_diags

I2 = np.eye(2)
Z2 = np.diag([1., -1.])
X2 = np.array([[0., 1.], [1., 0.]])
H2 = (X2 + Z2) / np.sqrt(2)

def tensor(factors):
    out = np.ones((1, 1))
    for f in factors:
        out = np.kron(out, f)
    return out

def pauli(n, sites, axis):
    # Bit 0 is the rightmost tensor factor, exactly as in the production kernels.
    return tensor([axis if i in sites else I2 for i in reversed(range(n))])

def templates(J, groups):
    """Rebuild matrices using scalar sums, independently of build_diags."""
    n = len(J)
    K = np.zeros_like(J)
    M = np.zeros_like(J)
    for i, j in combinations(range(n), 2):
        K[i, j] = K[j, i] = sum(J[i, k] * J[k, j] for k in range(n))
    for C, D in combinations(groups, 2):
        mu = sum(J[i, j] for i in C for j in D) / 9
        for i in C:
            for j in D:
                M[i, j] = M[j, i] = mu
    iu = np.triu_indices(n, 1)
    rms = lambda A: np.sqrt(np.mean(A[iu]**2))
    for A in (K, M):
        if rms(A):
            A *= rms(J) / rms(A)
    return J, K, M

def shell_coefficients(b):
    b1, b2, b3 = b
    return np.array([1.5*b1 + .75*b2 + .125*b3,
                     -.5*b1 - .5*b2 - .125*b3,
                     .25*b2 + .125*b3, -.125*b3])

def shell_pauli(n, groups, b, axis=Z2):
    a = shell_coefficients(b)
    out = len(groups)*a[0]*np.eye(1 << n)
    for C in groups:
        for r in (1, 2, 3):
            for sites in combinations(C, r):
                out += a[r] * pauli(n, sites, axis)
    return out

def main():
    errors, cases = {}, []
    def check(label, actual, expected, tol=2e-11):
        err = float(np.max(np.abs(np.asarray(actual) - np.asarray(expected))))
        errors[label] = max(errors.get(label, 0.), err)
        if not np.isfinite(err) or err > tol:
            raise AssertionError(f'{label}: {err} > {tol}')

    rng = np.random.default_rng(20261113)
    for n in (3, 6):
        for seed in (831100000 + 1000*n, 831100001 + 1000*n):
            J = make_J(n, seed)
            groups = [tuple(a + k*(n//3) for k in range(3)) for a in range(n//3)]
            mats = templates(J, groups)
            oracle = Model(n, seed, .73, J=J)
            built = build_diags(J, n)
            W = tensor([H2]*n)
            eye = np.eye(1 << n)
            def pair_op(A, axis):
                return sum((A[i, j]*pauli(n, (i, j), axis)
                            for i, j in combinations(range(n), 2)), np.zeros_like(eye))
            Dz = [pair_op(A, Z2) for A in mats]
            Dx = [pair_op(A, X2) for A in mats]
            for k, name in enumerate(('J', 'K', 'M')):
                check('template_'+name, mats[k], built[name])
                check('CPU_diagonal_'+name, np.diag(Dz[k]), oracle.diags[k])
                check('GPU_host_diagonal_'+name, np.diag(Dz[k]), built['diags'][k])
                check('Hadamard_ZZ_to_XX', W @ Dz[k] @ W, Dx[k])
            H = Dz[0] - .73*sum(pauli(n, (i,), X2) for i in range(n))
            Hrot = Dx[0] - .73*sum(pauli(n, (i,), Z2) for i in range(n))
            check('Hamiltonian_basis_change', W @ H @ W, Hrot)
            # Exhaustive 8-state shell spectrum and Walsh coefficients, one triplet.
            b = np.array([.37, -.28, .61])
            S3 = shell_pauli(3, [(0, 1, 2)], b)
            phases = []
            for s in range(8):
                k = s.bit_count()
                phases.append(b[0]*k + b[1]*k*(k-1)/2 + b[2]*k*(k-1)*(k-2)/6)
            check('triplet_all_8_eigenvalues', np.diag(S3), phases)
            for mask in range(8):
                coefficient = sum(phases[s]*(-1)**((s & mask).bit_count())
                                  for s in range(8))/8
                check('Walsh_Pauli_coefficients', coefficient, shell_coefficients(b)[mask.bit_count()])
            for L in (1, 2, 3):
                x = rng.normal(0, .55, size=3+3*L)
                g, a1, a2 = x[:3]
                Cz = expm(-1j*g*(Dz[0] + a1*Dz[1] + a2*Dz[2]))
                Cx = expm(-1j*g*(Dx[0] + a1*Dx[1] + a2*Dx[2]))
                v = np.ones(1 << n, complex)/np.sqrt(1 << n)
                vr = eye[:, 0].astype(complex)
                for b in x[3:].reshape(L, 3):
                    S = shell_pauli(n, groups, b)
                    check('CPU_shell_generator', np.diag(S), oracle.shell @ b)
                    check('GPU_host_shell_generator', np.diag(S), built['shell'] @ b)
                    snap = expm(-1j*S)
                    mix = expm(-1j*shell_pauli(n, groups, b, X2))
                    check('SNAP_basis_change', W @ snap @ W, mix)
                    # Compare entire layer matrices, not only the initial state.
                    code_layer = W @ np.diag(np.exp(-1j*(oracle.shell @ b))) @ W @ np.diag(
                        np.exp(-1j*g*(oracle.diags[0]+a1*oracle.diags[1]+a2*oracle.diags[2])))
                    check('full_layer_matrix', mix @ Cz, code_layer)
                    check('rotated_full_layer_matrix', W @ code_layer @ W, snap @ Cx)
                    v = mix @ Cz @ v
                    vr = snap @ Cx @ vr
                reference = oracle.state(x, L, 'nov3')
                check('full_state_CPU', v, reference)
                check('full_state_rotated', vr, W @ reference)
                check('energy_CPU', np.vdot(v, H @ v).real, oracle.energy(reference))
                check('energy_rotated', np.vdot(vr, Hrot @ vr).real, oracle.energy(reference))
                check('state_norm', np.vdot(v, v), 1)
                cases.append(dict(N=n, seed=seed, L=L))
    # Zero templates must stay zero: normalization must not divide by zero.
    zero = build_diags(np.zeros((6, 6)), 6)
    for name in ('J', 'K', 'M'):
        check('zero_template_'+name, zero[name], np.zeros((6, 6)))
    paths = ['cpu_oracle/src/hamiltonian.py', 'cpu_oracle/src/kernels_numba.py',
             'src/qumode_qsk_gpu/model.py', 'src/qumode_qsk_gpu/kernels.py',
             'archive/nov3_ansatz/verify_ansatz.py']
    result = dict(verdict='PASS', tolerance=2e-11, cases=cases,
                  max_absolute_errors=errors,
                  scope='CPU dense Pauli matrices vs CPU state evolution and GPU host builders; no CUDA execution',
                  numpy=np.__version__, source_sha256={p: hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in paths})
    (OUT/'verification_results.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2))

if __name__ == '__main__':
    main()
