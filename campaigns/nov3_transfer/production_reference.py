"""Matrix-free reference scans and bounded Nov3 model storage for production."""
from pathlib import Path

import numpy as np
from cupyx.scipy.sparse.linalg import LinearOperator, eigsh

from entropy_gpu_n24_pilot import KERNEL
from qumode_qsk_gpu import runtime
from qumode_qsk_gpu.model import Model, nov3_groups
from training_sizes import cpu

GRID = np.r_[np.round(.01 + .05*np.arange(60), 9), 3.]
RES_TOL = 1e-8


def atomic_npz(path, **payload):
    """Publish a complete numeric checkpoint with a single rename."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix('.tmp').open('wb') as f:
        np.savez(f, **payload)
    path.with_suffix('.tmp').replace(path)


class ReferenceSolver:
    krylov_sizes = (24, 48, 64)

    def __init__(self, n):
        self.n = n
        self.half = 1 << (n-1)
        self.xp = runtime.xp()
        kernel = self.xp.RawModule(code=KERNEL, options=('--fmad=false',))
        self.diagonal = kernel.get_function('diagonal')
        self.apply = kernel.get_function('parity_apply')
        self.blocks = ((self.half+255)//256,)
        self.threads = (256,)

    def diagonal_for(self, J):
        xp = self.xp
        out = xp.empty(self.half, dtype=xp.float64)
        self.diagonal(self.blocks, self.threads, (xp.asarray(J),out,np.int32(self.n),np.int32(self.half)))
        return out

    def operator(self, diag, field, parity):
        def matvec(v):
            out = self.xp.empty(self.half, dtype=self.xp.float64)
            self.apply(self.blocks,self.threads,
                       (self.xp.ascontiguousarray(v),diag,out,np.int32(self.n),np.int32(self.half),
                        np.float64(field),np.float64(parity)))
            return out
        return LinearOperator((self.half,self.half),matvec=matvec,dtype=np.float64)

    def solve(self, diag, field, parity, k, warm, rng):
        xp = self.xp
        op = self.operator(diag,field,parity)
        for attempt,ncv in enumerate(self.krylov_sizes):
            if self.n <= 9:
                # The small exact matrix follows the same parity-basis action.
                rows = xp.arange(self.half)
                H = xp.diag(diag)
                for q in range(self.n-1):
                    H[rows,rows^(1<<q)] -= field
                H[rows,rows^(self.half-1)] -= field*parity
                en,vec = xp.linalg.eigh(H)
                en,vec = en[:k],vec[:,:k]
            else:
                v0 = warm.copy() if attempt==0 and warm is not None else rng.standard_normal(self.half)
                en,vec = eigsh(op,k=k,which='SA',v0=v0,ncv=ncv,maxiter=3500,tol=2e-10)
            residuals = [float(xp.linalg.norm(op@vec[:,i]-en[i]*vec[:,i])) for i in range(k)]
            if np.isfinite(residuals).all() and max(residuals)<RES_TOL:
                return xp.asnumpy(en),vec,np.array(residuals)
        raise ArithmeticError(f'N={self.n} B={field} parity={parity}: residuals {residuals}')

    def entropy(self, representative):
        xp = self.xp
        state = xp.concatenate((representative,representative[::-1])) / np.sqrt(2.)
        cut = 1 << (self.n//2)
        schmidt = state.reshape(-1,cut)
        spectrum = xp.linalg.eigvalsh(schmidt.T@schmidt)
        weights = spectrum[spectrum>1e-15]
        return float(-xp.sum(weights*xp.log(weights)))

    def scan(self, seed, J):
        xp = self.xp
        rng = xp.random.default_rng(seed)
        diag = self.diagonal_for(J)
        warm = xp.ones(self.half,dtype=xp.float64)
        best = -np.inf
        entropies = []
        scan_residuals = []
        for index,field in enumerate(GRID):
            _,vec,res = self.solve(diag,field,1,1,warm,rng)
            warm = vec[:,0].copy()
            if float(warm.sum())<0:
                warm *= -1
            if float(warm.min()) < -1e-9:
                _,vec,res = self.solve(diag,field,1,1,None,rng)
                warm = vec[:,0].copy()
                if float(warm.sum())<0:
                    warm *= -1
                if float(warm.min()) < -1e-9:
                    raise ArithmeticError(f'Non-positive ground-state representative at B={field}')
            ent = self.entropy(warm)
            entropies.append(ent)
            scan_residuals.append(res[0])
            if ent>best:
                best,peak,peak_vector = ent,index,warm.copy()
        field = GRID[peak]
        # An independent start gets both low even eigenpairs for the gap.
        even,vs,even_res = self.solve(diag,field,1,2,None,rng)
        odd,_,odd_res = self.solve(diag,field,-1,1,None,rng)
        winner = vs[:,0].copy()
        if float(winner.sum())<0:
            winner *= -1
        overlap = float(xp.abs(xp.vdot(winner,peak_vector))**2)
        even_gap = even[1]-even[0]
        odd_gap = odd[0]-even[0]
        norm = float(xp.linalg.norm(winner))
        positive = float(winner.min())>=-1e-9
        interior = 0<peak<len(GRID)-1
        peak_ok = interior and best>max(entropies[peak-1],entropies[peak+1])+1e-12
        verified = abs(norm-1)<1e-10 and positive and overlap>1-1e-8 and min(odd_gap,even_gap)>-1e-9
        return dict(gpu_verified=verified,valid_peak=bool(verified and peak_ok and min(odd_gap,even_gap)>1e-9),
                    seed=seed,N=self.n,J=J,B=field,E0=even[0],gs_even=xp.asnumpy(winner),entropy=entropies,
                    fields=GRID,scan_residuals=scan_residuals,even_gap=even_gap,odd_gap=odd_gap,
                    gap_residuals=np.r_[even_res,odd_res],ground_overlap_check=overlap,
                    norm=norm,positive=positive,interior=interior)


class Circuits:
    """Keep shared circuit arrays on device and stream instance data as needed."""
    def __init__(self,n):
        self.n = n
        self.xp = runtime.xp()
        self.solver = ReferenceSolver(n)
        self.groups = nov3_groups(n)
        shell = cpu._shell_ops(n,self.groups)
        self.model = Model(n,0,0.,upload=False,built=dict(diags=[],shell=shell,groups=self.groups))
        self.model.shell = self.xp.asarray(shell)
        self.model.plus = self.xp.full(1<<n,1/np.sqrt(1<<n),dtype=self.xp.complex128)
        self.model.shell_host = None
        self.model.plus_host = None
        self.model._uploaded = True

    def compact(self, ref):
        xp,n,J = self.xp,self.n,ref['J']
        idx = np.triu_indices(n,1)
        k = J@J
        np.fill_diagonal(k,0)
        m = np.zeros_like(J)
        for i,group in enumerate(self.groups):
            for other in self.groups[i+1:]:
                block = J[np.ix_(group,other)].mean()
                m[np.ix_(group,other)] = block
                m[np.ix_(other,group)] = block
        strength = np.linalg.norm(J[idx])
        for mat in (k,m):
            norm = np.linalg.norm(mat[idx])
            if norm:
                mat *= strength/norm
        compact = [xp.asnumpy(self.solver.diagonal_for(mat)) for mat in (J,k,m)]
        return int(ref['seed']),float(ref['B']),float(ref['E0']),compact,ref['gs_even']

    def upload(self, compact):
        xp = self.xp
        seed,field,e0,diags,ground = compact
        device = [xp.asarray(d) for d in diags]
        gs = xp.asarray(ground)
        return seed,field,e0,[xp.concatenate((d,d[::-1])) for d in device],(
            xp.concatenate((gs,gs[::-1])).astype(xp.complex128)/np.sqrt(2.)
        )

    def bind(self, device_data):
        model = self.model
        model.seed,model.b,model.e0,model.diags,model.gs = device_data
        return model
