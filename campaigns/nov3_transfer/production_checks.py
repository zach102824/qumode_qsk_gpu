"""Physics and data checks that gate the production campaign."""
import numpy as np

from entropy_gpu_n24_pilot import reference
from matched_fidelity_refits import angles
from qumode_qsk_gpu import gradients, runtime
from production_reference import Circuits, GRID, ReferenceSolver, cpu


def dense_hamiltonian(J,B):
    n=len(J)
    bits=np.arange(1<<n)
    spins=1-2*((bits[:,None]>>np.arange(n))&1)
    matrix=np.diag(np.sum((spins@J)*spins,axis=1)/2)
    for q in range(n):
        matrix[bits,bits^(1<<q)]=-B
    return matrix


def physics_check(device):
    xp=runtime.xp()
    n,seed,B=6,760600055,.63
    J=cpu.make_J(n,seed)
    solver=ReferenceSolver(n)
    diag=solver.diagonal_for(J)
    matrix=dense_hamiltonian(J,B)
    h=1<<(n-1)
    indices=np.arange(h)
    rng=np.random.default_rng(19)
    vector=rng.normal(size=h)
    ground=None
    for sign in (1,-1):
        isometry=np.zeros((2*h,h))
        isometry[indices,indices]=1/np.sqrt(2.)
        isometry[2*h-1-indices,indices]=sign/np.sqrt(2.)
        np.testing.assert_allclose(xp.asnumpy(solver.operator(diag,B,sign)@xp.asarray(vector)),
                                   isometry.T@matrix@isometry@vector,rtol=0,atol=1e-12)
        exact,vec=np.linalg.eigh(isometry.T@matrix@isometry)
        actual,_,_=solver.solve(diag,B,sign,2,None,xp.random.default_rng(10))
        np.testing.assert_allclose(actual,exact[:2],atol=1e-10)
        if sign==1:
            ground=vec[:,0]
            ground=ground*np.sign(ground.sum())
            e0=exact[0]
    np.testing.assert_allclose(e0,np.linalg.eigvalsh(matrix)[0],atol=1e-11)
    cpu_model=cpu.Model(n,seed,B,J=J)
    cpu_state=np.r_[ground,ground[::-1]]/np.sqrt(2.)
    cpu_model.load_gs(cpu_state,e0)
    adapter=Circuits(n)
    payload=dict(J=J,seed=seed,B=B,E0=e0,gs_even=ground)
    model=adapter.bind(adapter.upload(adapter.compact(payload)))
    theta=rng.normal(.08,.22,12)
    reference_state=cpu_model.state(theta,3)
    gpu_state=model.state(theta,3)
    np.testing.assert_allclose(xp.asnumpy(gpu_state)[0],reference_state,atol=1e-12)
    np.testing.assert_allclose(xp.asnumpy(gpu_state)[0,::-1],reference_state,atol=1e-12)
    np.testing.assert_allclose(model.fidelity(gpu_state),cpu_model.fidelity(reference_state),atol=1e-12)
    np.testing.assert_allclose(model.energy(gpu_state),cpu_model.energy(reference_state),atol=1e-12)
    loss,g,_=gradients.nov3_infidelity_grad(model,theta,3)
    eps=1e-6
    shift=eps*np.eye(len(theta))
    numeric=np.array([(model.fidelity(model.state(theta-d,3))-model.fidelity(model.state(theta+d,3)))
                      / (2*eps) for d in shift])
    np.testing.assert_allclose(g,numeric,atol=1e-8)
    np.testing.assert_allclose(loss,1-model.fidelity(gpu_state),atol=1e-12)
    # Use an odd spin count to validate the reshape and Schmidt cut as well.
    odd=cpu.Model(9,760900009,B,compute_gs=True)
    cut=ReferenceSolver(9)
    rep=xp.asarray(odd.gs[:1<<8].real)*np.sqrt(2)
    from cpu_oracle.src.entropy import entropy
    np.testing.assert_allclose(cut.entropy(rep),entropy(odd.gs,9),atol=1e-11)
    del adapter,model,gpu_state
    runtime.free_memory_pool()
    seed,doc,path=reference(6+device)
    high=ReferenceSolver(24).scan(seed,cpu.make_J(24,seed))
    assert high['gpu_verified'] and high['valid_peak']
    assert high['B']==doc['peak']['b']
    np.testing.assert_allclose(high['entropy'],[row['S'] for row in doc['scan']],atol=1e-8,rtol=0)
    np.testing.assert_allclose([high['even_gap'],high['odd_gap']],
                               [doc['peak']['even_gap'],doc['peak']['gap']],atol=1e-8,rtol=0)
    with np.load(path,allow_pickle=False) as f:
        overlap=float(abs(np.vdot(f['gs'][:1<<23].real*np.sqrt(2.),high['gs_even']))**2)
    assert abs(overlap-1)<1e-8
    return dict(device=device,N24_seed=seed,fields=len(GRID),peak_B=high['B'],overlap=overlap,
                gap_residuals=high['gap_residuals'].tolist(),passed=True)


def verify_sharding(pools,out,bundle,plan):
    from production import combine,distributed,release_ensemble,set_ensemble,shard_loss
    cohort=plan['cohorts']['6']['A'][:10]
    fit=bundle['fits']['3']
    bounds=bundle['edge_bounds']
    x=np.r_[fit['x'],fit['k']]
    distributed(pools,set_ensemble,[(out,6,cohort[i::2]) for i in range(2)])
    value,g=combine(distributed(pools,shard_loss,[(x,3,fit,bounds)]*2))
    pools[0].submit(set_ensemble,out,6,cohort).result()
    single=combine([pools[0].submit(shard_loss,x,3,fit,bounds).result()])
    np.testing.assert_allclose(value,single[0],atol=2e-12)
    np.testing.assert_allclose(g,single[1],atol=2e-12)
    # Verify parameterization gradients including all slope and spectral terms.
    eps=1e-6
    direction=np.random.default_rng(26).normal(size=len(x))
    shifted=[combine([pools[0].submit(shard_loss,x+i*eps*direction,3,fit,bounds).result()])[0]
             for i in (-1,1)]
    np.testing.assert_allclose(g@direction,(shifted[1]-shifted[0])/(2*eps),atol=2e-7)
    distributed(pools,release_ensemble,[(),()])
    return dict(test_instances=len(cohort),max_gradient_difference=float(np.max(np.abs(g-single[1]))))
