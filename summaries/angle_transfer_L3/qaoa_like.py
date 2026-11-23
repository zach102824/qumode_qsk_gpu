"""Fit the QAOA subfamily representable by Nov3 at fixed depth."""
import json
from transfer import OUT, L, records, cpu, np, minimize, field


def embedding(theta):
    gamma, *betas = theta
    x = np.zeros(3+3*L)
    x[0] = gamma
    x[3::3] = -2*np.array(betas)
    return x


def train():
    models=[]
    for n,count in ((6,70),(9,70),(12,60)):
        for i in range(count):
            seed,_,ref=records(n,i)
            with np.load(ref) as f:
                models.append((cpu.Model(n,seed,float(f['b']),J=f['J']),1/(3*n*count)))
    def objective(theta, slopes=None):
        x=np.empty(2*L)
        x[::2]=theta[0]
        x[1::2]=theta[1:]
        energy,grad=0.,np.zeros_like(theta)
        for model,weight in models:
            delta=field(model)-center
            scale=np.ones_like(x) if slopes is None else 1+delta*np.tile(slopes,L)
            e,g,_=cpu.qaoa_energy_grad(model,x*scale,L)
            energy+=weight*e
            if slopes is None:
                grad[0]+=weight*g[::2].sum()
                grad[1:]+=weight*g[1::2]
            else:
                grad[:2]+=weight*delta*(x*g).reshape(L,2).sum(axis=0)
        return energy,grad if slopes is None else grad[:2]
    center=json.loads((OUT/'schedules.json').read_text())['field_center']
    theta=np.array([.35,-.5,-.3,-.15])
    model=models[-1][0]
    q=np.column_stack((np.full(L,theta[0]),theta[1:])).ravel()
    overlap=abs(np.vdot(model.state(q,L,'qaoa'),model.state(embedding(theta),L,'nov3')))
    assert abs(overlap-1)<1e-10
    fit=minimize(objective,theta,method='BFGS',jac=True,options=dict(gtol=1e-8))
    conditional=minimize(lambda slopes:objective(fit.x,slopes),np.zeros(2),method='BFGS',jac=True)
    (OUT/'qaoa_like.json').write_text(json.dumps(dict(theta=fit.x.tolist(),x=embedding(fit.x).tolist(),
         slopes=conditional.x.tolist(),conditional_train_energy=conditional.fun,train_energy=fit.fun,status=fit.message,checked_overlap=overlap),indent=2)+'\n')


if __name__=='__main__':
    train()
