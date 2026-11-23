"""Two-parameter finite-N decay descriptions, matched fitting metric and LOO CV."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
import csv,json,numpy as np
from scipy.optimize import minimize_scalar
P=Path(__file__).parent;SRC=P.parent;N=np.array([6.,9.,12.,15.,18.,21.]);rng=np.random.default_rng(1360);B=4000
raw=list(csv.DictReader((SRC/'per_instance.csv').open()))

def fit(y,n,kind):
 y=np.asarray(y);t=n-6 if kind!='power' else np.log(n/6)
 tc=t-t.mean();den=tc@tc
 if kind=='linear':
  rate=-np.sum(y*tc,axis=-1)/den;a=y.mean(axis=-1)+rate*t.mean();return a,rate
 rate=-np.sum(np.log(y)*tc,axis=-1)/den
 for _ in range(12):
  g=np.exp(-rate[...,None]*t);w1=y*g;w2=g*g;S1=w1.sum(axis=-1);S2=w2.sum(axis=-1);m1=(w1*t).sum(axis=-1)/S1;m2=(w2*t).sum(axis=-1)/S2;v1=(w1*t*t).sum(axis=-1)/S1-m1*m1;v2=(w2*t*t).sum(axis=-1)/S2-m2*m2
  rate=np.clip(rate-(m1-m2)/np.maximum(2*v2-v1,1e-12),0,.5 if kind=='exponential' else 3)
 g=np.exp(-rate[...,None]*t);a=(y*g).sum(axis=-1)/(g*g).sum(axis=-1);return a,rate

def predict(a,b,n,kind):
 if kind=='linear':return a[...,None]-b[...,None]*(n-6)
 t=n-6 if kind=='exponential' else np.log(n/6)
 return a[...,None]*np.exp(-b[...,None]*t)

def cv(y,kind):
 errors=[]
 for j in range(6):
  keep=np.arange(6)!=j;a,b=fit(y[...,keep],N[keep],kind);pred=predict(a,b,N[j:j+1],kind)[...,0];errors.append((pred-y[...,j])**2)
 return np.sqrt(np.mean(errors,axis=0))

def main():
 rows=[];paired=[]
 for opt in ('SPSA','BFGS'):
  for L in range(1,7):
   means=[];boots=[]
   for n in N:
    rs=[r for r in raw if r['optimizer']==opt and int(r['N'])==n and int(r['L'])==L];d={}
    for r in rs:d.setdefault(r['seed'],{})[r['method']]=float(r['fidelity'])
    x=np.array([[v['nov3'],v['qaoa']] for v in d.values()]);means.append(x.mean(axis=0));idx=rng.integers(0,len(x),size=(B,len(x)));boots.append(x[idx].mean(axis=1))
   mu=np.array(means);boot=np.stack(boots,axis=1);rates={}
   for method,j in (('nov3',0),('qaoa',1)):
    y=mu[:,j];yb=boot[:,:,j];model_results=[];cv_boots={}
    for kind in ('linear','exponential','power'):
     a,b=fit(y,N,kind);ab,bb=fit(yb,N,kind);pred=predict(a,b,N,kind);rmse=float(np.sqrt(np.mean((pred-y)**2)));cross=float(cv(y,kind));cross_boot=cv(yb,kind);cv_boots[kind]=cross_boot
     if kind!='linear':
      t=N-6 if kind=='exponential' else np.log(N/6)
      def objective(rate):
       g=np.exp(-rate*t);a0=(y@g)/(g@g);return float(np.sum((a0*g-y)**2))
      oracle=minimize_scalar(objective,bounds=(0,.5 if kind=='exponential' else 3),method='bounded',options={'xatol':1e-12});assert abs(oracle.x-b)<1e-6,(oracle.x,b)
     else:np.testing.assert_allclose(np.polyfit(N-6,y,1),[-b,a],atol=1e-12)
     model_results.append(dict(optimizer=opt,L=L,method=method,model=kind,amplitude_at_N6=float(a),rate=float(b),rate_bootstrap_SEM=float(bb.std(ddof=1)),rate_95_low=float(np.quantile(bb,.025)),rate_95_high=float(np.quantile(bb,.975)),fit_R2=float(1-np.sum((pred-y)**2)/np.sum((y-y.mean())**2)),fit_RMSE_percentage_points=100*rmse,LOO_RMSE_percentage_points=100*cross,LOO_95_low=100*float(np.quantile(cross_boot,.025)),LOO_95_high=100*float(np.quantile(cross_boot,.975)),relative_percent_loss_per_spin=float(100*(-np.expm1(-b))) if kind=='exponential' else None));rates[(method,kind)]=(b,bb)
    best=min(model_results,key=lambda r:r['LOO_RMSE_percentage_points'])['model']
    for r in model_results:
     r['best_LOO_model']=best;delta_cv=cv_boots[r['model']]-cv_boots[best];r['LOO_difference_from_best_low']=float(100*np.quantile(delta_cv,.025));r['LOO_difference_from_best_high']=float(100*np.quantile(delta_cv,.975))
    rows+=model_results
   for kind in ('linear','exponential','power'):
    bn,bootn=rates[('nov3',kind)];bq,bootq=rates[('qaoa',kind)];delta=bootq-bootn;paired.append(dict(optimizer=opt,L=L,model=kind,rate_qaoa_minus_nov3=float(bq-bn),low=float(np.quantile(delta,.025)),high=float(np.quantile(delta,.975))))
 for name,data in [('fits.csv',rows),('paired_rate_comparison.csv',paired)]:
  with (P/name).open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
 (P/'fits.json').write_text(json.dumps(rows,indent=2));(P/'source_snapshot.json').write_text((SRC/'snapshot.json').read_text())
 for opt in ('SPSA','BFGS'):
  print(opt)
  for L in range(1,7):
   vals=[]
   for method in ('nov3','qaoa'):
    rs=[r for r in rows if r['optimizer']==opt and r['L']==L and r['method']==method];e=next(r for r in rs if r['model']=='exponential');lin=next(r for r in rs if r['model']=='linear');best=next(r for r in rs if r['model']==r['best_LOO_model']);vals.append(dict(method=method,best=best['model'],bestCV=best['LOO_RMSE_percentage_points'],CV={r['model']:round(r['LOO_RMSE_percentage_points'],3) for r in rs},kappa=e['rate'],kappa_sem=e['rate_bootstrap_SEM'],linear_pp=100*lin['rate']))
   print(L,vals)
if __name__=='__main__':main()
