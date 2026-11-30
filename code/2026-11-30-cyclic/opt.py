import sys,random
import numpy as np
from scipy.optimize import minimize
from cyc import stats
k=int(sys.argv[1]); eps=float(sys.argv[2]); d=2*eps**2; cap=1/(1+d)
rng=random.Random(int(sys.argv[3]))
def unpack(x):
    c1,c2=x[0],x[1]; u=np.tanh(x[2:2+k]); v=np.tanh(x[2+k:2+2*k])
    c1=eps+(1-2*eps)/(1+np.exp(-c1)); c2=eps+(1-2*eps)/(1+np.exp(-c2))
    lam=cap/(1+np.exp(-x[-1]))
    return list(c1+eps*u),list(c2+eps*v),lam
def f(x):
    pi,pj,lam=unpack(x); return -(stats(pi,pj,lam,d)[1]-1)
best=None
for t in range(15):
    x0=np.array([rng.gauss(0,2) for _ in range(2+2*k+1)])
    r=minimize(f,x0,method='Nelder-Mead',options={'maxiter':4000,'xatol':1e-9,'fatol':1e-14})
    if best is None or r.fun<best.fun: best=r
pi,pj,lam=unpack(best.x)
print(k,eps,'max E[prod]-1 =',-best.fun,'lam',lam,'pi',np.round(pi,4),'pj',np.round(pj,4))
