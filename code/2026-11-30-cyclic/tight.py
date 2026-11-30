from fractions import Fraction as F
from cyc import stats
eps=F(1,20); d=2*eps**2
for k in (2,4,6):
  best=None
  for a in range(1,20):
    for b in range(1,20):
      c1=F(a,20); c2=F(b,20)
      if not(eps<=c1<=1-eps and eps<=c2<=1-eps): continue
      pi=[c1+eps if s%2==0 else c1-eps for s in range(k)]
      pj=[c2+eps if s%2==0 else c2-eps for s in range(k)]
      lam=1/(1+d)
      Es,Ep,m=stats(pi,pj,lam,d,exact=True)
      if best is None or Ep>best[0]: best=(Ep,c1,c2,Es)
  print(k,float(best[0]-1),best[1:],)
