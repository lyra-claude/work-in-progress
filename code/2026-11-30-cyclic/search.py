import random,sys
from cyc import stats
random.seed(int(sys.argv[2]) if len(sys.argv)>2 else 0)
k=int(sys.argv[1]); eps=0.05; d=2*eps**2
best=(-9,None)
for it in range(4000):
    c1=random.uniform(eps,1-eps); c2=random.uniform(eps,1-eps)
    pi=[c1+random.choice([-eps,eps,random.uniform(-eps,eps)]) for _ in range(k)]
    pj=[c2+random.choice([-eps,eps,random.uniform(-eps,eps)]) for _ in range(k)]
    lam=random.choice([1/(1+d), random.uniform(0,1/(1+d))])
    Es,Ep,_=stats(pi,pj,lam,d)
    if Ep-1>best[0]: best=(Ep-1,pi,pj,lam,Es)
print(k,best)
