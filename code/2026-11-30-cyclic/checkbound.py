import random,math,itertools
from fractions import Fraction as F
def Eg(q,b,lam,d):
    k=len(q); c=1-lam*d; M=[[1,0],[0,1]]
    for s in range(k):
        ps=[1-b[s],b[s]]
        A=[[ps[x]*(c+lam*q[s]*(x-y)) for y in (0,1)] for x in (0,1)]
        M=[[M[a][0]*A[0][j]+M[a][1]*A[1][j] for j in (0,1)] for a in (0,1)]
    return M[0][0]+M[1][1]
rng=random.Random(7); worst=-1; viol5=0; viol2=0; n=0
for it in range(20000):
    k=rng.randint(2,8); eps=rng.choice([F(1,20),F(1,10),F(1,4),F(2,5),F(1,2)])
    c1=eps+(1-2*eps)*F(rng.randint(0,20),20); c2=eps+(1-2*eps)*F(rng.randint(0,20),20)
    q=[c1+eps*F(rng.randint(-4,4),4) for _ in range(k)]; b=[c2+eps*F(rng.randint(-4,4),4) for _ in range(k)]
    for d in (2*eps**2, 5*eps**2):
        lam=F(rng.randint(1,20),20)/(1+d); c=1-lam*d
        v=Eg(q,b,lam,d)
        eta=lam*eps/c
        bound=(float(c)*math.exp(float(2*eps*eta+eta**2/2)))**k
        n+=1
        if float(v)>bound+1e-12: worst=max(worst,float(v)-bound)
        if v>1: (viol2:=viol2+1) if d==2*eps**2 else (viol5:=viol5+1)
# min sum X check
for k in range(2,9):
    mn=min(sum(w[s]*(x[s]-x[(s+1)%k]) for s in range(k)) for w in itertools.product((0,1),repeat=k) for x in itertools.product((0,1),repeat=k))
    print('k',k,'min sum(U-V) =',mn,' -floor(k/2)=',-(k//2))
print('evals',n,'Hoeffding-bound violations (excess)',worst,'E[prod]>1 count: delta=2eps^2',viol2,'delta=5eps^2',viol5)
