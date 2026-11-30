import sys,itertools
from fractions import Fraction as F
def Eg(q,b,lam,d):
    # E over x~Bern(b) of prod_s (c + lam q_s (x_s - x_{s+1})), W_i integrated exactly
    k=len(q); c=1-lam*d
    M=[[1,0],[0,1]]
    for s in range(k):
        ps=[1-b[s],b[s]]
        A=[[ps[x]*(c+lam*q[s]*(x-y)) for y in (0,1)] for x in (0,1)]
        M=[[M[a][0]*A[0][j]+M[a][1]*A[1][j] for j in (0,1)] for a in (0,1)]
    return M[0][0]+M[1][1]
def Esum(q,b,d):
    k=len(q); return sum(q[s]*(b[s]-b[(s+1)%k]) for s in range(k))-k*d
k=int(sys.argv[1]); eps=F(sys.argv[2]); d=2*eps**2; cap=1/(1+d)
N=int(sys.argv[3]) if len(sys.argv)>3 else 10
cs=[eps+(1-2*eps)*F(i,N) for i in range(N+1)]
lams=[cap*F(i,N) for i in range(1,N+1)]
worstP=(F(-10),); worstS=(F(-10),)
for sq in itertools.product((-1,1),repeat=k):
  for sb in itertools.product((-1,1),repeat=k):
    for c1 in cs:
      q=[c1+eps*t for t in sq]
      for c2 in cs:
        b=[c2+eps*t for t in sb]
        S=Esum(q,b,d)
        if S>worstS[0]: worstS=(S,sq,sb,c1,c2)
        for lam in lams:
          v=Eg(q,b,lam,d)-1
          if v>worstP[0]: worstP=(v,sq,sb,c1,c2,lam)
print('k',k,'eps',eps,'max E[sumX]=',worstS[0],'(per-item',worstS[0]/k,') ; max E[prod]-1 =',worstP[0],float(worstP[0]),'at',worstP[1:])
