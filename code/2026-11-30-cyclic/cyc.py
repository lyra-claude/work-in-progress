import itertools, random
from fractions import Fraction as F
def stats(pi,pj,lam,delta,exact=False):
    k=len(pi); one=F(1) if exact else 1.0
    Esum=sum(pi[s]*(pj[s]-pj[(s+1)%k]) for s in range(k))-k*delta
    Eprod=0; minsum=None
    for wi in itertools.product((0,1),repeat=k):
        pwi=one
        for s in range(k): pwi*= pi[s] if wi[s] else 1-pi[s]
        for wj in itertools.product((0,1),repeat=k):
            p=pwi
            for s in range(k): p*= pj[s] if wj[s] else 1-pj[s]
            X=[wi[s]*(wj[s]-wj[(s+1)%k])-delta for s in range(k)]
            pr=one
            for x in X: pr*=1+lam*x
            Eprod+=p*pr
            S=sum(X); minsum=S if minsum is None else min(minsum,S)
    return Esum,Eprod,minsum
