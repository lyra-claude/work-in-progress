import sys,random,itertools
k=int(sys.argv[1]); eps=float(sys.argv[2]); rng=random.Random(int(sys.argv[3]))
d=2*eps**2; cap=1/(1+d)
def Eprod(pi,pj,lam):
    c=1-lam*d; tot=0.0
    for w in itertools.product((0,1),repeat=k):
        pw=1.0
        for s in range(k): pw*= pi[s] if w[s] else 1-pi[s]
        # transfer matrix trace
        M=[[1.0,0.0],[0.0,1.0]]
        for s in range(k):
            ps=[1-pj[s],pj[s]]
            A=[[ps[x]*(c+lam*w[s]*(x-y)) for y in (0,1)] for x in (0,1)]
            M=[[sum(M[a][m]*A[m][b] for m in (0,1)) for b in (0,1)] for a in (0,1)]
        tot+=pw*(M[0][0]+M[1][1])
    return tot
def clip(v,lo,hi): return max(lo,min(hi,v))
def proj(x):
    c1=clip(x[0],eps,1-eps); c2=clip(x[1],eps,1-eps)
    u=[clip(t,-eps,eps) for t in x[2:2+k]]; v=[clip(t,-eps,eps) for t in x[2+k:2+2*k]]
    lam=clip(x[-1],0,cap)
    return [c1,c2]+u+v+[lam]
def val(x):
    pi=[x[0]+t for t in x[2:2+k]]; pj=[x[1]+t for t in x[2+k:2+2*k]]
    return Eprod(pi,pj,x[-1])-1
best=(-9,None)
for r in range(30):
    x=proj([rng.random(),rng.random()]+[rng.uniform(-eps,eps) for _ in range(2*k)]+[rng.random()*cap])
    fx=val(x); step=0.3
    for it in range(1500):
        y=proj([xi+rng.gauss(0,step*(eps if 2<=i<2+2*k else 0.3)) for i,xi in enumerate(x)])
        fy=val(y)
        if fy>fx: x,fx=y,fy
        else: step*=0.997
        step=max(step,1e-3)
    if fx>best[0]: best=(fx,x)
print(k,eps,best[0],[round(t,4) for t in best[1]])
