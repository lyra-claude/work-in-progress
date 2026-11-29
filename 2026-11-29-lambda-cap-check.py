import itertools, random, math
outs=list(itertools.product([0,1],repeat=4))  # Wia,Wib,Wja,Wjb
D=sorted({(a-b)*(c-d) for a,b,c,d in outs}); print("support of dWi*dWj:",D)
viol=0;worst_gap=0
for delta in [1e-4+(0.1-1e-4)*k/199 for k in range(200)]:
    cap=1/(1+2*delta)
    for lam in [k/1000 for k in range(1201)]:
        m=min(1+lam*(x-2*delta) for x in D)
        ok = m>=-1e-12
        if ok != (lam<=cap+1e-12): viol+=1
    # boundary: factor exactly 0 at cap, negative just above
    assert abs(1+cap*(-1-2*delta))<1e-12 and 1+(cap*1.001)*(-1-2*delta)<0
    clio=1/(2*(1+delta)); assert clio<cap
print("grid boundary mismatches:",viol)
# null mean check: independent Bernoullis, p's within 2*eps per judge across pair
random.seed(0); mx=-1
for _ in range(200000):
    eps=random.uniform(0,0.3); d=2*eps**2
    pia=random.uniform(eps,1-eps); pja=random.uniform(eps,1-eps)
    pib=pia+random.uniform(-2*eps,2*eps); pjb=pja+random.uniform(-2*eps,2*eps)
    if not(0<=pib<=1 and 0<=pjb<=1): continue
    ES=(pia-pib)*(pja-pjb)-2*d   # E[dWi dWj] under full indep
    mx=max(mx,ES)
print("max E[S_p] under null over 200k random configs:",mx)
# exact enumeration of E[S] at worst case
eps=0.1;pia,pib,pja,pjb=0.6,0.4,0.6,0.4
E=sum(math.prod([p if w else 1-p for w,p in zip(o,(pia,pib,pja,pjb))])*((o[0]-o[1])*(o[2]-o[3])) for o in outs)
print("worst-case enum E[dWi dWj]=",E," 2delta=",4*eps**2)
