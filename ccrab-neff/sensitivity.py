import json,glob,sys,collections,platform
import numpy as np
D='/home/lyra/projects/ccrab-neff/data'
TOOLS=['claude-code','codex','devin','pr-agent']
ev={}
for t in TOOLS:
    for f in glob.glob(f'{D}/{t}/results_eval_{t}/*/result.json'):
        d=json.load(open(f)); ev[(t,d['instance_id'])]=d
inst={i for (_,i) in ev}
items=[];repo={}
for f in glob.glob(f'{D}/res/agent_resolution_combined/*/result.json'):
    d=json.load(open(f)); i=d['instance_id']
    if i not in inst: continue
    seen=set()
    for r in d['results']:
        if r.get('resolved') is True and r.get('comment_text') is not None:
            k=(i,r['comment_text'])
            if k in seen: sys.exit('DUP')
            seen.add(k); items.append(k); repo[k]=d['repo']
n=len(items); assert n==234
P=np.zeros((4,n),int)
for a,t in enumerate(TOOLS):
    for j,(i,c) in enumerate(items):
        d=ev.get((t,i))
        if d:
            for r in d['results']:
                if r['comment_text']==c and r.get('test_passed') is True: P[a,j]=1
F=1-P
iid=np.array([i for i,_ in items]); rp=np.array([repo[k] for k in items])
complete=np.array([all((t,i) in ev for t in TOOLS) for i in iid])

def pool(r):
    rc=collections.Counter(r); big={x for x,c in rc.items() if c>=5}
    return big
def stats(f,r,big):
    m=f.shape[1]; phis=[]
    for a in range(4):
        for b in range(a+1,4):
            if f[a].std()==0 or f[b].std()==0: return None
            phis.append(np.corrcoef(f[a],f[b])[0,1])
    pb=float(np.mean(phis)); p=f.mean(1); sa=np.array([x if x in big else 'OTHER' for x in r])
    e=sum((sa==s).sum()*np.prod(f[:,sa==s].mean(1)) for s in set(sa))
    obs=int((f.sum(0)==4).sum()); mn=m*float(np.prod(p))
    return dict(phis=phis,phi_bar=pb,n_eff=4/(1+3*pb),obs=obs,null_marg=mn,null_strat=float(e),
                rm=obs/mn,rs=obs/float(e),nstrata=len(set(sa)))
def ci(v): return [float(x) for x in np.percentile(v,[2.5,97.5])]
def summ(B,drop):
    return dict(dropped=drop,phi_bar=ci([b['phi_bar'] for b in B]),n_eff=ci([b['n_eff'] for b in B]),
                ratio_marginal=ci([b['rm'] for b in B]),ratio_strat=ci([b['rs'] for b in B]))
def boot_item(f,r,big):
    rng=np.random.default_rng(20261201); B=[];drop=0; m=f.shape[1]
    for _ in range(2000):
        idx=rng.integers(0,m,m); s=stats(f[:,idx],r[idx],big)
        if s is None: drop+=1
        else: B.append(s)
    return summ(B,drop)
def boot_cluster(f,r,ids,big):
    rng=np.random.default_rng(20261201); B=[];drop=0
    u=sorted(set(ids)); where={i:np.where(ids==i)[0] for i in u}
    for _ in range(2000):
        ch=rng.integers(0,len(u),len(u)); idx=np.concatenate([where[u[c]] for c in ch])
        s=stats(f[:,idx],r[idx],big)
        if s is None: drop+=1
        else: B.append(s)
    return summ(B,drop)
def s3(f):
    d=f.sum(0); p=f.mean(1)
    return dict(counts={k:int((d==k).sum()) for k in range(5)},var_frac=float(np.var(d/4)),
                var_indep=float((p*(1-p)).sum()/16),excess=float(np.var(d/4)-(p*(1-p)).sum()/16))
out=dict(python=platform.python_version(),numpy=np.__version__,seed=20261201,reps=2000)
for name,mask in [('full',np.ones(n,bool)),('S1',complete)]:
    f=F[:,mask]; r=rp[mask]; ids=iid[mask]; big=pool(r)
    pt=stats(f,r,big)
    out[name]=dict(n_items=int(mask.sum()),n_instances=len(set(ids)),fail_rates=dict(zip(TOOLS,f.mean(1).tolist())),
        point={k:v for k,v in pt.items()},item_ci=boot_item(f,r,big),cluster_ci=boot_cluster(f,r,ids,big),S3=s3(f))
json.dump(out,open('/home/lyra/projects/ccrab-neff/scripts/sensitivity.json','w'),indent=1)
print(json.dumps(out,indent=1))
