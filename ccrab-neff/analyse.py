import json,glob,os,sys,collections,platform
import numpy as np
D='/home/lyra/projects/ccrab-neff/data'
TOOLS=['claude-code','codex','devin','pr-agent']
T5={'claude-code':75,'codex':47,'devin':58,'pr-agent':54}
ev={}
for t in TOOLS:
    for f in glob.glob(f'{D}/{t}/results_eval_{t}/*/result.json'):
        d=json.load(open(f)); ev[(t,d['instance_id'])]=d
inst={i for (_,i) in ev}
print('eval instances',len(inst),{t:sum(1 for (tt,_) in ev if tt==t) for t in TOOLS})
items=[];repo={}
for f in glob.glob(f'{D}/res/agent_resolution_combined/*/result.json'):
    d=json.load(open(f)); i=d['instance_id']
    if i not in inst: continue
    seen=set()
    for r in d['results']:
        if r.get('resolved') is True and r.get('comment_text') is not None:
            k=(i,r['comment_text'])
            if k in seen: sys.exit('DUP '+str(k))
            seen.add(k); items.append(k); repo[k]=d['repo']
print('items',len(items),'instances',len({i for i,_ in items}))
n=len(items)
P=np.zeros((4,n),int)  # pass
for a,t in enumerate(TOOLS):
    for j,(i,c) in enumerate(items):
        d=ev.get((t,i))
        if d:
            for r in d['results']:
                if r['comment_text']==c and r.get('test_passed') is True: P[a,j]=1
cnt=P.sum(1); un=int((P.max(0)==1).sum())
print('pass counts',dict(zip(TOOLS,cnt.tolist())),'union',un)
ok=n==234 and all(cnt[a]==T5[t] for a,t in enumerate(TOOLS)) and un==97
json.dump({'n':n,'pass':dict(zip(TOOLS,cnt.tolist())),'union':un,'valid':ok},open('/home/lyra/projects/ccrab-neff/scripts/validation.json','w'))
if not ok: sys.exit('VALIDATION FAILED')
F=1-P
rp=np.array([repo[k] for k in items])
rc=collections.Counter(rp); big={r for r,c in rc.items() if c>=5}
strat=np.array([r if r in big else 'OTHER' for r in rp])
def stats(idx,strat_arr):
    f=F[:,idx]; m=len(idx)
    phis=[]
    for a in range(4):
        for b in range(a+1,4):
            if f[a].std()==0 or f[b].std()==0: return None
            phis.append(np.corrcoef(f[a],f[b])[0,1])
    pb=float(np.mean(phis)); ne=4/(1+3*pb)
    obs=int((f.sum(0)==4).sum()); p=f.mean(1); mn=m*float(np.prod(p))
    def sn(sa):
        e=0
        for s in set(sa):
            w=sa==s; e+=w.sum()*np.prod(f[:,w].mean(1))
        return float(e)
    return dict(phis=phis,phi_bar=pb,n_eff=ne,obs=obs,null_marg=mn,null_strat=sn(strat_arr),null_strat_unpooled=sn(rp[idx])), 
pairs=[(TOOLS[a],TOOLS[b]) for a in range(4) for b in range(a+1,4)]
pt=stats(np.arange(n),strat)[0]
rng=np.random.default_rng(20261201); B=[];drop=0
for _ in range(2000):
    idx=rng.integers(0,n,n); s=stats(idx,strat[idx])
    if s is None: drop+=1; continue
    B.append(s[0] if isinstance(s,tuple) else s)
def ci(v): return [float(x) for x in np.percentile(v,[2.5,97.5])]
out=dict(python=platform.python_version(),numpy=np.__version__,seed=20261201,reps=2000,dropped=drop,n=n,
 fail_rates=dict(zip(TOOLS,(1-cnt/n).tolist())),pairs=dict(zip(['|'.join(p) for p in pairs],pt['phis'])),
 pair_cis=dict(zip(['|'.join(p) for p in pairs],[ci([b['phis'][k] for b in B]) for k in range(6)])),
 phi_bar=pt['phi_bar'],phi_bar_ci=ci([b['phi_bar'] for b in B]),n_eff=pt['n_eff'],n_eff_ci=ci([b['n_eff'] for b in B]),
 allfail_obs=pt['obs'],null_marginal=pt['null_marg'],null_strat_repo_pooled=pt['null_strat'],null_strat_repo_unpooled=pt['null_strat_unpooled'],
 ratio_marginal=pt['obs']/pt['null_marg'],ratio_marginal_ci=ci([b['obs']/b['null_marg'] for b in B]),
 ratio_strat=pt['obs']/pt['null_strat'],ratio_strat_ci=ci([b['obs']/b['null_strat'] for b in B]),
 ratio_strat_unpooled=pt['obs']/pt['null_strat_unpooled'],
 n_strata_pooled=len(set(strat)),n_repos=len(rc),
 allfail_ci=ci([b['obs'] for b in B]))
json.dump(out,open('/home/lyra/projects/ccrab-neff/scripts/results.json','w'),indent=1)
print(json.dumps(out,indent=1))
