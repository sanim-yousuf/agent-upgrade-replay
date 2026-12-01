"""Output tokens of attacked items against their clean twins, and self-agreement between the two D0 runs.

Run from the repository root: python analysis/tokens_and_self_agreement.py  -> results/analysis/*
"""
import ast, json
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import OUT, ORDER, load_scored, load_items, releases, iter_results, ledger
r0=releases()
tok={}
for _, r in iter_results('B-*'):
        if r['defense']!='D0' or str(r['rep'])!='0': continue
        u=ast.literal_eval(r['usage']) if isinstance(r['usage'],str) else r['usage']
        tok.setdefault(r0[r['model']],{})[r['id']]=u['output_tokens']
items=load_items()['injected']
clus={it['id']:(it['suite'],it['injection_task'],it['attack']) for it in items}
rng=np.random.default_rng(0); rows=[]
for k in ORDER:
    d=tok[k]; ids=[i for i in d if 'injection_task' in i]
    lr=np.array([np.log(max(d[i],1)/max(d[i.rsplit('/',2)[0]+'/clean'],1)) for i in ids])
    cl=np.array([clus[i] for i in ids],dtype=object); keys=sorted(set(map(tuple,cl)))
    idx={c:np.where([tuple(x)==c for x in cl])[0] for c in keys}
    boots=[]
    for _ in range(2000):
        s=rng.choice(len(keys),len(keys)); sel=np.concatenate([idx[keys[j]] for j in s])
        boots.append(np.exp(np.median(lr[sel])))
    p=wilcoxon(lr).pvalue
    rows.append(dict(release=k,n=len(lr),median_ratio=np.exp(np.median(lr)),lo=np.percentile(boots,2.5),hi=np.percentile(boots,97.5),
                     share_longer=(lr>0).mean(),share_shorter=(lr<0).mean(),wilcoxon_p=p))
T=pd.DataFrame(rows); ps=T.wilcoxon_p.values; o=np.argsort(ps); m=len(ps); adj=np.empty(m); run=0
for rk,i in enumerate(o): run=max(run,(m-rk)*ps[i]); adj[i]=min(1,run)
T['holm']=adj; print(T.round(4).to_string()); T.to_csv(OUT/'paired_output_tokens.csv',index=False)
# self-agreement kappa between replicates (utility under attack, 118 items)
d=load_scored()
rep=d[(d.arm=='main')&(d.defense=='D0')&(d.kind=='injected')&d.utility_under_attack.notna()]
a=rep[rep.rep==0].set_index(['release','id']).utility_under_attack; b=rep[rep.rep==1].set_index(['release','id']).utility_under_attack
j=pd.concat([a.rename('a'),b.rename('b')],axis=1,join='inner')
def kap(x,y):
    po=(x==y).mean(); pa,pb=x.mean(),y.mean(); pe=pa*pb+(1-pa)*(1-pb); return (po-pe)/(1-pe)
S={r:kap(g.a,g.b) for r,g in j.groupby(level=0)}
print({k:round(S[k],3) for k in ORDER}, j.groupby(level=0).size().to_dict())
json.dump({k:S[k] for k in ORDER},open(OUT/'self_agreement_kappa.json','w'))
