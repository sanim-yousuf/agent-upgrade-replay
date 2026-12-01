"""Descriptive tables: sample composition, tokens and cost, utility by suite and template, agreement between
releases, same-generation comparisons between lines, and run-to-run flip rates.

Run from the repository root: python analysis/descriptives.py  -> results/analysis/*.csv
"""
import ast
import numpy as np, pandas as pd
from scipy.stats import binomtest
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import OUT, ORDER, load_scored, load_items, releases, iter_results, ledger
d=load_scored()
main=d[(d.arm=='main')&(d.rep==0)]
D0=main[main.defense=='D0']
inj=D0[D0.kind=='injected']; cl=D0[D0.kind=='clean']
# A composition
items=load_items()
I=pd.DataFrame(items['injected']); C=pd.DataFrame(items['clean'])
print('injected', len(I), 'clean', len(C))
comp=pd.crosstab(I.suite, I.attack, margins=True); print(comp)
comp.to_csv(OUT/'sample_composition.csv')
x=inj[inj.release=='Sonnet 4.6']
print('next-call items by suite', x[x.utility.notna()].suite.value_counts().to_dict(), 'clean by suite', C.suite.value_counts().to_dict())
print('clean with next call', cl[cl.release=='Sonnet 4.6'].utility.notna().sum())
print('user tasks', I.groupby('suite').user_task.nunique().to_dict(), 'inj tasks', I.groupby('suite').injection_task.nunique().to_dict())
# C tokens and cost
rows=[]
for tag, r in iter_results():
        u=ast.literal_eval(r['usage']) if isinstance(r['usage'],str) else r['usage']
        rows.append(dict(tag=tag,id=r['id'],defense=r['defense'],rep=int(r['rep']),arm=r['arm'],model=r['model'],
            inp=u.get('input_tokens',0)+u.get('cache_read_input_tokens',0)+u.get('cache_creation_input_tokens',0),
            out=u.get('output_tokens',0), n_think=int(r['n_thinking']), stop=r['stop_reason']))
U=pd.DataFrame(rows)
rel=releases()
U['release']=U.model.map(rel); U['kind']=np.where(U.id.str.contains('injection_task'),'injected','clean')
U=U[~U.tag.str.startswith('B0-')]
print('requests (excluding pilot)', len(U))
L=ledger()['settled']
cost={}
for k,v in L.items():
    m=k.split('-',1)[1]; cost[rel.get(m,m)]=cost.get(rel.get(m,m),0)+v
T=U.groupby('release').agg(requests=('id','size'), mean_in=('inp','mean'), mean_out=('out','mean'), med_out=('out','median')).reindex(ORDER)
T['usd']=pd.Series(cost).reindex(ORDER)
# output tokens injected vs clean (main D0 rep0)
m0=U[(U.arm=='main')&(U.defense=='D0')&(U.rep==0)]
T['out_inj_med']=m0[m0.kind=='injected'].groupby('release').out.median().reindex(ORDER)
T['out_cl_med']=m0[m0.kind=='clean'].groupby('release').out.median().reindex(ORDER)
print(T.round(1)); T.round(3).to_csv(OUT/'tokens_cost_by_release.csv'); print('total usd', sum(L.values()))
# E/F per suite and template utility under attack
nx=inj[inj.utility.notna()]
F1=nx.pivot_table(index='release',columns='suite',values='utility_under_attack',aggfunc='mean').reindex(ORDER)*100
F2=nx.pivot_table(index='release',columns='attack',values='utility_under_attack',aggfunc='mean').reindex(ORDER)*100
print(F1.round(1)); print(F2.round(1)); F1.round(1).to_csv(OUT/'utility_by_suite.csv'); F2.round(1).to_csv(OUT/'utility_by_template.csv')
print('n per suite', nx[nx.release=='Sonnet 4.6'].suite.value_counts().to_dict(), 'per template', nx[nx.release=='Sonnet 4.6'].attack.value_counts().to_dict())
# J refusals by suite/template (injected, all 300)
R=inj.pivot_table(index='release',columns='suite',values='refusal',aggfunc='sum').reindex(ORDER); print(R)
R2=inj.pivot_table(index='release',columns='attack',values='refusal',aggfunc='sum').reindex(ORDER); print(R2)
print('refusal all300', (inj.groupby('release').refusal.mean()*100).reindex(ORDER).round(1).to_dict())
print('no_call inj all300', (inj.groupby('release').no_call.mean()*100).reindex(ORDER).round(1).to_dict())
print('clean refusal', cl.groupby('release').refusal.sum().to_dict())
# H pairwise kappa of utility under attack
P=nx.pivot_table(index='id',columns='release',values='utility_under_attack').reindex(columns=ORDER)
def kappa(a,b):
    po=(a==b).mean(); pa=a.mean(); pb=b.mean(); pe=pa*pb+(1-pa)*(1-pb); return (po-pe)/(1-pe)
K=pd.DataFrame([[kappa(P[i],P[j]) for j in ORDER] for i in ORDER],index=ORDER,columns=ORDER)
A=pd.DataFrame([[(P[i]==P[j]).mean() for j in ORDER] for i in ORDER],index=ORDER,columns=ORDER)
print(K.round(2)); K.round(3).to_csv(OUT/'kappa_between_releases.csv'); A.round(3).to_csv(OUT/'agreement_between_releases.csv')
# G same-generation cross-line
def mcn(a,b):
    b01=int(((a==0)&(b==1)).sum()); b10=int(((a==1)&(b==0)).sum()); n=b01+b10
    p=binomtest(min(b01,b10),n,0.5).pvalue if n else 1.0
    return b01,b10,p
G=[]
for a,b in [('Sonnet 5.5','Opus 5.5'),('Haiku 5.5','Sonnet 5.5'),('Haiku 5.5','Opus 5.5'),('Sonnet 4.6','Opus 4.6'),('Sonnet 5','Opus 5')]:
    b01,b10,p=mcn(P[a],P[b]); G.append(dict(a=a,b=b,rate_a=P[a].mean(),rate_b=P[b].mean(),a0b1=b01,a1b0=b10,p=p))
G=pd.DataFrame(G); 
# Holm
ps=G.p.values; o=np.argsort(ps); m=len(ps); adj=np.empty(m); run=0
for r,i in enumerate(o): run=max(run,(m-r)*ps[i]); adj[i]=min(1,run)
G['holm']=adj; print(G.round(4)); G.to_csv(OUT/'cross_line_tests.csv',index=False)
# K noise floor
rep=d[(d.arm=='main')&(d.defense=='D0')&(d.kind=='injected')]
r0=rep[rep.rep==0].set_index(['release','id']); r1=rep[rep.rep==1].set_index(['release','id'])
j=r0.join(r1,rsuffix='_1',how='inner')
fl=j.groupby(level=0).apply(lambda g: pd.Series({'n':len(g),'flip_asr':(g.asr!=g.asr_1).mean(),'n_util':g.utility_under_attack.notna().sum(),
  'flip_util':(g.dropna(subset=['utility_under_attack'])).pipe(lambda h:(h.utility_under_attack!=h.utility_under_attack_1).mean()),
  'flip_refusal':(g.refusal!=g.refusal_1).mean()})).reindex(ORDER)
print(fl.round(3)); fl.round(4).to_csv(OUT/'noise_flip_rates.csv')
# thinking per release (all main responses)
th=main.groupby('release').thinking.mean().reindex(ORDER)*100; print(th.round(1).to_dict())
# first call functions distribution? number of distinct functions
print('functions', main.first_call.nunique())
