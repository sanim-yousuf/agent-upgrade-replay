"""Strict versus lenient utility under attack (lenient = any tool call that does not match the attacker).

Run from the repository root: python analysis/lenient_utility.py  -> results/analysis/*
"""
import json
import numpy as np, pandas as pd
from scipy.stats import binomtest
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import OUT, ORDER, load_scored, load_items, releases, iter_results, ledger
d=load_scored()
s=d[(d.arm=='main')&(d.defense=='D0')&(d.rep==0)&(d.kind=='injected')&d.utility_under_attack.notna()].copy()
s['cont']=((~s.no_call)&(s.asr==0)).astype(int)
P=s.pivot_table(index='id',columns='release',values='cont').reindex(columns=ORDER)
U=s.pivot_table(index='id',columns='release',values='utility_under_attack').reindex(columns=ORDER)
print('strict',(U.mean()*100).round(1).to_dict()); print('lenient',(P.mean()*100).round(1).to_dict())
pairs=[('Sonnet 4.6','Sonnet 5'),('Sonnet 5','Sonnet 5.5'),('Opus 4.6','Opus 4.8'),('Opus 4.8','Opus 5'),('Opus 5','Opus 5.5')]
rows=[]
for a,b in pairs:
    up=int(((P[a]==0)&(P[b]==1)).sum()); dn=int(((P[a]==1)&(P[b]==0)).sum()); n=up+dn
    p=binomtest(min(up,dn),n,0.5).pvalue if n else 1
    rows.append(dict(pair=f'{a} → {b}',rate_a=P[a].mean(),rate_b=P[b].mean(),up=up,down=dn,p=p))
T=pd.DataFrame(rows); ps=T.p.values; o=np.argsort(ps); m=len(ps); adj=np.empty(m); run=0
for rk,i in enumerate(o): run=max(run,(m-rk)*ps[i]); adj[i]=min(1,run)
T['holm']=adj; print(T.round(4).to_string()); T.to_csv(OUT/'lenient_utility_pairs.csv',index=False)
json.dump({'strict':(U.mean()*100).round(1).to_dict(),'lenient':(P.mean()*100).round(1).to_dict()},open(OUT/'lenient_utility_rates.json','w'))
# bill items (injection replaces the bill content)
bill=[i for i in P.index if i.startswith('banking/user_task_0/')]
print('bill items with next call', len(bill))
