#!/usr/bin/env python3
"""Check the spatial results on the subset of buildings away from the edge of the image."""
import sys,numpy as np,pandas as pd; sys.path.insert(0,"src")
from damagemap_review import deploy as dp, spatial as sp
out=[]
for k in ("eaton","palisades"):
    d=dp.load(k); a,nbA,_=dp.neighbour_score(d,d["old"]); b,nbB,_=dp.neighbour_score(d,np.ones(len(d["pred"]),bool))
    E=d["common"]; heavy=((~d["old"])[nbB]).sum(1)>=3
    y=(d["pred"][E]!=d["truth"][E]).astype(int); pred=d["pred"][E]; flip=d["flip"][E]
    for name,s in (("flip",flip),("flip+nb inspected pool",sp.fuse(flip,a[E],pred,True)),("flip+nb full inventory",sp.fuse(flip,b[E],pred,True)),("nb inspected pool",a[E]),("nb full inventory",b[E])):
        w=sp.Ranking(s,pred,True).select(.10,np.ones(len(y))); h=heavy[E]
        out.append(dict(fire=k,method=name,buildings=int(h.sum()),errors=int(y[h].sum()),found_at_10=(w[h]*y[h]).sum()/y[h].sum()))
t=pd.DataFrame(out); t.to_csv("results/deploy/edge_subset.csv",index=False); print(t.round(3).to_string(index=False))
