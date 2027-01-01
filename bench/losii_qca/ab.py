"""Patched against stock timing from ab.sbatch: ab.py RESULTS_DIR/<job>"""
import json,sys,numpy as np
D=sys.argv[1]; V="stock patched patched stock stock patched patched stock".split()
def rows(n): return [d for d in map(json.loads,open(f"{D}/{n}.jsonl")) if "energy" in d]
B=[rows(f"b{i+1}_{v}") for i,v in enumerate(V)]; W=np.array([[d["wall"] for d in b] for b in B]); E=np.array([[d["energy"] for d in b] for b in B])
print(W.shape,all(d["ok"] for b in B for d in b))
for i,v in enumerate(V): print(i+1,v,"first %.2f mean(2..25) %.3f"%(W[i,0],W[i,1:].mean()),"gpu %d->%d files %d"%(B[i][1]["gpu_mib"],B[i][-1]["gpu_mib"],B[i][-1]["files"]))
s=[i for i,v in enumerate(V) if v=="stock"]; p=[i for i,v in enumerate(V) if v=="patched"]; w=W[:,1:]
print("ratio patched/stock",w[p].mean()/w[s].mean())
# paired dimers bootstrap (dimer means over blocks)
q=np.random.default_rng(1); a,b=w[s].mean(0),w[p].mean(0); z=[(lambda i:b[i].sum()/a[i].sum())(q.integers(0,24,24)) for _ in range(5000)]; print("dimer bootstrap",np.percentile(z,[2.5,97.5]))
# block level: t interval on log block means, 4 v 4 (df 6); and ABBA quads
L=np.log(w.mean(1)); d=L[p].mean()-L[s].mean(); se=np.sqrt(L[p].var(ddof=1)/4+L[s].var(ddof=1)/4); print("block t",np.exp(d),np.exp(d-2.447*se),np.exp(d+2.447*se))
print("first-dimer mean stock/patched",W[s,0].mean(),W[p,0].mean()); print("max dE",np.ptp(E,axis=0).max(),"stock-stock",np.ptp(E[s],axis=0).max())
