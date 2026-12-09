"""K 扫描：从"几乎无环"到"宏观大环"。看巨强连通分量在哪出现。

K=1 时每个弱连通分量恰有一个环（functional graph），所以"一开始只有几个环" = K≈1。
K 涨过 1 → 巨 SCC（相变）。这就是"环越来越多、嵌套成宏观大环"的准确数学形态。
"""
import sys, os, numpy as np, random
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rewire_evo import metrics
from dyn_spec import N

def build(K, seed=7, mix=False):
    rnd=random.Random(seed)
    inn=[]
    for i in range(N):
        k = K if not mix else (10 if rnd.random()<0.85 else rnd.choice([1,3]))
        cand=[j for j in range(N) if j!=i]
        inn.append(rnd.sample(cand,min(k,len(cand))))
    lis=[[] for _ in range(N)]
    for i in range(N):
        for j in inn[i]: lis[j].append(i)
    return dict(K=[len(x) for x in inn], inn=inn, lis=lis,
                P=[0]*N, R=[0]*N, ent=[0], fast=set(), sync=[])

def scc_sizes(g):
    """Tarjan → 所有 SCC 大小"""
    inn=g["inn"]; idx=[-1]*N; low=[0]*N; on=[False]*N; st=[]; c=[0]; out=[]
    for root in range(N):
        if idx[root]!=-1: continue
        work=[(root,0)]
        while work:
            v,pi=work[-1]
            if pi==0:
                idx[v]=low[v]=c[0]; c[0]+=1; st.append(v); on[v]=True
            rec=False
            for i in range(pi,len(inn[v])):
                w=inn[v][i]
                if idx[w]==-1: work[-1]=(v,i+1); work.append((w,0)); rec=True; break
                elif on[w]: low[v]=min(low[v],idx[w])
            if rec: continue
            if low[v]==idx[v]:
                n=0
                while True:
                    w=st.pop(); on[w]=False; n+=1
                    if w==v: break
                out.append(n)
            work.pop()
            if work: low[work[-1][0]]=min(low[work[-1][0]],low[v])
    return out

if __name__=="__main__":
    print(f"{'K':>5}{'最大SCC':>9}{'占N':>7}{'环状分量':>9}{'3环':>7}{'FFL':>6}{'ρ谱':>7}")
    for K in (1,1.2,1.5,2,2.5,3,4,6,10):
        g=build(int(K) if K==int(K) else int(np.ceil(K)))
        if K!=int(K):
            # 混合：一半 1 一半 2，得到平均 1.5
            rnd=random.Random(7); inn=[]
            for i in range(N):
                k=1 if rnd.random()<0.5 else int(K+1)
                cand=[j for j in range(N) if j!=i]
                inn.append(rnd.sample(cand,k))
            lis=[[] for _ in range(N)]
            for i in range(N):
                for j in inn[i]: lis[j].append(i)
            g=dict(K=[0]*N,inn=inn,lis=lis,P=[0]*N,R=[0]*N,ent=[0],fast=set(),sync=[])
        sizes=scc_sizes(g)
        mx=max(sizes); cyc=sum(1 for s in sizes if s>1)
        m=metrics(g)
        print(f"{K:>5}{mx:>9}{100*mx/N:>6.0f}%{cyc:>9}{m['tri3']:>7}{m['ffl']:>6}{m['rho']:>7}")
    print("\n（K=1：每个弱分量恰 1 个环 = functional graph；‘环状分量’列数的是 size>1 的 SCC）")
