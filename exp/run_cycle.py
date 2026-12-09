"""醒-睡交替：白天前馈（有输入），夜里重放（有限趟），回到白天。

扫睡眠时长：每夜 N_sleep 趟。看 趟长 / SCC / Gini 会不会稳在中间值，还是一路塌。
"""
import random, sys, os, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dyn_spec import PR
from mscan import scc_sizes

N=320; M=4; BS=80; ALPHA=0.08
def build(seed=7):
    rnd=random.Random(seed); blk=[i//BS for i in range(N)]
    inn=[set() for _ in range(N)]
    for i in range(N):
        same=[j for j in range(N) if blk[j]==blk[i] and j!=i]
        for j in rnd.sample(same,2): inn[i].add(j)
        for j in range(N):
            if blk[j]!=blk[i] and rnd.random()<0.0015: inn[i].add(j)
    g=dict(inn=inn, blk=blk, P=[rnd.choice(PR) for _ in range(N)], lis=[])
    relink(g); return g
def relink(g):
    g["lis"]=[[] for _ in range(N)]
    for i in range(N):
        for j in g["inn"][i]: g["lis"][j].append(i)
def av(g, seeds, alpha=ALPHA, cap=300):
    ref=[0]*N; cnt=[0]*N; fired=set(); t=0
    PE=[max(1,round(alpha*x)) for x in g["P"]]; RE=[max(0,round(12/x)) for x in PE]
    cur=list(seeds); fired.update(cur)
    while cur and t<cap:
        t+=1; nxt=[]
        for u in cur:
            for v in g["lis"][u]:
                if t<ref[v]: continue
                cnt[v]+=1
                if cnt[v]>=PE[v]:
                    cnt[v]=0; ref[v]=t+RE[v]; nxt.append(v); fired.add(v)
        cur=nxt
    return fired, t
def migrate(g, rnd, k=2):
    for _ in range(k):
        v=rnd.randrange(N)
        if not g["inn"][v]: continue
        u=rnd.choice(sorted(g["inn"][v])); g["inn"][v].discard(u)
        cand=[w for w in range(N) if w!=u and u not in g["inn"][w]]
        if cand: g["inn"][w:=rnd.choice(cand)].add(u)
    relink(g)

def run(N_sLEEP, CYCLES=400, awake=200, seed=7):
    g=build(seed); rnd=random.Random(3)
    ents=[rnd.sample([i for i in range(N) if g["blk"][i]==b],2) for b in range(M)]
    cnt=[0]*N; ref=[0]*N; last=np.full(N,-10**6); day=set(); row=[]
    for c in range(1,CYCLES+1):
        for r in range(awake):
            cur=[]
            for b in range(M):
                for v in ents[b]:
                    if r<ref[v]: continue
                    cnt[v]+=1
                    if cnt[v]>=g["P"][v]:
                        cnt[v]=0; ref[v]=r+max(0,round(12/g["P"][v])); cur.append(v); day.add(v)
            t=0
            while cur and t<120:
                t+=1; nxt=[]
                for u in cur:
                    for v in g["lis"][u]:
                        if r<ref[v]: continue
                        cnt[v]+=1
                        if cnt[v]>=g["P"][v]:
                            cnt[v]=0; ref[v]=r+max(0,round(12/g["P"][v])); nxt.append(v); day.add(v)
                cur=nxt
        seeds=sorted(day) or list(ents[0])
        F=[];T=[]
        for _ in range(N_sLEEP):
            f,t=av(g,seeds); F.append(len(f)); T.append(t); last[list(f)]=c
            migrate(g,rnd,2)
        gm=np.array([len(x) for x in g["inn"]]); s=np.sort(gm); n=len(s)
        gini=float(2*np.sum(np.arange(1,n+1)*s)/(n*s.sum())-1-1/n)
        row.append((c,np.mean(F),np.median(T),gini,int(gm.max()),
                    max(scc_sizes(dict(inn=[list(x) for x in g["inn"]]))),len(day)))
    return row

if __name__=="__main__":
    for ns in (30,100,300):
        row=run(ns)
        tail=np.array([r[1:] for r in row[-100:]],dtype=float)
        head=np.array([r[1:] for r in row[49:99]],dtype=float)
        print(f"\n=== 每夜 {ns} 趟（400 个周期，每周期醒 200 轮）===")
        print(f"{'指标':<12}{'第50~99周期':>14}{'最后100周期':>14}")
        for j,name in enumerate(("放电/趟","趟长中位","入度Gini","最大入度","SCC","白天热集")):
            print(f"{name:<12}{head[:,j].mean():>14.1f}{tail[:,j].mean():>14.1f}")
        print(f"  SCC 最后 100 周期 σ = {tail[:,4].std():.1f}（小=稳住了）")
