"""端到端：前馈 → 重放(随机搬迁边) → 观测。目的是证明动力学本身不塌不爆。

M=4 相 × 80 节点，块内 Kin=2，块间 q=0.0015，p 冻结（宽分布 = 尺子），
总边数守恒，但入度自由（一条边随机搬家：从 v 的入边里剪一条，接到随机 w 上）。
"""
import random, sys, os, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dyn_spec import PR
from mscan import scc_sizes

N=320; M=4; ALPHA=0.08
def build(seed=7):
    rnd=random.Random(seed); blk=[i//80 for i in range(N)]
    inn=[]
    for i in range(N):
        same=[j for j in range(N) if blk[j]==blk[i] and j!=i]
        src=rnd.sample(same,2)
        for j in range(N):
            if blk[j]!=blk[i] and rnd.random()<0.0015: src.append(j)
        inn.append(src)
    lis=[[] for _ in range(N)]
    for i in range(N):
        for j in inn[i]: lis[j].append(i)
    return dict(inn=inn, lis=lis, blk=blk, P=[rnd.choice(PR) for _ in range(N)])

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

def metrics(g, last):
    inn=g["inn"]; blk=g["blk"]
    indeg=np.array([len(x) for x in inn])
    s=np.sort(indeg); n=len(s); gini=(2*np.sum((np.arange(1,n+1))*s)/(n*s.sum()))-1-(1/n)
    return dict(indeg=indeg, gini=round(float(gini),3), maxin=int(indeg.max()),
                scc=max(scc_sizes(g)), cross=float(np.mean([sum(1 for j in inn[i] if blk[j]!=blk[i]) for i in range(N)])))

if __name__=="__main__":
    g=build()
    # 前馈：每块 2 个入口，2000 轮
    rnd=random.Random(3)
    ents=[rnd.sample([i for i in range(N) if g["blk"][i]==b],2) for b in range(M)]
    cnt=[0]*N; ref=[0]*N; hot=set()
    for r in range(2000):
        cur=[]
        for b in range(M):
            for v in ents[b]:
                if r<ref[v]: continue
                cnt[v]+=1
                if cnt[v]>=g["P"][v]:
                    cnt[v]=0; ref[v]=r+max(0,round(12/g["P"][v])); cur.append(v); hot.add(v)
        t=0
        while cur and t<300:
            t+=1; nxt=[]
            for u in cur:
                for v in g["lis"][u]:
                    if r<ref[v]: continue
                    cnt[v]+=1
                    if cnt[v]>=g["P"][v]:
                        cnt[v]=0; ref[v]=r+max(0,round(12/g["P"][v])); nxt.append(v); hot.add(v)
            cur=nxt
    seeds=sorted(hot)
    print("前馈 2000 轮结束：热集 %d/%d，平均放电 %.1f/轮" % (len(seeds), N, 0))
    m0=metrics(g,0)
    print("初始：整图SCC %d｜入度 Gini %.3f 最大 %d｜跨块边/节点 %.2f" % (m0["scc"],m0["gini"],m0["maxin"],m0["cross"]))
    print(f"\n{'趟':>5}{'放电/趟':>8}{'趟长中位':>9}{'max':>5}{'不熄':>5}{'SCC':>5}{'Gini':>7}{'最大入度':>8}{'跨块':>6}")
    last=np.full(N,-999); rw=random.Random(11); lens=[]; stuck=0
    for k in range(1,1001):
        f,T=av(g,seeds); lens.append(len(f)); stuck+= (T>=300)
        last[list(f)]=k
        # 随机搬家：一条边从随机 v 剪掉，接到随机 w
        for _ in range(3):
            v=rw.randrange(N)
            if not g["inn"][v]: continue
            u=rw.choice(g["inn"][v]); g["inn"][v].remove(u); g["lis"][u].remove(v)
            w=-1
            for _ in range(20):
                cand=rw.randrange(N)
                if cand!=u and cand not in g["inn"][w if w>=0 else v]: w=cand; break
            if w<0: w=rw.randrange(N)
            if u==w or u in g["inn"][w]: u=rw.randrange(N)
            g["inn"][w].append(u); g["lis"][u].append(w)
        if k%200==0:
            m=metrics(g,k)
            print(f"{k:>5}{np.mean(lens[-200:]):>8.1f}{int(np.median(lens[-200:])):>9}{max(lens[-200:]):>5}"
                  f"{stuck:>5}{m['scc']:>5}{m['gini']:>7}{m['maxin']:>8}{m['cross']:>6.2f}")
        if k%20==0: seeds=sorted(f) or seeds
    print("\n总不熄 %d/1000｜放电/趟 首200 %.1f → 末200 %.1f" % (stuck, np.mean(lens[:200]), np.mean(lens[-200:])))
