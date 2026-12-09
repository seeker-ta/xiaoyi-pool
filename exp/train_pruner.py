"""剪枝器最小训练环：学"怎么压 rate"。全程掩码态，零 LLM 调用。

策略 = 线性打分器（5 个局部特征 → 一个分）。
  剪：从分数最低的节点里剪一条入边
  长：接到分数最高的节点
奖励 = -趟长（= 一次重放的寻址收敛时间），硬约束：覆盖 ≥20%、SCC ≥0.35N，违反判负。
对照组 = 随机搬家（就是现在的初始策略）。

搜索用小规模（N=160）跑随机搜索，挑出最优权重，再到 N=320 上验证。
"""
import random, sys, os, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dyn_spec import PR

def build(N, M=4, seed=7):
    rnd=random.Random(seed); BS=N//M; blk=[i//BS for i in range(N)]
    inn=[set() for _ in range(N)]
    for i in range(N):
        same=[j for j in range(N) if blk[j]==blk[i] and j!=i]
        for j in rnd.sample(same,min(2,len(same))): inn[i].add(j)
        for j in range(N):
            if blk[j]!=blk[i] and rnd.random()<0.0015: inn[i].add(j)
    g=dict(inn=inn, blk=blk, P=[rnd.choice(PR) for _ in range(N)], N=N, M=M, lis=[])
    relink(g); return g
def scc_max(g):
    N=g["N"]; inn=[list(x) for x in g["inn"]]
    idx=[-1]*N; low=[0]*N; on=[False]*N; st=[]; c=[0]; best=[1]
    for root in range(N):
        if idx[root]!=-1: continue
        work=[(root,0)]
        while work:
            v,pi=work[-1]
            if pi==0: idx[v]=low[v]=c[0]; c[0]+=1; st.append(v); on[v]=True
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
                best[0]=max(best[0],n)
            work.pop()
            if work: low[work[-1][0]]=min(low[work[-1][0]],low[v])
    return best[0]

def relink(g):
    g["lis"]=[[] for _ in range(g["N"])]
    for i in range(g["N"]):
        for j in g["inn"][i]: g["lis"][j].append(i)

def av(g, seeds, alpha=0.08, cap=300):
    N=g["N"]; ref=[0]*N; cnt=[0]*N; fired=set(); t=0
    PE=[max(1,round(alpha*x)) for x in g["P"]]; RE=[max(0,round(12/x)) for x in PE]
    cur=list(seeds); fired.update(cur)
    near=[0]*N
    while cur and t<cap:
        t+=1; nxt=[]
        for u in cur:
            for v in g["lis"][u]:
                if t<ref[v]: continue
                cnt[v]+=1
                if cnt[v]>=PE[v]:
                    cnt[v]=0; ref[v]=t+RE[v]; nxt.append(v); fired.add(v)
                elif cnt[v]==PE[v]-1:
                    near[v]+=1
        cur=nxt
    return fired, t, near

def feats(g, near, last, T):
    N=g["N"]; inn=g["inn"]
    indeg=np.array([len(x) for x in inn],float); mx=max(1,indeg.max())
    age=np.array([T-max(0,last[i]) for i in range(N)],float); agemax=max(1,age.max())
    near_n=np.array(near,float); nx=max(1,near_n.max())
    pn=np.array(g["P"],float)/47.0
    return np.stack([near_n/nx, age/agemax, indeg/mx, pn],axis=1)   # 4 维：差一点/年龄/入度/p类

def step(g, w, near, last, T, rnd, k=2):
    N=g["N"]; F=feats(g,near,last,T); s=F@w
    for _ in range(k):
        vcut=int(np.argmin(s))
        if not g["inn"][vcut]: vcut=rnd.randrange(N)
        if not g["inn"][vcut]: continue
        u=rnd.choice(sorted(g["inn"][vcut])); g["inn"][vcut].discard(u)
        cand=[ w2 for w2 in range(N) if w2!=u and u not in g["inn"][w2]]
        if not cand: continue
        sc=s[cand]; top=np.argsort(sc)[-8:]
        g["inn"][cand[rnd.choice(top)]].add(u)
    relink(g)

def rollout(N, w, cycles=40, awake=120, sleep=20, seed=7, lr_seed=3):
    g=build(N,seed=seed); rnd=random.Random(lr_seed)
    M=g["M"]; BS=N//M
    ents=[rnd.sample([i for i in range(N) if g["blk"][i]==b],2) for b in range(M)]
    cnt=[0]*N; ref=[0]*N; last=np.full(N,0); day=set(); T=0; TL=[]; COV=[]
    for c in range(cycles):
        for r in range(awake):
            T+=1; cur=[]
            for b in range(M):
                for v in ents[b]:
                    cnt[v]+=1
                    if cnt[v]>=g["P"][v]:
                        cnt[v]=0; ref[v]=T+max(0,round(12/g["P"][v])); cur.append(v); day.add(v)
            t=0
            while cur and t<120:
                t+=1; nxt=[]
                for u in cur:
                    for v in g["lis"][u]:
                        if T<ref[v]: continue
                        cnt[v]+=1
                        if cnt[v]>=g["P"][v]:
                            cnt[v]=0; ref[v]=T+max(0,round(12/g["P"][v])); nxt.append(v); day.add(v)
                cur=nxt
        seeds=sorted(day) or list(ents[0])
        FS=[]
        for _ in range(sleep):
            f,t,near=av(g,seeds); T+=t; FS.append(len(f)); TL.append(t)
            last[list(f)]=T
            step(g,w,near,last,T,rnd,2)
        COV.append(np.mean(FS)/N)
    scc=scc_max(g)
    return float(np.median(TL[-40:])), float(np.mean(COV[-10:])), scc

if __name__=="__main__":
    N=160
    best=(None,-1e9)
    print("随机搜索（N=160，40 周期/候选，24 候选/轮）")
    for rnd_i in range(2):
        for k in range(24):
            w=np.random.default_rng(1000*rnd_i+k).normal(size=4)
            w[1]*=-1                                     # 年龄方向：负权重（越新越优先）
            tl,cov,scc=rollout(N,w)
            ok = cov>=0.20 and scc>=0.35*N
            score = -tl if ok else -1e4
            if score>best[1]: best=((w.copy(),tl,cov,scc),score)
        b=best[0]
        print(f"  轮{rnd_i+1} 最优 趟长 {b[1]:.1f} 覆盖 {b[2]:.2f} SCC {b[3]}  w={np.round(b[0],2)}")
    w,tl,cov,scc=best[0]
    z=np.zeros(4); tl0,cov0,scc0=rollout(N,z)
    print(f"\n对照组(随机搬家) 趟长 {tl0:.1f} 覆盖 {cov0:.2f} SCC {scc0}")
    print(f"训练后         趟长 {tl:.1f} 覆盖 {cov:.2f} SCC {scc}")
    N2=320
    tl2,cov2,scc2=rollout(N2,w,cycles=60,sleep=20)
    tl3,cov3,scc3=rollout(N2,np.zeros(4),cycles=60,sleep=20)
    print(f"\nN=320 验证：训练后 趟长 {tl2:.1f} 覆盖 {cov2:.2f} SCC {scc2}/{N2}｜随机 趟长 {tl3:.1f} 覆盖 {cov3:.2f} SCC {scc3}")
