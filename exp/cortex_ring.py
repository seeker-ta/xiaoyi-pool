"""皮层自成环逻辑：剪一条入边，长一条回边（x→v，x 是 v 的下游）→ 闭合一个环。

不随机、不学习、总边数守恒。对照：随机搬家 / 三角闭合。
"""
import random, sys, os, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from run_cycle import build, relink, av
from dyn_spec import PR

N=320; M=4; ALPHA=0.12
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

def tri3(g):
    N=g["N"]; A=np.zeros((N,N),dtype=np.int32)
    for i in range(N):
        for j in g["inn"][i]: A[j,i]=1
    return int(np.trace(A@A@A))//3

def descendants(g, v, cap=5000):
    seen=set(); st=[v]
    while st and len(seen)<cap:
        u=st.pop()
        for w in g["lis"][u]:
            if w not in seen: seen.add(w); st.append(w)
    seen.discard(v); return sorted(seen)

def ring_move(g, rnd, k=2):
    """剪 v 的一条入边，长一条从 v 的下游 x 到 v 的回边 → 闭合一个环。"""
    N=g["N"]
    for _ in range(k):
        v=rnd.randrange(N)
        if not g["inn"][v]: continue
        u=rnd.choice(sorted(g["inn"][v])); g["inn"][v].discard(u)
        des=descendants(g,v)
        tgt=None
        if des:
            tgt=rnd.choice(des)                       # 回边：v →…→ x → v
        else:
            nb=[j for j in sorted(g["inn"][v]) for j in g["lis"][j] if j!=u]
            tgt=rnd.choice(nb) if nb else None        # 三角闭合兜底
        if tgt is None:
            tgt=rnd.randrange(N)
        if tgt==v or tgt in g["inn"][v]:
            g["inn"][v].add(u); continue
        g["inn"][v].add(tgt)
    relink(g)

def rand_move(g, rnd, k=2):
    N=g["N"]
    for _ in range(k):
        v=rnd.randrange(N)
        if not g["inn"][v]: continue
        u=rnd.choice(sorted(g["inn"][v])); g["inn"][v].discard(u)
        cand=[w for w in range(N) if w!=u and u not in g["inn"][w]]
        if cand: g["inn"][rnd.choice(cand)].add(u)
    relink(g)

def run(movefn, cycles=300, awake=120, sleep=30, seed=7):
    g=build(seed=seed); g["N"]=N; g["M"]=M; rnd=random.Random(3)
    ents=[rnd.sample([i for i in range(N) if g["blk"][i]==b],2) for b in range(M)]
    cnt=[0]*N; ref=[0]*N; last=np.full(N,0); T=0; TL=[]; CV=[]; SZ=[]
    row=[]
    for c in range(1,cycles+1):
        day=set()                      # 种子 = 今天这一段，每周期重置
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
        seeds=sorted(day) or list(ents[0]); SZ.append(len(seeds))
        FS=[]
        for _ in range(sleep):
            f,t=av(g,seeds,ALPHA); T+=t; FS.append(len(f)); TL.append(t); last[list(f)]=T
            movefn(g,rnd,2)
        CV.append(np.mean(FS)/N)
        if c%50==0:
            row.append((c,int(np.median(TL[-50:])),np.mean(CV[-10:]),tri3(g),scc_max(g),int(np.mean(SZ[-50:]))))
    return row

if __name__=="__main__":
    for name,fn in (("成环(回边)",ring_move),("随机",rand_move)):
        row=run(fn)
        print(f"\n=== {name} ===")
        print(f"{'周期':>5}{'趟长':>7}{'覆盖':>7}{'3环':>7}{'SCC':>6}{'种子数':>8}")
        for r in row: print(f"{r[0]:>5}{r[1]:>7}{r[2]:>7.2f}{r[3]:>7}{r[4]:>6}{r[5]:>9}")
