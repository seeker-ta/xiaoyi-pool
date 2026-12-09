"""端到端 v2：去重边、先扫增益找选择性点亮的那档、再长跑。

前期前馈几乎不亮（p≈24、入口少）——这是要的：经验稀疏沉积，重放负责点亮。
"""
import random, sys, os, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dyn_spec import PR
from mscan import scc_sizes

N=320; M=4; BS=80

def build(seed=7):
    rnd=random.Random(seed); blk=[i//BS for i in range(N)]
    inn=[set() for _ in range(N)]
    for i in range(N):
        same=[j for j in range(N) if blk[j]==blk[i] and j!=i]
        for j in rnd.sample(same,2): inn[i].add(j)
        for j in range(N):
            if blk[j]!=blk[i] and rnd.random()<0.0015: inn[i].add(j)
    g=dict(inn=inn, blk=blk, P=[rnd.choice(PR) for _ in range(N)])
    relink(g); return g

def relink(g):
    g["lis"]=[[] for _ in range(N)]
    for i in range(N):
        for j in g["inn"][i]: g["lis"][j].append(i)

def av(g, seeds, alpha, cap=400):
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

def indeg_gini(g):
    d=np.array([len(x) for x in g["inn"]]); s=np.sort(d); n=len(s)
    return round(float(2*np.sum(np.arange(1,n+1)*s)/(n*s.sum())-1-1/n),3), int(d.max())

def migrate(g, rnd, n=3):
    for _ in range(n):
        v=rnd.randrange(N)
        if not g["inn"][v]: continue
        u=rnd.choice(sorted(g["inn"][v]))
        g["inn"][v].discard(u)
        cand=[w for w in range(N) if w!=u and u not in g["inn"][w]]
        if not cand: continue
        w=rnd.choice(cand); g["inn"][w].add(u)
    relink(g)

if __name__=="__main__":
    g=build(); rnd=random.Random(3)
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
    Kbar=np.mean([len(x) for x in g["inn"]])
    print("前馈后热集 %d/%d｜K 均值 %.2f｜p 均值 %.1f" % (len(seeds),N,Kbar,np.mean(g["P"])))
    print("\n增益扫描（每档 5 趟）")
    print(f"{'alpha':>7}{'p_eff均':>9}{'rho':>7}{'放电':>7}{'趟长':>6}{'覆盖':>7}")
    best=None
    for a in (1.0,0.6,0.4,0.3,0.2,0.12,0.08):
        pe=np.mean([max(1,round(a*x)) for x in g["P"]])
        rho=Kbar*np.mean([1.0/max(1,round(a*x)) for x in g["P"]])
        F=[];T=[]
        for _ in range(5):
            f,t=av(g,seeds,a); F.append(len(f)); T.append(t)
        print(f"{a:>7.2f}{pe:>9.1f}{rho:>7.2f}{np.mean(F):>7.0f}{np.mean(T):>6.0f}{100*np.mean(F)/N:>6.0f}%")
        cov=np.mean(F)/N
        if 6<=np.mean(T)<=80 and 0.10<=cov<=0.60:
            if best is None or abs(rho-1.0)<best[1]: best=(a,abs(rho-1.0))
    best = best[0] if best else 0.12
    print("\n采用 alpha = %.2f" % best)

    print(f"\n{'趟':>5}{'放电':>6}{'趟长':>6}{'Gini':>7}{'最大入度':>8}{'跨块/节点':>9}{'SCC':>5}{'age中位':>8}{'age半宽':>8}")
    last=np.full(N,-10**6); rw=random.Random(11); L=[]
    for k in range(1,3001):
        f,t=av(g,seeds,best); L.append((len(f),t))
        last[list(f)]=k
        migrate(g,rw,3)
        if k%300==0:
            gm,mx=indeg_gini(g)
            cr=np.mean([sum(1 for j in g["inn"][i] if g["blk"][j]!=g["blk"][i]) for i in range(N)])
            age=k-last; age[last<0]=k
            md=np.median(age); hw=np.mean(np.abs(age-md))/max(1,md)
            print(f"{k:>5}{np.mean([a for a,_ in L[-300:]]):>6.0f}{np.mean([b for _,b in L[-300:]]):>6.0f}"
                  f"{gm:>7}{mx:>8}{cr:>9.2f}{max(scc_sizes(dict(inn=[list(x) for x in g["inn"]]))):>5}{md:>8.0f}{hw:>8.2f}")
