"""相数 M 的影响：M 少 → 块大 → 链深？还是 M 多 → 分辨率高？

固定 N=320、块内 Kin=2、块间 q=0.0015，只改 M。
量：块内 SCC / 块内直径（链长）/ 整图 SCC / 跨块率 / 放电趟长。
"""
import random, sys, os, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dyn_spec import PR

N=320
def scc_sizes(g):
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

def build(sizes, Kin=2, q=0.0015, seed=7):
    rnd=random.Random(seed)
    blk=[]; 
    for b,s in enumerate(sizes): blk += [b]*s
    M=len(sizes)
    inn=[]
    for i in range(N):
        same=[j for j in range(N) if blk[j]==blk[i] and j!=i]
        src=rnd.sample(same,min(Kin,len(same)))
        for j in range(N):
            if blk[j]!=blk[i] and rnd.random()<q: src.append(j)
        inn.append(src)
    lis=[[] for _ in range(N)]
    for i in range(N):
        for j in inn[i]: lis[j].append(i)
    return dict(K=[len(x) for x in inn], inn=inn, lis=lis, blk=blk, M=M, sizes=sizes,
                P=[rnd.choice(PR) for _ in range(N)])

def diam(g, nodes, samples=25, seed=1):
    best=[]
    for s in random.Random(seed).sample(nodes, min(samples,len(nodes))):
        dist={s:0}; q=[s]
        while q:
            u=q.pop(0)
            for v in g["lis"][u]:
                if v not in dist: dist[v]=dist[u]+1; q.append(v)
        best.append(max(dist.values()))
    return float(np.mean(best)), max(best)

def spread(g, b0, alpha=0.08, seeds=5, cap=400):
    idx=[i for i in range(N) if g["blk"][i]==b0]
    sd=random.Random(1).sample(idx, min(seeds,len(idx)))
    PE=[max(1,round(alpha*x)) for x in g["P"]]; RE=[max(0,round(12/x)) for x in PE]
    ref=[0]*N; cnt=[0]*N; tot=0; out=0; t=0; cur=list(sd)
    while cur and t<cap:
        t+=1; nxt=[]
        for u in cur:
            for v in g["lis"][u]:
                if t<ref[v]: continue
                cnt[v]+=1
                if cnt[v]>=PE[v]:
                    cnt[v]=0; ref[v]=t+RE[v]; nxt.append(v); tot+=1
                    if g["blk"][v]!=b0: out+=1
        cur=nxt
    return tot,out,t

if __name__=="__main__":
    print(f"{'配置':<22}{'块内SCC':>9}{'块内直径':>9}{'整图SCC':>9}{'跨块率':>8}{'放电/趟':>8}{'趟长':>6}")
    for M in (2,3,4,8):
        sizes=[N//M]*M
        sizes[-1] += N-sum(sizes)
        g=build(sizes)
        per=[]; dm=[]
        for b in range(M):
            idx=[i for i in range(N) if g["blk"][i]==b]
            sub=dict(inn=[[j for j in g["inn"][i] if g["blk"][j]==b] for i in range(N)],lis=[],K=[0]*N)
            per.append(max(scc_sizes(sub))); dm.append(diam(g,idx)[0])
        F=O=Tt=0
        for b in range(min(M,4)):
            f,o,t=spread(g,b); F+=f; O+=o; Tt=max(Tt,t)
        print(f"{'M=%d 每块%d'%(M,N//M):<22}{np.mean(per):>9.0f}{np.mean(dm):>9.1f}"
              f"{max(scc_sizes(g)):>9}{100*O/max(1,F):>7.0f}%{F/4:>8.0f}{Tt:>6}")
    # 异构：几个大块（意识流）+ 几个小块（感觉/运动）
    for name,sizes in (("2大+4小",[120,120,20,20,20,20]),("3大+5小",[80,80,80,16,16,16,16,16])):
        g=build(sizes); M=len(sizes); per=[]; dm=[]
        for b in range(M):
            idx=[i for i in range(N) if g["blk"][i]==b]
            sub=dict(inn=[[j for j in g["inn"][i] if g["blk"][j]==b] for i in range(N)],lis=[],K=[0]*N)
            per.append(max(scc_sizes(sub))); dm.append(diam(g,idx)[0])
        F=O=Tt=0
        for b in range(M):
            f,o,t=spread(g,b); F+=f; O+=o; Tt=max(Tt,t)
        print(f"{name:<22}{np.mean(per):>9.0f}{np.mean(dm):>9.1f}"
              f"{max(scc_sizes(g)):>9}{100*O/max(1,F):>7.0f}%{F/M:>8.0f}{Tt:>6}")
