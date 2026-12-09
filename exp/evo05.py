"""在临界增益（pscale=0.5）下演化：剪枝 + 长芽（守恒），看 3 环/回响 会不会自己涨。

剪枝判据：连续 3 趟重放都没放电的节点 → 剪一条入边，长一条新芽（守恒）。
长芽位置：75% 接到"被剪那条边的源节点的上游"（三角闭合），25% 随机。
"""
import random, sys, os, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rewire_evo import metrics, null_z
from dyn_spec import make, N

CAP=1500; PS=0.5
def av(g, seeds):
    ref=[0]*N; cnt=[0]*N; hits=[0]*N; fired=set(); touched=set(); t=0
    PE=[max(1,round(PS*x)) for x in g["P"]]
    cur=list(seeds); fired.update(cur); touched.update(cur)
    while cur and t<CAP:
        t+=1; nxt=[]
        for u in cur:
            for v in g["lis"][u]:
                touched.add(v); hits[v]+=1
                if t<ref[v]: continue
                cnt[v]+=1
                if cnt[v]>=PE[v]:
                    cnt[v]=0; ref[v]=t+g["R"][v]; nxt.append(v); fired.add(v)
        cur=nxt
    return fired, touched, t, hits

if __name__=="__main__":
    g=make(dict(entries=5))
    hot=set(); cnt=[0]*N; ref=[0]*N
    for r in range(1,3001):
        ev=list(g["ent"]); t=0
        while ev and t<CAP:
            t+=1; fires=[]
            for v in ev:
                if r<ref[v]: continue
                cnt[v]+=1
                if cnt[v]>=g["P"][v]:
                    cnt[v]=0; ref[v]=r+g["R"][v]; fires.append(v); hot.add(v)
            ev=[w for u in fires for w in g["lis"][u]]
    seeds=sorted(hot)
    m0=metrics(g); print("初始：", m0)
    print(f"\n{'重放':>5}{'剪/长':>6}{'放电':>5}{'趟长':>5}{'最大回响':>8}{'SCC':>5}{'3环':>6}{'FFL':>6}{'ρ谱':>6}")
    miss=[0]*N; rnd=random.Random(11); last=None
    for k in range(1,901):
        fired,touched,T,hits=av(g,seeds)
        for v in range(N):
            miss[v]= 0 if v in fired else miss[v]+1
        rew=0
        for v in range(N):
            if miss[v]<3: continue
            miss[v]=0; rew+=1
            if not g["inn"][v]: continue
            u=rnd.choice(g["inn"][v])
            g["inn"][v].remove(u); g["lis"][u].remove(v)
            cand=[j for j in g["lis"][u] if j!=v]
            x = rnd.choice(cand) if (cand and rnd.random()<0.75) else None
            if x is None:
                x=rnd.randrange(N)
                while x==v: x=rnd.randrange(N)
            if x in g["inn"][v]:
                y=rnd.randrange(N)
                while y==v or y in g["inn"][v]: y=rnd.randrange(N)
                x=y
            g["inn"][v].append(x); g["lis"][x].append(v)
        if k%150==0:
            m=metrics(g); last=m
            print(f"{k:>5}{rew:>6}{len(fired):>5}{T:>5}{max(hits):>8}{m['scc']:>5}{m['tri3']:>6}{m['ffl']:>6}{m['rho']:>6}")
    z,mu,sd=null_z(g,last["tri3"])
    print("\n零模型（同入度序列随机图×20）：3环 均值 %.1f σ %.1f → z = %.2f" % (mu,sd,z))
