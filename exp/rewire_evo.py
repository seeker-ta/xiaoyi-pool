"""rewire：无输入重放期的 剪枝 + 长芽（守恒），看拓扑会不会自己长成环。

重放语义：种子**直接放电**（它就是记忆末尾那批正在放电的节点），然后逐跳传播到耗尽。

观测分层：
  结构  SCC 最大强连通分量 / 有向 3 环 / FFL / 无向转递度 / 谱半径
  动力  雪崩长度分布（从同一段记忆反复点火）
零模型  同入度序列随机图 → z-score（不然环变多只是边变多）
"""
import random, sys, os, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dyn_spec import make, N

CAP = 5000

def scc_max(g):
    """迭代 Tarjan：返回最大强连通分量大小"""
    inn=g["inn"]; lis=g["lis"]
    idx=[-1]*N; low=[0]*N; on=[False]*N; st=[]; counter=[0]; best=[1]
    for root in range(N):
        if idx[root]!=-1: continue
        work=[(root,0)]
        while work:
            v,pi=work[-1]
            if pi==0:
                idx[v]=low[v]=counter[0]; counter[0]+=1; st.append(v); on[v]=True
            rec=False
            for i in range(pi,len(inn[v])):
                w=inn[v][i]
                if idx[w]==-1:
                    work[-1]=(v,i+1); work.append((w,0)); rec=True; break
                elif on[w]: low[v]=min(low[v],idx[w])
            if rec: continue
            if low[v]==idx[v]:
                cnt=0
                while True:
                    w=st.pop(); on[w]=False; cnt+=1
                    if w==v: break
                best[0]=max(best[0],cnt)
            work.pop()
            if work:
                u=work[-1][0]; low[u]=min(low[u],low[v])
    return best[0]

def metrics(g):
    A=np.zeros((N,N),dtype=np.int32)
    for i in range(N):
        for j in g["inn"][i]: A[j,i]=1
    A2=A@A
    tri3=int(np.trace(A2@A))//3
    At=A.T
    ffl=0
    for x in range(N):
        out=np.nonzero(A[x])[0]
        if len(out)<2: continue
        ffl+=int((At[np.ix_(out,out)] & A[np.ix_(out,out)]).sum())
    U=((A|At)>0)
    deg=U.sum(1); tri=0; stems=0
    for i in range(N):
        nb=np.nonzero(U[i])[0]
        if len(nb)<2: continue
        stems+=len(nb)*(len(nb)-1)
        tri+=U[np.ix_(nb,nb)].sum()-len(nb)
    cc=round(float(tri/max(1,stems)),4)
    ev=np.linalg.eigvals(A.astype(np.float64)).real
    rho=round(float(max(abs(ev))),2)
    return dict(tri3=tri3, ffl=ffl, cc=cc, rho=rho, scc=scc_max(g))

def null_z(g, tri_obs, n=20, seed=1):
    rnd=random.Random(seed)
    src=[]; tgt=[]
    for i in range(N):
        for j in g["inn"][i]: src.append(j); tgt.append(i)
    ts=[]
    for _ in range(n):
        tt=list(tgt); rnd.shuffle(tt)
        A=np.zeros((N,N),dtype=np.int32)
        for s,t in zip(src,tt):
            if s!=t: A[s,t]=1
        ts.append(int(np.trace(A@A@A))//3)
    mu,sd=float(np.mean(ts)),float(np.std(ts))
    return (round(float((tri_obs-mu)/sd),2) if sd>1e-9 else 0.0), round(mu,1), round(sd,1)

def avalanche(g, seeds, cap=CAP, pscale=0.2):
    """重放语义按 SPEC §5：注入 + p 临时变小（增益 0.2×p）→ 才会有级联。"""
    ref=[0]*N; cnt=[0]*N; hits=[0]*N; fired=set(); touched=set(); t=0
    PE=[max(1,round(pscale*x)) for x in g["P"]]
    cur=list(seeds); fired.update(cur); touched.update(cur)
    while cur and t<cap:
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
    print("热集 %d 个节点｜初始：" % len(seeds), metrics(g))
    print(f"\n{'重放':>5}{'剪/长':>6}{'雪崩中位':>8}{'max':>6}{'最大回响':>8}{'≥2次节点':>9}{'SCC':>5}{'3环':>6}{'FFL':>6}{'ρ谱':>6}")
    rows=[]; miss=[0]*N; rnd=random.Random(5); lens=[]; echo=[]; maxhits=[]; nhit2=[]
    for k in range(1,3001):
        fired,touched,length,hits=avalanche(g,seeds)
        lens.append(len(fired)); echo.append(int(np.mean([h for h in hits if h])))
        maxhits.append(max(hits)); nhit2.append(sum(1 for h in hits if h>=2))
        for v in touched-fired: miss[v]+=1
        for v in fired: miss[v]=0
        rew=0
        for v in range(N):
            if miss[v]<3: continue
            miss[v]=0; rew+=1
            if not g["inn"][v]: continue
            u=rnd.choice(g["inn"][v]); g["inn"][v].remove(u); g["lis"][u].remove(v)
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
        if k%300==0:
            m=metrics(g); rows.append((k,rew,m,lens[-300:]))
            print(f"{k:>5}{rew:>6}{int(np.median(lens[-300:])):>8}{max(lens[-300:]):>6}"
                  f"{round(float(np.mean(maxhits[-300:])),1):>7}{round(float(np.mean(nhit2[-300:])),1):>7}"
                  f"{m['scc']:>5}{m['tri3']:>6}{m['ffl']:>6}{m['rho']:>6}")
    z,mu,sd=null_z(g,rows[-1][2]["tri3"])
    print("\n零模型（同入度序列随机图×20）：3环 均值 %.1f σ %.1f → z = %.2f" % (mu,sd,z))
    print("终态：", rows[-1][2])
