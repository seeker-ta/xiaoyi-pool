"""目标：亚稳态。从相变附近（K≈1.2）开始，剪枝+长芽守恒演化。

三处和上一版不同：
1. 重放增益 α 不再写死，由 ρ = K·⟨1/p_eff⟩ = 1 反解 → 自动钉在临界点
2. 剪枝判据跨多段记忆（6 个 episode 轮流重放，全部没放电才剪）
3. 观测重心是 SCC 大小的时序分布：均值/σ/翻转率，以及直方图是不是双峰（多相）
"""
import random, sys, os, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from kscan import scc_sizes
from dyn_spec import N, PR

CAP=1200

def build(K, seed=7):
    rnd=random.Random(seed); inn=[]
    for i in range(N):
        cand=[j for j in range(N) if j!=i]
        inn.append(rnd.sample(cand, int(K) if K==int(K) else (1 if rnd.random()<0.5 else 2)))
    lis=[[] for _ in range(N)]
    for i in range(N):
        for j in inn[i]: lis[j].append(i)
    P=[rnd.choice(PR) for _ in range(N)]
    R=[max(0,round(12/x)) for x in P]
    return dict(K=[len(x) for x in inn], inn=inn, lis=lis, P=P, R=R,
                ent=[0,20,40,60,80], fast=set(), sync=[])

def alpha_for(g, target=1.0):
    """反解 α 使 ρ = K·⟨1/p_eff⟩ = target"""
    Kbar=float(np.mean(g["K"]))
    lo,hi=0.005,1.0
    for _ in range(40):
        a=(lo+hi)/2
        pe=[max(1,round(a*x)) for x in g["P"]]
        rho=Kbar*float(np.mean([1.0/x for x in pe]))
        if rho>target: lo=a        # ρ 对 α 单调减：ρ 太大就要更大的 α
        else: hi=a
    return round((lo+hi)/2,4)

def avalanche(g, seeds, alpha, cap=CAP):
    ref=[0]*N; cnt=[0]*N; fired=set(); t=0
    PE=[max(1,round(alpha*x)) for x in g["P"]]
    RE=[max(0,round(12/x)) for x in PE]          # R 由 R=c/p 现算，不冻结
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

if __name__=="__main__":
    g=build(1.2)
    a=alpha_for(g,1.0)
    print("初始 K 均值 %.2f｜α(ρ=1) = %.4f｜SCC %d/%d" % (np.mean(g["K"]), a, max(scc_sizes(g)), N))

    # 前馈阶段：6 段记忆
    cnt=[0]*N; ref=[0]*N; eps=[]; hot=set()
    for r in range(1,3601):
        ev=list(g["ent"]); t=0
        while ev and t<CAP:
            t+=1; fires=[]
            for v in ev:
                if r<ref[v]: continue
                cnt[v]+=1
                if cnt[v]>=g["P"][v]:
                    cnt[v]=0; ref[v]=r+g["R"][v]; fires.append(v); hot.add(v)
            ev=[w for u in fires for w in g["lis"][u]]
        if r%600==0: eps.append(sorted(hot))
    print("记忆段 %d 段，各段热集大小 %s" % (len(eps),[len(e) for e in eps]))

    from rewire_evo import metrics
    print(f"\n{'趟':>5}{'剪/长':>6}{'放电':>5}{'趟长':>5}{'不熄':>5}{'SCC':>5}{'环分量':>7}{'ρ谱':>6}{'直径':>6}")
    miss=[0]*N; rnd=random.Random(11); scc_hist=[]; inside=[np.zeros(N,bool)]
    for k in range(1,601):
        ep=eps[(k-1)%len(eps)]
        fired,T=avalanche(g,ep,a)
        for v in range(N): miss[v]= 0 if v in fired else miss[v]+1
        rew=0
        for v in range(N):
            if miss[v]<20: continue            # 最近 20 趟（跨多段记忆）都没放电才剪
            miss[v]=0; rew+=1
            if not g["inn"][v]: continue
            u=rnd.choice(g["inn"][v]); g["inn"][v].remove(u); g["lis"][u].remove(v)
            cand=[j for j in g["lis"][u] if j!=v]
            x=rnd.choice(cand) if (cand and rnd.random()<0.75) else rnd.randrange(N)
            if x==v or x in g["inn"][v]: x=rnd.randrange(N)
            g["inn"][v].append(x); g["lis"][x].append(v)
        sz=scc_sizes(g); scc_hist.append(max(sz))
        if k%50==0:
            m=metrics(g)
            d=np.mean([max(np.bincount([0]))])  # 占位
            print(f"{k:>5}{rew:>6}{len(fired):>5}{T:>5}{'是' if T>=CAP else '':>5}"
                  f"{max(sz):>5}{sum(1 for s in sz if s>1):>7}{m['rho']:>6}")
    h=np.array(scc_hist)
    print("\nSCC 时序：均值 %.0f  中位 %.0f  σ %.0f  最小 %d 最大 %d" % (h.mean(),np.median(h),h.std(),h.min(),h.max()))
    print("前半均值 %.0f｜后半均值 %.0f（漂移 %+.0f）" % (h[:300].mean(),h[300:].mean(),h[300:].mean()-h[:300].mean()))
