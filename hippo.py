"""海马体 v0：同构的快层，用 rollout 选窗口（模型预测控制）。

慢层（LLM）一次几秒；快层就是 core.Pool —— 同一张邻接表、同一套 (K,p,R)，
只是槽里是符号不是文本，所以一次放电是微秒级。

窗口在这个符号层里唯一的物理作用是：**主模型的输出会被窗口里那几条的邻居吸收**，
也就是给 S 及其下游投递事件。所以窗口选得相干（同一簇），驱动面小，rate 低；
选得散（来自不同簇），驱动面大，rate 高。

对照：随机窗口 vs MPC 窗口。指标是放电/轮（= rate 的分子）。
"""
import random, copy, numpy as np
from core import Pool, run_cycle

class Hippo:
    def __init__(self, pool, n=7, cands=8, horizon=30):
        self.p=pool; self.n=n; self.cands=cands; self.horizon=horizon
        self.rnd=random.Random(11)

    def _clone(self):
        q=copy.copy(self.p)
        q.inn=[set(x) for x in self.p.inn]
        q.lis=[list(x) for x in self.p.lis]
        q.P=list(self.p.P); q.cnt=list(self.p.cnt); q.ref=list(self.p.ref)
        q.last=np.array(self.p.last); q.T=self.p.T
        q.rnd=random.Random(0)
        return q

    def score(self, S):
        """注入 S，跑到耗尽，返回刷新量（总放电数）。越小越好。"""
        q=self._clone()
        alpha=q.alpha
        PE=[max(1,round(alpha*x)) for x in q.P]; RE=[max(0,round(12/x)) for x in PE]
        ref=[0]*q.N; cnt=[0]*q.N; fired=set(S); cur=list(S); t=0; tot=len(S)
        while cur and t<self.horizon:
            t+=1; nxt=[]
            for u in cur:
                for v in q.lis[u]:
                    if t<ref[v]: continue
                    cnt[v]+=1
                    if cnt[v]>=PE[v]:
                        cnt[v]=0; ref[v]=t+RE[v]; nxt.append(v); fired.add(v)
            tot+=len(nxt); cur=nxt
        return tot

    def choose(self, pool_nodes):
        """从节点里抽 cands 个候选窗口，选 score 最小的。"""
        best=None; bs=1e18
        for _ in range(self.cands):
            S=self.rnd.sample(pool_nodes, self.n)
            s=self.score(S)
            if s<bs: bs=s; best=S
        return best, bs

def run_window(cycles=200, awake=120, sleep=30, mode="mpc", n=7, cands=8, every=20, seed=7, N=320, kin=2, per_block=2):
    p=Pool(N=N, seed=seed, kin=kin); hp=Hippo(p, n=n, cands=cands)
    nodes=list(range(p.N)); win=None; fires=0; per=[]
    rows=[]
    for c in range(1, cycles+1):
        day=set()
        for r in range(awake):
            if r % every == 0:
                if mode=="mpc": win,_=hp.choose(nodes)
                else: win=random.Random(seed*1000+c*100+r).sample(nodes, n)
            # 一轮：入口 2/块 + 窗口注入
            _f0=fires
            p.T+=1; cur=[]
            ents=[p.rnd.sample([i for i in range(p.N) if p.blk[i]==b],min(per_block,p.N//p.M-1)) for b in range(p.M)]
            drive=[v for e in ents for v in e]+list(win)
            for v in drive:
                if p.T<p.ref[v]: continue
                p.cnt[v]+=1
                if p.cnt[v]>=p.P[v]:
                    p.cnt[v]=0; p.ref[v]=p.T+max(0,round(12/p.P[v])); cur.append(v); day.add(v); fires+=1
            t=0
            while cur and t<120:
                t+=1; nxt=[]
                for u in cur:
                    for v in p.lis[u]:
                        if p.T<p.ref[v]: continue
                        p.cnt[v]+=1
                        if p.cnt[v]>=p.P[v]:
                            p.cnt[v]=0; p.ref[v]=p.T+max(0,round(12/p.P[v])); nxt.append(v); day.add(v); fires+=1
                cur=nxt
            per.append(fires-_f0)          # 这一轮的刷新量 = rate 的瞬时值
        seeds=sorted(day) or [nodes[0]]
        F=[];T=[]
        for _ in range(sleep):
            f,tt,_=p.replay(seeds); F.append(len(f)); T.append(tt); p.ring_move(2)
        if c%50==0:
            w=np.array(per[-2000:],float)
            rows.append(dict(cycle=c, rate=round(float(w.mean()),2), cv=round(float(w.std()/max(1e-9,w.mean())),3),
                             cover=round(float(np.mean(F[-30:])/p.N),3),
                             scc=p.scc(), gini=round(p.gini(),3), hops=int(np.median(T[-30:]))))
    return rows

if __name__=="__main__":
    for mode in ("random","mpc"):
        rows=run_window(mode=mode)
        print(f"\n=== 窗口策略：{mode} ===")
        print(f"{'周期':>5}{'放电/轮':>8}{'波动CV':>7}{'覆盖':>7}{'趟长':>6}{'SCC':>6}{'Gini':>7}")
        for r in rows:
            print(f"{r['cycle']:>5}{r['rate']:>8.2f}{r['cv']:>7.2f}{r['cover']:>7.2f}{r['hops']:>6}{r['scc']:>6}{r['gini']:>7.2f}")
