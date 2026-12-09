"""池子核心（唯一版本）。以后所有动力学脚本都从这里 import，不再各自手写状态机。

设计要点（每条都对应一次踩过的坑）：
  · 种子集 = 一次 awake() 调用的返回值 —— 结构上不允许跨周期累积
  · R 由 R=c/p 现算，重放时 p 变、R 跟着变（冻结 R = 振荡器）
  · 重放增益按 ρ=K⟨1/p_eff⟩ 反解，不写死
  · 皮层搬边只有两种：成环（回边/三角闭合）、随机。守恒：剪一条长一条
"""
import random, numpy as np

PR = [5,7,11,13,17,19,23,29,31,37,41,43,47]
C_REF = 12

class Pool:
    def __init__(self, N=320, M=4, kin=2, q=0.0015, seed=7, alpha=None, c=C_REF):
        self.N=N; self.M=M; self.q=q; self.kin=kin; self.C=c
        rnd=random.Random(seed)
        self.blk=[i//(N//M) for i in range(N)]
        self.inn=[set() for _ in range(N)]
        for i in range(N):
            same=[j for j in range(N) if self.blk[j]==self.blk[i] and j!=i]
            for j in rnd.sample(same, min(kin,len(same))): self.inn[i].add(j)
            for j in range(N):
                if self.blk[j]!=self.blk[i] and rnd.random()<q: self.inn[i].add(j)
        self.P=[rnd.choice(PR) for _ in range(N)]
        self.cnt=[0]*N; self.ref=[0]*N; self.last=np.zeros(N); self.T=0
        self.cite={}          # (u,v) -> 今天被引用的次数；awake() 开头清零
        self.rnd=random.Random(seed+1)
        self.alpha = alpha if alpha is not None else self.solve_alpha(1.0)
        self.relink()

    # ---------- 结构 ----------
    def relink(self):
        self.lis=[[] for _ in range(self.N)]
        for i in range(self.N):
            for j in self.inn[i]: self.lis[j].append(i)

    def kin_mean(self): return float(np.mean([len(x) for x in self.inn]))

    def solve_alpha(self, rho_target=1.0):
        """反解重放增益：K⟨1/p_eff⟩ = rho_target"""
        K=self.kin_mean(); lo,hi=0.005,1.0
        for _ in range(40):
            a=(lo+hi)/2
            pe=[max(1,round(a*x)) for x in self.P]
            rho=K*float(np.mean([1.0/x for x in pe]))
            if rho>rho_target: lo=a
            else: hi=a
        return round((lo+hi)/2,4)

    # ---------- 两个时期 ----------
    def awake(self, rounds=120, per_block=2):
        """白天：每块 per_block 个入口，每轮 1 个事件。返回**这一次**的经验集。"""
        self.cite={}          # 引用度按天清零（累计计数器会塌缩）
        ents=[self.rnd.sample([i for i in range(self.N) if self.blk[i]==b], per_block)
              for b in range(self.M)]
        day=set()
        for _ in range(rounds):
            self.T+=1; cur=[]
            for b in range(self.M):
                for v in ents[b]:
                    if self.T<self.ref[v]: continue
                    self.cnt[v]+=1
                    if self.cnt[v]>=self.P[v]:
                        self.cnt[v]=0; self.ref[v]=self.T+max(0,round(self.C/self.P[v]))
                        cur.append(v); day.add(v)
                        for u in self.inn[v]: self.cite[(u,v)]=self.cite.get((u,v),0)+1
            t=0
            while cur and t<120:
                t+=1; nxt=[]
                for u in cur:
                    for v in self.lis[u]:
                        if self.T<self.ref[v]: continue
                        self.cnt[v]+=1
                        if self.cnt[v]>=self.P[v]:
                            self.cnt[v]=0; self.ref[v]=self.T+max(0,round(self.C/self.P[v]))
                            nxt.append(v); day.add(v)
                            for u in self.inn[v]: self.cite[(u,v)]=self.cite.get((u,v),0)+1
                cur=nxt
        return day

    def replay(self, seeds, alpha=None, cap=300):
        """夜里：从一段记忆点火，跑到耗尽。返回 (放过的节点, 趟长, 差一点计数)"""
        a = alpha if alpha is not None else self.alpha
        PE=[max(1,round(a*x)) for x in self.P]
        RE=[max(0,round(self.C/x)) for x in PE]
        ref=[0]*self.N; cnt=[0]*self.N; near=[0]*self.N
        fired=set(seeds); cur=list(seeds); t=0
        while cur and t<cap:
            t+=1; nxt=[]
            for u in cur:
                for v in self.lis[u]:
                    if t<ref[v]: continue
                    cnt[v]+=1
                    if cnt[v]>=PE[v]:
                        cnt[v]=0; ref[v]=t+RE[v]; nxt.append(v); fired.add(v)
                        for u2 in self.inn[v]: self.cite[(u2,v)]=self.cite.get((u2,v),0)+1
                    elif cnt[v]==PE[v]-1:
                        near[v]+=1
            cur=nxt
        self.T+=t
        self.last[list(fired)]=self.T
        return fired, t, near

    # ---------- 皮层搬边（守恒：剪一条长一条）----------
    def _cut(self, v):
        if not self.inn[v]: return None
        u=self.rnd.choice(sorted(self.inn[v])); self.inn[v].discard(u); return u

    def ring_move(self, k=2):
        """成环：剪 v 的一条入边，长一条从 v 的下游 x 到 v 的回边。"""
        for _ in range(k):
            v=self.rnd.randrange(self.N); u=self._cut(v)
            if u is None: continue
            des=self.descendants(v)
            if des: tgt=self.rnd.choice(des)
            else: tgt=self.rnd.randrange(self.N)               # 叶子：没有下游可闭合，随机兜底
            if tgt!=v and tgt not in self.inn[v]: self.inn[v].add(tgt)
            else: self.inn[v].add(u)
        self.relink()

    def cite_move(self, k=2):
        """引用度驱动：剪掉最久没被引用的边，从引用度最高的下游成环接回来（等量守恒）。"""
        for _ in range(k):
            cand=[(self.cite.get((u,v),0), u, v) for v in range(self.N) for u in self.inn[v]]
            if not cand: continue
            _, u, v = min(cand)                     # 引用度最低的那条边
            self.inn[v].discard(u)
            des=self.descendants(v)
            if des:
                x=max(des, key=lambda z: self.cite.get((v,z),0))   # 引用度最高的一跳
            else:
                x=max(range(self.N), key=lambda z: sum(c for (a,b),c in self.cite.items() if b==z))
            if x!=v and x not in self.inn[v]: self.inn[v].add(x)
            else: self.inn[v].add(u)
        self.relink()

    def rand_move(self, k=2):
        for _ in range(k):
            v=self.rnd.randrange(self.N); u=self._cut(v)
            if u is None: continue
            cand=[w for w in range(self.N) if w!=u and u not in self.inn[w]]
            if cand: self.inn[self.rnd.choice(cand)].add(u)
            else: self.inn[v].add(u)
        self.relink()

    def descendants(self, v, cap=5000):
        seen=set(); st=[v]
        while st and len(seen)<cap:
            u=st.pop()
            for w in self.lis[u]:
                if w not in seen: seen.add(w); st.append(w)
        seen.discard(v); return sorted(seen)

    # ---------- 观测 ----------
    def scc(self):
        inn=[list(x) for x in self.inn]; N=self.N
        idx=[-1]*N; low=[0]*N; on=[False]*N; st=[]; c=[0]; best=1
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
                    best=max(best,n)
                work.pop()
                if work: low[work[-1][0]]=min(low[work[-1][0]],low[v])
        return best

    def tri3(self):
        A=np.zeros((self.N,self.N),dtype=np.int32)
        for i in range(self.N):
            for j in self.inn[i]: A[j,i]=1
        return int(np.trace(A@A@A))//3

    def gini(self):
        d=np.sort(np.array([len(x) for x in self.inn],float)); n=len(d)
        return float(2*np.sum(np.arange(1,n+1)*d)/(n*d.sum())-1-1/n)

    def cross_ratio(self):
        return float(np.mean([sum(1 for j in self.inn[i] if self.blk[j]!=self.blk[i])
                              for i in range(self.N)]))


def run_cycle(pool, cycles=300, awake_rounds=120, sleep=30, move="ring", k_move=2):
    """醒 → 睡 交替。返回每 50 周期一行的观测。"""
    rows=[]
    for c in range(1, cycles+1):
        day = pool.awake(awake_rounds)              # 种子 = 今天这一段（结构上不会累积）
        F=[]; T=[]
        for _ in range(sleep):
            f,Tt,_ = pool.replay(day)
            F.append(len(f)); T.append(Tt)
            (pool.ring_move if move=="ring" else pool.cite_move if move=="cite" else pool.rand_move)(k_move)
        if c % 50 == 0:
            rows.append(dict(cycle=c, hops=int(np.median(T[-50:])),
                             cover=round(float(np.mean(F[-50:])/pool.N),3),
                             tri=pool.tri3(), scc=pool.scc(),
                             gini=round(pool.gini(),3),
                             seeds=len(day)))
    return rows


if __name__ == "__main__":
    # 冒烟测试：复现"成环保核 / 随机拆核"。约 1 分钟。
    for mv in ("ring", "rand", "cite"):
        p = Pool()
        print(f"\n=== 皮层搬边：{mv} ===  alpha={p.alpha}  K均值={p.kin_mean():.2f}  初始SCC={p.scc()}")
        print(f"{'周期':>5}{'趟长':>6}{'覆盖':>7}{'3环':>5}{'SCC':>6}{'Gini':>7}{'种子':>5}")
        for r in run_cycle(p, cycles=100, sleep=30, move=mv):
            print(f"{r['cycle']:>5}{r['hops']:>6}{r['cover']:>7.2f}{r['tri']:>6}{r['scc']:>6}{r['gini']:>7.2f}{r['seeds']:>5}")
