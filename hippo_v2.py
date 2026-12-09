"""海马体：窗口该用什么向量预测"下一步会放电"？

三种表示，比 IoU（预测的 n 个 vs 下一轮实际放电的节点）：
  random   随机 n 个（下界）
  velocity 2s − s_prev，s = 活跃度向量（惯性外推）
  thresh   cnt/p 且不在不应期（阈值接近度）—— 阈值系统的正确状态量

τ=1，零参数。
"""
import random, numpy as np
from core import Pool

def run(mode="thresh", N=80, kin=2, per_block=6, awake=10, sleep=20, cycles=150, n=7, seed=7, G=None):
    p=Pool(N=N, kin=kin, seed=seed); rnd=random.Random(seed+1)
    prog_prev=np.zeros(N); pend=None; ious=[]; rows=[]
    G = float(G) if G is not None else 1.0
    for c in range(1, cycles+1):
        day=set()
        for r in range(awake):
            act=np.zeros(N)
            win = rnd.sample(range(N), n) if pend is None else pend
            p.T+=1; cur=[]
            ents=[rnd.sample([i for i in range(N) if p.blk[i]==b], per_block) for b in range(p.M)]
            for k,v in [((1,x) if True else None) for x in [] ]+[(1,x) for e in ents for x in e]+[(G,x) for x in win]:
                if p.T<p.ref[v]: continue
                p.cnt[v]+=k
                if p.cnt[v]>=p.P[v]:
                    p.cnt[v]=0; p.ref[v]=p.T+max(0,round(12/p.P[v])); cur.append(v); day.add(v); act[v]=1
            t=0
            while cur and t<120:
                t+=1; nxt=[]
                for u in cur:
                    for v in p.lis[u]:
                        if p.T<p.ref[v]: continue
                        p.cnt[v]+=1
                        if p.cnt[v]>=p.P[v]:
                            p.cnt[v]=0; p.ref[v]=p.T+max(0,round(12/p.P[v])); nxt.append(v); day.add(v); act[v]=1
                cur=nxt
            # 本轮预测 vs 本轮实际
            if pend is not None:
                A=set(np.nonzero(act)[0].tolist()); P=set(pend)
                ious.append(len(A&P)/max(1,len(A|P)))
            # 为下一轮做预测
            if mode=="random":
                pend=rnd.sample(range(N), n)
            else:
                prog=np.array([ (p.cnt[i]/p.P[i]) if p.T>=p.ref[i] else 0.0 for i in range(N)])
                if mode=="window":
                    pred=prog + (prog - prog_prev)   # 扰动窗口：s + λ·e；λ=1 即 2s−h
                else:
                    pred=prog                        # thresh：只看当前进度
                pend=list(np.argsort(-pred)[:n])
                prog_prev=prog
        seeds=sorted(day) or [0]
        F=[];T=[]
        for _ in range(sleep):
            f,tt,_=p.replay(seeds); F.append(len(f)); T.append(tt); p.ring_move(2)
        if c%50==0:
            rows.append((c, round(float(np.mean(F))/N,2), int(np.median(T)), p.scc()))
    return float(np.mean(ious)), rows

if __name__=="__main__":
    print(f"{'表示':<10}{'IoU':>7}   （随机≈n/N=9%，是下界）")
    for m in ("random","thresh","window"):
        iou,rows=run(mode=m)
        print(f"{m:<10}{iou:>7.3f}")
    print("\nthresh 的周期表现：")
    for r in run(mode="thresh")[1]:
        print(f"  周期{r[0]:>4} 覆盖{r[1]:.2f} 趟长{r[2]:>2} SCC{r[3]}")
