"""模块化拓扑：M 个块（块内 K=2）+ 稀疏长程（块间概率 q）。

问三件事：
1. q 扫到多大，M 个块会融合成一个相（整图一个巨 SCC）→ "相数"的相变
2. 所有块同时被驱动时，放电会不会在块之间轮换（= 主动切换窗口）
3. 每块的独立 SCC 有多大（= 一个块能自持多深）
"""
import random, sys, os, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dyn_spec import N, PR
from kscan import scc_sizes

def build(M=8, Kin=2, q=0.02, seed=7):
    rnd=random.Random(seed)
    bs=N//M; blk=[i//bs for i in range(N)]
    inn=[]
    for i in range(N):
        same=[j for j in range(N) if blk[j]==blk[i] and j!=i]
        src=rnd.sample(same, min(Kin,len(same)))
        for j in range(N):
            if blk[j]!=blk[i] and rnd.random()<q: src.append(j)
        inn.append(src)
    lis=[[] for _ in range(N)]
    for i in range(N):
        for j in inn[i]: lis[j].append(i)
    P=[rnd.choice(PR) for _ in range(N)]
    return dict(K=[len(x) for x in inn], inn=inn, lis=lis, P=P,
                R=[max(0,round(12/x)) for x in P], blk=blk, M=M, bs=bs,
                ent=[], fast=set(), sync=[])

def run(g, rounds=1200, alpha=1.0, per_block=2, cap=200):
    """每轮每个块给 per_block 个入口投递 1；逐层推进，有上限。"""
    rnd=random.Random(3); M=g["M"]; blk=g["blk"]
    PE=[max(1,round(alpha*x)) for x in g["P"]]
    RE=[max(0,round(12/x)) for x in PE]
    ents=[rnd.sample([i for i in range(N) if blk[i]==b], per_block) for b in range(M)]
    cnt=[0]*N; ref=[0]*N
    fb=np.zeros((rounds,M),dtype=np.int32); stuck=0
    for r in range(rounds):
        cur=[]
        for b in range(M):
            for v in ents[b]:
                if r<ref[v]: continue
                cnt[v]+=1
                if cnt[v]>=PE[v]:
                    cnt[v]=0; ref[v]=r+RE[v]; cur.append(v); fb[r,blk[v]]+=1
        t=0
        while cur and t<cap:
            t+=1; nxt=[]
            for u in cur:
                for v in g["lis"][u]:
                    if r<ref[v]: continue
                    cnt[v]+=1
                    if cnt[v]>=PE[v]:
                        cnt[v]=0; ref[v]=r+RE[v]; nxt.append(v); fb[r,blk[v]]+=1
            cur=nxt
        if t>=cap: stuck+=1
    return fb, stuck

if __name__=="__main__":
    print(f"{'q':>6}{'整图SCC':>8}{'块SCC均值':>10}{'块SCC最小':>10}{'放电/轮':>8}{'最亮块切换':>11}{'打满':>6}")
    for q in (0.002,0.01,0.03,0.1,0.3):
        g=build(q=q)
        sz=scc_sizes(g)
        per=[]
        for b in range(g["M"]):
            idx=set(i for i in range(N) if g["blk"][i]==b)
            sub=dict(inn=[[j for j in g["inn"][i] if j in idx] for i in range(N)],
                     lis=[], K=[0]*N)
            per.append(max(scc_sizes(sub)))
        fb,stuck=run(g)
        tot=fb.sum(1); dom=np.argmax(fb,axis=1)
        sw=int(np.sum(dom[1:]!=dom[:-1]))
        print(f"{q:>6}{max(sz):>8}{np.mean(per):>10.0f}{min(per):>10}{tot.mean():>8.1f}{sw:>11}{stuck:>6}")
    print("\n（块内 SCC 只算块内边；整图 SCC 含长程。M=8、每块 50 节点、块内 K=2）")
