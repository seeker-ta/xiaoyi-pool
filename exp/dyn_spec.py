"""SPEC 版池子：掩码态动力学 + 符号槽内容层。零 LLM 调用。

一轮 = 一次会话：主节点放电一次，向入口投递 1；随后池内逐跳传播，当轮内跑完。
"""
import random, sys, os, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import stream as S

N = 400
PR = [5,7,11,13,17,19,23,29,31,37,41,43,47]
C_REF = 12
QTY = (0.02,0.10,0.25,0.45,0.65,0.85,0.98)

def make(cfg):
    rnd = random.Random(cfg.get("seed", 7))
    K = [10 if rnd.random() < 0.85 else rnd.choice([1,3]) for _ in range(N)]
    if cfg.get("K") is not None: K = [cfg["K"]]*N
    if cfg.get("p_uniform") is not None: P = [cfg["p_uniform"]]*N
    elif cfg.get("p_fast"): P = [rnd.choice([5,7,11]) if rnd.random() < cfg["p_fast"] else rnd.choice(PR) for _ in range(N)]
    else: P = [rnd.choice(PR) for _ in range(N)]
    R = [max(0, round(C_REF/x)) for x in P]
    fast = set(i for i in range(N) if P[i] <= 11)
    inn=[]
    for i in range(N):
        pool = sorted(fast) if (cfg.get("cluster") and i in fast) else list(range(N))
        cand = [j for j in pool if j != i]
        inn.append(rnd.sample(cand, min(K[i], len(cand))))
    ent = list(range(N)) if cfg.get("all_ent") else rnd.sample(range(N), cfg.get("entries", 5))
    lis=[[] for _ in range(N)]
    for i in range(N):
        for j in inn[i]: lis[j].append(i)
    order=sorted(range(N), key=lambda i: P[i])
    sync=[order[int(len(order)*q)] for q in QTY]
    return dict(K=K,P=P,R=R,inn=inn,lis=lis,ent=ent,fast=fast,sync=sync)

def run(cfg, rounds=10000, op=None, M=1, cap=2000):
    g = make(cfg)
    cnt=[0]*N; ref=[0]*N; fn=[0]*N; slot=[[] for _ in range(N)]
    last=[None]*N; gaps=[[] for _ in range(N)]
    poolcaused=0; aval=[]; hits=0; mainseg=[]; ent=set(g["ent"])
    def main_slot():
        s=set(mainseg)
        for i in g["sync"]: s.update(slot[i])
        return s
    cap_i = ([max(1, round(M*(x/47)**3)) for x in g["P"]] if cfg.get("byp") else [M]*N)
    def compress(inp, v=-1):
        m = cap_i[v] if v >= 0 else M
        if not inp: return []
        if op=="retell": return [max(inp)]
        if op=="abstract":
            best={}
            for f in inp: best[int(S.C[f][0])]=max(best.get(int(S.C[f][0]),-1), f)
            return sorted(best.values())[-m:]
        return sorted(inp)[-m:]
    for r in range(1, rounds+1):
        mainseg=(mainseg+[r])[-3:]
        ev=[(e,"main") for e in g["ent"]]; t=0; per=0
        while ev and t<cap:
            t+=1; fires=[]
            for v,src in ev:
                if r<ref[v]: continue
                cnt[v]+=1
                if cnt[v]>=g["P"][v]:
                    cnt[v]=0; ref[v]=r+1+g["R"][v]; fires.append(v); fn[v]+=1; per+=1
                    if src=="pool": poolcaused+=1
                    if last[v] is not None: gaps[v].append(r-last[v])
                    last[v]=r
            if op:
                for v in fires:
                    inp=set()
                    for j in g["inn"][v]: inp.update(slot[j])
                    if v in ent: inp.update(main_slot())
                    slot[v]=compress(inp, v)
            ev=[(v,"pool") for u in fires for v in g["lis"][u]]
        if t>=cap: hits+=1
        aval.append(per)
    tau=[float(np.mean(x)) for x in gaps if len(x)>=3]
    out=dict(f=round(sum(aval)/rounds,2), cover=sum(1 for x in fn if x),
             rho=round(poolcaused/max(1,sum(fn)),3),
             tau=(round(min(tau),1),round(float(np.median(tau)),1),round(max(tau),1)) if tau else None,
             amax=max(aval), hits=hits, fires=sum(fn), slot=slot, mainseg=mainseg, g=g)
    return out

def content_metrics(d, rounds, op, M):
    g=d["g"]; slot=d["slot"]; sync=g["sync"]
    window=set(d["mainseg"])
    for i in sync: window.update(slot[i])
    lens=[len(s) for s in slot if s]; uniq=len(set(tuple(s) for s in slot))
    vec={}
    for i,s in enumerate(slot):
        v=np.zeros(S.V,dtype=np.float32)
        for f in s: v[S.C[f]]=S.IDF[S.C[f]]
        n=np.linalg.norm(v)
        if n>1e-9: vec[i]=v/n
    vecs=vec
    if len(vec)>1:
        ks=sorted(vec); Mx=np.stack([vec[k] for k in ks]); sim=Mx@Mx.T
        sm=sim[np.triu_indices(len(vecs),1)]
        coll=(round(float(sm.mean()),3), round(float(sm.std()),3))
    else: coll=(0.0,0.0)
    rnd=random.Random(99); hist=list(range(1,rounds+1))
    pick=rnd.sample(hist,200)
    kept=[f for f in pick if f in window]
    kept_t=[f for f in pick if any(int(S.C[f][0])==int(S.C[x][0]) for x in window)]
    topics=len({int(S.C[x][0]) for x in window if x<=rounds})
    age=[rounds-f for f in kept]
    where={}
    for i,s in enumerate(slot):
        for f in s: where.setdefault(f,i)
    cand=[(a,b) for a,b in zip(rnd.sample(hist,1500), rnd.sample(hist,1500)) if a!=b and a in where and b in where][:300]
    fid=0.0
    if len(cand)>30:
        truth=np.array([S.cos_idf(a,b) for a,b in cand])
        got=np.array([float(vec[where[a]] @ vec[where[b]]) for a,b in cand])
        if truth.std()>1e-9 and got.std()>1e-9: fid=float(np.corrcoef(truth,got)[0,1])
    return dict(avglen=round(float(np.mean(lens)),2) if lens else 0.0, uniq=uniq,
                coll=coll, fid=round(fid,3), kept=len(kept), topic=len(kept_t), topics=topics, n=len(pick),
                age=(min(age),int(np.median(age)),max(age)) if age else None,
                wsize=len(window), wfacts=len([x for x in window if x<=rounds]))

if __name__=="__main__":
    print("=== Sim A｜掩码态动力学（10000 轮，N=400，槽空、零 LLM 调用）===")
    cfgs=[("SPEC 原样(随机,入口5)",dict()),("K=3",dict(K=3)),("p 均匀=22",dict(p_uniform=22)),
          ("低阈23% 撒开",dict(p_fast=0.23)),("低阈23% 聚集",dict(p_fast=0.23,cluster=True)),
          ("入口1",dict(entries=1)),("入口20",dict(entries=20)),
          ("主广播全部400",dict(all_ent=True)),
          ("主广播400 低阈聚集",dict(all_ent=True,p_fast=0.23,cluster=True))]
    print(f"{'配置':<20}{'放电/轮':>7}{'覆盖':>8}{'ρ分支比':>8}{'τ最小/中/最大':>20}{'雪崩max':>8}{'爆轮':>5}")
    for name,c in cfgs:
        d=run(c); tau="%s/%s/%s"%d["tau"] if d["tau"] else "—"
        print(f"{name:<20}{d['f']:>7}{d['cover']:>4}/{N}{d['rho']:>8}{tau:>20}{d['amax']:>8}{d['hits']:>5}")
    print("\n=== Sim B｜符号槽（3000 轮；算子只是代理，不是 LLM）===")
    print(f"{'算子':<9}{'M':>3}{'槽长':>6}{'不同槽':>7}{'塌缩 均值/σ':>14}{'结构保真':>8}{'事实':>9}{'主题':>6}{'年龄 老/中/新':>14}{'窗口':>6}{'主题数':>6}")
    for op in ("retell","union","abstract"):
        for M,byp in ((1,False),(10,False),(10,True),(30,True)):
            d=run({"byp":byp}, rounds=3000, op=op, M=M)
            m=content_metrics(d, 3000, op, M)
            age="%d/%d/%d"%m["age"] if m["age"] else "—"
            print(f"{op:<9}{M:>3}{m['avglen']:>6}{m['uniq']:>7}{str(m['coll']):>14}{m['fid']:>8}"
                  f"{m['kept']:>5}/{m['n']}{m['topic']:>6}{age:>14}{m['wsize']:>6}{m['topics']:>6}")
