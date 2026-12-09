"""重放增益扫描：p_eff = pscale×p 时，一趟重放会不会级联、级联多大、会不会永不熄。

这是"无输入重放"能不能成立的分水岭：pscale=1 什么都不响，pscale=0.2 整池自激。
"""
import sys, os, numpy as np, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dyn_spec import make, N

CAP = 1500

def one(g, seeds, pscale, cap=CAP):
    ref=[0]*N; cnt=[0]*N; hits=[0]*N; fired=set(); touched=set(); t=0
    PE=[max(1, round(pscale*x)) for x in g["P"]]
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
    return len(fired), len(touched), t, max(hits), sum(1 for h in hits if h>=2)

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
    print("热集 %d/%d｜K 均值 %.1f｜p 均值 %.1f" % (len(seeds), N, np.mean(g["K"]), np.mean(g["P"])))
    print(f"\n{'pscale':>7}{'fires':>7}{'touched':>8}{'趟长(跳)':>9}{'最大回响':>9}{'≥2次节点':>9}{'是否熄':>7}")
    for ps in (1.0,0.7,0.5,0.4,0.35,0.3,0.25):
        t0=time.time(); r=one(g,seeds,ps)
        print(f"{ps:>7}{r[0]:>7}{r[1]:>8}{r[2]:>9}{r[3]:>9}{r[4]:>9}{"熄" if r[2]<CAP else "不熄":>7}  {time.time()-t0:.1f}s", flush=True)
