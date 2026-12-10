"""G scan: does the window write actually drive the pool?

Isolates the injection amplification G = N/n. The pool is driven only by
the window write (no external entries), so the dependence on G is visible.
A realistic background would raise the floor, not remove the sensitivity.

Metrics per round:
  fire_frac -- fraction of the n window slots that fire as a result
  iou       -- IoU(window_t, fired_t); the window "lands" if close to 1
"""
import sys, os, numpy as np
from core import Pool

N = 320
n = 7


def run(G, rounds=300, lam=1.0, tau=6.0):
    p = Pool()
    p.awake(rounds=60)                 # develop realistic counters
    t0 = p.T
    h = np.zeros(N)
    fire_frac, iou_rows = [], []
    for r in range(rounds):
        t = t0 + 1 + r
        s = np.array([p.cnt[i] / p.P[i] if t >= p.ref[i] else 0.0 for i in range(N)])
        h = h + (s - h) / tau
        e = s - h
        w = np.argsort(-(s + lam * e))[:n]

        for i in w:                    # write = inject G into the window slots
            if t < p.ref[i]:
                continue
            p.cnt[i] += G

        fired = set()
        for i in range(N):             # fire everything that crossed
            if t >= p.ref[i] and p.cnt[i] >= p.P[i]:
                p.cnt[i] = 0
                p.ref[i] = t + max(0, round(p.C / p.P[i]))
                fired.add(i)
        cur = list(fired)              # cascade
        while cur:
            nxt = []
            for u in cur:
                for v in p.lis[u]:
                    if t < p.ref[v]:
                        continue
                    p.cnt[v] += 1
                    if p.cnt[v] >= p.P[v]:
                        p.cnt[v] = 0
                        p.ref[v] = t + max(0, round(p.C / p.P[v]))
                        nxt.append(v)
            cur = nxt

        inter = len(set(w) & fired)
        fire_frac.append(inter / n)
        iou_rows.append(inter / len(set(w) | fired) if fired else 0.0)
    return dict(fire=np.mean(fire_frac), iou=np.mean(iou_rows),
                fire_last=np.mean(fire_frac[-60:]), iou_last=np.mean(iou_rows[-60:]))


if __name__ == "__main__":
    print(f"G = N/n = {N / n:.1f};  window n = {n}")
    print(f"{'G':>6}{'fire':>8}{'IoU':>8}{'fire(末60)':>12}{'IoU(末60)':>11}")
    for G in (1, 5, 22, 45, 90):
        r = run(G)
        print(f"{G:>6}{r['fire']:>8.2f}{r['iou']:>8.2f}{r['fire_last']:>12.2f}{r['iou_last']:>11.2f}")
