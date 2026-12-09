# -*- coding: utf-8 -*-
"""
mini_snn.py —— 按"扰动值 + 主窗口 = s + n·e"改写的最小版本。

概念（用户版）：
  s = 当前被扰动后的池子状态
  h = 池子的一阶滞后          h <- h + (s-h)/tau
  e = s - h                   扰动值
  w = s + n*e                 工作记忆窗口

这里的池子：
  320 个调谐单元，状态 s 是这 320 个读数；潜变量沿一个圆缓慢漂移（有稳定的速度），
  所以"往前带一点"的窗口在写/用时刻（t+delta）能对上真实状态。
  没加不应期——你们池子本来就是阈值触发、非脉冲，所以这不算偏离；要脉冲版另说。

检验：
  1) 余弦对齐度：w(t) 与真实 s(t+delta) 的相似度，对比 s(t)（当前窗）、h(t)（滞后窗）；
  2) 最优 n 是否 ≈ delta/tau（要提前看多远 / 池子时间常数）；
  3) 读数噪声变大（质量差）时，最优 n 怎么变；
  4) 只留 7 个槽（小瓶口，按 |e| 挑）时，对齐度还剩多少。
"""
import numpy as np

N = 320
TAU = 6.0
SIGMA = 0.18
OMEGA = 0.03


def simulate(steps=4000, tau=TAU, noise=0.0, seed=0):
    rng = np.random.default_rng(seed)
    dirs = rng.normal(size=(N, 2))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)

    S = np.zeros((steps, N))      # 干净真值
    O = np.zeros((steps, N))      # 带噪声观测 = s
    H = np.zeros((steps, N))      # 一阶滞后 h
    h = np.zeros(N)

    for t in range(steps):
        theta = np.array([np.cos(OMEGA * t), np.sin(OMEGA * t)]) + 0.01 * rng.normal(0, 1, 2)
        d = dirs - theta
        s = np.exp(-(d ** 2).sum(1) / (2 * SIGMA ** 2))
        o = s + noise * rng.standard_normal(N)
        h = h + (o - h) / tau
        S[t], O[t], H[t] = s, o, h
    return S, O, H


def cos(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def align(S, O, H, delta, n_grid, k_slots=None):
    sel = []
    for t in range(len(S) - delta):
        if k_slots:
            sel.append(np.argsort(-np.abs(O[t] - H[t]))[:k_slots])
        else:
            sel.append(None)

    def pick(v, idx):
        return v[idx] if idx is not None else v

    out = {}
    for n in n_grid:
        vals = []
        for t in range(len(S) - delta):
            w = O[t] + n * (O[t] - H[t])
            fut = S[t + delta]
            idx = sel[t]
            vals.append(cos(pick(w, idx), pick(fut, idx)))
        out[n] = np.mean(vals)
    base_s = np.mean([cos(pick(O[t], sel[t]), pick(S[t + delta], sel[t]))
                      for t in range(len(S) - delta)])
    base_h = np.mean([cos(pick(H[t], sel[t]), pick(S[t + delta], sel[t]))
                      for t in range(len(S) - delta)])
    return out, base_s, base_h


if __name__ == "__main__":
    n_grid = (0, 0.25, 0.5, 0.75, 1, 1.25, 1.5, 2, 2.5, 3, 4)
    print("== 对齐度：w(t) vs 真实 s(t+delta)（无噪声）==")
    S, O, H = simulate()
    for delta in (2, 6, 12):
        res, bs, bh = align(S, O, H, delta, n_grid)
        best = max(res, key=res.get)
        print(f"delta={delta:2d}  s={bs:.3f}  h={bh:.3f}  n*={best:<4g} P={res[best]:.3f}  "
              + " ".join(f"n{n:g}={res[n]:.3f}" for n in (0.25, 0.5, 1, 1.5, 2, 2.5, 3)))

    print("\n== 噪声（池子质量差）下的最优 n，delta=6 ==")
    for noise in (0.0, 0.01, 0.03, 0.1, 0.3):
        S, O, H = simulate(noise=noise)
        res, bs, bh = align(S, O, H, 6, n_grid)
        best = max(res, key=res.get)
        print(f"noise={noise:<5g} n*={best:<4g} P={res[best]:.3f}  s={bs:.3f}  h={bh:.3f}")

    print("\n== 小瓶口：只留 7 个槽（按 |e| 挑），delta=6、无噪声 ==")
    S, O, H = simulate()
    res, bs, bh = align(S, O, H, 6, n_grid, k_slots=7)
    best = max(res, key=res.get)
    print(f"top7  n*={best:<4g} P={res[best]:.3f}  s={bs:.3f}  h={bh:.3f}")
