# -*- coding: utf-8 -*-
"""leaky_closed_form.py — 单参数漏积分器的闭式锚点（修正版）

来源：青空（GLM）2026-12-10 的 leaky_demo.py 思路。
本文件两处修正：
  1. 原实现 h[t] = (1-α)h[t-1] + α·s[t-1] 滞后了一步，而闭式 c_n = n·α/(1-α)
     是按 h[t] = (1-α)h[t-1] + α·s[t] 推的；改回 s[t]，闭式才成立。
  2. 原脚本打印的“理论值”与实现错配（e 收敛到 k/α 而不是 k(1-α)/α），此处显式对照。

依赖：numpy。跑法：python exp/leaky_closed_form.py
"""
import numpy as np


def h_lagged(s, a):
    """原代码：参考帧用上一拍的 s（滞后一步）"""
    h = np.zeros_like(s)
    for t in range(1, len(s)):
        h[t] = (1 - a) * h[t - 1] + a * s[t - 1]
    return h


def h_nolag(s, a):
    """修正：h <- h + (s-h)*a，即 (1-a)h + a·s[t]"""
    h = np.zeros_like(s)
    for t in range(1, len(s)):
        h[t] = (1 - a) * h[t - 1] + a * s[t]
    return h


def main():
    a = 0.3
    k = 0.1
    T = 3000
    s = k * np.arange(T, dtype=float)

    e_lag = s - h_lagged(s, a)
    e_no = s - h_nolag(s, a)
    print(f"[斜坡] 原实现 e -> {e_lag[-1]:.4f}   (k/α = {k / a:.4f})")
    print(f"[斜坡] 修正后 e -> {e_no[-1]:.4f}   (k(1-α)/α = {k * (1 - a) / a:.4f})")

    # 稳态下 c = α/(1-α) 精确预测下一步
    c = a / (1 - a)
    w = s + c * e_no
    err = np.max(np.abs(w[500:-1] - s[501:]))
    print(f"[斜坡] 稳态 s + c·e vs s(t+1) 最大误差 = {err:.2e}")

    # 对一般提前步数 n：c_n = n·α/(1-α) 在斜坡上精确等于 s(t+n)
    n = 6
    cn = n * a / (1 - a)
    err_n = np.max(np.abs((s + cn * e_no)[500:-n] - s[500 + n:]))
    print(f"[斜坡] n={n}: c_n={cn:.3f}  误差 = {err_n:.2e}")

    # 与 mini_snn 拟合值对照：τ=6 -> α=1/6
    print("\n[锚点] λ = δ·α/(1-α)，τ=6（α=1/6）时：")
    alpha = 1.0 / 6.0
    fitted = {2: 0.5, 6: 1.5, 12: 3.0}
    for delta in (2, 6, 12):
        lam = delta * alpha / (1 - alpha)
        print(f"  δ={delta:2d}  公式 λ={lam:.2f}   mini_snn 拟合 λ*={fitted[delta]:.2f}")
    print("  比值恒 1.25 → 有效 α≈0.2；换 α=0.2 时公式给出 0.5/1.5/3.0")


if __name__ == "__main__":
    main()
