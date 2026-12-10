"""Ablation against surprise (-log p) gating / weighting, on the same rig as
exp/mini_snn.py ("读 s + n·e = 窗口"), delta=6.

Conditions
  1. read s only
  2. inertial window  w = s + λ·e
  3. inertial + surprise gate: window only updates when |e| exceeds its 80th
     percentile (a learned/detected "surprise" event), otherwise it is frozen
  4. inertial + surprise weighting: λ_eff = λ·|e|/q90 (trust velocity more when
     the surprise is large)
  5. learned predictor: least-squares map (s, e) -> s(t+delta), trained on the
     first half, tested on the second.  This is the analogue of training a
     log-p model to predict the next state.

Run:  python exp/ablation_logp.py
"""
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mini_snn import simulate, cos, N  # noqa: E402

delta = 6
lam = 1.5
n_slots = 7

S, O, H = simulate(steps=4000, noise=0.0, seed=0)
E = O - H
T = len(S)

train = slice(400, 2200)
test = slice(2200, T - delta)

# 3) surprise gate
m = np.abs(E[train]).max(axis=1)
thr = np.quantile(m, 0.80)

W_gate = np.zeros((T, N))
prev = O[0] + lam * E[0]
for t in range(T):
    if np.abs(E[t]).max() > thr:
        prev = O[t] + lam * E[t]
    W_gate[t] = prev

# 4) surprise weighting
q = np.quantile(m, 0.90) + 1e-9
W_sw = O + lam * E * np.minimum(np.abs(E) / q, 2.0)

# 5) learned predictor (s, e) -> s(t+delta)
X = np.concatenate([O, E], axis=1)
mean = X[train].mean(0)
Xc = (X - mean)[train][:-delta]
Yc = S[train][delta:] - S[train][delta:].mean(0)
Wm = np.linalg.lstsq(Xc, Yc, rcond=None)[0]
ol = (X[test] - mean)[:-delta]
W_learn = ol @ Wm + S[train][delta:].mean(0)

target = S[test][delta:]

def score(W):
    vals = [cos(w, t) for w, t in zip(W, target)]
    return float(np.mean(vals))

sel = [np.argsort(-np.abs(E[t]))[:n_slots] for t in range(T)]

W_learn_full = np.zeros((T, N))
mean_y = S[train][delta:].mean(0)
W_learn_full[test.start:test.stop - delta] = W_learn

def score_full(Wf):
    vals = [cos(Wf[t], S[t + delta]) for t in range(test.start, test.stop - delta)]
    return float(np.mean(vals))

def score_full_slots(Wf):
    vals = [cos(Wf[t][sel[t]], S[t + delta][sel[t]])
            for t in range(test.start, test.stop - delta)]
    return float(np.mean(vals))

rows = []
for name, Wf in [
    ("read s only", O),
    ("inertial w = s + 1.5·e", O + lam * E),
    ("inertial + surprise gate (|e|>q80)", W_gate),
    ("inertial + surprise weighting", W_sw),
    ("learned predictor (least squares)", W_learn_full),
]:
    rows.append((name, score_full(Wf), score_full_slots(Wf)))

print(f"delta={delta}  test steps={test.stop - test.start - delta}")
print(f"{'condition':40s} {'cos@320':>8s} {'cos@top7':>9s}")
for name, c1, c2 in rows:
    print(f"{name:40s} {c1:8.3f} {c2:9.3f}")

frozen = np.mean(np.abs(E[test][:-delta]).max(axis=1) <= thr)
print(f"\ngate freezes the window on {frozen * 100:.0f}% of test steps")
print(f"read s only baseline   cos@top7 = {rows[0][2]:.3f}")
