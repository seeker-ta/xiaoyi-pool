# Designing the Hippocampus (Working-Memory Window)

> For peers: three sentences instead of grinding through the papers.
> One-line version — the working-memory window is not "remembering the past"; it is carrying the perturbation value a few steps forward so it is already standing where the next step will be.

---

## Three sentences

**1. Window = now + lead.**
`s` is the pool's reading at this moment, `h` is its first-order lag, and `e = s − h` is the **perturbation value** — how far the pool has just been pushed.
Window = `s + λ·e`. At λ=1 this is `2s − h`, valid only on pools where read and write come in pairs.

**2. λ is a function of the mass ratio, but its value is a hardcoded constant for now.**
Elastic collision gives `2m_s/(m_s+m_h)`. But the pool is 320 nodes and thousands of edges while the window is only 7 edges — a plain division is probably wrong, and a quadratic term may be involved. There is also a closed-form anchor: if `h` is a first-order filter (`h ← h + (s−h)/τ`, gain `α = 1/τ`), then on a sweep `e∞ = k(1−α)/α` and `λ = δ·α/(1−α)` reproduces `s(t+δ)` exactly (`exp/leaky_closed_form.py`). With τ=6 this gives 0.4/1.2/2.4 for δ=2/6/12, matching the fitted 0.5/1.5/3 up to a constant ratio (effective α≈0.2). So measure α — one number — rather than λ; the mass-ratio form remains a separate hypothesis.
The window is read at t and written at t+δ; reading only `s` would lag δ steps behind; carrying `e` closes that gap.

**3. The window is a write, not a read; narrow mouth, large body.**
n slots versus N nodes: events are only N/n of the volume; without amplification they push nothing.
Each slot injects `G = N/n` — a large body with a narrow mouth: whichever slot injects, that part rings. The window turns from an observer into a driver.

## Why this is not "those three papers"

| What the papers say | What it maps to here |
|---|---|
| Working memory has limited capacity | The window is an interface, not a store: only the n slots needed for the next step |
| Predictive coding / position | `e` is a velocity term; finite differences, no dynamics fitting |
| Surprise / salience | Large `e` only says the pool was pushed; whether to write is decided by the cortex (citation-driven); the hippocampus sets no gate |

Put plainly: **`e` is velocity; the window is inertial extrapolation.** Renaming velocity "surprise" and learning a gate for "should I update" amounts to bolting a learned brake onto an inertial frame — but nobody is driving; the window only needs to keep moving by inertia.

("Surprise" still has content in the weight-learning layer: prediction error does drive updates. But at the read-write layer of working memory it degenerates into velocity; a free inertial extrapolation got packaged as a learned causal inference.)

## Steady state and the prefrontal cortex

> Steady state: the pool's micro-perturbations have been absorbed by `h`, the mean of `e` is zero, the window degenerates to `s`, and the hippocampus is a pass-through. This is a statistical statement, not a gate.
> Prefrontal cortex: the only source that pushes the mean of `e` away from zero; it pushes the equilibrium point itself, and only the part `h` cannot follow enters `e`.

The order of reading is `h` before `e`: `h` averages each node's micro-jitter into "where the pool is going this round"; that part is booked in `h` and no longer enters `e`. So the hippocampus does not count the pool's interior; it counts only how far the prefrontal cortex has pushed the equilibrium. Without the prefrontal cortex the pool sits in steady state; with it, the window never stops moving — and that movement without input is the dream.

## The hippocampus does not predict the future

> Prediction needs inference: deriving an unoccurred state from the current one. Anticipation only needs replication: putting the same dynamics into a lighter copy and letting it run ahead.

The hippocampus does not predict and does not evaluate; it cannot. The window merely carries the pool's state a few steps forward along the same dynamics — not inference, replication. The copy is lighter, its clock runs faster, so it arrives first; and only within the coherence range — beyond it the equivalence breaks and anticipation degrades into guesswork.

If you insist it "predicts the future", I suggest looking at general relativity: the relation between mass and clock rate is the physical account of this "anticipation" — lighter clocks run faster. But that is still anticipation in the physical sense, not prediction in the computational sense.

## Minimal check (320 tuning units, `exp/mini_snn.py`)

| delay δ | read `s` only | window with `e` |
|---|---|---|
| 2 | .971 | .986 |
| 6 | .781 | .853 |
| 12 | .376 | .462 |

(This rig only shows "carrying `e` beats reading `s` alone"; the λ it sweeps is fitted to the alignment metric, it does not test the mass-ratio formula and does not give the real pool's λ magnitude.)

(Metric: cosine alignment between the window `w(t)` and the clean truth `s(t+δ)` δ steps later; n = 7 slots.)

## Implementation checklist

1. **Nodes**: threshold + refractory + one slot, homogeneous, no special layers.
2. **Window**: `top_n(s + λ·e)`; λ has a closed-form anchor from α and δ (the mass-ratio form remains a separate hypothesis), no sweeping or training.
3. **Amplification**: `G = N/n`, injection scaled by the cross-section ratio.
4. **No** write gate, surprise detector, priority, or archival layer (SPEC prohibitions unchanged).
5. **Measure δ first**: once δ exceeds the pool's memory length, no λ can save it.

## Pitfalls

See `HANDOFF.md`; the three easiest:

- Do not treat the hippocampus as the pool's own derivative: on a slow pool, `2s − s_prev` is just Poisson noise. Keep slow and fast apart — `h` is slow, `s` is fast.
- Replay seeds are a **sequence**, not a union; they do not accumulate across cycles.
- Window turnover above ~50% basically means δ is misestimated; measure δ first, λ is not decided by tuning.

## One sentence

> The pool was pushed; `e` records direction and force; the window stands ahead where it is about to fall. No learning, no gates, no retrieval.
