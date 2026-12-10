# The working-memory window is inertial extrapolation, not surprise

**seeker-ta**

December 2026 · <https://github.com/seeker-ta/xiaoyi-pool>

## Abstract

A threshold-based pool network keeps a small working-memory window as an interface to a large, homogeneous population of leaky accumulators. We show that this window is naturally written as `w = s + λ·e`, where `s` is the current firing-progress observable and `e = s − h` is the perturbation value of a first-order lag `h`. We argue this is an **inertial extrapolation**: it reproduces the pool's next state within its coherence time, and it does not predict, evaluate, or gate content. The "surprise" construct currently used to describe working-memory updating reduces, at the read–write layer, to a velocity term; at the weight-learning layer it retains content. We state the minimal model, its boundaries, a small numerical check (cosine alignment .971→.986 at δ=2, .781→.853 at δ=6, .376→.462 at δ=12), and the exact conditions under which the claim fails.

**Position.** The claim does not depend on this particular pool. Any system that (i) reads at `t` and writes at `t+δ`, and (ii) keeps a first-order lag of its own observable, exhibits the same window: a few steps of anticipation, not prediction. The pool below is an instance, not the argument.

## 1. The model

**Pool.** N = 320 threshold nodes, homogeneous. Each node accumulates citations in its own counter, emits when `cnt ≥ p`, enters a refractory period `R`, and overwrites its single slot. There are no special layers.

**Window.** The main window is 3 own recent rounds plus `n` mirror segments (n = 7). At each step:

- `s` — firing progress `cnt/p` for non-refractory nodes;
- `h` — first-order lag of `s`;
- `e = s − h` — the perturbation value: how far the pool has just been pushed;
- `w = top_n(s + λ·e)` — the window, as a write, with injection amplification `G = N/n`.

At λ = 1 this is the classical spring `2s − h`. It is valid only on pools where read and write come in pairs.

**No gate.** Whether to write is decided by the cortex (citation-driven edge rewiring), not by the hippocampus. The hippocampus sets no write gate, no surprise detector, no priority, no archival layer.

## 1.1 The physics of the lead

The window is a **time-shifted copy**: `w(t) ≈ s(t+Δ)`. Newtonian mechanics suffices — copy the structure and let the copy run a few steps early; information is carried by the structure, so copying the structure copies the future, with no inference and no model.

Relativity is the language for "earlier", not the mechanism. Two identical clocks at different gravitational potentials run at different rates, `Δt/t = ΔΦ/c²`; the clock at higher potential is ahead. That gives "a few steps into the future" a well-defined metric — and a bound: the copy leads only while the two stay in step. The lead itself is Newtonian.

## 2. Reading the literature

| Claim in the literature | What it maps to here |
|---|---|
| Working memory has limited capacity | The window is an **interface, not a store**: only the n slots needed for the next step |
| Predictive coding / position | `e` is a **velocity term**; finite differences, no dynamics fitting |
| Surprise / salience | Large `e` only says the pool was pushed; no gate; surprise retains content only at the weight-learning layer |

In one sentence: **`e` is velocity; the window is inertial extrapolation.** Renaming velocity "surprise" and learning a gate for "should I update" amounts to bolting a learned brake onto an inertial frame — but nobody is driving, so the window only needs to keep moving by inertia.

"Surprise" is not empty in the weight-learning layer: prediction error does drive updates there. It degenerates into velocity at the read–write layer of working memory, where a free inertial extrapolation has been packaged as a learned causal inference.

## 3. Boundaries

The claim is stated to make the failure modes explicit.

1. **Hidden velocity.** `h` measures `s`. If the driving state is not observable in `s`, then `e` is not a speed term but a delayed one — the model is mis-specified.
2. **Regime switching.** Two inertial frames cannot be represented by one `h`; a single window then tracks neither.
3. **Noise.** In a high-dimensional noisy readout, `h` itself needs an estimator; λ should shrink toward 0, becoming a pass-through of the current reading.
4. **Coherence time.** Anticipation is exact only while the copy and the pool stay in step; beyond that horizon the equivalence breaks and anticipation degrades into guesswork. The horizon is set by the pool's dynamics, not by an arbitrary constant.
5. **λ has a closed-form anchor.** If `h` is a first-order filter `h ← h + (s−h)/τ` (gain `α = 1/τ`), then on a sweep `e_∞ = k(1−α)/α` and `w = s + c_n·e` with `c_n = n·α/(1−α)` reproduces `s(t+n)` exactly in steady state (`exp/leaky_closed_form.py`). With τ=6 this gives λ = 0.4 / 1.2 / 2.4 for δ = 2 / 6 / 12, against 0.5 / 1.5 / 3 fitted in the minimal rig — a constant ratio of 1.25, i.e. an effective α≈0.2. So measure α (one number), not λ. The mass-ratio form `2m_s/(m_s+m_h)` remains a separate hypothesis.

## 4. Minimal numerical check

`exp/mini_snn.py`: 320 tuning units, delayed clean truth, cosine alignment between `w(t)` and `s(t+δ)`.

| delay δ | read `s` only | window with `e` |
|---|---|---|
| 2 | .971 | .986 |
| 6 | .781 | .853 |
| 12 | .376 | .462 |

Caveat: the rig only shows that carrying `e` beats reading `s` alone. The λ it sweeps is fitted to the alignment metric; it does not test the closed-form anchor above and does not give the real pool's λ magnitude.

### Ablation: is a surprise gate necessary?

`exp/ablation_logp.py` (same rig, δ=6). A "surprise event" is `|e|` above its 80th percentile on the training half; a gated window updates only when such an event fires, a weighted one scales the lead by `|e|/q90`. A supervised linear map `(s, e) → s(t+δ)` is included as a control.

| condition | cos@320 | cos@top-7 |
|---|---|---|
| read `s` only | .781 | .975 |
| inertial `w = s + 1.5·e` | .853 | .983 |
| + surprise gate (`|e| > q80`) | .674 | .940 |
| + surprise weighting | .837 | .983 |
| learned map (control) | .999 | 1.000 |

The gate freezes the window on 80% of test steps and costs about 0.18 in alignment: adding "surprise" to an inertial window is not a refinement, it is a large loss. Reweighting by surprise magnitude is indistinguishable from the fixed window. The learned map is a control on task difficulty, not a competitor — it says the toy dynamics are easy to fit, so the mechanism's value is not accuracy but that it needs no fitting at all.

## 5. What to measure, and how to falsify

- **Measure δ first** (read–write delay). Window turnover above ~50% basically means δ is misestimated; λ is not decided by tuning.
- **Steady state**: with the prefrontal source off, `e`'s mean should be zero — a statistical statement, not a gate. The pool's own micro-perturbations are absorbed by `h`; only the mesoscale push from the prefrontal source displaces the equilibrium.
- **Prediction vs. anticipation**: the model requires only that the window be a time-shifted copy, `w(t) ≈ s(t+Δ)`. Any experiment that shows the window extrapolating non-inertially, or that shows a learned gate is necessary, falsifies the account.
- **Dream**: movement of the window without input is the prefrontal push itself, not retrieval.

## 6. Reproducibility

Code and documents: `core.py`, `hippo.py`, `exp/mini_snn.py`, `SPEC.md`, `HANDOFF.md`, `HIPPOCAMPUS.md` (Chinese), `HIPPOCAMPUS.en.md` (this text in full). The SPEC's prohibitions apply unchanged: no write gate, no surprise gate, no content gate, no priority, no indexing, no archival layer.

## In the author's words

> 如果一定要说他预测未来，那一起看广义相对论吧。— seeker-ta

("If you insist that it predicts the future, then let us look at general relativity together." — the author's phrasing, kept verbatim.)

## References

1. R. Landauer, "Irreversibility and heat generation in the computing process," *IBM Journal of Research and Development* 5(3): 183–191, 1961.

> **Acknowledgement.** DeepSeek Harness (AI agent, deepseek-flash) drafted this text and prepared the numerical tables under the author's direction; all claims are the author's and were checked against the repository scripts. Under arXiv policy the AI assistant is not listed as an author; responsibility for every claim rests with the author.
