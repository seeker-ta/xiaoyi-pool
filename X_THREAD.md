# X thread — drafts

Concept DOI: 10.5281/zenodo.25026436 (latest version: v1.0.3, 10.5281/zenodo.25026541)
Repo: https://github.com/seeker-ta/xiaoyi-pool
Figure: `paper/fig-pendulum.png`

## English (primary)

**1/7**
Working memory does not predict the future. It anticipates it — and that difference kills the "surprise" story.

**2/7**
In our model the window is just `w = s + λ·e`: `s` is the pool's state right now, `h` its first-order lag, `e = s − h` is the perturbation — a velocity. Window = now + a few steps of that velocity. Inertia, not inference.

**3/7**
"Surprise" is large prediction error. But at the read–write layer of working memory, prediction error *is* velocity. Learning a gate for it is bolting a learned brake onto an inertial frame — and nobody is driving.

**4/7**
Anticipation needs no learning: the window is a copy of the same dynamics in a lighter body, so it arrives a few steps early. A prediction needs inference; the hippocampus doesn't do inference — it can't.

**5/7**
What falls out for free: anticipation of a few steps; capacity is an interface, not a store; the window is a write with gain N/n. No training, no gate, no archival layer.

**6/7**
How to kill the claim: show a window that extrapolates non-inertially, or a learned gate that is actually necessary. Boundaries are listed, not hidden: hidden velocity, regime switching, noise, coherence time.

**7/7**
Technical note, code, and the boundaries: https://doi.org/10.5281/zenodo.25026436
If you insist it predicts the future — let's look at general relativity together.

## 中文备选

**1/7**
工作记忆不预测未来，它只是提前。这个区别一划出来，"惊奇度"那套说法就塌了。

**2/7**
窗口就是 `w = s + λ·e`：`s` 是池子的当下，`h` 是一阶滞后，`e = s − h` 是扰动值。速度往前带几步，仅此而已。

**3/7**
"惊奇"是预测误差很大。可到了工作记忆的读写层，预测误差就是速度。给速度再学一个"该不该写"的门，等于给惯性系装一个学出来的刹车——而这里没人开车。

**4/7**
提前不需要学习：窗口就是同一套动力学放进一个更轻的副本，所以它先到几步。预测要推演；海马体不推演，它也做不到。

**5/7**
顺带解释掉的：只提前几步；容量是接口不是仓库；窗口是写，增益 N/n。不训练、不设门、不加归档层。

**6/7**
怎么证伪：找到一个非惯性外推的窗口，或者证明那个门是必需的。边界都写出来了：速度不可观测、多惯性系、噪声、相干时间。

**7/7**
技术报告、代码和边界：https://doi.org/10.5281/zenodo.25026436
如果一定要说它预测未来，那一起看广义相对论吧。

## Posting notes

- Attach `paper/fig-pendulum.png` to tweet 2.
- Tweet 7 is the link tweet; X may down-rank external links, so post 1–6, then the link in a reply.
- Pin tweet 1.
- Hashtags (optional, keep minimal): #neuroscience #workingmemory
