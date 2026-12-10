# 池子 · 一个不拟合动力学的记忆架构

> A memory architecture that never fits a dynamics model.
> 一个算子，一张图。前馈和递归是同一张图上的两种边。

> 只想看海马体怎么设计？三句话，[`HIPPOCAMPUS.md`](HIPPOCAMPUS.md)（English: [`HIPPOCAMPUS.en.md`](HIPPOCAMPUS.en.md)）。
>
> 技术报告 / 论文：[`PAPER.md`](PAPER.md) · [PDF](paper/hippocampus-window.pdf)。
> DOI: [10.5281/zenodo.25049536](https://doi.org/10.5281/zenodo.25049536)（最新版；概念 DOI [10.5281/zenodo.25026436](https://doi.org/10.5281/zenodo.25026436) 永远指向最新版本）

---

## 这不是什么

- 不是 RAG，没有向量库，没有检索
- 不是 Attention 的变体，没有权重矩阵
- 不是一个"框架"或"库"，它是一份可重跑的实验账本
- **没有任何一个数字是估的**——下面每张表都能用 `python core.py` 重跑

## 这是什么

一个由 N 个节点组成的稀疏图。每个节点一个槽，一个阈值，一个不应期。节点放电时读自己的关联集，写一条压缩后的推断覆盖自己的槽。

在此基础上加了三样东西：

| 机制 | 一句话 |
|---|---|
| **hop** | 每条内容带一个"离原文几跳"的号。压缩才 +1，复述不升，满 10 次锁定 |
| **扰动窗口** | 窗口 = `s + λ·e`。`s` 是当下，`h` 是一阶滞后，`e = s − h` 是扰动值；λ 先写死为常数（质量比的函数，具体待实测）；λ=1 时就是 `2s − h` |
| **引用驱动建边** | 剪掉引用度最低的边，从引用度最高的下游成环接回来。总边数守恒 |

## 三个已经量出来的结论

**1. 放电率与节点数无关，只由驱动决定**

```
fires/轮 ≈ 驱动量 / (p − K)
```

N=320 和 N=40 都是 ~1.05 次/轮。变的只是"每个节点多久更新一次"（280 轮 vs 38 轮）。

**2. 巨环的相变在 K=1**

| K | 最大强连通分量 | 直径 |
|---|---|---|
| 1 | 9 / 400 (2%) | 2.2 |
| 1.2 | 224 (56%) | — |
| 2 | 314 (78%) | **9.3** |
| 10 | 400 (100%) | **4.0** |

K=1 时每个弱分量恰好一个环（functional graph）；K 一过 1 就出现巨核。**而 K=2 时链最长**——"稀疏造深度"这句话在这里有一个数了。

**3. 信息接上结构之后，结构才稳**

| 搬边规则 | 3 环数的时序（300 周期） | 极差 |
|---|---|---|
| 随机成环 | 7 4 5 10 2 11 | 9 |
| **引用驱动** | 12 10 9 9 9 9 | **3** |

同样是成环，接上引用之后它落在 9~10 就不动了——**结构有了吸引子**。

## 窗口是"写"不是"读"

7 个窗口位对 320 个节点，只占 2%。所以每个位必须按 $G = N/n$ 放大（瓶身/瓶口的截面比）。放大之后：

| 策略 | G=1 | G=5 | G=11 |
|---|---|---|---|
| 随机 | 0.060 | 0.242 | 0.452 |
| 进度 `cnt/p` | 0.278 | 0.466 | 0.674 |
| **窗口 `s + e`**（λ=1，即 `2·(cnt/p) − 上次`） | **0.287** | **0.489** | **0.710** |

（数字是"预测的 7 个位 vs 下一轮实际放电"的 IoU）

顺序在三档 G 上完全一致。而随机策略也跟着涨到 0.452——因为放大之后**注入哪个，哪个就响**，预言自我实现。

窗口因此从"观察"变成了"驱动"：7 个位真的能撬动全池。

## 为什么不用拟合动力学

`s` 和 `h` 不是函数，是**两张表**。`e` 是两张表逐格相减。代码就三行：

```python
prog[i] = cnt[i] / P[i] if 不在不应期 else 0      # 当下 s
e[i]    = prog[i] - h[i]                           # 扰动值
window  = 排序取前 n 的 (prog + lam*e)             # 往前带 λ 步
```

有限差分是动力学的零模型：不猜形状，只量坡度。`h` 是池子的一阶滞后，`s` 是当下，`e = s − h` 就是这一刻池子被推了多远——叫扰动值，不叫惊奇，也没有"该记新东西"的意思。它只有一个用法：**给窗口带路**。窗口在 t 读出、在 t+δ 才写，只读 `s` 就会落后 δ 步；把 `e` 带上，窗口就是个提前量。λ 先写死为常数（质量比的函数，具体待实测），不训练。λ=1 就是下面那张表测的特例。

## 怎么跑

```bash
pip install numpy
python core.py        # 冒烟测试：成环保核 / 随机拆核，约 1 分钟
python hippo_v2.py    # 窗口策略对比：随机 / 进度 / 扰动窗口
python exp/mini_snn.py  # 最小 SNN：验“窗口 = s + λ·e 在 δ 步后更准”（δ=6 时 .78 → .85）
cd exp && python kscan.py    # K 扫描：巨环相变
```

`stream.npz` + `stream.py` 是冻结的判据流（10000 条事实，24 主题 / 16 属性 / 4056 值，5% 波峰），两个必须在同一层。

## 还没验的

- **内容层整个没进来**。符号层里槽装的是 fact id，可以验结构和动力学，验不了"该记什么"
- 额前叶（原文席位选择）只有一个占位定义
- 17 条踩过的坑见 `HANDOFF.md`——那里比这份 README 有用

## English summary

A sparse threshold-network memory with the same operator at every node.
Three additions over a plain reservoir: **hop tags** (compression depth, locked after 10),
a **perturbation window** (`s + λ·(s−h)`, the readout carried forward by the read-write gap, λ a hardcoded constant for now, mass-ratio form TBD; `λ=1` is the `2s−h` spring), and
**citation-driven rewiring** (prune lowest-cited edge, regrow a cycle; edge count conserved).
All numbers in this repo are reproducible with `python core.py`; none are estimated.

## License

MIT
