"""判据流（冻结）：频率分层的稀疏超维向量流。

一条事实 = {主题, 属性, 值} 三个概念维（V=4096 稀疏）
  0..23    主题维   Zipf(0.8)   df 最高 1860 / 最低 186
  24..39   属性维   近均匀      df ~600
  40..4095 值维     Zipf(0.9)   多数 df=1（几乎唯一）
波峰 5%：冷门主题(rank>=16) + 冷门属性(末4) + 全新值

两层相似度（都用来当判据）：
  Jaccard   主题层（结构性）   同主题 0.35 / 无关 0.02
  IDF 加权  实例层（特异性）   同值 0.13 / 无关 0.00

判据：
  structure_fidelity(pred)  = corr(池子给出的相似度, 真值相似度)
  collapse(pred)            = 池子里所有槽两两相似度的均值（接近 1 = 塌缩）
  spread(pred)              = 上述分布的标准差（低 = 没区分度）
"""
import os
import numpy as np

_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "stream.npz")
_d = np.load(_PATH)
C      = _d["C"]          # (T,3) int16  每条事实的三个概念 id
PEAKS  = _d["peaks"]      # (T,)  int8
IDF    = _d["idf"]        # (V,)  float32
DF     = _d["df"]         # (V,)  int32
TOPIC  = _d["TOPIC"]; ATTR = _d["ATTR"]; VALUE = _d["VALUE"]
V, T = int(_d["meta"][0]), int(_d["meta"][1])
N_TOPIC, N_ATTR = int(_d["meta"][2]), int(_d["meta"][3])

def vec(i):
    """第 i 条事实的稀疏向量（稠密返回，已乘 IDF）"""
    v = np.zeros(V, dtype=np.float32)
    v[C[i]] = IDF[C[i]]
    return v

def jaccard(i, j):
    """主题层：概念集合的 Jaccard"""
    a, b = set(C[i].tolist()), set(C[j].tolist())
    return len(a & b) / len(a | b)

def cos_idf(i, j):
    """实例层：IDF 加权余弦"""
    a, b = vec(i), vec(j)
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(a @ b / (na * nb)) if na > 1e-9 and nb > 1e-9 else 0.0

def is_peak(i):
    return bool(PEAKS[i])

def sample_pairs(n=2000, seed=0):
    rng = np.random.default_rng(seed)
    a = rng.integers(0, T, n); b = rng.integers(0, T, n)
    m = a != b
    return a[m], b[m]

def structure_fidelity(pred, n=2000, seed=0, level="idf"):
    """pred(i,j) -> 池子给出的相似度；返回与真值的 Pearson 相关"""
    a, b = sample_pairs(n, seed)
    truth = np.array([(cos_idf if level == "idf" else jaccard)(i, j) for i, j in zip(a, b)])
    got = np.array([pred(i, j) for i, j in zip(a, b)])
    if truth.std() < 1e-9 or got.std() < 1e-9:
        return 0.0
    return float(np.corrcoef(truth, got)[0, 1])

def collapse(sim_matrix):
    """sim_matrix: (m,m) 池子槽之间的相似度；返回上三角均值与标准差"""
    m = sim_matrix.shape[0]
    iu = np.triu_indices(m, 1)
    v = sim_matrix[iu]
    return float(v.mean()), float(v.std())

if __name__ == "__main__":
    print("流：V=%d T=%d 主题%d 属性%d 波峰%d(%.1f%%)" % (V, T, N_TOPIC, N_ATTR, PEAKS.sum(), 100 * PEAKS.mean()))
    a, b = sample_pairs(3000)
    same_topic = np.array([bool(set(C[i]) & set(C[j]) & set(TOPIC)) for i, j in zip(a, b)])
    same_val   = np.array([bool(set(C[i]) & set(C[j]) & set(VALUE)) for i, j in zip(a, b)])
    jac = np.array([jaccard(i, j) for i, j in zip(a, b)])
    cod = np.array([cos_idf(i, j) for i, j in zip(a, b)])
    for name, m in (("无关", ~(same_topic | same_val)), ("同主题", same_topic & ~same_val), ("同值", same_val)):
        if m.sum() > 10:
            print("  %-6s n=%4d  Jaccard %.2f  IDF %.2f" % (name, m.sum(), jac[m].mean(), cod[m].mean()))
    print("自检：structure_fidelity(真值自身) = %.3f" % structure_fidelity(cos_idf, n=300))
