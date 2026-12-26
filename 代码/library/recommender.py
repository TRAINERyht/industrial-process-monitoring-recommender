# -*- coding: utf-8 -*-
"""案例检索 + 相似度加权聚合推荐器（纯数值内核）。

链路：查询 39 维特征 -> 与案例库参考集算相似度 -> 取最相似 k 个案例
      -> 按相似度平方加权聚合 27 个模型历史 F1 -> 输出候选排序与相似案例。
LLM 不参与这一步，只在语义层做约束解析与解释。
"""
import re

import numpy as np

TOPK = 5
DEFAULT_K = 3
# 最近邻原始鲁棒距离阈值（越小越相似；TEP基础库 H 100 例留一分布的 p95≈4.9、p99≈5.6，
# 扩展库 175 例 p95≈5.8、p99≈9.0）。超过 warn 提示低置信，超过 reject 直接不推荐。
DEFAULT_WARN_DISTANCE = 6.0
DEFAULT_REJECT_DISTANCE = 9.0

# 形状类：曲线形态、相关结构、频带分布、内在维度
SHAPE_KEYS = [
    "k90_ratio", "corr_change", "ac1_tr", "ac1_te", "ac1_diff",
    "skew", "kurt", "corr_abs", "resid_energy",
    "acf2_tr", "acf5_tr", "acf10_tr", "acf2_te",
    "spec_ent_tr", "spec_dom_tr", "band_low_tr", "band_mid_tr", "band_high_tr",
    "spec_ent_te", "spec_dom_te", "band_low_te", "band_mid_te", "band_high_te",
]
# 强度类：漂移幅度、方差/分布变化、尺度
STRENGTH_KEYS = [
    "shift_norm", "shift_pc_frac", "shift_resid", "var_change",
    "iqr_tr", "spread90_tr", "iqr_te", "spread90_te",
    "ks_mean", "ks_max", "std_ratio", "drift_cusum",
]
# 规模类：不参与相似度（不同数据源变量数、采样长度不可比），仅留档
META_KEYS = ["logD", "logNte", "logNtr", "ratio"]


def family_of(name):
    for k in ("LagPCA", "PCA", "SFA", "analytic_ssa", "SSA", "CVA", "RobustCov", "MCUSUM"):
        if name.startswith(k):
            return {"analytic_ssa": "SSA", "analytic_ssa1": "SSA"}.get(k, k)
    return "other"


class CaseRecommender:
    """案例库检索推荐器。

    metric:
      euclid_robust  剔除 4 个规模特征，固定用归一化基准（默认 TEP H 100 例）的均值/标准差，
                     z 截断到 ±6 后算欧氏距离。跨过程、跨采样长度都稳，默认推荐。
      euclid         全 39 维标准化欧氏距离（只用库内参考集自身统计量），TEP 单库基线用。
      shape          形状(余弦) x 强度(距离衰减)
      supervised     从库内相对 F1 轮廓学逐特征权重（小库不建议）
    """

    def __init__(self, lib, k=DEFAULT_K, alpha=0.5, fit_idx=None,
                 metric="euclid_robust", norm_X=None, warn_distance=None, reject_distance=None):
        self.lib = lib
        self.k = int(k)
        self.alpha = alpha
        self.metric = metric
        self.warn_distance = float(DEFAULT_WARN_DISTANCE if warn_distance is None else warn_distance)
        self.reject_distance = float(DEFAULT_REJECT_DISTANCE if reject_distance is None else reject_distance)
        idx = {n: i for i, n in enumerate(lib["feats"])}
        self.si = np.array([idx[n] for n in SHAPE_KEYS if n in idx], dtype=int)
        self.ti = np.array([idx[n] for n in STRENGTH_KEYS if n in idx], dtype=int)
        all_idx = np.arange(len(lib["ids"]))
        self.lib_idx = all_idx if fit_idx is None else np.asarray(fit_idx, int)
        # 归一化基准：优先用外部固定参照（TEP H），否则用库内参考集自身
        base_X = lib["X"][self.lib_idx] if norm_X is None else np.asarray(norm_X, float)
        self.mu = base_X.mean(0)
        self.sd = np.maximum(base_X.std(0), 1e-9)
        self.use_idx = np.array([j for j, n in enumerate(lib["feats"]) if n not in META_KEYS], int)
        Xf = lib["X"][self.lib_idx]
        D = np.linalg.norm(((Xf - self.mu) / self.sd)[:, self.si], axis=1)
        self.scale = float(np.median(D[D > 0]) + 1e-9)
        self.w = np.ones(len(lib["feats"]))
        if metric == "supervised":
            self.w = self._learn_weights()

    def _learn_weights(self):
        Xf, Mf = self.lib["X"][self.lib_idx], self.lib["M"][self.lib_idx]
        if len(Xf) < 4:
            return self.w
        R = (Mf - Mf.mean(1, keepdims=True)) / (Mf.std(1, keepdims=True) + 1e-9)
        ii, jj = np.triu_indices(len(Xf), k=1)
        rn = np.linalg.norm(R, axis=1, keepdims=True)
        prof = (R[ii] * R[jj]).sum(1) / np.maximum((rn[ii] * rn[jj]).ravel(), 1e-9)
        target = 1 - prof
        D = np.abs((Xf[ii] - Xf[jj]) / self.sd)
        w = np.zeros(Xf.shape[1])
        for d in range(Xf.shape[1]):
            a = D[:, d]
            if a.std() < 1e-12:
                continue
            w[d] = max(0.0, float(np.corrcoef(a, target)[0, 1]))
        w = w / (w.mean() + 1e-9)
        return np.clip(w, 0.05, 20.0)

    def _z(self, X):
        return (np.asarray(X, float) - self.mu) / self.sd

    def _distances(self, Xq, Xlib):
        """原始距离矩阵（未按查询中位数归一化），用于相似案例判定与拒答门限。"""
        Xq = np.asarray(Xq, float)
        Xl = np.asarray(Xlib, float)
        if self.metric == "euclid_robust":
            u = self.use_idx
            Rq = np.clip((Xq[:, u] - self.mu[u]) / self.sd[u], -6.0, 6.0)
            Rl = np.clip((Xl[:, u] - self.mu[u]) / self.sd[u], -6.0, 6.0)
            return np.linalg.norm(Rq[:, None, :] - Rl[None, :, :], axis=2)
        if self.metric == "euclid":
            Zq, Zl = self._z(Xq), self._z(Xl)
            return np.linalg.norm(Zq[:, None, :] - Zl[None, :, :], axis=2)
        if self.metric == "supervised":
            Zq, Zl = self._z(Xq), self._z(Xl)
            a, b = Zq * np.sqrt(self.w), Zl * np.sqrt(self.w)
            return np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2)
        u = self.use_idx
        Rq = np.clip((Xq[:, u] - self.mu[u]) / self.sd[u], -6.0, 6.0)
        Rl = np.clip((Xl[:, u] - self.mu[u]) / self.sd[u], -6.0, 6.0)
        return np.linalg.norm(Rq[:, None, :] - Rl[None, :, :], axis=2)

    def similarity(self, Xq, Xlib):
        """返回 (n_query, n_lib) 相似度矩阵，取值 0~1。"""
        if self.metric in ("euclid_robust", "euclid", "supervised"):
            d = self._distances(Xq, Xlib)
            return np.exp(-d / (np.median(d) + 1e-9))
        Zq, Zl = self._z(Xq), self._z(Xlib)
        # shape：形状余弦 x 强度距离衰减
        Sq, Sl = Zq[:, self.si], Zl[:, self.si]
        Tq, Tl = Zq[:, self.ti], Zl[:, self.ti]
        nq = np.linalg.norm(Sq, axis=1, keepdims=True)
        nl = np.linalg.norm(Sl, axis=1, keepdims=True)
        cos = (Sq @ Sl.T) / np.maximum(nq * nl.T, 1e-12)
        shape = np.clip((cos + 1.0) / 2.0, 0.0, 1.0)
        d = np.linalg.norm(Tq[:, None, :] - Tl[None, :, :], axis=2)
        strength = np.exp(-d / self.scale)
        return self.alpha * shape + (1.0 - self.alpha) * strength

    def recommend(self, Xq, return_detail=False):
        lib = self.lib
        S = self.similarity(Xq, lib["X"][self.lib_idx])
        Lm = lib["M"][self.lib_idx]
        k = max(1, min(self.k, len(self.lib_idx)))
        orders, scores, nbs = [], [], []
        for i in range(len(Xq)):
            top = np.argsort(-S[i])[:k]
            w = S[i, top] ** 2 + 1e-9
            rel = Lm[top] / np.maximum(Lm[top].max(axis=1, keepdims=True), 1e-9)
            score = (rel * w[:, None]).sum(axis=0) / w.sum()
            orders.append(np.argsort(-score))
            scores.append(score)
            nbs.append(top)
        orders = np.array(orders)
        if return_detail:
            return orders, np.array(scores), S, nbs
        return orders

    def recommend_one(self, vectors, topk=TOPK):
        """单条 39 维向量推荐，返回 Top-k、完整排序与相似案例。"""
        v = np.asarray(vectors, float).reshape(1, -1)
        orders, scores, S, nbs = self.recommend(v, return_detail=True)
        order, score = orders[0], scores[0]
        lib = self.lib
        top = [dict(rank=r + 1, model=lib["models"][j], family=family_of(lib["models"][j]),
                    predicted=round(float(score[j]), 4))
               for r, j in enumerate(order[:topk])]
        full = [dict(model=lib["models"][j], family=family_of(lib["models"][j]),
                     predicted=round(float(score[j]), 6)) for j in order]
        d_all = self._distances(v, lib["X"][self.lib_idx])[0]
        nearest = float(d_all.min())
        support = ("none" if nearest > self.reject_distance
                   else ("low" if nearest > self.warn_distance else "ok"))
        similar = [dict(case=lib["ids"][self.lib_idx[j]],
                        similarity=round(float(S[0, j]), 4),
                        distance=round(float(d_all[j]), 3))
                   for j in nbs[0][:3]]
        return dict(top_candidates=top, full_ranking=full, similar_cases=similar,
                    nearest_distance=round(nearest, 3), support_status=support,
                    warn_distance=self.warn_distance, reject_distance=self.reject_distance)
