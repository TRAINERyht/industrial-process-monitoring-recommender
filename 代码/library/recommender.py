# -*- coding: utf-8 -*-
"""案例检索 + 相似度加权聚合推荐器（纯数值内核）。

链路：查询 39 维特征 -> 与案例库参考集算相似度 -> 取最相似 k 个案例
      -> 按相似度平方加权聚合 27 个模型历史 F1 -> 输出候选排序与相似案例。
LLM 不参与这一步，只在语义层做约束解析与解释。
"""
import numpy as np

TOPK = 5
DEFAULT_K = 3
# 最近邻原始鲁棒距离阈值（越小越相似；TEP基础库 H 100 例留一分布的 p95≈4.9、p99≈5.6，
# 扩展库 175 例 p95≈5.8、p99≈9.0）。超过 warn 提示低置信，超过 reject 直接不推荐。
DEFAULT_WARN_DISTANCE = 6.0
DEFAULT_REJECT_DISTANCE = 9.0

# 规模类：不参与相似度（不同数据源的变量数、采样长度不可比），仅作为特征留档
META_KEYS = ["logD", "logNte", "logNtr", "ratio"]


def family_of(name):
    for k in ("LagPCA", "PCA", "SFA", "analytic_ssa", "SSA", "CVA", "RobustCov", "MCUSUM"):
        if name.startswith(k):
            return {"analytic_ssa": "SSA", "analytic_ssa1": "SSA"}.get(k, k)
    return "other"


class CaseRecommender:
    """案例库检索推荐器。

    metric:
      euclid_robust  剔除 4 个规模特征（logD / logNte / logNtr / ratio），用固定归一化基准
                     （默认 TEP H 100 例）的均值与标准差标准化，z 截断 ±6 后计算欧氏距离。
      euclid         全 39 维标准化欧氏距离，使用库内参考集自身统计量。
    """

    def __init__(self, lib, k=DEFAULT_K, fit_idx=None,
                 metric="euclid_robust", norm_X=None, warn_distance=None, reject_distance=None):
        if metric not in ("euclid", "euclid_robust"):
            raise ValueError("不支持的相似度：%s" % metric)
        self.lib = lib
        self.k = int(k)
        self.metric = metric
        self.warn_distance = float(DEFAULT_WARN_DISTANCE if warn_distance is None else warn_distance)
        self.reject_distance = float(DEFAULT_REJECT_DISTANCE if reject_distance is None else reject_distance)
        all_idx = np.arange(len(lib["ids"]))
        self.lib_idx = all_idx if fit_idx is None else np.asarray(fit_idx, int)
        # 归一化基准：优先用外部固定参照（TEP H），否则用库内参考集自身
        base_X = lib["X"][self.lib_idx] if norm_X is None else np.asarray(norm_X, float)
        self.mu = base_X.mean(0)
        self.sd = np.maximum(base_X.std(0), 1e-9)
        self.use_idx = np.array([j for j, n in enumerate(lib["feats"]) if n not in META_KEYS], int)

    def _z(self, X):
        return (np.asarray(X, float) - self.mu) / self.sd

    def _distances(self, Xq, Xlib):
        """原始距离矩阵（未按查询中位数归一化），用于相似案例判定与拒答门限。"""
        Xq = np.asarray(Xq, float)
        Xl = np.asarray(Xlib, float)
        if self.metric == "euclid":
            Zq, Zl = self._z(Xq), self._z(Xl)
            return np.linalg.norm(Zq[:, None, :] - Zl[None, :, :], axis=2)
        u = self.use_idx
        Rq = np.clip((Xq[:, u] - self.mu[u]) / self.sd[u], -6.0, 6.0)
        Rl = np.clip((Xl[:, u] - self.mu[u]) / self.sd[u], -6.0, 6.0)
        return np.linalg.norm(Rq[:, None, :] - Rl[None, :, :], axis=2)

    def similarity(self, Xq, Xlib):
        """返回 (n_query, n_lib) 相似度矩阵，取值 0~1。"""
        d = self._distances(Xq, Xlib)
        return np.exp(-d / (np.median(d) + 1e-9))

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
