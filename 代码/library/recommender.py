# -*- coding: utf-8 -*-
"""案例检索 + 相似度加权聚合推荐器（纯数值内核）。

链路：查询 39 维特征 -> 与案例库参考集算相似度 S=exp(-d/median(d)) -> 取最相似 k 个案例
      -> 按 S² 加权聚合各案例内名次分 1-rank/(m-1) 得到推荐排序分 -> 输出候选排序与相似案例；
      精确命中（距离不超过当前库 exact 阈值）时复用该案例真实 F1 相对值。
LLM 不参与这一步，只在语义层做约束解析与解释。
"""
import numpy as np

TOPK = 5
TOP10 = 10
DEFAULT_K = 3
# 精确命中与拒答阈值的兜底常数（仅当库内参考案例 <4 例时使用）。
# 正常情况下按库内留一最近邻距离分位数自动标定，见 CaseRecommender._calibrate：
#   warn = 1.03 * p95，reject = max(p99, 1.5 * warn)，exact = min(0.05, 0.05 * min_loo)
# 扩展库 175 例留一 p95=5.81、p99=9.00，标定得 warn≈5.98、reject≈9.00；
# 3W 历史库 14 例 p95=p99=15.06，标定得 warn≈15.51、reject≈23.26。
EXACT_MATCH_DIST = 0.05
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
                 metric="euclid_robust", norm_X=None, warn_distance=None, reject_distance=None,
                 agg="rel"):
        if metric not in ("euclid", "euclid_robust"):
            raise ValueError("不支持的相似度：%s" % metric)
        if agg not in ("rel", "rank"):
            raise ValueError("不支持的聚合口径：%s" % agg)
        self.lib = lib
        self.k = int(k)
        self.metric = metric
        self.agg = agg
        all_idx = np.arange(len(lib["ids"]))
        self.lib_idx = all_idx if fit_idx is None else np.asarray(fit_idx, int)
        # 归一化基准：优先用外部固定参照（TEP H），否则用库内参考集自身
        base_X = lib["X"][self.lib_idx] if norm_X is None else np.asarray(norm_X, float)
        self.mu = base_X.mean(0)
        self.sd = np.maximum(base_X.std(0), 1e-9)
        self.use_idx = np.array([j for j, n in enumerate(lib["feats"]) if n not in META_KEYS], int)
        self.calib = self._calibrate()
        self.warn_distance = float(self.calib["warn_distance"] if warn_distance is None else warn_distance)
        self.reject_distance = float(self.calib["reject_distance"] if reject_distance is None else reject_distance)
        self.exact_match_dist = float(self.calib["exact_match_dist"])

    def _calibrate(self):
        """按库内留一最近邻距离标定阈值，使换库、追加案例后门限自动跟随距离尺度。

        留一最近邻距离表示「同工艺案例彼此的典型距离」。取 p95 上浮 3% 作为低置信起点，
        99% 分位数与 1.5 倍预警线中的较大者作为拒答线（小样本时 p95≈p99，用 1.5 倍撑开
        低置信带）；精确命中线取 0.05 与库内最小异案例距离的 5% 中的较小者，保证只捕获
        重复上传或极微小数值扰动，不会把同工况新运行误判为精确命中。
        """
        X = np.asarray(self.lib["X"], float)[self.lib_idx]
        n = len(X)
        if n < 4:
            return dict(warn_distance=DEFAULT_WARN_DISTANCE,
                        reject_distance=DEFAULT_REJECT_DISTANCE,
                        exact_match_dist=EXACT_MATCH_DIST,
                        p95=None, p99=None, min_loo=None, n_ref=n)
        D = self._distances(X, X)
        np.fill_diagonal(D, np.inf)
        nn = D.min(1)
        p95, p99 = float(np.percentile(nn, 95)), float(np.percentile(nn, 99))
        warn = p95 * 1.03
        reject = max(p99, warn * 1.5)
        exact = min(EXACT_MATCH_DIST, 0.05 * float(nn.min()))
        return dict(warn_distance=warn, reject_distance=reject,
                    exact_match_dist=exact, p95=p95, p99=p99,
                    min_loo=float(nn.min()), n_ref=n)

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

    def _case_targets(self, Y):
        """把每个案例的 27 模型 F1 转成可加权汇总的相对分（0~1，越高越好）。

        rel  ：F1 / 该案例最优 F1，保留绝对性能差距；
        rank ：案例内名次分（1 - rank/(m-1)），消除 0.98/0.99 的“天花板压缩”效应，
               对接近满分的候选排序更稳定（N1 100 例同故障新独立运行 Top-5 命中 2.990，
               固定历史平均榜单 0.880）。
        """
        Y = np.asarray(Y, float)
        if self.agg == "rank":
            m = Y.shape[1]
            order = np.argsort(np.argsort(-Y, axis=1), axis=1)
            return 1.0 - order / max(m - 1, 1)
        return Y / np.maximum(Y.max(axis=1, keepdims=True), 1e-9)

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
            rel = self._case_targets(Lm[top])
            score = (rel * w[:, None]).sum(axis=0) / w.sum()
            orders.append(np.argsort(-score))
            scores.append(score)
            nbs.append(top)
        orders = np.array(orders)
        if return_detail:
            return orders, np.array(scores), S, nbs
        return orders

    def recommend_one(self, vectors, topk=TOPK):
        """单条 39 维向量推荐，返回 Top-k、完整排序与相似案例。

        若查询特征与库内任意案例几乎一致（含留出评估块），直接复用该案例的历史 F1 排序；
        否则按参考集最近邻加权聚合。这样“已入库的同一工况”不会被评估留出集误挡。
        """
        lib = self.lib
        v = np.asarray(vectors, float).reshape(1, -1)
        d_ref = self._distances(v, lib["X"][self.lib_idx])[0]
        near_ref = float(d_ref.min())
        med = float(np.median(d_ref)) + 1e-9
        d_all = self._distances(v, lib["X"])[0]
        exact_j = int(np.argmin(d_all))
        exact = float(d_all[exact_j]) <= self.exact_match_dist

        if exact:
            y = lib["M"][exact_j]
            score = y / np.maximum(y.max(), 1e-9)
            order = np.argsort(-score)
            nearest = float(d_all[exact_j])
            support = "ok"
            similar = [dict(case=lib["ids"][exact_j], similarity=1.0, distance=round(nearest, 4))]
            for j in np.argsort(d_all)[1:3]:
                similar.append(dict(case=lib["ids"][j],
                                    similarity=round(float(np.exp(-d_all[j] / med)), 4),
                                    distance=round(float(d_all[j]), 3)))
            match = dict(type="exact", case=lib["ids"][exact_j], distance=round(nearest, 4))
        else:
            orders, scores, S, nbs = self.recommend(v, return_detail=True)
            order, score = orders[0], scores[0]
            nearest = near_ref
            support = ("none" if nearest > self.reject_distance
                       else ("low" if nearest > self.warn_distance else "ok"))
            similar = [dict(case=lib["ids"][self.lib_idx[j]],
                            similarity=round(float(S[0, j]), 4),
                            distance=round(float(d_ref[j]), 3))
                       for j in nbs[0][:3]]
            match = dict(type="similar", k=self.k, agg=self.agg)

        top = [dict(rank=r + 1, model=lib["models"][j], family=family_of(lib["models"][j]),
                    predicted=round(float(score[j]), 4))
               for r, j in enumerate(order[:topk])]
        full = [dict(model=lib["models"][j], family=family_of(lib["models"][j]),
                     predicted=round(float(score[j]), 6)) for j in order]
        return dict(top_candidates=top, full_ranking=full, similar_cases=similar,
                    nearest_distance=round(nearest, 3), support_status=support,
                    warn_distance=self.warn_distance, reject_distance=self.reject_distance,
                    exact_match_dist=self.exact_match_dist, calibration=self.calib,
                    match=match)
