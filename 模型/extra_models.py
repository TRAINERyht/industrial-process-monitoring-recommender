# -*- coding: utf-8 -*-
"""RecV2 新增候选模型：动态 PCA 与鲁棒协方差距离。

统一接口：fit(train) / score(test, fault_start, fault_end) -> F1。
控制限由训练统计量 0.95 或 0.99 分位数给出，避免 KDE 在退化分布上失效。
"""
import warnings
import numpy as np
from sklearn.decomposition import PCA as skPCA
from sklearn.covariance import LedoitWolf

warnings.filterwarnings("ignore")


def f1_from_alarm(alarm, s, e):
    alarm = np.asarray(alarm, bool)
    TP = int(np.sum(alarm[s:e]))
    FN = (e - s) - TP
    FP = int(np.sum(alarm[:s]) + np.sum(alarm[e:]))
    P = TP / (TP + FP) if TP + FP else 0.0
    R = TP / (TP + FN) if TP + FN else 0.0
    return 2 * P * R / (P + R) if P + R else 0.0


def _roll_mean(x, w):
    """居中滑动均值，边缘复制填充，避免端点伪报警。"""
    if w <= 1:
        return x
    pad = w // 2
    xp = np.pad(x, pad, mode="edge")
    k = np.ones(w) / w
    return np.convolve(xp, k, mode="valid")[:len(x)]


def _windows(X, L):
    n, D = X.shape
    if n <= L:
        L = max(1, n // 2)
    idx = np.arange(L - 1, n)
    W = np.stack([X[L - 1 - k: n - k] for k in range(L)], axis=1).reshape(len(idx), -1)
    return W, idx


class LagPCA:
    def __init__(self, lag=4, conf=0.99):
        self.lag, self.conf = lag, conf
        self.name = f"LagPCA_L{lag}_c{int(conf*100)}"

    def fit(self, train):
        X = np.asarray(train, float)
        if X.shape[0] > 1200:
            rs = np.random.RandomState(0)
            X = X[rs.choice(len(X), 1200, replace=False)]
        W, _ = _windows(X, self.lag)
        self.mu, self.sd = W.mean(0), np.maximum(W.std(0), 1e-9)
        Z = (W - self.mu) / self.sd
        self.pca = skPCA(n_components=0.99, svd_solver="full").fit(Z)
        F = self.pca.transform(Z)
        self.inv = np.linalg.pinv(np.cov(F, rowvar=False))
        self.comp = self.pca.components_
        t2, spe, _ = self._stat(X)
        self.lim = (np.quantile(t2, self.conf), np.quantile(spe, self.conf))

    def _stat(self, X):
        W, idx = _windows(X, self.lag)
        Z = (W - self.mu) / self.sd
        F = self.pca.transform(Z)
        R = Z - F @ self.comp
        t2 = np.einsum("ij,jk,ik->i", F, self.inv, F)
        spe = np.einsum("ij,ij->i", R, R)
        return t2, spe, idx

    def alarm(self, test):
        """返回逐点报警向量。

        拆出来是因为 F1 只是报警的压缩，做 point-adjust 口径对照时需要原始报警点。
        """
        test = np.asarray(test, float)
        t2, spe, idx = self._stat(test)
        out = np.zeros(len(test), bool)
        out[idx] = (t2 > self.lim[0]) | (spe > self.lim[1])
        return out

    def score(self, test, s, e):
        return f1_from_alarm(self.alarm(test), s, e)


class RobustCov:
    """Ledoit-Wolf 收缩协方差马氏距离：比 MinCovDet 快几个数量级，对高维更稳。"""

    def __init__(self, conf=0.99):
        self.conf = conf
        self.name = f"RobustCov_c{int(conf*100)}"

    def fit(self, train):
        X = np.asarray(train, float)
        if X.shape[0] > 1500:
            rs = np.random.RandomState(0)
            X = X[rs.choice(len(X), 1500, replace=False)]
        self.mu = X.mean(0)
        Z = X - self.mu
        self.cov = LedoitWolf().fit(Z)
        self.inv = np.linalg.pinv(self.cov.covariance_)
        self.lim = np.quantile(self._d(Z), self.conf)

    def _d(self, X):
        return np.einsum("ij,jk,ik->i", X, self.inv, X)

    def alarm(self, test):
        return self._d(np.asarray(test, float) - self.mu) > self.lim

    def score(self, test, s, e):
        return f1_from_alarm(self.alarm(test), s, e)


def new_candidates():
    return [LagPCA(2, 0.95), LagPCA(2, 0.99), LagPCA(4, 0.95), LagPCA(4, 0.99),
            RobustCov(0.95), RobustCov(0.99)]


class MCUSUM:
    """多元累积和控制图（Multivariate CUSUM）。

    思路：白化后算每点的偏差范数，再对它做双侧 CUSUM 累加。
    普通 PCA 残差只看"这一帧偏不偏"，对缓慢斜坡不敏感；
    CUSUM 累加小偏移，几十帧后才越界，正好补这个盲区。
    代价是对噪声更敏感，所以先做滑动平滑。

    k 是容忍漂移（以训练标准差为单位），h 是报警阈值。
    """

    def __init__(self, k=0.5, h=5.0, smooth=5):
        self.k, self.h, self.smooth = k, h, smooth
        self.name = f"MCUSUM_k{k}_h{h}"

    def fit(self, train):
        X = np.asarray(train, float)
        self.mu = X.mean(0)
        self.sd = np.maximum(X.std(0), 1e-9)
        d = _roll_mean(np.linalg.norm((X - self.mu) / self.sd, axis=1), self.smooth)
        self.base = float(np.median(d))
        self.scale = float(max(np.std(d), 1e-9))
        self.lim = float(np.quantile(self._cusum(d, self.base, self.scale, self.k), 0.99))
        return self

    @staticmethod
    def _cusum(d, base=None, scale=None, k=0.5):
        z = (d - base) / scale
        sp = np.zeros(len(z))
        sn = np.zeros(len(z))
        for i in range(1, len(z)):
            a = sp[i - 1] + z[i] - k
            b = sn[i - 1] - z[i] - k
            sp[i] = a if a > 0 else 0.0
            sn[i] = b if b > 0 else 0.0
        return np.maximum(sp, sn)

    def alarm(self, test):
        X = np.asarray(test, float)
        d = _roll_mean(np.linalg.norm((X - self.mu) / self.sd, axis=1), self.smooth)
        st = self._cusum(d, self.base, self.scale, self.k)
        return st > max(self.lim, self.h)

    def score(self, test, s, e):
        return f1_from_alarm(self.alarm(test), s, e)


STAT20 = ["PCA1", "PCA2", "PCA3", "PCA4", "PCA5",
          "SFA1", "SFA2", "SFA3", "SFA4", "SFA5",
          "analytic_ssa1", "analytic_ssa2", "analytic_ssa3", "analytic_ssa4", "analytic_ssa5",
          "CVA1", "CVA2", "CVA3", "CVA4", "CVA5"]
