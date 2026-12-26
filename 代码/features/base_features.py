# -*- coding: utf-8 -*-
"""案例级基础特征（16 维）：漂移幅度、内在维度、方差/相关变化、非高斯性等。

与课程项目 exp_plus_feats.case_feats 同实现，只在 (train, test) 两个数组上计算。
"""
import numpy as np
from scipy.stats import skew as sp_skew, kurtosis as sp_kurt
from sklearn.decomposition import PCA as skPCA


def _corr(M):
    if M.shape[1] < 2:
        return np.zeros((1, 1))
    C = np.corrcoef(M.T)
    return np.nan_to_num(C)


def _ac1(M):
    M = M - M.mean(0)
    d = (M ** 2).sum(0) + 1e-12
    return float(np.mean((M[1:] * M[:-1]).sum(0) / d))


def case_feats(tr, te):
    tr = np.nan_to_num(np.asarray(tr, float), nan=0., posinf=0., neginf=0.)
    te = np.nan_to_num(np.asarray(te, float), nan=0., posinf=0., neginf=0.)
    v = tr.var(0)
    keep = v > 1e-12
    if keep.sum() < 2:
        keep = np.ones_like(keep, bool)
    tr, te = tr[:, keep], te[:, keep]
    D, ntr, nte = tr.shape[1], tr.shape[0], te.shape[0]

    mu, sd = tr.mean(0), tr.std(0) + 1e-12
    Ztr, Zte = (tr - mu) / sd, (te - mu) / sd

    f = {}
    f['logD'] = np.log(D)
    f['logNte'] = np.log(nte)
    f['ratio'] = np.log(max(nte, 1) / D)

    ncomp = int(min(D, ntr - 1, max(2, nte)))
    try:
        p = skPCA(n_components=ncomp).fit(Ztr)
        evr = p.explained_variance_ratio_
        k90 = int(np.searchsorted(np.cumsum(evr), 0.90) + 1)
        k90 = max(1, min(k90, ncomp))
        P = p.components_[:k90]
    except Exception:
        k90, P = 1, np.eye(D)[:1]
    f['k90_ratio'] = k90 / D

    m = max(1, nte // 5)
    A, B = Zte[:m], Zte[-m:]
    dmu = B.mean(0) - A.mean(0)
    nd = np.linalg.norm(dmu) + 1e-12
    f['shift_norm'] = nd / np.sqrt(D)
    proj = P @ dmu
    f['shift_pc_frac'] = np.linalg.norm(proj) / nd
    f['shift_resid'] = np.linalg.norm(dmu - P.T @ proj) / np.sqrt(D)

    f['var_change'] = float(np.mean(np.abs(np.log((B.var(0) + 1e-6) / (A.var(0) + 1e-6)))))
    try:
        f['corr_change'] = float(np.linalg.norm(_corr(B) - _corr(A)) / D)
    except Exception:
        f['corr_change'] = 0.0

    f['ac1_tr'] = _ac1(Ztr)
    f['ac1_te'] = _ac1(Zte)
    f['ac1_diff'] = f['ac1_te'] - f['ac1_tr']

    f['skew'] = float(np.mean(np.abs(sp_skew(Ztr, axis=0))))
    f['kurt'] = float(np.mean(np.abs(sp_kurt(Ztr, axis=0))))

    C = _corr(Ztr)
    f['corr_abs'] = float(np.mean(np.abs(C[~np.eye(D, dtype=bool)]))) if D > 1 else 0.0

    tot = (Zte ** 2).mean()
    resid = Zte - Zte @ P.T @ P
    f['resid_energy'] = float((resid ** 2).mean() / (tot + 1e-12))
    return f, D, ntr, nte
