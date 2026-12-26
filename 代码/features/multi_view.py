# -*- coding: utf-8 -*-
"""39 维过程画像特征：16 维基础特征 + 时序/频域/分布/漂移视角。

引用案例库与新上传数据都调用 multi_view_features(train, test)，保证同口径。
"""
import numpy as np
from scipy import stats

from .base_features import case_feats

BASE_KEYS = None


def _acf(x, lag):
    x = np.asarray(x, float)
    if len(x) <= lag + 1:
        return 0.0
    x = x - x.mean()
    d = np.dot(x[:-lag], x[lag:])
    n = np.dot(x, x)
    return float(d / n) if n > 1e-12 else 0.0


def _fft_feats(x):
    x = np.asarray(x, float)
    if x.shape[0] < 8:
        return [0.0, 0.0, 0.0, 0.0, 0.0]
    spec = np.abs(np.fft.rfft(x - x.mean(axis=0), axis=0)) ** 2
    tot = spec.sum() + 1e-12
    p = (spec / tot).ravel()
    p = p[p > 1e-15]
    ent = float(-(p * np.log(p)).sum() / np.log(max(len(p), 2)))
    bands = np.array_split(spec, 3, axis=0)
    e = [float(b.sum() / tot) for b in bands]
    dom = float(spec.max() / tot)
    return [ent, dom] + e


def multi_view_features(train, test):
    """返回 1D float 向量（39 维）与特征名列表。"""
    global BASE_KEYS
    tr = np.nan_to_num(np.asarray(train, float), nan=0., posinf=0., neginf=0.)
    te = np.nan_to_num(np.asarray(test, float), nan=0., posinf=0., neginf=0.)
    # 近常量列先剔除：整列缺失或全 0 的传感器会让标准化炸出 1e6 量级特征
    _sd0 = tr.std(0)
    _pos0 = _sd0[_sd0 > 0]
    if len(_pos0):
        _thr0 = max(float(np.median(_pos0)) * 1e-4, 1e-12)
        _keep0 = _sd0 > _thr0
        if _keep0.sum() >= 2:
            tr, te = tr[:, _keep0], te[:, _keep0]
    base, _, _, _ = case_feats(tr, te)
    if BASE_KEYS is None:
        BASE_KEYS = list(base.keys())
    f = [float(base[k]) for k in BASE_KEYS]
    names = list(BASE_KEYS)

    def add(name, value):
        names.append(name)
        f.append(float(value))

    ztr = (tr - tr.mean(0)) / (tr.std(0) + 1e-9)
    zte = (te - te.mean(0)) / (te.std(0) + 1e-9)

    add("logNtr", np.log(max(tr.shape[0], 1)))
    for lag in (2, 5, 10):
        add(f"acf{lag}_tr", np.mean([_acf(ztr[:, j], lag) for j in range(ztr.shape[1])]))
    add("acf2_te", np.mean([_acf(zte[:, j], 2) for j in range(zte.shape[1])]))

    for tag, X in (("tr", ztr), ("te", zte)):
        vals = np.array([_fft_feats(X[:, j]) for j in range(X.shape[1])])
        for i, nm in enumerate(["spec_ent", "spec_dom", "band_low", "band_mid", "band_high"]):
            add(f"{nm}_{tag}", vals[:, i].mean())

    # 分位距除以训练段典型标准差，消除量纲差异
    _sd_t = tr.std(0)
    _sd_pos = _sd_t[_sd_t > 0]
    _SCALE = max(float(np.median(_sd_pos)) if len(_sd_pos) else 1.0, 1e-9)
    for tag, X in (("tr", tr), ("te", te)):
        add(f"iqr_{tag}", np.mean(np.percentile(X, 75, axis=0) - np.percentile(X, 25, axis=0)) / _SCALE)
        add(f"spread90_{tag}", np.mean(np.percentile(X, 90, axis=0) - np.percentile(X, 10, axis=0)) / _SCALE)

    ks = []
    for j in range(min(tr.shape[1], te.shape[1])):
        a, b = tr[:, j], te[:, j]
        try:
            ks.append(stats.ks_2samp(a, b).statistic)
        except Exception:
            ks.append(0.0)
    add("ks_mean", np.mean(ks))
    add("ks_max", np.max(ks) if ks else 0.0)

    _tr_sd, _te_sd = tr.std(0), te.std(0)
    _pos = _tr_sd[_tr_sd > 0]
    _floor = max(float(np.quantile(_pos, 0.01)) if len(_pos) else 1e-9, 1e-9)
    _ratio = (_te_sd + 1e-9) / np.maximum(_tr_sd, _floor)
    add("std_ratio", float(np.median(np.clip(_ratio, 1e-3, 1e3))))

    c = np.cumsum(ztr.mean(axis=1))
    c = c - c.mean()
    add("drift_cusum", float(np.max(np.abs(c)) / (len(c) ** 0.5)))

    arr = np.nan_to_num(np.asarray(f, float), posinf=0., neginf=0.)
    return arr, names


def feature_names():
    if BASE_KEYS is None:
        rng = np.random.RandomState(0)
        multi_view_features(rng.randn(200, 4), rng.randn(200, 4))
    return list(BASE_KEYS) + [
        "logNtr", "acf2_tr", "acf5_tr", "acf10_tr", "acf2_te",
        "spec_ent_tr", "spec_dom_tr", "band_low_tr", "band_mid_tr", "band_high_tr",
        "spec_ent_te", "spec_dom_te", "band_low_te", "band_mid_te", "band_high_te",
        "iqr_tr", "spread90_tr", "iqr_te", "spread90_te",
        "ks_mean", "ks_max", "std_ratio", "drift_cusum",
    ]
