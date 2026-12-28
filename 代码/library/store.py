# -*- coding: utf-8 -*-
"""案例库存储与管理。

一个案例库 = 案例库/<库名>/ 一个文件夹，包含四个文件：
  library.json    库配置（检索参考集、相似度方法、k、模型统计等）
  features.csv    每行一个案例的 39 维特征
  f1_matrix.csv   每行一个案例在 27 个模型上的真实 F1
  cases.csv       案例元信息（block、来源、样本量、故障段范围等）

registry.json 记录当前激活的案例库；推荐与对话都只在激活库内检索。
"""
import copy
import json
import os
import re
import time

import numpy as np
import pandas as pd

from ..config import (LIBRARY_DIR, REGISTRY_FILE, DEFAULT_LIBRARY, MODEL_PROFILE)
from .recommender import CaseRecommender, family_of

_BASE_PROFILE = None


def _order_models(models):
    from models27 import CANON
    if set(models) == set(CANON):
        return list(CANON)
    return list(models)


def safe_library_name(name):
    s = (name or "").strip()
    if not s:
        return ""
    s = re.sub(r'[\\/:*?"<>|\r\n\t]', "_", s).strip(" .")
    return s[:40]


def library_dir(name):
    return os.path.join(LIBRARY_DIR, name)


def list_library_names():
    if not os.path.isdir(LIBRARY_DIR):
        return []
    out = []
    for d in sorted(os.listdir(LIBRARY_DIR)):
        if os.path.isfile(os.path.join(LIBRARY_DIR, d, "library.json")):
            out.append(d)
    return out


def _read_registry():
    if os.path.exists(REGISTRY_FILE):
        try:
            with open(REGISTRY_FILE, encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {}


def get_active_name():
    reg = _read_registry()
    name = reg.get("active")
    if name and os.path.isfile(os.path.join(library_dir(name), "library.json")):
        return name
    names = list_library_names()
    if DEFAULT_LIBRARY in names:
        return DEFAULT_LIBRARY
    return names[0] if names else None


def set_active(name):
    os.makedirs(LIBRARY_DIR, exist_ok=True)
    reg = _read_registry()
    reg["active"] = name
    with open(REGISTRY_FILE, "w", encoding="utf-8") as f:
        json.dump(reg, f, ensure_ascii=False, indent=2)


def load_library(name=None):
    """读取案例库为内存字典。name 为空时读取当前激活库。"""
    name = name or get_active_name()
    if not name:
        raise FileNotFoundError("案例库目录为空，请先放入案例库或新建案例库")
    d = library_dir(name)
    with open(os.path.join(d, "library.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    F = pd.read_csv(os.path.join(d, "features.csv"), encoding="utf-8-sig")
    Y = pd.read_csv(os.path.join(d, "f1_matrix.csv"), encoding="utf-8-sig")
    meta = pd.read_csv(os.path.join(d, "cases.csv"), encoding="utf-8-sig")
    ids = F.iloc[:, 0].astype(str).tolist()
    if ids != Y.iloc[:, 0].astype(str).tolist():
        raise ValueError("案例库 %s 的特征表与 F1 表案例未对齐" % name)
    feats = list(F.columns[1:])
    models = _order_models(list(Y.columns[1:]))
    X = F[feats].to_numpy(float)
    M = Y[models].to_numpy(float)
    meta["case"] = meta["case"].astype(str)
    meta = meta.set_index("case").reindex(ids).reset_index()
    meta["block"] = meta["block"].fillna("U").astype(str)
    return dict(name=name, ids=ids, feats=feats, X=X, M=M, models=models,
                blocks=meta["block"].values, meta=meta, cfg=cfg)


def save_library(name, ids, feats, F, models, Y, meta, cfg):
    """把库写到 案例库/<name>/，并返回目录路径。"""
    d = library_dir(name)
    os.makedirs(d, exist_ok=True)
    fdf = pd.DataFrame(np.asarray(F, float), columns=feats)
    fdf.insert(0, "case", ids)
    ydf = pd.DataFrame(np.asarray(Y, float), columns=models)
    ydf.insert(0, "case", ids)
    mdf = pd.DataFrame(meta)
    fdf.to_csv(os.path.join(d, "features.csv"), index=False, encoding="utf-8-sig")
    ydf.to_csv(os.path.join(d, "f1_matrix.csv"), index=False, encoding="utf-8-sig")
    mdf.to_csv(os.path.join(d, "cases.csv"), index=False, encoding="utf-8-sig")
    with open(os.path.join(d, "library.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)
    return d


def norm_reference(lib):
    """读取库配置里指定的固定归一化参照（TEP基础库 H 块），读不到返回 None。"""
    ref = lib["cfg"].get("norm_ref")
    if not ref:
        return None
    try:
        rlib = load_library(ref["library"])
    except Exception:
        return None
    m = np.isin(rlib["blocks"], ref.get("blocks", ["H"]))
    return rlib["X"][m] if m.any() else None


def make_recommender(lib):
    cfg = lib["cfg"]
    ref_idx = np.where(np.isin(lib["blocks"], cfg.get("ref_blocks", ["U"])))[0]
    if len(ref_idx) == 0:
        ref_idx = np.arange(len(lib["ids"]))
    rec = CaseRecommender(lib, k=int(cfg.get("k", 3)),
                          fit_idx=ref_idx, metric=cfg.get("metric", "euclid_robust"),
                          norm_X=norm_reference(lib),
                          warn_distance=cfg.get("warn_distance"),
                          reject_distance=cfg.get("reject_distance"),
                          agg=cfg.get("agg", "rel"))
    return rec, ref_idx


def base_profile():
    global _BASE_PROFILE
    if _BASE_PROFILE is None:
        with open(MODEL_PROFILE, encoding="utf-8") as f:
            _BASE_PROFILE = json.load(f)
    return copy.deepcopy(_BASE_PROFILE)


def effective_profile(lib):
    """模型画像：耗时/内存取离线实测；F1 统计对用户新建库改用库内案例均值。"""
    prof = base_profile()
    stats = lib["cfg"].get("model_stats")
    if stats:
        for m, st in stats.items():
            if m in prof["models"]:
                prof["models"][m]["mean_f1_H"] = st.get("mean_f1")
                prof["models"][m]["p10_f1_H"] = st.get("p10_f1")
        prof["f1_term"] = lib["cfg"].get("f1_term", "库内均F1")
    else:
        prof["f1_term"] = lib["cfg"].get("f1_term", "H块均F1")
    return prof


def library_summary(name=None, lib=None):
    if lib is None:
        lib = load_library(name)
    cfg = lib["cfg"]
    ref_blocks = cfg.get("ref_blocks", ["U"])
    n_ref = int(np.isin(lib["blocks"], ref_blocks).sum())
    # 对外只暴露可检索的案例数：内置库里留作评估的 N1/N2 不计入、不展示
    return dict(name=lib["name"], description=cfg.get("description", ""),
                type=cfg.get("type", "user"), n_cases=n_ref, n_ref=n_ref,
                ref_blocks=ref_blocks, metric=cfg.get("metric", ""), k=int(cfg.get("k", 3)),
                f1_term=cfg.get("f1_term", "H块均F1"),
                created_at=cfg.get("created_at", ""), source_file=cfg.get("source_file", ""))


def all_library_summaries():
    active = get_active_name()
    out = []
    for nm in list_library_names():
        try:
            s = library_summary(nm)
            s["active"] = (nm == active)
            out.append(s)
        except Exception as ex:
            out.append(dict(name=nm, description="", type="user", n_cases=0, n_ref=0,
                            active=False, error=str(ex)))
    # 内置库在前，用户库按创建时间倒序
    builtin = [s for s in out if s.get("type") == "builtin"]
    users = [s for s in out if s.get("type") != "builtin"]
    users.sort(key=lambda s: s.get("created_at", ""), reverse=True)
    return builtin + users


def model_stats_of(Y, models):
    """库内每个模型的均值、p10 与拿最优比例。"""
    Y = np.asarray(Y, float)
    out = {}
    best = np.argmax(Y, axis=1)
    for j, m in enumerate(models):
        col = Y[:, j]
        out[m] = dict(mean_f1=round(float(np.mean(col)), 4),
                      p10_f1=round(float(np.quantile(col, 0.1)), 4),
                      best_rate=round(float(np.mean(best == j)), 4))
    return out


def tune_k(lib):
    """在库内案例上做留一，按排序质量（Top-5 命中 + Spearman ρ）选择 k。

    只用「预测第 1 名的 F1 均值」会偏向大 k（大 k 趋于库均最优模型），
    高分段的 F1 又高度压缩，导致排序命中反而下降；小库限制 k≤5 避免稀释同工况。
    """
    from scipy.stats import spearmanr
    n = len(lib["ids"])
    if n <= 2:
        return 1
    if n < 6:
        return max(1, min(3, n - 1))
    rec, ref_idx = make_recommender(lib)
    S = rec.similarity(lib["X"], lib["X"][ref_idx])
    Lm = lib["M"][ref_idx]
    nref = len(ref_idx)
    if nref == n:
        np.fill_diagonal(S, -1.0)
    cands = (1, 3, 5) if n < 30 else (1, 3, 5, 7, 10, 12)
    best_k, best_v = 1, -1e9
    for k in cands:
        if k >= nref:
            continue
        scores = []
        for i in range(n):
            top = np.argsort(-S[i])[:k]
            w = S[i, top] ** 2 + 1e-9
            rel = rec._case_targets(Lm[top])
            score = (rel * w[:, None]).sum(axis=0) / w.sum()
            scores.append(score)
        vals = []
        for i in range(n):
            pred = np.argsort(-np.asarray(scores[i]))
            act = np.argsort(-Lm[i])
            hit5 = len(set(pred[:5]) & set(act[:5])) / 5.0
            rho = spearmanr(pred, act).statistic
            vals.append(hit5 + (0.0 if not np.isfinite(rho) else float(rho)))
        v = float(np.mean(vals))
        if v > best_v + 1e-12:
            best_k, best_v = k, v
    return best_k


def build_method_note(lib):
    cfg = lib["cfg"]
    name = lib["name"]
    k = int(cfg.get("k", 3))
    ref_blocks = cfg.get("ref_blocks", ["U"])
    n_ref = int(np.isin(lib["blocks"], ref_blocks).sum())
    f1_term = cfg.get("f1_term", "H块均F1")
    agg = cfg.get("agg", "rel")
    rec, _ = make_recommender(lib)
    agg_desc = ("按相似度平方 S² 加权聚合各案例内名次分 1−rank/(m−1)（消除高分段的微小绝对差）" if agg == "rank"
                else "按相似度平方加权聚合其真实 F1")
    exact_desc = ("若特征距离不超过当前库 exact 阈值（%.4f），直接复用该案例的历史 F1 排序；否则" % rec.exact_match_dist
                  if cfg.get("type") == "builtin" else "")
    thr_desc = ("低置信/拒答门限按本库留一最近邻距离分位数自动标定"
                "（预警 %.2f、拒答 %.2f）。" % (rec.warn_distance, rec.reject_distance))
    if cfg.get("type") == "builtin":
        if name == "TEP基础库":
            note = ("计算方法：%s把上传数据提取为 39 维过程特征 → 与案例库「%s」中 %d 个"
                    "历史工况（TEP H 块）计算相似度 → 取最相似的 %d 个案例，%s → 得到 27 个"
                    "候选模型的「推荐排序分」（0~1，值越高表示排序越靠前；它是名次分加权结果，"
                    "不是该模型在这段数据上的真实 F1）。"
                    % (exact_desc, name, n_ref, k, agg_desc))
        else:
            note = ("计算方法：%s把上传数据提取为 39 维过程特征（相似度剔除 4 个规模类维度，"
                    "固定以 TEP H 块为归一化基准）→ 与案例库「%s」中 %d 个历史工况"
                    "（TEP H 块 100 例 + 基准论文 5 类过程 75 例）计算相似度 → 取最相似的 %d 个案例，"
                    "%s → 得到 27 个候选模型的「推荐排序分」（0~1，值越高表示排序越靠前；"
                    "它是案例内名次分加权结果，不是该模型在这段数据上的真实 F1）。"
                    % (exact_desc, name, n_ref, k, agg_desc))
    else:
        note = ("计算方法：把上传数据提取为 39 维过程特征（与建库同口径，相似度固定以 TEP H 100 例为"
                "归一化基准）→ 在新建案例库「%s」的 %d 个历史案例中计算相似度 → 取最相似的 %d 个案例，"
                "%s → 得到 27 个候选模型的「推荐排序分」（0~1，用于排序；"
                "不是该模型在这段数据上的真实 F1）。%s 为该库 %d 个历史案例的真值均值。"
                % (name, n_ref, k, agg_desc, f1_term, len(lib["ids"])))
    return note + thr_desc
