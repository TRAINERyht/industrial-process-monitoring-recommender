# -*- coding: utf-8 -*-
"""案例库构建：历史数据 -> 39 维特征 + 27 模型真值 F1 -> 写入 案例库/<库名>/。

支持新建案例库（mode=new）与把历史数据追加到已有用户案例库（mode=append）。
构建完成后在库内做留一选 k，并保存模型统计供约束重排使用。
"""
import json
import os
import time

import numpy as np
import pandas as pd

from .ingest import parse_history_bytes
from .repair import prepare_history, FormatError
from .store import (safe_library_name, library_dir, list_library_names, load_library,
                    save_library, model_stats_of, tune_k, set_active)
from ..config import NORM_REF
from ..features.multi_view import multi_view_features, feature_names
from models27 import build_models, CANON, run_one

NTR_CAP = 1200
NTE_CAP = 1500


def _uniform_sample(a, k):
    n = len(a)
    if n <= k:
        return a.copy()
    return a[np.linspace(0, n - 1, k).astype(int)]


def _prepare_arrays(train, test):
    tr = np.where(np.isfinite(train), train, np.nan)
    te = np.where(np.isfinite(test), test, np.nan)
    with np.errstate(all="ignore"):
        med = np.nanmedian(tr, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    tr = np.where(np.isnan(tr), med[None, :], tr)
    te = np.where(np.isnan(te), med[None, :], te)
    sd = tr.std(0)
    keep = sd > 1e-12
    if keep.sum() >= 2:
        tr, te = tr[:, keep], te[:, keep]
    return tr, te


def _cap_case(tr, te, s, e):
    tr = _uniform_sample(tr, NTR_CAP)
    if len(te) <= NTE_CAP:
        return tr, te, int(s), int(e)
    pre, fault, tail = te[:s], te[s:e], te[e:]
    pre2 = _uniform_sample(pre, 240)
    fault2 = _uniform_sample(fault, 1140)
    tail2 = _uniform_sample(tail, 120)
    te2 = np.vstack([pre2, fault2, tail2])
    return tr, te2, len(pre2), len(pre2) + len(fault2)


def compute_case(case):
    """单案例：清洗 -> 封顶采样 -> 39 维特征 -> 27 模型 F1。"""
    tr, te = _prepare_arrays(np.asarray(case["train"], float), np.asarray(case["test"], float))
    tr, te, s, e = _cap_case(tr, te, case["fault_start"], case["fault_end"])
    feat, names = multi_view_features(tr, te)
    feat = np.nan_to_num(np.asarray(feat, float), nan=0.0, posinf=0.0, neginf=0.0)
    scores = []
    for nm, m in build_models():
        try:
            v = float(run_one(m, nm, tr, te, s, e))
            if not np.isfinite(v):
                v = 0.0
        except Exception:
            v = 0.0
        scores.append(v)
    meta = dict(case=case["name"], n_train=int(len(tr)), n_test=int(len(te)),
                D=int(tr.shape[1]), fault_start=int(s), fault_end=int(e))
    return feat, np.array(scores, float), meta, names


def _validate_target(name, description, mode, target):
    name = safe_library_name(name)
    if mode == "append":
        target = (target or "").strip()
        if target not in list_library_names():
            raise ValueError("要追加的案例库不存在：%s" % target)
        tcfg = load_library(target)["cfg"]
        if tcfg.get("type") == "builtin":
            raise ValueError("内置案例库不允许追加，请选择「新建案例库」")
        return target
    if not name:
        raise ValueError("请填写案例库名称")
    if name in list_library_names():
        raise ValueError("已存在同名案例库「%s」，请换一个名称，或选择「追加到已有案例库」" % name)
    return name


def build_library(name, description, data, filename, mode="new", target=None, progress=None,
                  llm_chat=None):
    """解析历史数据并建库/扩库。返回结果摘要字典。

    格式不符时先由 prepare_history 让大模型诊断并按白名单方案修复；无法修复时抛 FormatError
    （其 report 含检查结论与修改建议）。
    """
    t0 = time.time()
    target_name = _validate_target(name, description, mode, target)
    rep = prepare_history(data, filename, llm_chat=llm_chat)
    if rep["status"] == "failed":
        raise FormatError(rep["report"])
    cases, warnings = rep["cases"], rep["warnings"]
    n_add = len(cases)
    if progress:
        prefix = "格式已自动修复；" if rep["status"] == "repaired" else ""
        progress(0, n_add, prefix + "已解析 %d 个历史案例，开始计算特征与 27 模型 F1" % n_add)

    feats = feature_names()
    new_F, new_Y, new_meta = [], [], []
    for i, c in enumerate(cases):
        if progress:
            progress(i, n_add, "正在计算案例 %d/%d：%s" % (i + 1, n_add, c["name"]))
        f, sc, meta, names = compute_case(c)
        if list(names) != list(feats):
            raise RuntimeError("特征列顺序异常：%s" % c["name"])
        new_F.append(f)
        new_Y.append(sc)
        new_meta.append(dict(case=c["name"], block="U", process="用户数据", source=filename,
                             n_train=meta["n_train"], n_test=meta["n_test"], D=meta["D"],
                             fault_start=meta["fault_start"], fault_end=meta["fault_end"]))
    new_F = np.vstack(new_F)
    new_Y = np.vstack(new_Y)

    if mode == "append":
        old = load_library(target_name)
        old_ids = list(old["ids"])
        dup = [m["case"] for m in new_meta if m["case"] in old_ids]
        if dup:
            raise ValueError("案例名与库内已有案例重复：%s" % "、".join(dup[:5]))
        if list(old["feats"]) != list(feats):
            raise RuntimeError("特征列与已有案例库不一致")
        ids = old_ids + [m["case"] for m in new_meta]
        F = np.vstack([old["X"], new_F])
        Y = np.vstack([old["M"], new_Y])
        meta_df = pd.concat([old["meta"], pd.DataFrame(new_meta)], ignore_index=True)
        cfg = dict(old["cfg"])
        cfg["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        cfg["source_files"] = list(cfg.get("source_files", [])) + [filename]
        name_final = target_name
    else:
        name_final = target_name
        ids = [m["case"] for m in new_meta]
        F, Y = new_F, new_Y
        meta_df = pd.DataFrame(new_meta)
        cfg = dict(name=name_final, description=(description or "").strip() or ("由 %s 构建的案例库" % filename),
                   type="user", created_at=time.strftime("%Y-%m-%d %H:%M:%S"),
                   source_file=filename, source_files=[filename],
                   ref_blocks=["U"], norm_ref=dict(NORM_REF), metric="euclid_robust",
                   k=3, agg="rank", f1_term="库内均F1")

    models = list(CANON)
    cfg["model_stats"] = model_stats_of(Y, models)
    meta_cols = ["case", "block", "process", "source", "n_train", "n_test", "D", "fault_start", "fault_end"]
    meta_df = meta_df[meta_cols]
    save_library(name_final, ids, feats, F, models, Y, meta_df, cfg)
    lib = load_library(name_final)
    k = int(tune_k(lib))
    lib["cfg"]["k"] = k
    with open(os.path.join(library_dir(name_final), "library.json"), "w", encoding="utf-8") as fh:
        json.dump(lib["cfg"], fh, ensure_ascii=False, indent=2)
    set_active(name_final)

    best_models = {}
    for j in np.argmax(Y, axis=1):
        best_models[models[int(j)]] = best_models.get(models[int(j)], 0) + 1
    if progress:
        progress(n_add, n_add, "案例库「%s」已保存" % name_final)
    return dict(name=name_final, mode=mode, n_added=n_add, n_cases=len(ids), n_ref=len(ids),
                k=k, elapsed_s=round(time.time() - t0, 1), warnings=warnings,
                source_file=filename, description=cfg.get("description", ""),
                format_report=rep["report"],
                best_models=dict(sorted(best_models.items(), key=lambda kv: -kv[1])))
