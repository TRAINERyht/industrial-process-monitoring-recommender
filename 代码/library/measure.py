# -*- coding: utf-8 -*-
"""实测 F1：对上传的带故障段标注的数据，逐个训练/检测 27 个候选模型并算逐点 F1。

推荐路径（新方法）只提取 39 维特征并在案例库里检索加权历史 F1，不训练模型；
实测路径（传统方法）需要数据带 to_detect_after_fault 故障段标签，跑完 27 个模型后
得到每个模型的真实 F1 排名，再与推荐排序对照。
"""
import base64
import time

import numpy as np
from scipy.stats import spearmanr

from .builder import _prepare_arrays, _cap_case
from .repair import prepare_query, prepare_query_bytes
from .recommender import family_of
from models27 import build_models, run_one


def _parse_payload(payload, llm_chat):
    fn = payload.get("file_name") or "上传数据.csv"
    b64 = payload.get("data_b64")
    if b64:
        try:
            data = base64.b64decode(b64, validate=False)
        except Exception:
            raise ValueError("文件内容解码失败")
        if not data:
            raise ValueError("文件为空")
        return prepare_query_bytes(data, fn, llm_chat=llm_chat)
    return prepare_query(payload.get("csv_text") or "", fn, llm_chat=llm_chat)


def _compare(res, rec):
    """把实测 F1 排名与推荐结果并列：预测 Top-5 的实测位置、重合、Spearman。"""
    if not isinstance(rec, dict) or rec.get("abstain") or not rec.get("top5"):
        return None
    raw = res.get("raw_scores") or {}
    rows = res["rows"]
    actual_by = {r["model"]: r for r in rows}
    pred_rows = rec.get("full_ranking") or rec.get("top5") or []
    pred_rank, pred_score = {}, {}
    for i, c in enumerate(pred_rows, 1):
        nm = c.get("model")
        if nm in actual_by:
            pred_rank[nm] = i
            pred_score[nm] = float(c.get("predicted", 0.0))
    pred_top5 = [c["model"] for c in (rec.get("top5") or []) if c.get("model") in actual_by]
    pred_top10 = [c["model"] for c in (rec.get("top10") or rec.get("top5") or [])
                  if c.get("model") in actual_by]
    pred_bottom5 = [c["model"] for c in pred_rows[-5:] if c.get("model") in actual_by]
    for r in rows:
        nm = r["model"]
        r["pred_rank"] = pred_rank.get(nm)
        r["predicted"] = round(pred_score[nm], 4) if nm in pred_score else None
        r["in_pred_top5"] = nm in pred_top5
        r["in_pred_top10"] = nm in pred_top10
        r["in_pred_excluded"] = nm in pred_bottom5

    common = [m for m in actual_by if m in pred_score]
    rho = None
    if len(common) >= 3:
        a = np.array([pred_score[m] for m in common], float)
        b = np.array([float(raw.get(m, 0.0)) for m in common], float)
        if a.std() > 1e-12 and b.std() > 1e-12:
            rho = float(spearmanr(a, b).correlation)

    best = float(res["best_f1"])
    actual_best = best if best > 0 else 1e-9
    top1 = pred_top5[0] if pred_top5 else None
    top1_f1 = float(raw.get(top1, 0.0)) if top1 else None
    top1_rank = actual_by[top1]["rank"] if top1 in actual_by else None
    top1_rel = round(top1_f1 / actual_best, 4) if top1_f1 is not None else None
    top5_present = [m for m in pred_top5 if m in actual_by]
    top5_best_rel = (round(max(float(raw.get(m, 0.0)) for m in top5_present) / actual_best, 4)
                     if top5_present else None)
    act_top5 = [r["model"] for r in res["actual_top5"]]
    act_top10 = [r["model"] for r in rows[:10]]
    act_bottom5 = [r["model"] for r in rows[-5:]]
    overlap = [m for m in pred_top5 if m in set(act_top5)]
    overlap10 = [m for m in pred_top10 if m in set(act_top10)]
    excl_hit = [m for m in pred_bottom5 if m in set(act_bottom5)]
    excluded = [m for m in actual_by if m not in pred_score]
    return dict(
        predicted_top5=pred_top5, actual_top5=act_top5,
        overlap5=overlap, overlap_count=len(overlap),
        predicted_top10=pred_top10, actual_top10=act_top10,
        overlap10=overlap10, overlap10_count=len(overlap10),
        predicted_excluded=pred_bottom5, actual_excluded=act_bottom5,
        excluded_hit=excl_hit, excluded_hit_count=len(excl_hit),
        spearman=round(rho, 4) if rho is not None else None,
        predicted_top1=top1, predicted_top1_actual_rank=top1_rank,
        predicted_top1_actual_f1=round(top1_f1, 4) if top1_f1 is not None else None,
        predicted_top1_actual_rel=top1_rel,
        predicted_top5_best_actual_rel=top5_best_rel,
        n_predicted_models=len(pred_score), n_common=len(common),
        excluded_from_prediction=excluded,
    )


def _summary(res):
    lines = ["文件「%s」实测完成：%d 个候选模型全部在故障段上算完逐点 F1（耗时 %.1f 秒；%d 个有效变量，训练段 %d 点、测试段 %d 点，故障段 %d–%d）。" %
             (res.get("file") or "上传数据", res["n_models"], res["elapsed_s"],
              res.get("vars", res.get("D")), res.get("n_train", 0),
              res["n_test"], res["fault_start"], res["fault_end"])]
    if res.get("excluded_desc"):
        lines.append("已排除无关列：%s。" % res["excluded_desc"])
    lines.append("实测 Top-5：" + "、".join("%s %.4f" % (r["model"], r["f1"]) for r in res["actual_top5"]) + "。")
    comp = res.get("comparison")
    if comp:
        lines.append("预测 Top-5：%s；与实测 Top-5 重合 %d/5%s。" % (
            "、".join(comp["predicted_top5"]) or "（无）", comp["overlap_count"],
            "（" + "、".join(comp["overlap5"]) + "）" if comp["overlap5"] else ""))
        lines.append("预测 Top-10：%s；与实测 Top-10 重合 %d/10%s。" % (
            "、".join(comp["predicted_top10"]) or "（无）", comp["overlap10_count"],
            "（" + "、".join(comp["overlap10"]) + "）" if comp["overlap10"] else ""))
        lines.append("预测排除（排序末 5 名）：%s；其中 %d/5 落在实测末 5 名%s。" % (
            "、".join(comp["predicted_excluded"]) or "（无）", comp["excluded_hit_count"],
            "（" + "、".join(comp["excluded_hit"]) + "）" if comp["excluded_hit"] else ""))
        if comp.get("predicted_top1_actual_rank") is not None:
            lines.append("预测第 1 名 %s 的实测排名为第 %d（实测 F1 %.4f，为实测最优的 %.1f%%）；"
                         "预测 Top-5 中最高实测 F1 为实测最优的 %s；推荐排序分与实测 F1 的 Spearman ρ = %s。" %
                         (comp["predicted_top1"], comp["predicted_top1_actual_rank"],
                          comp["predicted_top1_actual_f1"] or 0.0,
                          100.0 * (comp["predicted_top1_actual_rel"] or 0.0),
                          ("%.1f%%" % (100.0 * comp["predicted_top5_best_actual_rel"])
                           if comp.get("predicted_top5_best_actual_rel") is not None else "—"),
                          ("%.3f" % comp["spearman"]) if comp.get("spearman") is not None else "—"))
        if comp.get("excluded_from_prediction"):
            lines.append("当前预测排除了 %d 个模型，Spearman 只按共同 %d 个模型计算。" %
                         (len(comp["excluded_from_prediction"]), comp["n_common"]))
        if (res.get("match") or {}).get("type") == "exact":
            lines.append("推荐已精确命中库内已入库案例「%s」（特征距离 %.4f），直接复用其历史 F1 排序。" %
                         (res["match"].get("case", ""), res["match"].get("distance", 0.0)))
        lines.append("说明：推荐排序分是相似历史案例 F1 或案例内名次分的加权结果（0~1，用于排序），实测 F1 是本数据故障段上的逐点 F1，两者不是同一量。")
    elif res.get("prediction_abstain"):
        lines.append("当前案例库「%s」中无相似案例，推荐已按拒答阈值终止，故本次只给出实测排序；"
                     "如需预测与实测对照，请先用同工艺历史数据建库并获取推荐结果，再对同一文件实测。" %
                     (res.get("prediction_library") or "当前库"))
    else:
        lines.append("本次实测未附预测结果，只给出实测排序。")
    fr = res.get("format_report")
    if fr:
        lines.append("上传文件格式已自动修复：" + "；".join(fr.get("actions") or ["规范化列名"]))
    return "\n".join(lines)


def run_measurement(payload, llm_chat=None, progress=None):
    """解析上传数据 -> 检查故障段 -> 跑 27 模型 -> 实测排名与预测对照。"""
    t0 = time.time()
    rep = _parse_payload(payload, llm_chat)
    if rep["status"] == "failed":
        rd = rep.get("report") or {}
        raise ValueError(rd.get("summary") or "数据格式检查未通过，无法实测")
    meta = rep["meta"] or {}
    fs, fe = meta.get("fault_start"), meta.get("fault_end")
    if fs is None or fe is None or fe <= fs:
        raise ValueError("数据中没有故障段标注（to_detect_after_fault），无法计算实测 F1。"
                         "实测需要知道故障区间：请上传带 to_detect_after_fault 段的完整数据。")
    tr = np.asarray(rep["tr"], float)
    te = np.asarray(rep["te"], float)
    trp, tep, s, e = _cap_case(*_prepare_arrays(tr, te), int(fs), int(fe))
    models = build_models()
    n = len(models)
    if progress:
        progress(0, n, "已解析数据并确认故障段，开始实测 27 个模型")
    raw_scores = {}
    names = [nm for nm, _ in models]
    for i, (nm, mdl) in enumerate(models):
        if progress:
            progress(i, n, "正在实测 %d/%d：%s" % (i + 1, n, nm))
        try:
            v = float(run_one(mdl, nm, trp, tep, s, e))
            if not np.isfinite(v):
                v = 0.0
        except Exception:
            v = 0.0
        raw_scores[nm] = v
    if progress:
        progress(n, n, "27 个模型实测完成，整理排名与对照")
    order = {nm: i for i, nm in enumerate(names)}
    ranked = sorted(names, key=lambda nm: (-raw_scores[nm], order[nm]))
    rows = [dict(rank=i + 1, model=nm, family=family_of(nm), f1=round(float(raw_scores[nm]), 4),
                 pred_rank=None, predicted=None, in_pred_top5=False,
                 in_pred_top10=False, in_pred_excluded=False)
            for i, nm in enumerate(ranked)]
    res = dict(ok=True, file=payload.get("file_name") or "上传数据.csv",
               rows=rows, actual_top5=rows[:5], best=rows[0], best_f1=rows[0]["f1"],
               n_models=n, n_train=int(trp.shape[0]), n_test=int(tep.shape[0]), D=int(trp.shape[1]),
               vars=int(trp.shape[1]), raw_vars=int(meta.get("raw_vars") or tr.shape[1]),
               excluded_columns=meta.get("excluded_columns") or [],
               excluded_desc=meta.get("excluded_desc") or "",
               input_n_train=int(len(tr)), input_n_test=int(len(te)),
               fault_start=int(s), fault_end=int(e), n_after_fault=int(meta.get("n_after_fault") or 0),
               format_report=rep["report"] if rep["status"] == "repaired" else None,
               elapsed_s=round(time.time() - t0, 2), raw_scores=raw_scores)
    rec = payload.get("rec")
    res["prediction_abstain"] = bool(isinstance(rec, dict) and rec.get("abstain"))
    res["prediction_library"] = ((rec.get("library") or {}).get("name", "") if isinstance(rec, dict) else "")
    res["match"] = (rec.get("match") if isinstance(rec, dict) else None)
    res["comparison"] = _compare(res, rec) if isinstance(rec, dict) else None
    res["summary"] = _summary(res)
    res.pop("raw_scores", None)
    return res
