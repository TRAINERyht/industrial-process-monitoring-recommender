# -*- coding: utf-8 -*-
"""相似工况评估：对案例库参考集中的每个案例做留一，检验库内有相似案例时的推荐效果和拒答门限。

每次假设该案例不在库内，用其余参考案例检索并推荐，再用该案例的真实 27 模型 F1 评估；
每个查询都能在库内找到同工况或同工艺的案例，对应「同工况或同工况类似故障、新跑一次」的场景。

同时统计留一情况下的最近邻原始鲁棒距离分布，用于核对拒答阈值（默认 warn=6.0 / reject=9.0）。

用法：python eval_similar_case.py [--library TEP基准扩展库]
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from 代码.library.store import load_library, make_recommender  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--library", default="TEP基准扩展库")
    ap.add_argument("--out", default=os.path.join(ROOT, "评测", "eval_similar_case.csv"))
    a = ap.parse_args()
    lib = load_library(a.library)
    rec, ref_idx = make_recommender(lib)
    X = lib["X"]
    M = lib["M"]
    meta = lib.get("meta")
    proc_map = {}
    if meta is not None and "process" in getattr(meta, "columns", []):
        proc_map = dict(zip(meta["case"].astype(str), meta["process"].astype(str)))
    ref_idx = np.asarray(ref_idx, int)
    k = rec.k
    rows = []
    for ii, i in enumerate(ref_idx):
        Xq = X[i:i + 1]
        xl = X[ref_idx]
        S = rec.similarity(Xq, xl)[0].copy()
        D = rec._distances(Xq, xl)[0].copy()
        S[ii] = -np.inf           # 留出本案例
        D[ii] = np.inf
        nearest = float(D.min())
        top = np.argsort(-S)[:k]
        w = S[top] ** 2 + 1e-9
        Lm = M[ref_idx][top]
        rel = Lm / np.maximum(Lm.max(axis=1, keepdims=True), 1e-9)
        pred = (rel * w[:, None]).sum(axis=0) / w.sum()
        order = np.argsort(-pred)
        true = M[i]
        best = float(true.max())
        chosen = int(order[0])
        top5 = order[:5]
        rows.append(dict(
            case=lib["ids"][i], block=str(lib["blocks"][i]),
            process=proc_map.get(str(lib["ids"][i]), ""),
            nearest_distance=round(nearest, 3),
            support=("none" if nearest > rec.reject_distance
                     else ("low" if nearest > rec.warn_distance else "ok")),
            nn_case=lib["ids"][ref_idx[int(np.argmin(D))]],
            top1_model=lib["models"][chosen],
            top1_f1=round(float(true[chosen]), 4),
            best_f1=round(best, 4),
            top1_rel=round(float(true[chosen]) / max(best, 1e-9), 4),
            top5_best_rel=round(float(true[top5].max()) / max(best, 1e-9), 4),
            hit5=int(int(np.argmax(true)) in set(int(x) for x in top5)),
            top5_mean_rel=round(float((true[top5] / max(best, 1e-9)).mean()), 4),
        ))
    df = pd.DataFrame(rows)
    df.to_csv(a.out, index=False, encoding="utf-8-sig")
    print("library:", a.library, "ref cases:", len(df))

    def summ(g):
        d = g["nearest_distance"]
        return pd.Series(dict(
            n=len(g),
            d_med=d.median(), d_p90=d.quantile(0.90), d_max=d.max(),
            d_le_warn=100*(d<=rec.warn_distance).mean(),
            d_le_reject=100*(d<=rec.reject_distance).mean(),
            top1_rel=g["top1_rel"].mean(),
            top1_rel_ge90=100*(g["top1_rel"]>=0.90).mean(),
            top5_best_rel=g["top5_best_rel"].mean(),
            hit5=100*g["hit5"].mean(),
            top5_mean_rel=g["top5_mean_rel"].mean(),
        ))

    print("\nALL:\n", summ(df).round(4).to_string())
    by = df.groupby("block", group_keys=False).apply(summ)
    print("\nBY BLOCK:\n", by.round(4).to_string())
    if df["process"].astype(str).str.len().gt(0).any() and df["process"].nunique() > 0:
        by2 = df.groupby("process", group_keys=False).apply(summ)
        print("\nBY PROCESS:\n", by2.round(4).to_string())
    print("\nsaved:", a.out)


if __name__ == "__main__":
    main()
