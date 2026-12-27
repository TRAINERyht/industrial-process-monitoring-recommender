# -*- coding: utf-8 -*-
"""识别与故障分类、模型推荐无关的编号/常量列，供特征提取、建库与实测统一使用。

判据以数据特征为主、列名为辅：
- 列名明确是 ID / 序号 / 时间戳 / case_id / sample_idx；
- 常量或近常量列（无区分度）；
- 全空或几乎全空列；
- 严格单调且近似等差的唯一值序列（典型的行号、时间戳、自增长 ID）。
真实传感器变量即使整体缓慢漂移，通常仍含波动，不会被误判为序号列。
"""
import re

import numpy as np

_NAME_ID = re.compile(
    r"^(sample_idx|sample_index|sample_id|case_id|caseid|idx|id|index|row|"
    r"序号|编号|样本编号|采样点|时间点|时间|时间戳|timestamp|datetime|date|time|"
    r"unnamed|unnamed:\s*\d+)$", re.I)
_NAME_SUFFIX = re.compile(r"(^|_)(id|idx|index)$", re.I)
_NAME_TIME = re.compile(r"(时间|时间戳|timestamp|datetime|^date$|^time$)", re.I)


def _classify(name, col):
    """返回排除原因，或 None 表示保留。"""
    nm = str(name).strip()
    a = np.asarray(col, float)
    n = a.size
    if n == 0:
        return "空列"
    finite = np.isfinite(a)
    if finite.mean() < 0.05:
        return "缺失率超过 95%"
    a = a[finite]
    if a.size < 5:
        return None
    uniq = np.unique(a)
    if uniq.size <= 1:
        return "常量列，无区分度"
    mean = float(np.mean(a))
    std = float(np.std(a))
    if uniq.size <= 2 and std <= max(abs(mean), 1.0) * 1e-6:
        return "近常量列，无区分度"

    d = np.diff(a)
    nz = d[np.abs(d) > max(1e-12, std * 1e-9)]
    if len(nz) >= 0.95 * len(d) and uniq.size >= 0.98 * a.size:
        up = float(np.mean(nz > 0))
        down = float(np.mean(nz < 0))
        if max(up, down) >= 0.98:
            step = float(np.mean(np.abs(nz)))
            cv = float(np.std(nz) / (step + 1e-12))
            if cv < 0.15:
                return "严格等差的递增/递减序号（疑似 ID 或采样序号）"
            if _NAME_TIME.search(nm):
                return "单调递增的时间/时间戳列"

    if _NAME_ID.match(nm):
        return "列名标识为 ID/序号/时间"
    if _NAME_SUFFIX.search(nm) and uniq.size >= 0.95 * a.size:
        return "列名以 ID/序号结尾且取值近乎唯一"
    return None


def detect_uninformative_columns(names, values, reserved=()):
    """返回 (keep_indices, excluded)。

    names: 变量列名列表；values: shape (n, len(names)) 的数值数组；
    reserved: 不应作为变量检查的保留列名集合（如 segment / sample_idx）。
    excluded: [{"column": 列名, "index": 原列位置, "reason": 原因}]。
    """
    names = [str(c) for c in names]
    arr = np.asarray(values, float)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    reserved = {str(c) for c in reserved}
    excluded = []
    for j, nm in enumerate(names):
        if nm in reserved or j >= arr.shape[1]:
            continue
        r = _classify(nm, arr[:, j])
        if r:
            excluded.append(dict(column=nm, index=j, reason=r))
    keep = [j for j, nm in enumerate(names) if nm not in reserved
            and all(e["index"] != j for e in excluded)]
    # 至少保留 2 个变量，避免过滤过度导致无法建模
    if len(keep) < 2:
        for e in reversed(excluded[:2 - len(keep)]):
            keep.append(e["index"])
            keep.sort()
            excluded.remove(e)
    return keep, excluded


def describe_excluded(excluded):
    """把排除结果整理成简短中文说明。"""
    if not excluded:
        return ""
    return "；".join("%s（%s）" % (e["column"], e["reason"]) for e in excluded)
