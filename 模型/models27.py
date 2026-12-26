# -*- coding: utf-8 -*-
"""27 个候选检测模型的构造 + 报警提取 + F1 口径。

stat20_models()   20 个统计模型（PCA×5 / SFA×5 / SSA×5 / CVA×5）
build_models()    20 个统计模型 + 7 个自研（LagPCA×4 / RobustCov×2 / MCUSUM×1）= 27
alarm_of()        取每个时刻是否报警的布尔向量
run_one()         在一个案例上跑单个模型并返回逐点 F1

口径：报警落在故障段内 -> TP；落在故障段之前的正常前缀 -> FP；故障段内没报 -> FN。
"""
import os
import sys
import contextlib
import io

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

# 27 列固定顺序，不要改：M0 基线与其他排序都按此顺序断平局。
CANON = ["PCA1", "PCA2", "PCA3", "PCA4", "PCA5",
         "SFA1", "SFA2", "SFA3", "SFA4", "SFA5",
         "analytic_ssa1", "analytic_ssa2", "analytic_ssa3", "analytic_ssa4", "analytic_ssa5",
         "CVA1", "CVA2", "CVA3", "CVA4", "CVA5",
         "LagPCA_L2_c95", "LagPCA_L2_c99", "LagPCA_L4_c95", "LagPCA_L4_c99",
         "RobustCov_c95", "RobustCov_c99", "MCUSUM_k0.5_h5.0"]


def stat20_models():
    from model_bank.PCA import PCA
    from model_bank.SFA import SFA
    from model_bank.SSA import analytic_ssa as SSA
    from model_bank.CCA import CVA
    return ([PCA(0.99, c) for c in (0.75, 0.8, 0.85, 0.9, 0.95)] +
            [SFA(0.99, k) for k in (2, 3, 4, 5, 6)] +
            [SSA(0.99, k) for k in (2, 3, 4, 5, 6)] +
            [CVA(k, k, 0.99) for k in (2, 3, 4, 5, 6)])


def build_models():
    """返回 27 个未 fit 模型，顺序与 CANON 一致。"""
    from extra_models import LagPCA, RobustCov, MCUSUM
    out, cnt = [], {}
    for m in stat20_models():
        c = m.__class__.__name__
        cnt[c] = cnt.get(c, 0) + 1
        out.append((f"{c}{cnt[c]}", m))
    for nm in CANON[-7:]:
        if nm.startswith("LagPCA"):
            L = int(nm.split("_L")[1].split("_")[0])
            conf = float("0." + nm.split("c")[-1])
            out.append((nm, LagPCA(L, conf)))
        elif nm.startswith("RobustCov"):
            out.append((nm, RobustCov(float("0." + nm.split("c")[-1]))))
        else:
            out.append((nm, MCUSUM(0.5, 5.0)))
    return out


def alarm_of(obj, test):
    if hasattr(obj, "alarm"):
        return np.asarray(obj.alarm(test), bool)
    st = getattr(obj, "T2_fault", None)
    if st is None:
        return None
    if hasattr(obj, "T2_kzx") and hasattr(obj, "SPE_kzx"):
        return (np.asarray(st[0] >= obj.T2_kzx, bool) |
                np.asarray(st[1] >= obj.SPE_kzx, bool))
    if hasattr(obj, "Td_kzx") and hasattr(obj, "Te_kzx"):
        return (np.asarray(st[0] >= obj.Td_kzx, bool) |
                np.asarray(st[1] >= obj.Te_kzx, bool))
    if hasattr(obj, "T2_kzx"):
        return np.asarray(st[0] >= obj.T2_kzx, bool)
    return None


def f1_from_alarm(alarm, s, e):
    from extra_models import f1_from_alarm as _f1
    return _f1(alarm, s, e)


def run_one(mdl, nm, train, test, s, e):
    """跑一个模型并返回逐点 F1。失败抛出异常，由调用方决定记 0 还是记缺失。"""
    with contextlib.redirect_stdout(io.StringIO()):
        if mdl.__class__.__module__.startswith("model_bank"):
            mdl.fit(train, nm)
            mdl.score(test, s, e, overall=True)
        else:
            mdl.fit(train)
            mdl.score(test, s, e)
    al = alarm_of(mdl, test)
    if al is None:
        raise RuntimeError("拿不到报警向量")
    if len(al) != len(test):
        al = (np.concatenate([al, np.zeros(len(test) - len(al), bool)])
              if len(al) < len(test) else al[:len(test)])
    return float(f1_from_alarm(al, s, e))
