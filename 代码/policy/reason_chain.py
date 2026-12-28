"""固定思维链：数值内核驱动的可核验决策记录与结构化解释，固定为 6 步。

数据轮：1 感知与维度核验 → 2 过程特征提取 → 3 相似案例匹配 → 4 推荐排序分；
知识轮：5 专家知识默认约束 + 本轮临时约束重排；
校验轮：6 事实校验与思维链报告。

步骤顺序固定，由数值内核按序产出每一步的实际观测事实；大模型只按此链解释，
不得跳步、颠倒或改写内核数字。约束模式下校验不通过则回退到同样 6 步的模板报告。
"""

STEPS = [
    ("1", "感知与维度核验", "Observe · 数据轮"),
    ("2", "过程特征提取", "Think · 数据轮"),
    ("3", "相似案例匹配", "Act · 数据轮"),
    ("4", "推荐排序分计算", "Act · 数据轮"),
    ("5", "知识约束重排", "Reason · 知识轮"),
    ("6", "事实校验与解释", "Observe / Refine · 校验轮"),
]

CHAIN_BAR = "思维链：①维度核验 → ②39维特征 → ③案例匹配 → ④推荐排序分 → ⑤专家知识+本轮约束重排 → ⑥校验解释"


def _shape_text(rec):
    s = rec.get("data_shape") or {}
    parts = []
    if s.get("vars") is not None:
        parts.append("%s 个变量" % s["vars"])
    if s.get("n_train") is not None:
        parts.append("训练段 %s 点" % s["n_train"])
    if s.get("n_test") is not None:
        parts.append("待检测段 %s 点" % s["n_test"])
    if s.get("fault_start") is not None and s.get("fault_end") is not None:
        parts.append("故障段 %s–%s" % (s["fault_start"], s["fault_end"]))
    txt = "、".join(parts) if parts else "已按长表口径读取并核验"
    if s.get("excluded_desc"):
        txt += "；已自动排除无关列：" + s["excluded_desc"]
    return txt


def chain_steps_fact(rec):
    """按固定 6 步给出每一步的实际观测值，供大模型系统提示使用。"""
    lib = rec.get("library") or {}
    f1_term = rec.get("f1_term") or "H块均F1"
    sims = rec.get("similar_cases") or []
    sim_txt = "、".join("%s（相似度 %.4f，距离 %.2f）" %
                       (x["case"], x.get("similarity", 0.0), x.get("distance", 0.0))
                       for x in sims[:3]) or "无"
    nd = rec.get("nearest_distance")
    dist_txt = ("最近邻距离 %.2f（预警阈值 %.1f，拒答阈值 %.1f）" %
                (nd, rec.get("warn_distance", 6.0), rec.get("reject_distance", 9.0))
                if nd is not None else "最近邻距离未计算")
    top5 = rec.get("top5") or []
    pred_txt = "、".join("%s %.4f" % (c["model"], c["predicted"]) for c in top5[:5])
    return "\n".join([
        "【固定思维链：必须按 1→6 顺序组织回答，不得跳步、颠倒或补造中间数值】",
        "1. 感知与维度核验（Observe·数据轮）：文件 %s；%s；%s" % (
            rec.get("file", "上传文件"), _shape_text(rec),
            "已按白名单修复格式：" + "；".join((rec.get("format_report") or {}).get("actions") or [])
            if (rec.get("format_report") or {}).get("actions") else "格式检查通过"),
        "2. 过程特征提取（Think·数据轮）：已计算 39 维过程特征（基础统计、分布形态、动态与相关特征）；"
        "相似度计算剔除 4 个规模类维度，固定以 TEP H 块为归一化基准。",
        "3. 相似案例匹配（Act·数据轮）：案例库「%s」（参考 %s 个历史案例，k=%s，metric=%s）；%s；"
        "最相似案例：%s；支持状态：%s%s。" % (
            lib.get("name", ""), lib.get("n_ref", ""), lib.get("k", ""), lib.get("metric", ""),
            dist_txt, sim_txt, rec.get("support_status", "ok"),
            ("；精确命中已入库案例「%s」，直接复用其 F1 排序" % (rec.get("match") or {}).get("case", "")
             if (rec.get("match") or {}).get("type") == "exact" else "")),
        "4. 推荐排序分计算（Act·数据轮）：%s，得到 27 个候选的"
        "推荐排序分（案例内名次分加权结果，不是该数据上的真实 F1）；当前排序下前 5 名：%s。" % (
            ("命中同案例，按该案例历史 F1 相对值排序" if (rec.get("match") or {}).get("type") == "exact"
             else "按最相似 %s 个案例的名次分 1−rank/(m−1) 以相似度平方 S² 加权" % lib.get("k", 3),
            pred_txt)),
        "5. 知识约束重排（Reason·知识轮）：先应用专家知识默认约束（内在默认、长期生效），再应用本轮临时约束；"
        "当前排序依据：%s。数据特征锁定候选范围，专家知识与本轮约束决定最终取舍与权衡。" % (
            rec.get("constraint_desc") or "无额外约束，按推荐排序分排序"),
        "6. 事实校验与解释（Observe / Refine）：核对 Top-5 顺序、推荐排序分、%s、耗时与内存是否与内核事实包一致，"
        "并检查低置信与合规候选/放宽备选的区分；无可行候选时必须说明导致不可行的约束与放宽条件。"
        "约束模式校验不通过时按固定 6 步模板输出。回答中须说明推荐排序分不是真实 F1，"
        "耗时/内存/%s 为离线统计结果。" % (f1_term, f1_term),
    ])


def template_chain_reply(rec):
    """约束模式事实校验失败时的回退报告，仍严格按固定 6 步输出。"""
    f1_term = rec.get("f1_term") or "H块均F1"
    lib = rec.get("library") or {}
    sims = rec.get("similar_cases") or []
    sim_txt = "、".join("%s（相似度 %.4f，距离 %.2f）" %
                       (x["case"], x.get("similarity", 0.0), x.get("distance", 0.0))
                       for x in sims[:3]) or "无"
    lines = [
        "1. 感知与维度核验：%s，%s。" % (rec.get("file", "上传文件"), _shape_text(rec)),
        "2. 过程特征提取：已提取 39 维过程特征（基础统计、分布形态、动态与相关特征）。",
        "3. 相似案例匹配：在案例库「%s」检索，最近邻距离 %.2f，最相似案例为 %s%s。" % (
            lib.get("name", ""), rec.get("nearest_distance") or 0.0, sim_txt,
            ("；精确命中已入库案例「%s」" % (rec.get("match") or {}).get("case", "")
             if (rec.get("match") or {}).get("type") == "exact" else "")),
        "4. 推荐排序分计算：%s，得到 27 个候选的推荐排序分（非该数据真实 F1）。" % (
            "命中同案例，直接复用其历史 %s 排序" % f1_term
            if (rec.get("match") or {}).get("type") == "exact"
            else "按相似案例内名次分 1−rank/(m−1) 以相似度平方 S² 加权"),
        "5. 知识约束重排：" + (rec.get("constraint_desc") or "无额外约束，按推荐排序分排序") +
        "，最终合规候选如下：",
    ]
    for c in rec.get("top5") or []:
        lines.append("%d. %s（%s族）：推荐排序分 %.4f，实测耗时 %s ms，峰值内存 %s KB，%s %s。" %
                     (c["rank"], c["model"], c["family"], c["predicted"],
                      c.get("runtime_ms"), c.get("peak_kb"), f1_term, c.get("mean_f1_H")))
    if rec.get("infeasible_reasons"):
        lines.extend(rec["infeasible_reasons"])
        if rec.get("relax_suggestions"):
            lines.append("可选放宽条件：" + "；".join(rec["relax_suggestions"]) + "。")
    lines.append("6. 事实校验与解释：以上顺序与数字均来自数值内核，耗时、内存与 %s 为离线统计结果，"
                 "推荐排序分不是这段数据的真实 F1。" % f1_term)
    if rec.get("low_confidence"):
        lines.append("提示：最近邻距离 %.2f 超过预警阈值，库内缺少高度相似案例，结果置信度较低，"
                     "建议补充同工况历史案例。" % rec.get("nearest_distance", 0.0))
    return "\n".join(lines)


def verify_chain(txt, rec):
    """核验约束模式回答是否按固定 6 步顺序推进（宽松锚点，失败回退模板）。"""
    if not rec or not (rec.get("top5") or []):
        return True
    clean = (txt or "").replace("\\_", "_").replace("\\", "")
    anchors = [
        ("维度", "变量", "训练段", "待检测段"),
        ("39 维", "39维", "特征"),
        ("相似案例", "最近邻距离", "距离"),
        ("推荐排序分"),
        ("约束", "专家知识"),
        ("事实校验", "离线统计", "不是这段数据的真实 F1", "不是该数据", "真实 F1"),
    ]
    pos = -1
    for group in anchors:
        if isinstance(group, str):
            group = (group,)
        found = [clean.find(k, pos + 1) for k in group]
        found = [p for p in found if p >= 0]
        if not found:
            return False
        pos = min(found)
    return True
