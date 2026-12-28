# -*- coding: utf-8 -*-
"""自然语言约束解析 + 确定性多目标重排（锚定本机真实硬件）。

LLM 只负责把定性需求解析成结构化 JSON（速度/内存/精度/稳健/排除/偏好），
绝不直接输出模型排名或分数；数值阈值由程序从文本中确定性抽取，
排序由程序按实测模型画像（耗时、内存、库均 F1）与本机硬件画像确定性执行。
"""
import json
import math
import os
import re

from ..config import HARDWARE_FILE


def _load_hardware():
    if os.path.exists(HARDWARE_FILE):
        try:
            with open(HARDWARE_FILE, encoding="utf-8") as f:
                d = json.load(f)
            if isinstance(d, dict) and d:
                return d
        except Exception:
            pass
    return {"label": "本机边缘节点", "summary_line": ""}


HARDWARE = _load_hardware()
FAMILIES = ("PCA", "LagPCA", "SFA", "SSA", "CVA", "RobustCov", "MCUSUM")


def _build_parse_system():
    return (
        "你是工业过程监测模型选型的需求解析模块。把用户的自然语言需求解析为严格 JSON，"
        "只输出一个 JSON 对象，不要解释、不要 Markdown、不要给出模型排名或分数。\n"
        "当前部署硬件：" + HARDWARE.get("summary_line", "见用户描述") + "\n"
        "字段说明：\n"
        '  "exclude_families": 明确不要用的方法族数组，取值仅限 PCA/LagPCA/SFA/SSA/CVA/RobustCov/MCUSUM；\n'
        '  "prefer_families": 只有用户明确说「倾向/优先/改用某类方法」时才填，最多 2 个，同上白名单；'
        '用户只是在描述速度、内存、精度或场景时一律填空数组 [];\n'
        '  "speed": "none" | "light" | "strict"（要求快/实时/低延迟/计算快/检测快 -> light 或 strict，语气强为 strict）；\n'
        '  "memory": "none" | "light" | "strict"（给出了具体内存预算、或明确要求轻量/资源受限 -> light 或 strict）；\n'
        '  "accuracy": "none" | "light" | "strict"（更准确/更精确/精度优先/宁可慢也要准/漏报少 -> light 或 strict）；\n'
        '  "robustness": "none" | "light"（稳健/抗漂移/抗噪声/新故障泛化 -> light）；\n'
        '  "summary": 用不超过 40 字概括用户的选型约束和具体数值，无约束则为空字符串。\n'
        "强度判断：出现「宁可慢」「精度优先」「要求更高」「必须准」「越高越好」时 accuracy 取 strict；"
        "出现「实时」「低延迟」「必须快」或给出了毫秒级耗时上限时 speed 取 strict；"
        "出现「内存不超过 X MB」「内存预算」「带不动」时 memory 取 strict。\n"
        "注意：PCA 与 LagPCA 是两个不同方法族，用户只说 PCA 类时不要把 LagPCA 一并排除，除非明确说排除所有含 PCA 的方法。"
        "白名单只是合法取值清单，绝不表示用户偏好；没有明确点名某族时 exclude_families 和 prefer_families 都必须为 []。"
        "疑问句、追问或讨论（如「为什么排除 PCA？」「这些候选里哪几个最稳？」）只是询问原因，不是新的选型要求；"
        "除非用户明确要求排除/倾向/限制，否则所有字段取 none/空数组/空字符串。"
        "如果没有任何选型约束，所有字段取 none/空数组/summary 为空。"
    )


def reload_hardware():
    """重新读取 edge_hardware.json，并刷新需求解析提示词中的硬件描述。"""
    global HARDWARE, PARSE_SYSTEM
    HARDWARE = _load_hardware()
    PARSE_SYSTEM = _build_parse_system()
    return HARDWARE


PARSE_SYSTEM = _build_parse_system()

CONSTRAINT_HINT = re.compile(
    r"不用|排除|禁用|不要|剔除|避开|倾向|优先|更快|快一点|实时|低延迟|延迟|速度|开销|轻量|"
    r"内存|显存|硬件|算力|带不动|CPU|GPU|边缘|本机|这台|部署|资源|准确|精确|精度|漏报|检出|"
    r"宁可|稳健|抗噪|漂移|泛化|F1|ms|毫秒|MB|GB|秒"
)

LIMIT_WORDS = r"以内|以下|低于|不超过|不能超过|不得超过|别超过|小于|不大于|控制在|限定在|限制在|限制为|限定为|设为|预算|最多|至多|≤|<=|<|不高于"
UNIT_SCALE = {"KB": 1.0, "MB": 1024.0, "MIB": 1024.0, "兆": 1024.0,
              "GB": 1024.0 * 1024.0, "GIB": 1024.0 * 1024.0}


def is_pure_question(text):
    """解释/询问类句子不当作新约束（如「为什么排除 PCA？」「哪几个最稳？」）。"""
    t = (text or "").strip()
    if re.search(r"^(为什么|为何|凭什么|怎么会|怎么选|如何选|哪|哪个|哪些|谁)", t):
        return True
    if re.search(r"[?？]\s*$", t) and re.search(r"(吗|呢|是否|是不是|有没有|对不对)\s*[?？]?\s*$", t):
        if not re.search(r"限制|改成|换成|不超过|以内|不低于|至少|不要|不用|排除|禁止|请|帮我|给我|要求|必须", t):
            return True
    return False


def need_parse(text):
    return bool(CONSTRAINT_HINT.search(text or ""))


def _clean_list(x):
    if not isinstance(x, list):
        return []
    canon = {f.upper(): f for f in FAMILIES}
    return [canon[str(v).strip().upper()] for v in x if str(v).strip().upper() in canon]


def _norm_level(x):
    return x if x in ("light", "strict") else "none"


def parse_numeric_limits(text):
    """从文本确定性抽取数值阈值：耗时 ms、内存 KB、库均 F1 下限。"""
    t = (text or "").upper()
    out = dict(latency_limit_ms=None, mem_limit_kb=None, f1_min=None, edge_node=False)

    m = re.search(r"(\d+(?:\.\d+)?)\s*(MS|毫秒)\s*(?:" + LIMIT_WORDS + r")", t)
    if not m:
        m = re.search(r"(?:" + LIMIT_WORDS + r")\s*(\d+(?:\.\d+)?)\s*(MS|毫秒)", t)
    if m:
        out["latency_limit_ms"] = float(m.group(1))
    else:
        m = re.search(r"(\d+(?:\.\d+)?)\s*秒\s*(?:" + LIMIT_WORDS + r")", t)
        if m:
            out["latency_limit_ms"] = round(float(m.group(1)) * 1000, 1)
        else:
            m = re.search(r"每秒\s*(\d+(?:\.\d+)?)\s*次", t)
            if m and float(m.group(1)) > 0:
                out["latency_limit_ms"] = round(1000.0 / float(m.group(1)), 1)

    m = re.search(r"内存[^。；，,]{0,12}?(\d+(?:\.\d+)?)\s*(MB|MiB|兆|GB|GiB|KB)[^。；，,]{0,6}?(?:" + LIMIT_WORDS + r")", t, re.I)
    if not m:
        m = re.search(r"(?:" + LIMIT_WORDS + r")\s*(\d+(?:\.\d+)?)\s*(MB|MiB|兆|GB|GiB|KB)[^。；，,]{0,6}?内存", t, re.I)
    if not m:
        m = re.search(r"(?:" + LIMIT_WORDS + r")\s*(\d+(?:\.\d+)?)\s*(MB|MiB|兆|GB|GiB|KB)(?!\s*显存)", t, re.I)
    if m:
        out["mem_limit_kb"] = round(float(m.group(1)) * UNIT_SCALE[m.group(2).upper()], 1)

    m = re.search(r"F1[^。；，,]{0,10}?(?:不低于|至少|高于|大于|≥|>=)\s*(0?\.\d+|1(?:\.0+)?)", t)
    if not m:
        m = re.search(r"(?:不低于|至少|高于|大于|≥|>=)\s*(0?\.\d+|1(?:\.0+)?)[^。；，,]{0,6}?F1", t)
    if m:
        out["f1_min"] = float(m.group(1))

    out["edge_node"] = bool(re.search(r"本机|这台|边缘|现场设备|本地部署|部署在", text or ""))
    return out


def normalize(parsed, text=""):
    """白名单校验 + 数值阈值合并，防止 LLM 输出越界字段或编造数字。"""
    if not isinstance(parsed, dict):
        parsed = {}
    limits = parse_numeric_limits(text)
    exc = _clean_list(parsed.get("exclude_families"))
    pref = [f for f in _clean_list(parsed.get("prefer_families")) if f not in exc][:2]
    speed = _norm_level(parsed.get("speed"))
    memory = _norm_level(parsed.get("memory"))
    accuracy = _norm_level(parsed.get("accuracy"))
    robustness = _norm_level(parsed.get("robustness"))
    if limits["latency_limit_ms"] is not None and speed == "none":
        speed = "strict"
    if limits["mem_limit_kb"] is not None and memory == "none":
        memory = "strict"
    if limits["f1_min"] is not None and accuracy == "none":
        accuracy = "strict"
    if limits["edge_node"] and speed == "none" and re.search(r"实时|在线", text or ""):
        speed = "strict"
    return dict(exclude_families=sorted(set(exc)), prefer_families=pref,
                speed=speed, memory=memory, accuracy=accuracy, robustness=robustness,
                latency_limit_ms=limits["latency_limit_ms"],
                mem_limit_kb=limits["mem_limit_kb"],
                f1_min=limits["f1_min"],
                edge_node=limits["edge_node"],
                summary=str(parsed.get("summary") or "")[:60])


def rule_parse(text):
    """确定性的关键词解析：常见显式约束不依赖大模型，保证同一句话解析结果可复现。"""
    if is_pure_question(text):
        return normalize({})
    t = (text or "").upper()
    out = dict(exclude_families=[], prefer_families=[], speed="none", memory="none",
               accuracy="none", robustness="none", summary="")
    # 方法族按分句判断：同一句里“不要 CVA”不会误伤另一句“优先 SFA”
    for cl in re.split(r"[，,。；;！!？?\n]", text or ""):
        ct = cl.upper()
        if re.search(r"不用|排除|禁用|不要|剔除|避开|别用|别选|不能选|不准用|都不|不考虑", cl):
            for key in FAMILIES:
                if key.upper() in ct:
                    if key == "PCA" and "LAGPCA" in ct and ct.count("PCA") == ct.count("LAGPCA"):
                        continue
                    if key == "SSA" and "ANALYTIC_SSA" in ct and ct.count("SSA") == ct.count("ANALYTIC_SSA"):
                        continue
                    out["exclude_families"].append(key)
        if re.search(r"优先|倾向|偏好|首选|更看好|多用|改用|希望用|看好|只用|仅用|只要|就选|就使用", cl):
            for key in FAMILIES:
                if key in ct and key not in out["exclude_families"]:
                    if key == "PCA" and "LAGPCA" in ct and ct.count("PCA") == ct.count("LAGPCA"):
                        continue
                    if key == "SSA" and "ANALYTIC_SSA" in ct and ct.count("SSA") == ct.count("ANALYTIC_SSA"):
                        continue
                    out["prefer_families"].append(key)
    if re.search(r"实时|低延迟|严格.*快|必须快|尽快", text or ""):
        out["speed"] = "strict"
    elif re.search(r"快|轻量|轻一点|轻巧|开销小|计算量小|别太慢|不要慢", text or ""):
        out["speed"] = "light"
    if re.search(r"内存.*小|内存.*不够|带不动|硬件.*差|算力.*有限|边缘|CPU|内存.*预算|内存.*不超过", text or ""):
        out["memory"] = "strict" if re.search(r"带不动|不够|有限|很差|不超过|预算", text or "") else "light"
    if re.search(r"宁可慢|必须准|精度优先|越高越好|更精确|更准确|更准|准一点|精度.*不能掉|别掉精度|精度.*别降|F1.*不低于|F1.*至少", text or ""):
        out["accuracy"] = "strict" if re.search(r"宁可慢|必须准|精度优先|越高越好|不低于|至少|不能掉|别掉|别降", text or "") else "light"
    if re.search(r"稳健|抗噪|漂移|泛化|新故障", text or ""):
        out["robustness"] = "light"
    out["exclude_families"] = sorted(set(out["exclude_families"]))
    out["prefer_families"] = [f for f in dict.fromkeys(out["prefer_families"])
                              if f not in out["exclude_families"]][:2]
    out["summary"] = "；".join(k for k, v in
                               (("排除", out["exclude_families"]), ("倾向", out["prefer_families"]),
                                ("速度", out["speed"]), ("内存", out["memory"]),
                                ("精度", out["accuracy"]), ("稳健", out["robustness"]))
                               if v and v != "none")
    return normalize(out, text)


def llm_parse(text, chat_fn):
    """显式关键词约束先用确定性规则解析（可复现、少一次大模型调用）；
    规则没有识别出任何约束但文本仍像需求时，再交给大模型解析；数值阈值始终由程序从原文抽取。"""
    if is_pure_question(text):
        return normalize({})
    rule = rule_parse(text)
    if any((rule.get("exclude_families"), rule.get("prefer_families"),
            rule.get("speed") not in (None, "none"), rule.get("memory") not in (None, "none"),
            rule.get("accuracy") not in (None, "none"), rule.get("robustness") not in (None, "none"),
            rule.get("latency_limit_ms") is not None, rule.get("mem_limit_kb") is not None,
            rule.get("f1_min") is not None, rule.get("edge_node"))):
        return rule
    try:
        raw, _ = chat_fn(PARSE_SYSTEM, "工程师需求：" + (text or ""), max_tokens=320)
        m = re.search(r"\{[\s\S]*\}", raw or "")
        return normalize(json.loads(m.group(0)), text) if m else rule
    except Exception:
        return rule


def _describe_active(p, filters=None):
    """把一份结构化约束向量转成中文描述（用于约束说明）。"""
    active = []
    if p.get("edge_node"):
        active.append("本机边缘硬件（%s / %s / %d GB 内存 / %s %d GB 显存）" %
                      (HARDWARE.get("label", "本机"),
                       HARDWARE.get("cpu", "").split("（")[0],
                       HARDWARE.get("ram_gb", 0),
                       HARDWARE.get("gpu", "").replace("NVIDIA GeForce ", ""),
                       HARDWARE.get("vram_gb", 0)))
    if p.get("exclude_families"):
        active.append("排除 " + "/".join(p["exclude_families"]))
    if p.get("prefer_families"):
        active.append("倾向 " + "/".join(p["prefer_families"]))
    for key, label in (("speed", "速度优先"), ("memory", "内存/硬件受限"),
                       ("accuracy", "精度优先"), ("robustness", "稳健优先")):
        if p.get(key) != "none":
            active.append(label + ("（强）" if p[key] == "strict" else ""))
    return active + list(filters or [])


def rerank(rec, parsed, profile, expert_parsed=None):
    """按专家默认约束 + 本轮临时约束对完整候选做确定性重排，返回 (新结果, 约束说明)。"""
    p = normalize(parsed)
    if isinstance(parsed, dict):
        for k in ("latency_limit_ms", "mem_limit_kb", "f1_min"):
            if parsed.get(k) is not None:
                p[k] = parsed[k]
        p["edge_node"] = bool(parsed.get("edge_node", False))
    user_p = dict(p)
    if expert_parsed:
        from .expert_knowledge import merge_constraints, describe_parsed
        expert_desc = describe_parsed(expert_parsed)
        if expert_desc:
            p = merge_constraints(expert_parsed, p)
        user_bits = _describe_active(user_p)
        if user_p.get("latency_limit_ms") is not None:
            user_bits.append("实测耗时 ≤ %.1f ms" % user_p["latency_limit_ms"])
        if user_p.get("mem_limit_kb") is not None:
            user_bits.append("峰值内存 ≤ %.0f MB" % (user_p["mem_limit_kb"] / 1024.0))
        if user_p.get("f1_min") is not None:
            user_bits.append("库内 F1 ≥ %.2f" % user_p["f1_min"])
        user_desc = "；".join(user_bits)
    else:
        expert_desc, user_desc = "", ""
    prof = profile.get("models", {})
    f1_term = profile.get("f1_term", "H块均F1")
    full = rec["full_ranking"]
    excl = set(p["exclude_families"])
    base = [c for c in full if c["family"] not in excl]

    checks = []
    hard_labels = []
    if excl:
        lab = "排除方法族：" + "、".join(sorted(excl))
        hard_labels.append(lab)
        checks.append(dict(label=lab, count=len(base)))

    limits = []
    if p["latency_limit_ms"] is not None:
        lim = p["latency_limit_ms"]
        lab = "实测耗时 ≤ %.1f ms" % lim
        limits.append((lab, "runtime_ms", lambda v, lim=lim: v is not None and v <= lim))
    if p["mem_limit_kb"] is not None:
        lim = p["mem_limit_kb"]
        lab = "峰值内存 ≤ %.0f MB" % (lim / 1024.0)
        limits.append((lab, "peak_kb", lambda v, lim=lim: v is not None and v <= lim))
    if p["f1_min"] is not None:
        lim = p["f1_min"]
        lab = "%s ≥ %.2f" % (f1_term, lim)
        limits.append((lab, "mean_f1_H", lambda v, lim=lim: v is not None and v >= lim))
    for lab, field, ok in limits:
        hard_labels.append(lab)
        checks.append(dict(label=lab,
                           count=sum(1 for c in base if ok(prof.get(c["model"], {}).get(field)))))

    feasible = [c for c in base
                if all(ok(prof.get(c["model"], {}).get(field)) for _, field, ok in limits)]
    n_ok = len(feasible)
    feasible_set = {c["model"] for c in feasible}
    infeasible_reasons, relax_suggestions = [], []
    if n_ok == 0:
        zero = [ch["label"] for ch in checks if ch["count"] == 0]
        if zero:
            infeasible_reasons.append("无可行候选：" + "、".join(zero) + "单独即无候选满足")
            relax_suggestions = ["放宽" + lab for lab in zero]
        else:
            infeasible_reasons.append("无可行候选：各硬约束单独均有候选，但交集为空（" +
                                      "；".join(hard_labels) + "）")
            relax_suggestions = ["放宽任一项：" + "、".join(hard_labels)]

    # 归一化基准取完整候选集，保证合规候选与放宽备选的综合分可比
    rts = [math.log(max(prof.get(c["model"], {}).get("runtime_ms", 50.0), 0.1)) for c in full]
    mems = [math.log(max(prof.get(c["model"], {}).get("peak_kb", 100.0), 0.1)) for c in full]
    rmin, rmax = min(rts), max(rts)
    mmin, mmax = min(mems), max(mems)

    a = 0.45 if p["accuracy"] == "strict" else (0.25 if p["accuracy"] == "light" else 0.0)
    b = 0.20 if p["robustness"] == "light" else 0.0
    c = 0.28 if p["speed"] == "strict" else (0.12 if p["speed"] == "light" else 0.0)
    d = 0.25 if p["memory"] == "strict" else (0.12 if p["memory"] == "light" else 0.0)
    if p["memory"] != "none" and c == 0.0:
        c = 0.15 if p["memory"] == "strict" else 0.08

    def make_row(cinfo, over_budget=False, reasons=None):
        pr = prof.get(cinfo["model"], {})
        rt = math.log(max(pr.get("runtime_ms", 50.0), 0.1))
        mem = math.log(max(pr.get("peak_kb", 100.0), 0.1))
        rt_n = (rt - rmin) / (rmax - rmin + 1e-9)
        mem_n = (mem - mmin) / (mmax - mmin + 1e-9)
        pref = 0.03 if cinfo["family"] in p["prefer_families"] else 0.0
        comp = (cinfo["predicted"]
                + a * (pr.get("mean_f1_H", 0.80) - 0.80)
                + b * (pr.get("p10_f1_H", 0.50) - 0.50)
                - c * rt_n - d * mem_n + pref)
        return dict(model=cinfo["model"], family=cinfo["family"],
                    predicted=cinfo["predicted"], composite=round(float(comp), 4),
                    runtime_ms=pr.get("runtime_ms"), peak_kb=pr.get("peak_kb"),
                    mean_f1_H=pr.get("mean_f1_H"), p10_f1_H=pr.get("p10_f1_H"),
                    over_budget=over_budget, reasons=reasons or [])

    scored = [make_row(cinfo) for cinfo in feasible]
    scored.sort(key=lambda x: -x["composite"])
    top5 = [dict(rank=i + 1, **row) for i, row in enumerate(scored[:5])]
    top10 = [dict(rank=i + 1, **row) for i, row in enumerate(scored[:10])]

    alternatives = []
    if len(feasible_set) < len(full):
        alt_rows = []
        for cinfo in full:
            if cinfo["model"] in feasible_set:
                continue
            pr = prof.get(cinfo["model"], {})
            reasons = (["方法族受限"] if cinfo["family"] in excl else [])
            reasons += [lab for lab, field, ok in limits if not ok(pr.get(field))]
            row = make_row(cinfo, over_budget=True, reasons=reasons)
            row["_nviol"] = len(reasons)
            alt_rows.append(row)
        alt_rows.sort(key=lambda x: (x["_nviol"], -x["composite"]))
        alternatives = [dict(rank=i + 1, **{k: v for k, v in r.items() if k != "_nviol"})
                        for i, r in enumerate(alt_rows[:5])]

    conflict_notes = []
    if expert_parsed:
        for key, lab in (("latency_limit_ms", "耗时上限"), ("mem_limit_kb", "内存上限"),
                         ("f1_min", "库内F1下限")):
            ev, uv = expert_parsed.get(key), user_p.get(key)
            if ev is not None and uv is not None and abs(float(ev) - float(uv)) > 1e-9:
                chosen = (min(ev, uv) if key != "f1_min" else max(ev, uv))
                unit = (" MB" if key == "mem_limit_kb" else (" ms" if key == "latency_limit_ms" else ""))
                factor = (1.0 / 1024.0 if key == "mem_limit_kb" else 1.0)
                conflict_notes.append("%s：专家默认 %s 与本轮 %s 不同，按更严者 %s 执行" %
                                      (lab, "%.2f%s" % (float(ev) * factor, unit),
                                       "%.2f%s" % (float(uv) * factor, unit),
                                       "%.2f%s" % (float(chosen) * factor, unit)))

    if expert_desc and user_desc:
        desc = "按 [专家知识默认约束：" + expert_desc + "] 与 [本次约束：" + user_desc + "]"
    elif expert_desc:
        desc = "按 [专家知识默认约束：" + expert_desc + "]"
    else:
        active = _describe_active(p, hard_labels)
        desc = "按 [" + "；".join(active) + "] 重排" if active else "无额外约束，按推荐排序分排序"
    if n_ok == 0:
        desc += "；" + infeasible_reasons[0] + "，需" + "或".join(relax_suggestions) + "；需放宽条件的备选单列"
    elif hard_labels:
        desc += "；满足全部硬约束的可行候选共 %d 个" % n_ok
        if alternatives:
            desc += "，超预算或放宽备选单列"
    if conflict_notes:
        desc += "；" + "；".join(conflict_notes)

    out = dict(rec)
    out["top5"] = top5
    out["top10"] = top10
    out["full_ranking"] = scored
    out["feasible_count"] = n_ok
    out["hard_checks"] = checks
    out["infeasible_reasons"] = infeasible_reasons
    out["relax_suggestions"] = relax_suggestions
    out["alternatives"] = alternatives
    out["constraints"] = p
    out["constraint_desc"] = desc
    out["excluded"] = p["exclude_families"]
    out["hardware"] = HARDWARE.get("label", "")
    out["expert_constraints"] = expert_parsed if expert_parsed else None
    return out, desc
