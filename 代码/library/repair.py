# -*- coding: utf-8 -*-
"""上传文件格式检查 + 大模型诊断 + 受限自动修复。

流程（历史数据建库与单案例查询共用）：
  1) 严格解析（ingest）；通过则直接返回，不调用大模型；
  2) 不通过时：程序先生成结构检查摘要（工作表、行列数、列名、取值分布、是否有案例列/分段列/标签列），
     连同严格解析报错一起交给大模型，由大模型输出一份受约束的修复方案 JSON；
  3) 程序只执行白名单内的确定性操作（表头下移、转置、角色列映射、取值映射、删列、由标签+划分列推导 segment），
     再按严格口径重新解析；修复成功则返回 cases + 修复说明，失败或大模型认为不能修则返回原因与具体建议。

大模型不执行代码、不改写数值，只做列语义识别与取值归类。
"""
import json
import os
import re

import numpy as np
import pandas as pd

from .ingest import (read_sheets, parse_history_bytes, parse_history_frames,
                     parse_query_csv, parse_query_frame, KNOWN_SEG)


class FormatError(Exception):
    """严格解析和大模型修复均无法得到可用格式时抛出，report 为给用户看的检查报告。"""

    def __init__(self, report):
        self.report = report
        super().__init__(report.get("summary") or "格式检查未通过")


REPAIR_SYSTEM = (
    "你是工业过程监测数据导入模块的格式检查与修复规划器。用户上传的数据文件（Excel/CSV）可能格式不规范，"
    "系统要把它转成标准长表：每行一个采样点，必须包含 segment 列（取值 normal_train=正常训练段 / "
    "to_detect_before_fault=待检测段故障前正常部分 / to_detect_after_fault=待检测段故障部分），"
    "可选包含 case_id（案例名）与 sample_idx（采样点序号），其余列为传感器变量（数值）。\n"
    "系统不能执行任意代码，只能按你输出的 JSON 计划执行以下确定性处理：\n"
    "1) header_row：真正的表头不在第一行时，给出表头所在行号（从 0 开始，作用于整个文件）；否则 null。\n"
    "2) transpose：若表格是转置存放（每行是一个变量、每列是一个采样点，即列数远多于行数），设 true。"
    "程序会把第一列当变量名、其余列转成采样点；转置后原第一列里名为 label/segment 之类的行会变成列；"
    "若原表列头是采样点序号，程序会自动补 sample_idx 列。transpose=true 时 roles 与 drop_columns 要填转置后的列名。\n"
    "3) roles：指出语义角色对应的原始列名（必须与检查摘要中的列名完全一致；没有就填 null）：\n"
    '   {"case_id": 案例编号/名称列, "segment": 阶段/分段列, "sample_idx": 采样点序号列, '
    '"label": 故障标签列, "split": 数据集划分列(如 train/test、训练/测试), "train_flag": 是否训练段标记列}\n'
    "4) 取值归类（照抄该列里实际出现的取值原文）：\n"
    '   segment_values: {"train": [...], "before": [...], "after": [...], "detect": [...]}（某类为空就填 []）\n'
    '   label_values: {"fault": [...], "normal": [...]}（哪些取值代表故障/正常）\n'
    '   split_values: {"train": [...], "test": [...]}（哪些取值代表训练段/待检测段；train_flag 列中表示"是训练段"的取值填在 train）\n'
    "5) drop_columns：不是传感器变量的列名列表（如备注、操作员、字符串时间、编号等）；没有就填 []。\n"
    "6) fixed_case_name：没有 case_id 列、又只有一个案例时给它起的名字；否则填空字符串。\n\n"
    "判断规则：\n"
    "- 有 segment 列：能用 segment_values 把取值归到 train/before/after/detect 即可修；\n"
    "- 没有 segment 但有 label 列：必须同时有 split 或 train_flag 列，程序才能重建 segment"
    "（训练段→normal_train；待检测段里正常→to_detect_before_fault，故障→to_detect_after_fault）；"
    "只有 label 没有训练/测试划分时无法确定训练段，can_repair 必须为 false；\n"
    "- 既没有 segment 也没有 label：无法计算各模型真实 F1，can_repair 必须为 false；\n"
    "- 变量列不足 2 列、可用行数过少、或文件根本无法读取：can_repair 必须为 false；\n"
    "- 能用 header_row / transpose / roles / 取值映射 / 删列解决的，尽量修，can_repair=true。\n"
    "- 只依据检查摘要中真实存在的列名和取值，绝不编造；拿不准时宁可 can_repair=false。\n\n"
    "输出一个 JSON 对象，不要 Markdown、不要额外解释。字段：\n"
    '{"can_repair": bool, "analysis": "中文检查结论：工作表与行列规模、变量列数、有无案例列/分段列/标签列/划分列、'
    '发现的具体问题与修复思路（<=160字）", "header_row": int|null, "transpose": bool, "roles": {...}, '
    '"segment_values": {...}, "label_values": {...}, "split_values": {...}, "drop_columns": [...], '
    '"fixed_case_name": "", "suggestions": ["不能自动修复或仍缺数据时给用户的具体建议，<=3条"]}'
)

DEFAULT_SEG = KNOWN_SEG
SEG_CANON = {"train": "normal_train", "before": "to_detect_before_fault",
             "after": "to_detect_after_fault", "detect": "to_detect"}
DEFAULT_FAULT = {"1", "fault", "故障", "异常", "故障段", "yes", "true", "y", "是"}
DEFAULT_NORMAL = {"0", "normal", "正常", "no", "false", "n", "否"}
DEFAULT_SPLIT_TRAIN = {"train", "训练", "训练集", "训练段", "训练数据"}
DEFAULT_SPLIT_TEST = {"test", "测试", "测试集", "待检测", "验证", "验证集"}


def _tok(v):
    s = str(v).strip().lower()
    if re.fullmatch(r"-?\d+\.0+", s):
        s = s.split(".")[0]
    return s


def _fmt_val(v, maxlen=18):
    s = str(v).strip()
    return s[:maxlen]


def build_profile(sheets, max_chars=4200):
    """把若干工作表压成文字版结构摘要，供大模型做格式检查。"""
    lines = []
    for sheet_name, df in sheets:
        if df is None or len(df) == 0:
            continue
        name = sheet_name or "(csv)"
        nrow, ncol = df.shape
        cols = [str(c).strip() for c in df.columns]
        lines.append("【工作表 %s】%d 行 × %d 列" % (name, nrow, ncol))
        if ncol > 40 and nrow <= 40:
            first = df.iloc[:, 0].astype(str).str.strip().tolist()
            lines.append("  疑似转置存放（行少列多）。第一列各行取值（变量名/标签行）: " + "、".join(first[:26]))
            lines.append("  列名示例: " + ", ".join(cols[:6]) + " ... " + cols[-1])
            try:
                prev = df.iloc[:min(nrow, 6), :min(5, ncol)].to_string(index=False, header=False)
                lines.append("  前 6 行前 5 列预览:\n" + prev)
            except Exception:
                pass
        else:
            lines.append("  列名: " + ", ".join(cols[:30]) + (" ..." if ncol > 30 else ""))
            for c in cols[:26]:
                s = df[c]
                nonnull = int(s.notna().sum())
                uniq = int(s.nunique(dropna=True))
                if uniq <= 10:
                    vc = s.astype(str).str.strip().value_counts().head(10)
                    txt = "、".join("%s×%d" % (_fmt_val(k), int(v)) for k, v in vc.items())
                    lines.append("  - %s：非空 %d/%d，取值[%s]" % (c, nonnull, nrow, txt))
                else:
                    num = pd.to_numeric(s, errors="coerce")
                    frac = float(num.notna().mean()) if len(s) else 0.0
                    if frac > 0.9:
                        lines.append("  - %s：数值列，范围[%.4g, %.4g]，缺失%.0f%%" %
                                     (c, float(num.min()), float(num.max()),
                                      100 * (1 - nonnull / max(nrow, 1))))
                    else:
                        ex = "、".join(_fmt_val(x) for x in s.dropna().astype(str).unique()[:3])
                        lines.append("  - %s：文本列，唯一值 %d，示例[%s]" % (c, uniq, ex))
            try:
                prev = df[cols[:min(8, ncol)]].iloc[:min(4, nrow)].to_string(index=False)
                lines.append("  前 4 行预览:\n" + prev)
            except Exception:
                pass
    text = "\n".join(lines)
    return text[:max_chars]


def describe_structure(sheets):
    """不依赖大模型的确定性结构描述。"""
    parts = []
    for sn, df in sheets:
        if df is None or len(df) == 0:
            continue
        cols = [str(c).strip() for c in df.columns]
        low = {c.lower() for c in cols}
        has_seg = any(k in low for k in ("segment", "segment_name", "阶段", "段"))
        has_label = any(k in low for k in ("label", "is_fault", "anomaly", "y", "标签"))
        parts.append("%s %d 行×%d 列（%s，%s）" % (sn or "CSV", df.shape[0], df.shape[1],
                                               "有分段列" if has_seg else "无分段列",
                                               "有标签列" if has_label else "无标签列"))
    return "文件结构：" + "；".join(parts) if parts else "文件结构：无有效工作表"


def default_suggestions():
    return [
        "按标准格式整理：每行一个采样点，含 case_id（案例名）、segment（normal_train 正常训练段 / to_detect_before_fault 故障前正常段 / to_detect_after_fault 故障段）、sample_idx（可选）和传感器变量列",
        "如果只有 0/1 标签列，再补一列 train/test 划分（训练段标记），系统才能区分正常训练段与待检测段",
        "没有标签就无法计算各模型真实 F1，不能建成案例库；缺少合格数据时可用公开带标签数据集：TEP、3W 海上油井、SMD、SKAB、MetroPT3 等",
        "对照示例：界面建库面板的「下载建库示例」（测试数据/历史数据建库示例.xlsx）",
    ]


def _as_list(x):
    if isinstance(x, (list, tuple)):
        return [v for v in x if v is not None and str(v).strip() != ""]
    if x is None:
        return []
    return [x]


def _as_values_map(x):
    out = {}
    if isinstance(x, dict):
        for k, vs in x.items():
            out[str(k).strip().lower()] = [_tok(v) for v in _as_list(vs)]
    return out


def _ask_plan(llm_chat, strict_msg, profile):
    if llm_chat is None:
        return None, "大模型接口未配置"
    try:
        raw, _ = llm_chat(REPAIR_SYSTEM + "\n严格解析报错：" + strict_msg,
                          "文件结构检查：\n" + profile, max_tokens=900)
        m = re.search(r"\{[\s\S]*\}", raw or "")
        if not m:
            return None, "大模型未返回可解析的 JSON 修复方案"
        return json.loads(m.group(0)), None
    except Exception as e:
        return None, "大模型诊断调用失败：%s" % e


def _transpose_df(df):
    """每行一个变量、每列一个采样点 -> 每行一个采样点、每列一个变量。"""
    first = df.iloc[:, 0]
    names = [str(x).strip() for x in first.tolist()]
    # 逐行转置并保留原始取值（segment/label 这类文本行会变成文本列，数值行变成数值列）
    out = df.iloc[:, 1:].T.reset_index(drop=True)
    cols, cnt = [], {}
    for i, nm in enumerate(names):
        nm = nm if nm and nm.lower() != "nan" else "var_%d" % (i + 1)
        if nm in cnt:
            cnt[nm] += 1
            nm = "%s_%d" % (nm, cnt[nm])
        else:
            cnt[nm] = 0
        cols.append(nm)
    out.columns = cols
    hdr = [str(h).strip() for h in df.columns[1:]]
    if hdr and all(re.fullmatch(r"-?\d+(\.0+)?", h) for h in hdr) and "sample_idx" not in out.columns:
        out.insert(0, "sample_idx", [int(float(h)) for h in hdr])
    return out


def _find_col(cols, name):
    if name is None:
        return None
    name = str(name).strip()
    if not name or name.lower() in ("null", "none"):
        return None
    for c in cols:
        if c == name:
            return c
    low = {c.lower(): c for c in cols}
    return low.get(name.lower())


def _normalize_sheet(sheet_name, df, roles, seg_map, fault_set, normal_set,
                     split_train, split_test, drop_cols, fixed_name, stem):
    cols = [str(c).strip() for c in df.columns]
    df = df.copy()
    df.columns = cols

    def rc(role):
        v = roles.get(role)
        if v is None:
            return None
        c = _find_col(cols, v)
        if c is None and str(v).strip():
            raise ValueError("修复方案引用的 %s 列「%s」不存在" % (role, v))
        return c

    case_col, seg_col, idx_col = rc("case_id"), rc("segment"), rc("sample_idx")
    label_col, split_col, flag_col = rc("label"), rc("split"), rc("train_flag")
    drop = set()
    for c in drop_cols or []:
        cc = _find_col(cols, c)
        if cc is not None:
            drop.add(cc)
    used = {c for c in (case_col, seg_col, idx_col, label_col, split_col, flag_col) if c} | drop
    var_cols = [c for c in cols if c not in used]

    if seg_col is None and label_col is None:
        return None

    out = pd.DataFrame(index=df.index)
    if case_col is not None:
        out["case_id"] = df[case_col].astype(str).str.strip()
    elif fixed_name:
        out["case_id"] = fixed_name
    else:
        out["case_id"] = sheet_name or stem
    if idx_col is not None:
        out["sample_idx"] = pd.to_numeric(df[idx_col], errors="coerce")
    else:
        out["sample_idx"] = np.arange(1, len(df) + 1)

    if seg_col is not None:
        raw = df[seg_col].astype(str).str.strip()

        def _seg_of(v):
            kind = seg_map.get(_tok(v)) or DEFAULT_SEG.get(_tok(v))
            return SEG_CANON.get(kind)

        out["segment"] = raw.map(_seg_of).to_numpy()
    else:
        if split_col is not None:
            sp = df[split_col].astype(str).map(_tok)
            is_train = sp.isin(split_train).to_numpy()
            is_test = sp.isin(split_test).to_numpy()
            if not is_train.any() and not is_test.any():
                raise ValueError("划分列「%s」的取值无法归类为训练/测试（取值示例：%s）"
                                 % (split_col, "、".join(sp.unique()[:5])))
            unknown_split = ~(is_train | is_test)
            if unknown_split.any():
                raise ValueError("划分列「%s」有无法识别的取值：%s"
                                 % (split_col, "、".join(sp[unknown_split].unique()[:4])))
        elif flag_col is not None:
            fl = df[flag_col].astype(str).map(_tok)
            is_train = fl.isin(split_train).to_numpy()
        else:
            raise ValueError("只有标签列没有训练/测试划分列，无法区分 normal_train 与待检测段")
        lab = df[label_col].astype(str).map(_tok)
        is_fault = lab.isin(fault_set).to_numpy()
        is_normal = lab.isin(normal_set).to_numpy()
        unknown = ~(is_fault | is_normal)
        if unknown.any():
            raise ValueError("标签列「%s」有无法识别的取值：%s"
                             % (label_col, "、".join(lab[unknown].unique()[:4])))
        out["segment"] = np.where(is_train, "normal_train",
                                  np.where(is_fault, "to_detect_after_fault", "to_detect_before_fault"))
    if label_col is not None:
        # 保留 0/1 标签：当 segment 里含 to_detect 时，后续解析用它把待检测段拆成故障前/故障段
        lab = df[label_col].astype(str).map(_tok)
        out["label"] = np.where(lab.isin(fault_set), 1, 0).astype(int)
    for c in var_cols:
        out[c] = pd.to_numeric(df[c], errors="coerce")
    return out


def apply_plan(data, filename, sheets, plan, stem):
    """按修复方案把原始工作表转成标准列名表；返回 (frames, actions)。"""
    actions = []
    hdr = plan.get("header_row")
    if hdr is not None:
        try:
            hdr = int(hdr)
        except (TypeError, ValueError):
            hdr = 0
        if hdr > 0:
            if hdr > 100:
                raise ValueError("header_row 超出合理范围")
            sheets = read_sheets(data, filename, header_row=hdr)
            actions.append("表头下移到第 %d 行" % (hdr + 1))

    if plan.get("transpose") is True:
        new_sheets = []
        for sn, df in sheets:
            if df is None or len(df) == 0:
                continue
            new_sheets.append((sn, _transpose_df(df) if df.shape[1] > df.shape[0] else df))
        sheets = new_sheets
        actions.append("转置表格（原表每行一个变量、每列一个采样点，转成每行一个采样点）")

    all_cols = [str(c).strip() for _, df in sheets if df is not None for c in df.columns]
    roles = plan.get("roles") if isinstance(plan.get("roles"), dict) else {}
    roles = {str(k): v for k, v in roles.items() if isinstance(v, str)}
    # 大模型偶尔把标题文字误写为角色列名；只丢弃在所有工作表中都不存在的引用，
    # 避免单次误引导致整次修复失败。
    for k in list(roles):
        if roles[k] and _find_col(all_cols, roles[k]) is None:
            roles[k] = None
    if not roles.get("segment") and not roles.get("label"):
        raise ValueError("修复方案没有指定分段列（segment）或标签列（label），无法得到 segment")
    if (not roles.get("segment") and roles.get("label")
            and not (roles.get("split") or roles.get("train_flag"))):
        raise ValueError("只有标签列、缺少训练/测试划分列（split 或 train_flag），无法确定 normal_train 与待检测段")
    seg_raw = _as_values_map(plan.get("segment_values"))
    seg_map = {}
    for kind in ("train", "before", "after", "detect"):
        for v in seg_raw.get(kind, []):
            seg_map[v] = kind
    lab_raw = _as_values_map(plan.get("label_values"))
    fault_set = set(DEFAULT_FAULT) | set(lab_raw.get("fault", []))
    normal_set = set(DEFAULT_NORMAL) | set(lab_raw.get("normal", []))
    sp_raw = _as_values_map(plan.get("split_values"))
    split_train = set(DEFAULT_SPLIT_TRAIN) | set(sp_raw.get("train", []))
    split_test = set(DEFAULT_SPLIT_TEST) | set(sp_raw.get("test", []))
    drop_cols = [str(c) for c in _as_list(plan.get("drop_columns"))
                 if _find_col(all_cols, str(c)) is not None]
    fixed_name = str(plan.get("fixed_case_name") or "").strip()

    for role, label in (("case_id", "案例列"), ("segment", "分段列"), ("sample_idx", "采样点序号列"),
                        ("label", "标签列"), ("split", "划分列"), ("train_flag", "训练段标记列")):
        if roles.get(role):
            actions.append("%s=%s" % (label, roles[role]))
    if roles.get("label") and not roles.get("segment"):
        actions.append("由标签列+划分列推导 segment（训练段→normal_train，待检测正常→to_detect_before_fault，故障→to_detect_after_fault）")
    if seg_map:
        actions.append("重映射 segment 取值")
    if drop_cols:
        actions.append("剔除非传感器列：" + "、".join(drop_cols[:6]))

    frames, skipped = [], []
    for sn, df in sheets:
        if df is None or len(df) == 0:
            continue
        cdf = _normalize_sheet(sn, df, roles, seg_map, fault_set, normal_set,
                               split_train, split_test, drop_cols, fixed_name, stem)
        if cdf is None:
            skipped.append(sn or "CSV")
            continue
        frames.append((sn, cdf))
    if not frames:
        raise ValueError("没有找到可用的分段列或标签列（跳过：%s）" % "、".join(skipped or ["全部工作表"]))
    return frames, actions


def _failed_report(summary, analysis, strict_msg, suggestions, structure="", actions=None, llm_err=""):
    suggestions = [str(s).strip() for s in (suggestions or []) if str(s).strip()]
    dflt = default_suggestions()
    merged = list(suggestions)
    if not any(("数据集" in s or "TEP" in s or "3W" in s or "SMD" in s) for s in merged):
        merged.append(dflt[2])
    if not any(("示例" in s or "历史数据建库示例" in s) for s in merged):
        merged.append(dflt[3])
    if not merged:
        merged = dflt
    suggestions = merged[:5]
    analysis_parts = [p for p in (analysis, structure) if p]
    return dict(status="failed", summary=summary, analysis="\n".join(analysis_parts),
                actions=list(actions or []), suggestions=suggestions,
                error=strict_msg, llm_error=llm_err)


def _correct_header_row(data, filename, sheets, plan):
    """若方案引用的列名在当前表头中不存在，按前若干行做确定性表头校正。

    大模型偶尔漏填 header_row（首行为标题行）或把标题文字误当角色列名；
    这里以“方案引用的角色列被覆盖的数量”为准，选出最匹配的表头行。
    """
    roles = plan.get("roles") if isinstance(plan.get("roles"), dict) else {}
    needed = [str(v).strip() for v in roles.values() if isinstance(v, str) and str(v).strip()]
    if not needed:
        return sheets, plan

    def cover(shts):
        cols = [str(c).strip() for _, df in shts if df is not None for c in df.columns]
        return sum(1 for v in needed if _find_col(cols, v) is not None)

    best = cover(sheets)
    if best >= len(needed):
        return sheets, plan
    cur = int(plan.get("header_row") or 0)
    for h in (1, 2, 3, 4, 5):
        if h == cur:
            continue
        try:
            cand = read_sheets(data, filename, header_row=h)
        except Exception:
            continue
        c = cover(cand)
        if c > best:
            best, sheets = c, cand
            plan = dict(plan)
            plan["header_row"] = h
            if best >= len(needed):
                break
    return sheets, plan


def _deterministic_plan(data, filename):
    """大模型方案不可用时的确定性兜底：按表头关键词识别标准角色列。"""
    for h in (0, 1, 2, 3, 4, 5):
        try:
            shts = read_sheets(data, filename, header_row=h)
        except Exception:
            continue
        for _, df in shts:
            if df is None or len(df) == 0:
                continue
            cols = [str(c).strip() for c in df.columns]
            low = {c.lower(): c for c in cols}
            idx = next((c for c in cols if any(k in c for k in ("采样点", "sample_idx", "采样序号"))), None)
            lab = next((c for c in cols if any(k in c.lower() for k in ("故障标签", "label", "is_fault", "标签"))), None)
            seg = next((low.get(k) for k in ("segment", "segment_name", "阶段", "数据段", "划分", "split")), None)
            if seg is None:
                seg = next((c for c in cols if any(k in c for k in ("数据段", "划分", "阶段", "segment"))), None)
            case = next((low.get(k) for k in ("case_id", "案例", "案例编号")), None)
            if lab is None or seg is None:
                continue
            vals = set(df[seg].astype(str).str.strip().unique())
            if vals & (DEFAULT_SPLIT_TRAIN | DEFAULT_SPLIT_TEST):
                role = "split"
            else:
                role = "segment"
            roles = {"label": lab, role: seg}
            if idx:
                roles["sample_idx"] = idx
            if case:
                roles["case_id"] = case
            return dict(can_repair=True, header_row=h, transpose=False, roles=roles,
                        segment_values={}, label_values={}, split_values={},
                        drop_columns=[], fixed_case_name=None)
    return None


def _run_repair(data, filename, strict_msg, llm_chat, purpose):
    """读取表格 -> 大模型诊断 -> 执行方案。返回 (status, frames, report 或 失败 report)。"""
    stem = os.path.splitext(os.path.basename(filename or "上传文件"))[0]
    try:
        sheets = read_sheets(data, filename)
    except Exception as e:
        return "failed", None, _failed_report(
            "文件无法读取：%s" % e, "文件不是有效的 Excel/CSV 工作簿，连行列内容都无法查看。",
            strict_msg, ["用 Excel 重新另存为 .xlsx，或导出为 UTF-8 编码的 .csv 后重试",
                         "先下载界面建库面板的「下载建库示例」（测试数据/历史数据建库示例.xlsx）核对格式"],
            structure="")

    profile = build_profile(sheets)
    structure = describe_structure(sheets)
    plan, llm_err = _ask_plan(llm_chat, strict_msg, profile)
    if not isinstance(plan, dict):
        return "failed", None, _failed_report(
            "格式检查未通过，自动诊断不可用：" + (llm_err or "未知原因"),
            "严格解析失败，且大模型未能给出可用修复方案。", strict_msg, [], structure, llm_err=llm_err or "")

    analysis = str(plan.get("analysis") or "").strip()
    suggestions = _as_list(plan.get("suggestions"))
    if plan.get("can_repair") is not True:
        return "failed", None, _failed_report(
            "格式检查未通过，大模型判断不能自动修复。", analysis, strict_msg, suggestions, structure)

    sheets, plan = _correct_header_row(data, filename, sheets, plan)
    try:
        frames, actions = apply_plan(data, filename, sheets, plan, stem)
    except Exception as ex:
        dp = _deterministic_plan(data, filename)
        if dp is not None:
            try:
                dsheets = read_sheets(data, filename, header_row=int(dp["header_row"] or 0))
                frames, actions = apply_plan(data, filename, dsheets, dp, stem)
                actions = ["程序确定性兜底（" + str(dp["header_row"] + 1) + " 行为表头）"] + actions
                analysis = (analysis + "；" if analysis else "") + "大模型方案未覆盖表头角色，按表头关键词确定性恢复。"
            except Exception:
                return "failed", None, _failed_report(
                    "已尝试按大模型方案修复，但仍不符合格式要求：%s" % ex,
                    analysis, strict_msg, suggestions, structure, actions=[])
        else:
            return "failed", None, _failed_report(
                "已尝试按大模型方案修复，但仍不符合格式要求：%s" % ex,
                analysis, strict_msg, suggestions, structure, actions=[])

    report = dict(status="repaired",
                  summary=("已按大模型方案自动处理格式问题（%s），原解析报错：%s" % ("；".join(actions) or "规范化列名", strict_msg))
                  if actions else "已按大模型方案规范化格式",
                  analysis=analysis, actions=actions, suggestions=[], error=strict_msg, llm_error="")
    return "ok", frames, report


def prepare_history(data, filename, llm_chat=None):
    """建库用：严格解析历史数据；失败则大模型诊断/修复。

    返回 dict(status='ok'|'repaired'|'failed', cases, warnings, report)
    """
    stem = os.path.splitext(os.path.basename(filename or "历史数据"))[0]
    try:
        cases, warnings = parse_history_bytes(data, filename)
        rep = dict(status="ok", summary="格式检查通过：解析出 %d 个历史案例。" % len(cases),
                   analysis="", actions=[], suggestions=[], error="", llm_error="")
        return dict(status="ok", cases=cases, warnings=warnings, report=rep)
    except Exception as e:
        strict_msg = str(e)

    status, frames, report = _run_repair(data, filename, strict_msg, llm_chat, "history")
    if status == "failed":
        return dict(status="failed", cases=[], warnings=[], report=report)
    try:
        cases, warnings = parse_history_frames(frames, stem)
    except Exception as ex:
        rep = _failed_report("已尝试按大模型方案修复，但仍不符合格式要求：%s" % ex,
                             report.get("analysis", ""), strict_msg,
                             report.get("suggestions") or [], "",
                             actions=report.get("actions", []))
        return dict(status="failed", cases=[], warnings=[], report=rep)
    report["summary"] = "已自动处理格式问题（%s），解析出 %d 个历史案例；原解析报错：%s" % (
        "；".join(report.get("actions") or ["规范化列名"]), len(cases), strict_msg)
    if len(cases) == 1:
        warnings = list(warnings) + ["只解析到 1 个历史案例：可以建库，但案例越少推荐越不稳，建议补充更多历史批次"]
    return dict(status="repaired", cases=cases, warnings=warnings, report=report)


def prepare_query(csv_text, filename, llm_chat=None):
    """推荐用单案例查询文件：严格解析；失败则大模型诊断/修复。

    返回 dict(status='ok'|'repaired'|'failed', tr, te, meta, report)
    """
    try:
        tr, te, meta = parse_query_csv(csv_text)
        rep = dict(status="ok", summary="格式检查通过，未做修改。", analysis="", actions=[],
                   suggestions=[], error="", llm_error="")
        return dict(status="ok", tr=tr, te=te, meta=meta, report=rep)
    except Exception as e:
        strict_msg = str(e)

    data = (csv_text or "").encode("utf-8-sig")
    status, frames, report = _run_repair(data, filename or "查询数据.csv", strict_msg, llm_chat, "query")
    if status == "failed":
        return dict(status="failed", tr=None, te=None, meta=None, report=report)
    try:
        if len(frames) == 1:
            df = frames[0][1]
        else:
            df = pd.concat([f for _, f in frames], ignore_index=True)
        tr, te, meta = parse_query_frame(df)
    except Exception as ex:
        rep = _failed_report("已尝试按大模型方案修复，但仍不符合格式要求：%s" % ex,
                             report.get("analysis", ""), strict_msg,
                             report.get("suggestions") or [], "",
                             actions=report.get("actions", []))
        return dict(status="failed", tr=None, te=None, meta=None, report=rep)
    report["summary"] = "已自动处理格式问题（%s）；原解析报错：%s" % (
        "；".join(report.get("actions") or ["规范化列名"]), strict_msg)
    return dict(status="repaired", tr=tr, te=te, meta=meta, report=report)


def prepare_query_bytes(data, filename, llm_chat=None):
    """推荐用单案例查询文件（CSV / Excel 均可）：严格解析 -> 失败则大模型诊断修复。

    返回 dict(status='ok'|'repaired'|'failed', tr, te, meta, report)
    """
    name = filename or "查询数据.csv"
    ext = os.path.splitext(name)[1].lower()
    if ext not in (".csv", ".xlsx", ".xlsm", ".xls"):
        return dict(status="failed", tr=None, te=None, meta=None, report=_failed_report(
            "不支持的文件类型：%s" % (ext or "未知"), "查询文件仅支持 .csv / .xlsx / .xls。", "",
            ["另存为 .csv 或 .xlsx 后重新上传"]))
    if ext == ".csv":
        txt = None
        for enc in ("utf-8-sig", "utf-8", "gbk"):
            try:
                txt = data.decode(enc)
                break
            except UnicodeDecodeError:
                continue
        if txt is None:
            txt = data.decode("utf-8", errors="ignore")
        return prepare_query(txt, name, llm_chat=llm_chat)

    # Excel：已有 segment 列则直接走严格解析；否则交给大模型诊断/修复
    strict_msg = ""
    try:
        sheets = read_sheets(data, name)
        for sn, df in sheets:
            if df is None or len(df) == 0:
                continue
            dfc = df.copy()
            dfc.columns = [str(c).strip() for c in dfc.columns]
            if "segment" not in dfc.columns:
                continue
            try:
                tr, te, meta = parse_query_frame(dfc)
                rep = dict(status="ok", summary="格式检查通过，未做修改。", analysis="", actions=[],
                           suggestions=[], error="", llm_error="")
                return dict(status="ok", tr=tr, te=te, meta=meta, report=rep)
            except Exception as ex:
                strict_msg = str(ex)
        if not strict_msg:
            strict_msg = "查询文件缺少 segment 列（应为 normal_train / to_detect_before_fault / to_detect_after_fault）"
    except Exception as ex:
        strict_msg = str(ex)

    status, frames, report = _run_repair(data, name, strict_msg, llm_chat, "query")
    if status == "failed":
        return dict(status="failed", tr=None, te=None, meta=None, report=report)
    try:
        df = frames[0][1] if len(frames) == 1 else pd.concat([f for _, f in frames], ignore_index=True)
        tr, te, meta = parse_query_frame(df)
    except Exception as ex:
        rep = _failed_report("已尝试按大模型方案修复，但仍不符合格式要求：%s" % ex,
                             report.get("analysis", ""), strict_msg,
                             report.get("suggestions") or [], "",
                             actions=report.get("actions", []))
        return dict(status="failed", tr=None, te=None, meta=None, report=rep)
    report["summary"] = "已自动处理格式问题（%s）；原解析报错：%s" % (
        "；".join(report.get("actions") or ["规范化列名"]), strict_msg)
    return dict(status="repaired", tr=tr, te=te, meta=meta, report=report)
