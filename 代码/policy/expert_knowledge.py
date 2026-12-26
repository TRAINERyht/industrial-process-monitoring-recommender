# -*- coding: utf-8 -*-
"""专家知识库：专家录入的长期经验与默认选型约束。

与每轮对话中单独给出的临时约束不同，专家知识一经录入即持久保存，
作为系统内在的默认约束，在每次推荐与约束重排中自动生效，无需重复说明。
数值约束由确定性规则从专家原文中解析，大模型不直接产出排名或分数；
无法结构化的条文仍作为背景知识注入大模型上下文，用于解释与需求理解。
"""
import datetime
import json
import os
import re

from ..config import CODE_DIR
from . import constraint as policy

EXPERT_FILE = os.path.join(CODE_DIR, "llm", "expert_knowledge.json")

LEVEL_ORDER = {"none": 0, "light": 1, "strict": 2}

EXPERT_HINT = re.compile(
    r"专家知识|以下是专家|以下这些是专家|作为专家知识|录入专家|添加专家|记住以下专家|"
    r"专家经验|专家建议|工艺约定|默认约束|_default_expert", re.I
)
EXPERT_CLEAR = re.compile(r"清空|删除|移除|取消|作废|清除", re.I)
EXPERT_VIEW = re.compile(r"查看|列出|显示|有哪些|当前", re.I)
EXPERT_PREFIX = re.compile(
    r"^\s*(?:请|帮我)?\s*(?:把以下(?:内容|这些|规则|要求)?(?:作为|录入为|记为|加入)?\s*专家知识|"
    r"录入专家知识|添加专家知识|以下(?:这些)?是专家知识|以下是专家(?:经验|建议)|"
    r"记住以下(?:专家知识|专家经验|内容)|专家知识(?:录入|如下|：|:))\s*[：:]?\s*",
    re.I
)


def _now():
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def load_entries():
    """读取专家条目列表；文件不存在或损坏时返回空列表。"""
    if not os.path.exists(EXPERT_FILE):
        return []
    try:
        with open(EXPERT_FILE, encoding="utf-8") as f:
            data = json.load(f)
        items = data.get("entries") if isinstance(data, dict) else data
        if not isinstance(items, list):
            return []
        out = []
        for it in items:
            if not isinstance(it, dict):
                continue
            txt = str(it.get("text") or "").strip()
            if txt:
                out.append(dict(id=str(it.get("id") or ""), text=txt,
                                added_at=str(it.get("added_at") or "")))
        return out
    except Exception:
        return []


def save_entries(entries):
    """写回专家条目并刷新解析结果。"""
    clean = []
    for it in entries or []:
        txt = str(it.get("text") or "").strip()
        if txt:
            clean.append(dict(id=str(it.get("id") or ""), text=txt,
                              added_at=str(it.get("added_at") or _now())))
    os.makedirs(os.path.dirname(EXPERT_FILE), exist_ok=True)
    with open(EXPERT_FILE, "w", encoding="utf-8") as f:
        json.dump(dict(entries=clean, updated_at=_now()), f, ensure_ascii=False, indent=2)
    return clean


def add_entry(text):
    entries = load_entries()
    txt = str(text or "").strip()
    if not txt:
        return entries, "专家知识内容不能为空"
    if len(txt) > 1500:
        return entries, "单条专家知识不超过 1500 字，请分条录入"
    if any(e["text"] == txt for e in entries):
        return entries, "该条专家知识已存在，未重复录入"
    eid = "ek_%d_%d" % (int(__import__("time").time() * 1000), len(entries) + 1)
    entries.append(dict(id=eid, text=txt, added_at=_now()))
    return save_entries(entries), None


def _merge_expert(base, parsed):
    """把一条解析出的约束并入专家默认约束：数值取更严格者，排除族取并集。"""
    for k in ("exclude_families", "prefer_families"):
        base[k] = sorted(set(base.get(k) or []) | set(parsed.get(k) or []))
    base["prefer_families"] = [f for f in base["prefer_families"]
                               if f not in base["exclude_families"]][:2]
    for k in ("speed", "memory", "accuracy"):
        base[k] = max([base.get(k, "none"), parsed.get(k, "none")],
                      key=lambda v: LEVEL_ORDER.get(v, 0))
    if parsed.get("robustness") == "light":
        base["robustness"] = "light"
    for k in ("latency_limit_ms", "mem_limit_kb"):
        a, b = base.get(k), parsed.get(k)
        base[k] = min(a, b) if (a is not None and b is not None) else (a if a is not None else b)
    a, b = base.get("f1_min"), parsed.get("f1_min")
    base["f1_min"] = max(a, b) if (a is not None and b is not None) else (a if a is not None else b)
    base["edge_node"] = bool(base.get("edge_node") or parsed.get("edge_node"))
    return base


def default_parsed(entries=None):
    """把全部专家条文确定性解析为一份默认约束向量。"""
    empty = policy.normalize({})
    for k in ("latency_limit_ms", "mem_limit_kb", "f1_min"):
        empty[k] = None
    empty["edge_node"] = False
    for e in (entries if entries is not None else load_entries()):
        p = policy.rule_parse(e["text"])
        _merge_expert(empty, p)
    return empty


def merge_constraints(expert, user):
    """分层合并：专家知识为内在默认约束，始终生效；本轮临时约束可追加更严要求或改变倾向方法族。"""
    e = dict(expert or default_parsed())
    u = policy.normalize(user or {})
    if isinstance(user, dict):
        for k in ("latency_limit_ms", "mem_limit_kb", "f1_min"):
            if user.get(k) is not None:
                u[k] = user[k]
        u["edge_node"] = bool(user.get("edge_node", False))
    out = dict(u)
    out["exclude_families"] = sorted(set(u["exclude_families"]) | set(e.get("exclude_families") or []))
    if not u["prefer_families"]:
        out["prefer_families"] = [f for f in (e.get("prefer_families") or [])
                                  if f not in out["exclude_families"]][:2]
    else:
        out["prefer_families"] = [f for f in u["prefer_families"]
                                  if f not in out["exclude_families"]][:2]
    for k in ("speed", "memory", "accuracy"):
        out[k] = max([u.get(k, "none"), e.get(k, "none")], key=lambda v: LEVEL_ORDER.get(v, 0))
    if e.get("robustness") == "light" or u.get("robustness") == "light":
        out["robustness"] = "light"
    for k in ("latency_limit_ms", "mem_limit_kb"):
        a, b = u.get(k), e.get(k)
        out[k] = min(a, b) if (a is not None and b is not None) else (a if a is not None else b)
    a, b = u.get("f1_min"), e.get("f1_min")
    out["f1_min"] = max(a, b) if (a is not None and b is not None) else (a if a is not None else b)
    out["edge_node"] = bool(u.get("edge_node") or e.get("edge_node"))
    return out


def describe_parsed(p):
    """把默认约束向量转成中文摘要，供界面与事实包展示。"""
    p = p or {}
    parts = []
    if p.get("exclude_families"):
        parts.append("排除 " + "/".join(p["exclude_families"]))
    if p.get("prefer_families"):
        parts.append("倾向 " + "/".join(p["prefer_families"]))
    for key, label in (("speed", "速度优先"), ("memory", "内存/硬件受限"),
                       ("accuracy", "精度优先"), ("robustness", "稳健优先")):
        if p.get(key) not in (None, "", "none"):
            parts.append(label + ("（强）" if p[key] == "strict" else ""))
    if p.get("latency_limit_ms") is not None:
        parts.append("实测耗时 ≤ %.1f ms" % p["latency_limit_ms"])
    if p.get("mem_limit_kb") is not None:
        parts.append("峰值内存 ≤ %.0f MB" % (p["mem_limit_kb"] / 1024.0))
    if p.get("f1_min") is not None:
        parts.append("库内 F1 ≥ %.2f" % p["f1_min"])
    if p.get("edge_node"):
        parts.append("本机边缘硬件")
    return "；".join(parts)


def expert_state():
    entries = load_entries()
    parsed = default_parsed(entries)
    return dict(ok=True, entries=entries, n_entries=len(entries),
                parsed=parsed, summary=describe_parsed(parsed))


def format_expert_context():
    """注入大模型系统提示的专家知识背景（区分默认约束与单次约束）。"""
    entries = load_entries()
    if not entries:
        return "当前未录入专家知识。"
    p = default_parsed(entries)
    lines = ["【专家知识库：以下为专家预先录入的长期经验，默认内在生效，并非用户本轮新提出的约束】"]
    for i, e in enumerate(entries, 1):
        lines.append("%d. %s" % (i, e["text"]))
    s = describe_parsed(p)
    if s:
        lines.append("已由数值内核确定性解析为默认约束：" + s +
                     "；该约束已参与每次推荐的约束重排，不得说成用户刚刚提出的要求。")
    else:
        lines.append("以上条文未含可量化的选型约束，仅作为解释与需求理解时的背景知识，不得据此编造数值或改动内核排序。")
    lines.append("专家知识默认生效；用户本轮单独给出的约束为临时要求，可追加更严格的数值/性能条件或改变倾向方法族，"
                 "专家默认约束不被本轮未提及的字段抹除；如需放宽专家默认限制，应修改或删除对应专家条目。")
    return "\n".join(lines)


def handle_expert_command(q):
    """识别对话框里的专家知识录入/查看/清空指令；非相关消息返回 None。"""
    t = str(q or "").strip()
    if not t or not EXPERT_HINT.search(t):
        return None
    if EXPERT_CLEAR.search(t) and not re.search(r"排除|禁用|不要|剔除|避免", t):
        save_entries([])
        return dict(content="已清空专家知识库。后续推荐不再应用专家默认约束。",
                    expert_changed=True)
    body = EXPERT_PREFIX.sub("", t).strip()
    if body == t and not re.search(r"录入|添加|作为专家知识|以下是专家|记住", t):
        st = expert_state()
        if EXPERT_VIEW.search(t):
            lines = ["当前专家知识库共 %d 条：" % st["n_entries"]]
            lines += ["%d. %s" % (i, e["text"]) for i, e in enumerate(st["entries"], 1)]
            lines.append("生效的默认约束：" + (st["summary"] or "无量化约束，仅作背景知识"))
            return dict(content="\n".join(lines), expert_changed=False)
        return None
    if not body:
        st = expert_state()
        return dict(content="当前专家知识库共 %d 条；生效的默认约束：%s。"
                             % (st["n_entries"], st["summary"] or "无量化约束，仅作背景知识"),
                    expert_changed=False)
    entries, err = add_entry(body)
    if err:
        return dict(content=err, expert_changed=False)
    s = describe_parsed(default_parsed(entries))
    msg = "已录入专家知识（当前共 %d 条），后续每次推荐与约束重排都会默认生效，无需重复说明。" % len(entries)
    if s:
        msg += "\n已解析为默认约束：" + s + "；后续本轮约束可追加更严要求或改变倾向方法族，如需放宽请修改或删除该专家条目。"
    else:
        msg += "\n该条未含可量化选型条件，将作为解释与需求理解的背景知识注入大模型。"
    return dict(content=msg, expert_changed=True)
