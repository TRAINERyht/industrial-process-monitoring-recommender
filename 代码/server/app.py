# -*- coding: utf-8 -*-
"""HTTP 服务：对话界面 + 案例库管理（切换 / 新建 / 追加）+ 数值推荐内核。

启动：项目根目录下 python run.py，然后浏览器打开 http://127.0.0.1:8767
"""
import base64
import json
import os
import re
import sys
import threading
import time
import traceback
from urllib.parse import urlparse

HERE = os.path.dirname(os.path.abspath(__file__))
CODE_DIR = os.path.dirname(HERE)
ROOT_DIR = os.path.dirname(CODE_DIR)
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from 代码.config import (PORT, WEB_UI, HISTORY_EXAMPLE, EXAMPLES_FILE, LLM_CONFIG as CFG_PATH)  # noqa: E402
from 代码.library.store import (load_library, make_recommender, effective_profile,  # noqa: E402
                              build_method_note, get_active_name, set_active,
                              all_library_summaries, list_library_names, safe_library_name)
from 代码.library.recommender import TOPK, TOP10, EXACT_MATCH_DIST  # noqa: E402
from 代码.library.ingest import parse_query_csv  # noqa: E402
from 代码.library.repair import prepare_history, prepare_query, prepare_query_bytes, FormatError  # noqa: E402
from 代码.library.builder import build_library, _prepare_arrays, _cap_case  # noqa: E402
from 代码.library.measure import run_measurement  # noqa: E402
from 代码.features.multi_view import multi_view_features  # noqa: E402
from 代码.policy.constraint import llm_parse, need_parse, normalize, rerank  # noqa: E402
from 代码.policy import constraint as policy  # noqa: E402
from 代码.policy import expert_knowledge as ek  # noqa: E402
from 代码.policy import reason_chain as rc  # noqa: E402
from 代码.hardware import detect_hardware, save_hardware  # noqa: E402
from 代码.llm.client import LLMClient, load_presets, save_presets  # noqa: E402
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer  # noqa: E402

CLIENT = LLMClient()
STATE_LOCK = threading.RLock()
JOB_LOCK = threading.Lock()
MEASURE_LOCK = threading.Lock()
JOBS = {}
STATE = None

_COMMON_SYSTEM = (
    "你是工业过程监测的模型推荐助手。数值推荐内核负责计算排名、分数和约束过滤，你负责理解需求、解析约束、解释结果和普通对话。"
    "用户可在「案例推荐」上传单个待检测数据（CSV / Excel），在「新建案例库」上传带 segment 列的历史数据建库；"
    "上传文件格式不符合要求时，系统会先自动检查并尝试按大模型给出的方案修复，无法修复时如实说明问题和修改办法。"
    "只使用用户提供的数据和上下文中的信息，不编造实验结果、模型名称或指标数字；不确定时直接说明。"
    "用户用自然语言要求切换或调整大模型配置时，系统会自动处理，不要编造配置结果。"
    "专家知识库由领域专家预先录入，属于内在的默认约束，在每次推荐与约束重排中自动生效；"
    "用户每轮单独提出的约束是临时要求，可追加更严格条件或改变倾向方法族，专家默认约束不被本轮未提及的字段抹除；"
    "不要把专家知识说成用户刚刚提出的要求。"
    "推理必须严格遵循固定的 1→6 步思维链（数据轮 Observe/Think/Act → 知识轮 Reason → 校验轮 Observe/Refine）："
    "① 感知与维度核验 → ② 过程特征提取 → ③ 相似案例匹配 → ④ 推荐排序分计算 → ⑤ 知识约束重排 → ⑥ 事实校验与解释；"
    "不得跳步、颠倒顺序或补造中间数值，每一步只引用事实包中给出的真实观测值。"
)

SYSTEM = (
    _COMMON_SYSTEM +
    "回答严格按固定 1→6 步编号组织，步骤 5 列出最终 Top-5 及其原有数字，步骤 6 说明推荐排序分与离线统计口径；"
    "按其排名顺序和原有数字复述，不自行重排、改动或新增数字。回答不超过 260 字。"
)

SYSTEM_FREE = (
    _COMMON_SYSTEM +
    "当前为自由推理模式：仍须按固定 1→6 步思维链先写出内核的客观观测与解释，"
    "步骤 5 先以一行列出内核 Top-5 的模型名和推荐排序分并标明为内核参考结果；"
    "在步骤 6 完成事实校验后，可结合方法族特性与约束自行推理，给出自己的排序或结论并说明理由，并说明这是自由推理结果、不保证复现。"
    "只能引用上下文中出现过的模型名与数字，不编造指标、耗时、内存或模型。"
    "没有数值推荐结果时正常对话，不虚构推荐。回答不超过 450 字。"
)

SYSTEM_SMALLTALK = (
    "你是面向工业过程监测的模型推荐助手，负责理解需求、解析约束、解释推荐结果和普通对话。"
    "当前用户只是在问候、询问你的身份或能力，请自然、简短地回应，不超过 120 字；"
    "不要输出模型排名、预测分、指标数字或思维链步骤，也不要编造上传文件的分析结论。"
)

SMALLTALK_FALLBACK = (
    "你好，我是面向工业过程监测的模型推荐助手。可以上传待检测数据获取 Top-5 候选与固定 6 步思维链解释，"
    "按自然语言约束或专家知识默认约束重排，并用历史数据新建或扩充案例库、实测 27 个模型的真实 F1。"
)

_SMALLTALK_EXACT = re.compile(
    r"^(你好|您好|嗨|哈喽|hi|hello|hey|在吗|在么|你是谁|你是什么|你叫什么|"
    r"介绍一下你自己|介绍下自己|自我介绍|你能做什么|你是干什么|"
    r"谢谢|感谢|多谢|辛苦了|好的|嗯|ok)[！？。!?.,，~～\s]*$", re.I)
_SMALLTALK_HINT = ("你好", "您好", "你是谁", "你叫什么", "介绍一下自己", "介绍下自己", "你能做什么", "你是干什么", "嗨")
_BUSINESS_WORDS = ("推荐", "模型", "数据", "约束", "实测", "案例", "格式", "上传", "F1", "top",
                   "故障", "检测", "内存", "耗时", "精度", "稳健", "专家", "知识", "硬件",
                   "建库", "扩充", "修复", "对比", "指标", "距离", "拒答", "sfa", "pca", "cva")


def is_smalltalk(q):
    """纯问候、身份/能力询问或简短寒暄，不应触发文件推荐或拒答流程。"""
    s = (q or "").strip()
    if not s or len(s) > 40:
        return False
    if _SMALLTALK_EXACT.match(s):
        return True
    low = s.lower()
    return any(k in s for k in _SMALLTALK_HINT) and not any(k in low for k in _BUSINESS_WORDS)


MODES = {
    "constraint": dict(label="约束模式（可复现）", reproducible=True, temperature=0.0),
    "free": dict(label="自由推理模式（不保证可复现）", reproducible=False, temperature=0.6),
}


def chat_mode_of(req):
    m = str((req or {}).get("mode") or "constraint").strip().lower()
    return m if m in MODES else "constraint"


def mask_key(k):
    k = k or ""
    return (k[:6] + "****" + k[-4:]) if len(k) > 12 else ("****" if k else "")


def public_config():
    return dict(label=CLIENT.label, base_url=CLIENT.base_url, model=CLIENT.model,
                max_tokens=CLIENT.max_tokens, api_key_masked=mask_key(CLIENT.api_key),
                has_key=bool(CLIENT.api_key), presets=load_presets(),
                env_override=[k for k in ("base_url", "api_key", "model", "label")
                              if os.environ.get("LLM_" + k.upper()) is not None])


def persist_and_apply_config(cfg):
    """写回 llm_config.json 并热替换全局 CLIENT。"""
    global CLIENT
    old = {}
    if os.path.exists(CFG_PATH):
        with open(CFG_PATH, encoding="utf-8") as f:
            old = json.load(f)
    old.update({k: cfg[k] for k in ("label", "base_url", "api_key", "model", "max_tokens")})
    with open(CFG_PATH, "w", encoding="utf-8") as f:
        json.dump(old, f, ensure_ascii=False, indent=2)
    CLIENT = LLMClient(cfg)


def load_state(name=None):
    """加载案例库并构建推荐器与模型画像。"""
    name = name or get_active_name()
    if not name:
        raise FileNotFoundError("案例库目录为空，请先放入案例库或通过界面新建")
    lib = load_library(name)
    rec, ref_idx = make_recommender(lib)
    prof = effective_profile(lib)
    return dict(name=name, lib=lib, rec=rec, ref_idx=ref_idx, profile=prof,
                method_note=build_method_note(lib),
                k=int(lib["cfg"].get("k", 3)),
                metric=lib["cfg"].get("metric", "euclid_robust"),
                f1_term=prof.get("f1_term", "H块均F1"),
                n_ref=int(len(ref_idx)), n_cases=int(len(ref_idx)),
                lib_type=lib["cfg"].get("type", "user"),
                description=lib["cfg"].get("description", ""))


def activate_library(name):
    global STATE
    st = load_state(name)
    set_active(name)
    with STATE_LOCK:
        STATE = st
    return st


def llm_chat(system, user, max_tokens=300):
    return CLIENT.chat([dict(role="system", content=system),
                        dict(role="user", content=user)],
                       max_tokens=max_tokens, temperature=0.0, timeout=180)


def has_constraint(parsed):
    """解析结果里是否至少有一项有效约束；纯追问/解释不算。"""
    p = parsed or {}
    if p.get("exclude_families") or p.get("prefer_families"):
        return True
    for k in ("speed", "memory", "accuracy", "robustness"):
        if p.get(k) not in (None, "", "none"):
            return True
    for k in ("latency_limit_ms", "mem_limit_kb", "f1_min"):
        if p.get(k) is not None:
            return True
    return bool(p.get("edge_node"))


def format_abstain(rec):
    """没有相似历史案例时的固定回复（不调用大模型，避免凭空给出推荐）。"""
    libinfo = rec.get("library") or {}
    nd = rec.get("nearest_distance")
    wd = rec.get("warn_distance", 6.0)
    rj = rec.get("reject_distance", 9.0)
    sims = rec.get("similar_cases") or []
    nn_txt = "；".join("%s（距离 %.2f，相似度 %.3f）" % (s["case"], s.get("distance", 0.0), s["similarity"])
                      for s in sims[:3]) if sims else "无"
    lines = [
        "没有给出模型推荐：固定思维链在步骤 3（相似案例匹配）终止，未进入预测与重排。"
        "当前案例库「%s」中没有与上传数据足够相似的历史案例。" % libinfo.get("name", ""),
        "最近邻距离 %.2f，超过拒答阈值 %.2f（越小越相似；常规相似案例约在 %.1f 以内，%.1f–%.1f 为低置信）。"
        % (nd, rj, wd, wd, rj),
        "最接近的参考案例：" + nn_txt + "。",
        "可能原因：该工况尚未入库，变量或采样长度与库内案例差异过大，或者上传的只是过短片段。",
        "建议：切换到包含同类工况的案例库；或用「新建 / 扩充案例库」补充同工况历史数据后重新上传。",
    ]
    return "\n".join(lines)


def compute_recommendation(csv_text=None, file_name="上传文件", data_b64=None):
    st = STATE
    if data_b64:
        try:
            data = base64.b64decode(data_b64, validate=False)
        except Exception:
            return dict(ok=False, error="文件内容解码失败")
        if not data:
            return dict(ok=False, error="文件为空")
        rep = prepare_query_bytes(data, file_name, llm_chat=llm_chat)
    else:
        rep = prepare_query(csv_text or "", file_name, llm_chat=llm_chat)
    if rep["status"] == "failed":
        rd = rep["report"]
        return dict(ok=False, error=rd.get("summary") or "数据格式检查未通过", format_report=rd)
    tr, te, meta = rep["tr"], rep["te"], rep["meta"]
    fr = rep["report"] if rep["status"] == "repaired" else None
    advisory = ""
    if st.get("lib", {}).get("cfg", {}).get("type") == "user" and st["n_ref"] < 10:
        advisory = ("当前案例库只有 %d 个历史案例，参考样本偏少，推荐结果波动可能较大，"
                    "建议补充更多同工况历史案例。" % st["n_ref"])
    trp, tep, s_cap, e_cap = _cap_case(*_prepare_arrays(tr, te),
                                       int(meta["fault_start"]) if meta.get("fault_start") is not None else 0,
                                       int(meta["fault_end"]) if meta.get("fault_end") is not None else len(te))
    v, _ = multi_view_features(trp, tep)
    raw = st["rec"].recommend_one(v, topk=TOP10)
    prof = st["profile"].get("models", {})
    support = raw.get("support_status", "ok")
    nd = raw.get("nearest_distance")
    wd = raw.get("warn_distance", 6.0)
    rj = raw.get("reject_distance", 9.0)
    libinfo = dict(name=st["name"], n_ref=st["n_ref"], n_cases=st["n_cases"],
                   k=st["k"], metric=st["metric"], f1_term=st["f1_term"],
                   warn_distance=round(wd, 3), reject_distance=round(rj, 3),
                   exact_match_dist=round(raw.get("exact_match_dist", EXACT_MATCH_DIST), 4))

    def with_profile(c):
        p = prof.get(c["model"], {})
        return dict(c, runtime_ms=p.get("runtime_ms"), peak_kb=p.get("peak_kb"),
                    mean_f1_H=p.get("mean_f1_H"), p10_f1_H=p.get("p10_f1_H"))

    if support == "none":
        rec = dict(
            ok=True, abstain=True, file=file_name, data_shape=meta,
            method_note=st["method_note"],
            top5=[], top10=[], full_ranking=[], similar_cases=raw["similar_cases"],
            excluded=[], constraint_desc="", library=libinfo, f1_term=st["f1_term"],
            format_report=fr, advisory="", nearest_distance=nd, support_status="none",
            warn_distance=wd, reject_distance=rj, low_confidence=False,
            brief="已在案例库「%s」检索，但没有发现足够相似的历史案例，未给出推荐。" % st["name"],
        )
        rec["abstain_message"] = format_abstain(rec)
        return rec

    if support == "low":
        msg = ("最近邻距离 %.2f 超过预警阈值 %.1f（拒答阈值 %.1f），库内缺少高度相似案例，"
               "推荐结果置信度较低，建议补充同工况历史案例。" % (nd, wd, rj))
        advisory = (advisory + " " + msg).strip() if advisory else msg

    out = dict(
        ok=True, abstain=False, file=file_name, data_shape=meta,
        method_note=st["method_note"],
        top5=[with_profile(c) for c in raw["top_candidates"][:TOPK]],
        top10=[with_profile(c) for c in raw["top_candidates"]],
        full_ranking=[with_profile(c) for c in raw["full_ranking"]],
        similar_cases=raw["similar_cases"],
        match=raw.get("match"),
        excluded=[], constraint_desc="", library=libinfo, f1_term=st["f1_term"],
        format_report=fr, advisory=advisory,
        nearest_distance=nd, support_status=support, warn_distance=wd, reject_distance=rj,
        low_confidence=(support == "low"),
        brief=("特征与库内已入库案例「%s」几乎一致，直接复用该案例的 27 模型 F1 排序。" %
               raw["match"]["case"] if (raw.get("match") or {}).get("type") == "exact"
               else "已提取 39 维特征，在案例库「%s」中检索最相似的 %d 个历史案例并按相似度加权汇总 F1。"
               % (st["name"], st["k"])),
    )
    expert = ek.default_parsed() if ek.load_entries() else None
    if expert:
        out, _ = rerank(out, normalize({}), st["profile"], expert_parsed=expert)
    return out


def format_rec_fact(rec, free=False):
    """给大模型的事实包：只允许引用其中的模型名、分数、实测开销与案例编号。"""
    st = STATE
    libinfo = rec.get("library") or {}
    lib_name = libinfo.get("name", st["name"])
    n_ref = libinfo.get("n_ref", st["n_ref"])
    f1_term = rec.get("f1_term") or st["f1_term"]
    head = ("【数值推荐内核参考结果：下列模型名与数字只能原样引用，不得新增或编造】" if free
            else "【数值推荐内核已算出的结果，必须以此为准，不得改写或新增分数】")
    lines = [head,
             policy.HARDWARE.get("summary_line", ""),
             "当前案例库：%s（参考 %d 个历史案例）" % (lib_name, n_ref),
             rec.get("method_note") or st["method_note"],
             "当前排序：" + (rec.get("constraint_desc") or "无额外约束，按推荐排序分排序")]
    if rec.get("expert_constraints") and ek.describe_parsed(rec["expert_constraints"]):
        lines.append("专家知识默认约束（专家预先录入、默认内在生效，不是用户本轮提出的要求）：" +
                     ek.describe_parsed(rec["expert_constraints"]))
    if rec.get("nearest_distance") is not None:
        lines.append("最近邻距离 %.2f（越小越相似；常规相似案例约在 %.1f 以内，超过 %.1f 为低置信）" %
                     (rec["nearest_distance"], rec.get("warn_distance", 6.0),
                      rec.get("warn_distance", 6.0)))
    if rec.get("low_confidence"):
        lines.append("注意：最近邻距离已超过预警阈值，库内缺少高度相似案例，必须在回答开头提醒用户"
                     "结果置信度较低，建议补充同工况历史案例，不要当作可靠推荐。")
    if rec.get("infeasible_reasons"):
        lines.append("；".join(rec["infeasible_reasons"]))
        if rec.get("relax_suggestions"):
            lines.append("可选放宽条件：" + "；".join(rec["relax_suggestions"]) + "。")
    for c in rec["top5"]:
        lines.append("%d. %s（%s族）推荐排序分 %.4f，实测耗时 %s ms，峰值内存 %s KB，%s %s" %
                     (c["rank"], c["model"], c["family"], c["predicted"],
                      c.get("runtime_ms"), c.get("peak_kb"), f1_term, c.get("mean_f1_H")))
    if rec.get("alternatives"):
        lines.append("需放宽条件的备选（不满足全部硬约束，不得当作合规候选）：" +
                     "；".join("%s（违反：%s）推荐排序分 %.4f" %
                              (c["model"], "、".join(c.get("reasons") or []), c["predicted"])
                              for c in rec["alternatives"]))
    lines.append("相似历史案例：" + "、".join(
        "%s 相似度 %.4f" % (s["case"], s["similarity"]) for s in rec["similar_cases"]))
    if (rec.get("match") or {}).get("type") == "exact":
        lines.append("精确命中库内已入库案例「%s」（特征距离 %.4f），直接复用该案例的 27 模型 F1 排序。" %
                     (rec["match"].get("case", ""), rec["match"].get("distance", 0.0)))
    if rec.get("excluded"):
        lines.append("已按用户约束排除的方法族：" + "、".join(rec["excluded"]))
    if free:
        rows = rec.get("full_ranking") or rec["top5"]
        lines.append("内核可行候选排序（%d 个候选，模型:推荐排序分/综合分）：" % len(rows) +
                     "；".join("%s:%.4f/%.4f" % (c["model"], c["predicted"],
                                                 c.get("composite", c["predicted"]))
                              for c in rows))
        lines.append("以上只有 Top-5 给出了耗时、峰值内存与 %s；其余候选没有这些数字，不得编造。" % f1_term)
    lines.append("注意：推荐排序分不是这些模型在该数据上的真实 F1；实测耗时/内存/%s 是离线统计结果，"
                 "也不要说成这段数据的真实 F1。" % f1_term)
    lines.append("合规候选仅含满足全部硬约束的模型；需放宽条件的备选单列展示，不得当成合格候选推荐。")
    return "\n".join(lines)


def format_chain_fact(rec, free=False):
    """固定思维链事实包：6 步实际观测值 + 允许引用的模型名与数字。"""
    return rc.chain_steps_fact(rec) + "\n\n" + format_rec_fact(rec, free=free)


def format_measure_fact(m):
    """把实测 F1 结果整理成事实包，供大模型回答追问时引用。"""
    rows = m.get("rows") or []
    if not rows:
        return ""
    lines = ["【该文件实测 F1 结果（全部 %d 个候选模型已在故障段上跑完，逐点 F1，非推荐排序分）】" %
             m.get("n_models", len(rows)),
             "实测 Top-5：" + "、".join("%s %.4f" % (r["model"], r.get("f1", 0.0)) for r in rows[:5])]
    comp = m.get("comparison")
    if comp:
        lines.append("预测 Top-5：" + "、".join(comp.get("predicted_top5") or []))
        lines.append("预测 Top-10：" + "、".join(comp.get("predicted_top10") or []))
        lines.append("预测排除（末 5 名）：" + "、".join(comp.get("predicted_excluded") or []))
        lines.append("Top-5 重合 %d/5，Top-10 重合 %d/10，预测排除末 5 名中 %d/5 落在实测末 5 名；"
                     "预测第 1 名实测排名 #%s；推荐排序分与实测 F1 的 Spearman ρ=%s" %
                     (comp.get("overlap_count", 0), comp.get("overlap10_count", 0),
                      comp.get("excluded_hit_count", 0), comp.get("predicted_top1_actual_rank"),
                      comp.get("spearman")))
    lines.append("引用实测数字必须以本段为准，不得改编；实测 F1 与推荐排序分不是同一量，不要混说。")
    return "\n".join(lines)


def verify_order(txt, rec):
    """核验大模型复述的 Top-5 顺序与数值内核一致。"""
    clean = (txt or "").replace("\\_", "_").replace("\\", "")
    pos = [clean.find(c["model"]) for c in rec["top5"]]
    if any(p < 0 for p in pos) or pos != sorted(pos):
        return False
    return True


def verify_numbers(txt, rec):
    """核验每个 Top-5 候选后面确实出现了内核推荐排序分（4 位或 3 位小数）。"""
    clean = (txt or "").replace("\\_", "_").replace("\\", "")
    for c in rec.get("top5") or []:
        pos = clean.find(c["model"])
        if pos < 0:
            return False
        win = clean[pos:pos + 120]
        p = float(c["predicted"])
        if (("%.4f" % p) not in win) and (("%.3f" % p) not in win):
            return False
    return True


def template_reply(rec):
    """固定 6 步思维链回退模板（约束模式事实校验不通过时使用）。"""
    return rc.template_chain_reply(rec)


def build_cfg_from_req(req):
    cur = CLIENT.cfg
    cfg = dict(cur)
    for k in ("label", "base_url", "model"):
        if (req.get(k) or "").strip():
            cfg[k] = req[k].strip()
    if req.get("api_key"):
        cfg["api_key"] = req["api_key"].strip()
    if req.get("max_tokens"):
        try:
            cfg["max_tokens"] = max(64, int(req["max_tokens"]))
        except ValueError:
            pass
    cfg["base_url"] = cfg["base_url"].rstrip("/")
    return cfg


def test_client(cfg):
    c = LLMClient(cfg)
    t0 = time.time()
    txt, _ = c.chat([dict(role="user", content="只回复两个字：就绪")],
                    max_tokens=64, temperature=0.0, timeout=60)
    return txt[:80], round(time.time() - t0, 2)


# ----------------------------- 设备信息检测 -----------------------------

HW_HINT = re.compile(r"设备信息|硬件信息|设备配置|硬件配置|本机配置|本机硬件|本机设备|电脑配置|机器配置|"
                     r"配置信息|设备情况|硬件情况|检测设备|检测本机|检测当前设备|识别设备")


def handle_hardware_command(q):
    """自然语言要求检测本机设备信息。"""
    q = (q or "").strip()
    if not q or not HW_HINT.search(q):
        return None
    if ("推荐" in q or "选型" in q or "模型" in q) and not ("检测" in q or "设备信息" in q or "硬件信息" in q):
        return None
    try:
        info = detect_hardware()
        save_hardware(info)
        policy.reload_hardware()
    except Exception as e:
        return dict(content="设备信息检测失败：%s" % e)
    return dict(content="已检测并更新本机设备信息：\n%s\n后续的实时/内存约束判断与需求解析会按这台机器的实际硬件计算。" %
                         (info.get("summary_line") or info.get("label", "")))


# ----------------------------- 自然语言改模型设置 -----------------------------

CONFIG_HINT = re.compile(
    r"大模型|模型设置|模型接口|api\s*key|deepseek|深度求索|chatgpt|gpt|qwen|通义|千问|混元|hunyuan|"
    r"lm\s*studio|ollama|硅基流动|siliconflow|vllm|max_tokens|最大输出|接口地址|base_?url", re.I)
CONFIG_ACTION = re.compile(r"切换|换|改|用|设为|设置|配置|调|连接|接入|添加|增加|保存|删除|删掉|去掉", re.I)


def _config_system():
    cfg = CLIENT.cfg
    presets = load_presets()
    plines = "\n".join("- %s | base_url=%s | model=%s | label=%s" %
                       (p["name"], p["base_url"], p["model"], p["label"]) for p in presets) or "（无）"
    return (
        "你是模型设置助手。用户可能用自然语言要求切换或调整系统使用的大模型/接口配置。"
        "根据用户消息输出一个严格 JSON 对象，不要 Markdown、不要解释。\n"
        "当前配置：label=%s；base_url=%s；model=%s；max_tokens=%s；是否已有密钥=%s\n"
        "已有预设：\n%s\n"
        "输出字段：\n"
        '{"action": "switch"|"update"|"add_preset"|"delete_preset"|"none", '
        '"name": "预设名称（新增/删除预设时填；其他可空）", "label": "页面显示名称", '
        '"base_url": "接口地址", "model": "模型名", '
        '"api_key": "仅当用户消息里明确写出 API Key 时照抄，否则空字符串", '
        '"max_tokens": 整数或 null, "save_preset": true/false, "analysis": "一句话说明做了什么或为什么不做"}\n'
        "规则：\n"
        "- 用户说「切到 DeepSeek」「用 DeepSeek 的对话模型」「用 DeepSeek 便宜一点的模型」→ action=switch，"
        "base_url=https://api.deepseek.com/v1，model=deepseek-chat，label=DeepSeek（不选 deepseek-reasoner）；\n"
        "- 其他常见服务：通义千问 https://dashscope.aliyuncs.com/compatible-mode/v1 + qwen-plus；"
        "腾讯混元 https://api.hunyuan.cloud.tencent.com/v1 + hunyuan-turbos-latest；"
        "硅基流动 https://api.siliconflow.cn/v1 + Qwen/Qwen2.5-32B-Instruct；"
        "用户给出其他 OpenAI 兼容接口时按其提供的 base_url 和 model 填；\n"
        "- 用户点名已有预设时，沿用该预设的 base_url/model/label；\n"
        "- 只改参数（如把单次最大输出改成 1200、改显示名）→ action=update，只填要改的字段，其余留空；\n"
        "- 要求把某配置记成预设 → action=add_preset（name、base_url、model、label、max_tokens 尽量填全）；\n"
        "- 要求删除某预设 → action=delete_preset，name 必须是已有预设名之一；\n"
        "- 与模型配置无关 → action=none；\n"
        "- 绝不编造 API Key；用户没写就留空字符串。"
    ) % (cfg.get("label", ""), cfg.get("base_url", ""), cfg.get("model", ""),
         cfg.get("max_tokens", 900), "是" if cfg.get("api_key") else "否", plines)


def _extract_key(text):
    m = re.search(r"(sk-[A-Za-z0-9_\-]{10,})", text or "")
    return m.group(1) if m else ""


def _host_of(url):
    try:
        return (urlparse(url).netloc or "").lower()
    except Exception:
        return ""


def _upsert_preset(item):
    presets = load_presets()
    name = str(item.get("name") or "").strip()
    if not name:
        return None, "预设名称不能为空"
    try:
        mt = max(64, min(int(item.get("max_tokens") or 900), 8192))
    except (TypeError, ValueError):
        mt = 900
    clean = dict(name=name, label=str(item.get("label") or name).strip() or name,
                 base_url=str(item.get("base_url") or "").strip().rstrip("/"),
                 model=str(item.get("model") or "").strip(), max_tokens=mt)
    if not clean["base_url"] or not clean["model"]:
        return None, "预设需要接口地址 base_url 和模型名 model"
    if not re.match(r"^https?://", clean["base_url"], re.I):
        return None, "接口地址需以 http:// 或 https:// 开头"
    out, replaced = [], False
    for p in presets:
        if p["name"] == name:
            out.append(clean)
            replaced = True
        else:
            out.append(p)
    if not replaced:
        out.append(clean)
    save_presets(out)
    return clean, None


def handle_config_command(q):
    """识别并执行自然语言的大模型设置指令；不是配置指令返回 None。"""
    q = (q or "").strip()
    if not q or not (CONFIG_HINT.search(q) and CONFIG_ACTION.search(q)):
        return None
    if not CLIENT.base_url or not CLIENT.model:
        return dict(content="大模型尚未配置。请点右上角「模型设置」，选择预设（如 DeepSeek）并填写 API Key，点「保存并生效」。")
    try:
        raw, _ = CLIENT.chat([dict(role="system", content=_config_system()),
                              dict(role="user", content=q)],
                             max_tokens=420, temperature=0.0, timeout=90)
    except Exception:
        return None
    m = re.search(r"\{[\s\S]*\}", raw or "")
    if not m:
        return None
    try:
        plan = json.loads(m.group(0))
    except Exception:
        return None
    if not isinstance(plan, dict):
        return None
    action = str(plan.get("action") or "none").strip().lower()
    analysis = str(plan.get("analysis") or "").strip()

    if action == "delete_preset":
        name = str(plan.get("name") or "").strip()
        presets = load_presets()
        keep = [p for p in presets if p["name"] != name]
        if not name or len(keep) == len(presets):
            return dict(content="没有找到名为「%s」的预设。当前预设：%s" %
                                 (name or "（空）", "、".join(p["name"] for p in presets) or "无"))
        save_presets(keep)
        return dict(content="已删除预设「%s」。当前预设：%s" %
                             (name, "、".join(p["name"] for p in keep) or "（无）"))

    if action == "add_preset":
        nm = str(plan.get("name") or plan.get("label") or plan.get("model") or "").strip()
        item = dict(name=nm, label=plan.get("label") or nm, base_url=plan.get("base_url"),
                    model=plan.get("model"), max_tokens=plan.get("max_tokens") or 900)
        p, err = _upsert_preset(item)
        if err:
            return dict(content="无法保存预设：%s" % err)
        return dict(content="已保存预设「%s」（%s / %s），可在右上角「模型设置」里点选使用。" %
                             (p["name"], p["base_url"], p["model"]))

    if action not in ("switch", "update"):
        return None

    cur = CLIENT.cfg
    cfg = dict(cur)
    new_base = str(plan.get("base_url") or "").strip().rstrip("/")
    new_model = str(plan.get("model") or "").strip()
    new_label = str(plan.get("label") or "").strip()
    if new_base:
        cfg["base_url"] = new_base
    if new_model:
        cfg["model"] = new_model
    if new_label:
        cfg["label"] = new_label
    elif new_model and new_model != cur.get("model"):
        cfg["label"] = cfg["model"]
    if plan.get("max_tokens") not in (None, ""):
        try:
            cfg["max_tokens"] = max(64, min(int(plan["max_tokens"]), 8192))
        except (TypeError, ValueError):
            pass
    cfg["base_url"] = cfg["base_url"].rstrip("/")
    supplied_key = str(plan.get("api_key") or "").strip() or _extract_key(q)
    if supplied_key:
        cfg["api_key"] = supplied_key
    same_host = _host_of(cfg["base_url"]) == _host_of(cur.get("base_url", ""))
    host_only = _host_of(cfg["base_url"]).split(":")[0]
    local = host_only in ("127.0.0.1", "localhost")
    if not supplied_key and not local and not same_host:
        return dict(content=("要切换到 %s（%s）需要该服务的 API Key。请在右上角「模型设置」里填写并保存，"
                             "或直接把 Key 发给我（sk- 开头）；当前配置未改动。" %
                             (cfg.get("label", ""), cfg["base_url"])))
    if cfg == dict(cur):
        return dict(content="当前配置已经是：%s / %s（%s），无需修改。%s" %
                             (cfg["label"], cfg["model"], cfg["base_url"], analysis))
    try:
        reply, sec = test_client(cfg)
    except Exception as e:
        return dict(content="已尝试切换到「%s」，但连接测试失败：%s\n当前配置未改动。" %
                             (cfg.get("label", ""), e))
    persist_and_apply_config(cfg)
    note = ("已切换大模型并生效：%s ｜ 模型 %s ｜ 接口 %s ｜ max_tokens %s"
            "（连接测试 %.2f 秒，回复：%s）" %
            (CLIENT.label, CLIENT.model, CLIENT.base_url, CLIENT.max_tokens, sec, reply))
    if plan.get("save_preset"):
        pname = str(plan.get("name") or ("%s（%s）" % (CLIENT.label, CLIENT.model))).strip()
        _upsert_preset(dict(name=pname, label=CLIENT.label, base_url=CLIENT.base_url,
                            model=CLIENT.model, max_tokens=CLIENT.max_tokens))
        note += "；并已保存为预设「%s」" % pname
    return dict(content=note)


def fit_context(msgs, budget=3500):
    """按字符粗估 token 预算：保留 system 与最新若干轮；放不下时从最旧轮次开始丢弃，
    最新一条仍超限时按预算截断，避免多轮对话后总长度超过模型上下文。"""
    def rough_tokens(s):
        return sum(2 if ord(ch) > 127 else 1 for ch in s)

    msgs = [dict(m) for m in msgs]
    sys_msgs = [m for m in msgs if m.get("role") == "system"]
    convo = [m for m in msgs if m.get("role") != "system"]
    sys_tokens = sum(rough_tokens(m.get("content", "")) for m in sys_msgs)
    remain = max(200, budget - sys_tokens)
    kept, used = [], 0
    for m in reversed(convo):
        t = rough_tokens(m.get("content", ""))
        if used + t <= remain:
            kept.append(m)
            used += t
            continue
        if not kept:
            out, cost = [], 0
            for ch in m.get("content", ""):
                c = 2 if ord(ch) > 127 else 1
                if cost + c > remain:
                    break
                out.append(ch)
                cost += c
            m = dict(m)
            m["content"] = "".join(out) + "\n（因上下文限制，内容已截断）"
            kept.append(m)
            used += cost
        break
    kept.reverse()
    return sys_msgs + kept


# ----------------------------- 建库后台任务 -----------------------------

def _new_job(payload):
    job_id = "%d_%d" % (int(time.time() * 1000), int.from_bytes(os.urandom(3), "big"))
    job = dict(id=job_id, status="running", done=0, total=0,
               message="正在检查格式并解析文件…",
               error=None, result=None, format_report=None, started=time.time(),
               name=payload.get("name") or payload.get("target") or "", mode=payload.get("mode", "new"))
    JOBS[job_id] = job
    return job


def _start_build(payload):
    if not JOB_LOCK.acquire(blocking=False):
        raise RuntimeError("已有建库任务在运行，请等待完成后再试")
    job = _new_job(payload)

    def progress(done, total, message):
        job["done"], job["total"], job["message"] = int(done), int(total), str(message)

    def worker():
        try:
            res = build_library(payload["name"], payload["description"], payload["data"],
                                payload["filename"], mode=payload["mode"],
                                target=payload.get("target"), progress=progress,
                                llm_chat=llm_chat)
            job["format_report"] = res.get("format_report")
            activate_library(res["name"])
            job["total"] = job["total"] or res["n_added"]
            job["done"] = job["total"]
            job["result"] = res
            job["message"] = "案例库已建好并设为当前案例库"
            job["status"] = "done"
        except FormatError as ex:
            job["format_report"] = ex.report
            job["error"] = ex.report.get("summary") or "格式检查未通过，且无法自动修复"
            job["message"] = "格式检查未通过，未能自动修复"
            job["status"] = "error"
        except Exception as ex:
            job["error"] = str(ex)
            job["message"] = "建库失败"
            job["status"] = "error"
        finally:
            JOB_LOCK.release()

    threading.Thread(target=worker, daemon=True, name="build-library").start()
    return job


def _start_measure(req):
    if not MEASURE_LOCK.acquire(blocking=False):
        raise RuntimeError("已有实测任务在运行，请等待完成后再试")
    job_id = "%d_%d" % (int(time.time() * 1000), int.from_bytes(os.urandom(3), "big"))
    job = dict(id=job_id, status="running", done=0, total=0,
               message="正在解析数据并检查故障段…", error=None, result=None, started=time.time())
    JOBS[job_id] = job
    payload = dict(csv_text=req.get("csv_text", ""), file_name=req.get("file_name", "上传数据"),
                   data_b64=req.get("data_b64"), rec=req.get("rec"))

    def progress(done, total, message):
        job["done"], job["total"], job["message"] = int(done), int(total), str(message)

    def worker():
        try:
            res = run_measurement(payload, llm_chat=llm_chat, progress=progress)
            job["result"] = res
            job["total"] = res["n_models"]
            job["done"] = res["n_models"]
            job["message"] = "实测完成"
            job["status"] = "done"
        except Exception as ex:
            job["error"] = str(ex)
            job["message"] = "实测失败：%s" % ex
            job["status"] = "error"
        finally:
            MEASURE_LOCK.release()

    threading.Thread(target=worker, daemon=True, name="measure-f1").start()
    return job


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def _send(self, code, data, ctype="application/json; charset=utf-8", extra=None):
        b = (data if isinstance(data, bytes)
             else json.dumps(data, ensure_ascii=False).encode("utf-8"))
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(b)))
        if extra:
            for k, v in extra.items():
                self.send_header(k, v)
        self.end_headers()
        try:
            self.wfile.write(b)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path in ("/", "/index.html"):
            try:
                with open(WEB_UI, encoding="utf-8") as f:
                    html = f.read()
                self._send(200, html.encode("utf-8"), "text/html; charset=utf-8")
            except Exception as ex:
                self._send(500, "页面读取失败：%s" % ex, "text/plain; charset=utf-8")
            return
        if path == "/api/status":
            try:
                CLIENT.models(timeout=3)
                st = STATE
                self._send(200, dict(ok=True, backend=CLIENT.label, model=CLIENT.model,
                                     base_url=CLIENT.base_url, library=st["name"],
                                     n_ref=st["n_ref"], n_cases=st["n_cases"], k=st["k"],
                                     metric=st["metric"], f1_term=st["f1_term"],
                                     thresholds=dict(warn_distance=round(st["rec"].warn_distance, 3),
                                                     reject_distance=round(st["rec"].reject_distance, 3),
                                                     exact_match_dist=round(st["rec"].exact_match_dist, 4),
                                                     p95=st["rec"].calib.get("p95"),
                                                     p99=st["rec"].calib.get("p99")),
                                     expert_count=len(ek.load_entries())))
            except Exception as e:
                self._send(200, dict(ok=False, backend=CLIENT.label,
                                     error="大模型接口不可用：%s" % e))
            return
        if path == "/api/config":
            self._send(200, public_config())
            return
        if path == "/api/hardware":
            self._send(200, dict(ok=True, hardware=policy.HARDWARE))
            return
        if path == "/api/expert":
            self._send(200, ek.expert_state())
            return
        if path == "/api/examples":
            try:
                with open(EXAMPLES_FILE, encoding="utf-8") as f:
                    ex = json.load(f)
                if not isinstance(ex, dict):
                    ex = {}
                ex["ok"] = True
                self._send(200, ex)
            except Exception as e:
                self._send(200, dict(ok=False, error=str(e)))
            return
        if path == "/api/libraries":
            try:
                self._send(200, dict(ok=True, active=get_active_name(),
                                     libraries=all_library_summaries()))
            except Exception as e:
                self._send(200, dict(ok=False, error=str(e)))
            return
        if path == "/api/library/job":
            qs = self.path.split("?", 1)[1] if "?" in self.path else ""
            jid = ""
            for kv in qs.split("&"):
                if kv.startswith("id="):
                    jid = kv[3:]
            job = JOBS.get(jid)
            if not job:
                self._send(200, dict(ok=False, error="任务不存在或已过期"))
            else:
                self._send(200, dict(ok=True, job=job))
            return
        if path == "/api/history_template":
            try:
                with open(HISTORY_EXAMPLE, "rb") as f:
                    data = f.read()
                self._send(200, data,
                           "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                           extra={"Content-Disposition": "attachment; filename=history_library_example.xlsx"})
            except Exception as e:
                self._send(404, dict(ok=False, error="示例文件不存在：%s" % e))
            return
        self._send(404, dict(ok=False, error="not found"))

    def do_POST(self):
        path = self.path.split("?", 1)[0]
        try:
            n = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(n).decode("utf-8"))
        except Exception as e:
            self._send(400, dict(ok=False, error="请求解析失败：%s" % e))
            return
        try:
            if path == "/api/config/test":
                cfg = build_cfg_from_req(req)
                reply, sec = test_client(cfg)
                self._send(200, dict(ok=True, reply=reply, latency=sec,
                                     backend=cfg["label"], model=cfg["model"]))
                return
            if path == "/api/config":
                cfg = build_cfg_from_req(req)
                reply, sec = test_client(cfg)
                persist_and_apply_config(cfg)
                env_ov = public_config()["env_override"]
                note = "实测连接通过（%s 秒，回复：%s）" % (sec, reply)
                if env_ov:
                    note += "；注意：环境变量 LLM_%s 覆盖了配置文件" % "/LLM_".join(env_ov)
                self._send(200, dict(ok=True, label=CLIENT.label, model=CLIENT.model,
                                     base_url=CLIENT.base_url, test_note=note))
                return
            if path == "/api/presets":
                item = dict(name=req.get("name"), label=req.get("label"),
                            base_url=req.get("base_url"), model=req.get("model"),
                            max_tokens=req.get("max_tokens"))
                p, err = _upsert_preset(item)
                if err:
                    self._send(200, dict(ok=False, error=err))
                else:
                    self._send(200, dict(ok=True, preset=p, presets=load_presets()))
                return
            if path == "/api/presets/delete":
                name = (req.get("name") or "").strip()
                presets = load_presets()
                keep = [p for p in presets if p["name"] != name]
                if not name or len(keep) == len(presets):
                    self._send(200, dict(ok=False, error="预设不存在：%s" % name))
                else:
                    save_presets(keep)
                    self._send(200, dict(ok=True, presets=load_presets()))
                return
            if path == "/api/expert":
                action = str(req.get("action") or "add").strip().lower()
                if action in ("clear", "reset"):
                    ek.save_entries([])
                elif action == "delete":
                    eid = str(req.get("id") or "").strip()
                    entries = ek.load_entries()
                    keep = [e for e in entries if e["id"] != eid]
                    if len(keep) == len(entries):
                        self._send(200, dict(ok=False, error="未找到该条专家知识"))
                        return
                    ek.save_entries(keep)
                elif action == "replace":
                    text = str(req.get("text") or "").strip()
                    if not text:
                        self._send(200, dict(ok=False, error="专家知识内容不能为空"))
                        return
                    ek.save_entries([dict(id="ek_1", text=line.strip())
                                     for line in text.splitlines() if line.strip()])
                else:
                    _, err = ek.add_entry(req.get("text"))
                    if err:
                        self._send(200, dict(ok=False, error=err))
                        return
                self._send(200, ek.expert_state())
                return
            if path == "/api/hardware/detect":
                try:
                    old_hw = dict(policy.HARDWARE)
                    info = detect_hardware()
                    save_hardware(info)
                    policy.reload_hardware()
                    changed = [k for k in ("label", "cpu", "ram_gb", "gpu", "vram_gb")
                               if str(old_hw.get(k)) != str(info.get(k))]
                    self._send(200, dict(ok=True, hardware=policy.HARDWARE, changed=changed))
                except Exception as e:
                    self._send(200, dict(ok=False, error="设备信息检测失败：%s" % e))
                return
            if path == "/api/library/activate":
                name = (req.get("name") or "").strip()
                if name not in list_library_names():
                    self._send(200, dict(ok=False, error="案例库不存在：%s" % name))
                    return
                st = activate_library(name)
                s = dict(name=st["name"], n_ref=st["n_ref"], n_cases=st["n_cases"], k=st["k"],
                         metric=st["metric"], f1_term=st["f1_term"])
                self._send(200, dict(ok=True, library=s, method_note=st["method_note"]))
                return
            if path == "/api/library/build":
                try:
                    self._handle_build(req)
                except Exception as e:
                    self._send(200, dict(ok=False, error=str(e)))
                return
            if path == "/api/format/check":
                try:
                    self._handle_format_check(req)
                except Exception as e:
                    self._send(200, dict(ok=False, error=str(e)))
                return
            if path == "/api/recommend":
                try:
                    rec = compute_recommendation(req.get("csv_text", ""), req.get("file_name", "上传文件"),
                                                 data_b64=req.get("data_b64"))
                    self._send(200, rec)
                except Exception as e:
                    self._send(200, dict(ok=False, error="推荐失败：%s" % e))
                return
            if path == "/api/measure":
                try:
                    job = _start_measure(req)
                    self._send(200, dict(ok=True, job_id=job["id"]))
                except Exception as e:
                    self._send(200, dict(ok=False, error="实测启动失败：%s" % e))
                return
            if path == "/api/chat":
                self._handle_chat(req)
                return
            self._send(404, dict(ok=False, error="not found"))
        except Exception as e:
            self._send(500, dict(ok=False, error="%s: %s" % (type(e).__name__, e)))

    def _handle_build(self, req):
        filename = os.path.basename((req.get("file_name") or "").strip())
        b64 = req.get("data_b64") or ""
        if not filename or not b64:
            raise ValueError("请选择历史数据文件")
        ext = os.path.splitext(filename)[1].lower()
        if ext not in (".xlsx", ".xlsm", ".xls", ".csv"):
            raise ValueError("历史数据文件仅支持 .xlsx / .xls / .csv")
        try:
            data = base64.b64decode(b64, validate=False)
        except Exception:
            raise ValueError("文件内容解码失败")
        if not data:
            raise ValueError("文件为空")
        if len(data) > 80 * 1024 * 1024:
            raise ValueError("文件超过 80 MB，请拆分后上传")
        mode = "append" if req.get("mode") == "append" else "new"
        name = safe_library_name(req.get("name") or "")
        target = (req.get("target") or "").strip()
        desc = (req.get("description") or "").strip()[:200]
        if mode == "new":
            if not name:
                raise ValueError("请填写案例库名称")
            if name in list_library_names():
                raise ValueError("已存在同名案例库「%s」，请换一个名称，或选择追加到已有案例库" % name)
        else:
            if target not in list_library_names():
                raise ValueError("请选择要追加的已有案例库")
            if load_library(target)["cfg"].get("type") == "builtin":
                raise ValueError("内置案例库不允许追加，请选择新建案例库")
        payload = dict(name=name, description=desc, data=data, filename=filename,
                       mode=mode, target=target)
        job = _start_build(payload)
        self._send(200, dict(ok=True, job_id=job["id"]))

    def _handle_format_check(self, req):
        filename = os.path.basename((req.get("file_name") or "").strip())
        b64 = req.get("data_b64") or ""
        if not filename or not b64:
            raise ValueError("请选择要检查的数据文件")
        ext = os.path.splitext(filename)[1].lower()
        if ext not in (".xlsx", ".xlsm", ".xls", ".csv"):
            raise ValueError("仅支持 .xlsx / .xls / .csv")
        try:
            data = base64.b64decode(b64, validate=False)
        except Exception:
            raise ValueError("文件内容解码失败")
        if not data:
            raise ValueError("文件为空")
        if len(data) > 80 * 1024 * 1024:
            raise ValueError("文件超过 80 MB，请拆分后检查")
        rep = prepare_history(data, filename, llm_chat=llm_chat)
        rd = rep["report"]
        out = dict(ok=True, status=rep["status"], report=rd, n_cases=len(rep["cases"]),
                   case_names=[c["name"] for c in rep["cases"][:10]], warnings=rep["warnings"][:5])
        if rep["status"] != "failed" and len(rep["cases"]) == 1:
            out["note"] = ("按历史数据格式检查只解析到 1 个案例；如果这是单案例查询文件，"
                           "请到「案例推荐」页签上传，同样会自动检查并尝试修复格式。")
        self._send(200, out)

    def _handle_chat(self, req):
        rec = req.get("rec")
        mode = chat_mode_of(req)
        mcfg = MODES[mode]
        reproducible = bool(mcfg["reproducible"])
        last_q = next((m.get("content", "") for m in reversed(req.get("messages", []))
                       if m.get("role") == "user"), "")
        st = STATE
        # 专家知识录入/查看/清空优先处理（持久生效，不走数值推荐）
        typed_q = (last_q or "").split("\n\n【上传文件")[0]
        expert_cmd = ek.handle_expert_command(typed_q)
        if expert_cmd is not None:
            self._send(200, dict(content=expert_cmd["content"],
                                 attach="专家知识库已更新" if expert_cmd.get("expert_changed") else "专家知识库",
                                 rec_out=None, timings=None, order_ok=None, library=st["name"],
                                 expert_changed=bool(expert_cmd.get("expert_changed")),
                                 mode=mode, reproducible=reproducible))
            return
        # 自然语言改模型设置（切换/调参/增删预设）优先处理
        handled = handle_config_command(typed_q)
        if handled is not None:
            self._send(200, dict(content=handled["content"], attach="已处理大模型设置", rec_out=None,
                                 timings=None, order_ok=None, library=st["name"],
                                 config_changed=True, mode=mode, reproducible=reproducible))
            return
        hw = handle_hardware_command(typed_q)
        if hw is not None:
            self._send(200, dict(content=hw["content"], attach="已更新设备信息", rec_out=None,
                                 timings=None, order_ok=None, library=st["name"],
                                 hardware_changed=True, mode=mode, reproducible=reproducible))
            return
        if is_smalltalk(typed_q):
            msgs = fit_context([dict(role="system", content=SYSTEM_SMALLTALK)] + req.get("messages", []))
            try:
                greeting, timings = CLIENT.chat(msgs, max_tokens=min(CLIENT.max_tokens, 160),
                                                temperature=0.4, timeout=60)
            except Exception:
                greeting, timings = SMALLTALK_FALLBACK, None
            if not rec:
                self._send(200, dict(content=greeting.strip(), attach="普通对话",
                                     rec_out=None, timings=timings, order_ok=None, facts_ok=None,
                                     chain_ok=None, chain_steps=[], library=st["name"], mode=mode,
                                     reproducible=reproducible, smalltalk=True))
                return
            # 同一轮：先回应问候，再接着给出当前文件的数据分析（拒答或 6 步推荐）
            if rec.get("abstain"):
                body = rec.get("abstain_message") or format_abstain(rec)
                attach = "固定思维链在步骤 3 终止｜未找到相似案例，未给出推荐"
                rec_out, chain_ok, order_ok, facts_ok = None, None, None, None
            else:
                body = template_reply(rec)
                chain_ok = order_ok = facts_ok = True
                rec_out = dict(rec, chat_mode=mode, reproducible=reproducible)
                if mode == "constraint":
                    attach = ("约束模式（可复现）｜" + rc.CHAIN_BAR + "｜数值内核已计算 Top-5：" +
                              (rec.get("constraint_desc") or "按推荐排序分排序") +
                              "｜思维链顺序与数字校验通过")
                else:
                    attach = ("自由推理模式（不保证可复现）｜" + rc.CHAIN_BAR +
                              "｜以下为数值内核参考结果，可继续追问自由推理结论")
            self._send(200, dict(content=greeting.strip() + "\n\n" + body,
                                 attach=attach, rec_out=rec_out, timings=timings,
                                 order_ok=order_ok, facts_ok=facts_ok, chain_ok=chain_ok,
                                 chain_steps=[dict(step=s, label=l, react=r) for s, l, r in rc.STEPS],
                                 library=st["name"], mode=mode, reproducible=reproducible,
                                 abstain=bool(rec.get("abstain")), smalltalk=True))
            return
        if rec and rec.get("abstain"):
            txt = rec.get("abstain_message") or format_abstain(rec)
            self._send(200, dict(content=txt, attach="固定思维链在步骤 3 终止｜未找到相似案例，未给出推荐",
                                 rec_out=None, timings=None, order_ok=None, chain_ok=None,
                                 chain_steps=[dict(step=s, label=l, react=r) for s, l, r in rc.STEPS],
                                 library=st["name"], mode=mode, reproducible=reproducible, abstain=True))
            return
        enforce_order = False
        expert_parsed = ek.default_parsed() if ek.load_entries() else None
        if rec:
            q_parse = typed_q if typed_q else last_q
            parsed = llm_parse(q_parse, llm_chat) if need_parse(q_parse) else normalize({})
            if has_constraint(parsed):
                base = req.get("base_rec") or rec
                rec, _ = rerank(base, parsed, st["profile"], expert_parsed=expert_parsed)
                enforce_order = True
            elif expert_parsed:
                rec, _ = rerank(rec, normalize({}), st["profile"], expert_parsed=expert_parsed)
                enforce_order = ("chat_mode" not in rec)
            elif "chat_mode" not in rec:
                # 刚上传数据后的首次回答；若用户在问实测结果这类事实，则不强制复述预测 Top-5
                qlow = q_parse or ""
                asking_measure = (isinstance(req.get("measure"), dict)
                                  and re.search(r"实测|真实|对照|差|一致|解释|为什么|怎么", qlow, re.I)
                                  and not re.search(r"推荐|选型|候选|Top-?5", qlow, re.I))
                enforce_order = not asking_measure
        sys_msg = SYSTEM if mode == "constraint" else SYSTEM_FREE
        attach = ""
        if rec:
            libinfo = rec.get("library") or {}
            sys_msg += "\n\n当前案例库：%s（%d 个案例，k=%d）。" % (
                libinfo.get("name", st["name"]), libinfo.get("n_ref", st["n_ref"]),
                libinfo.get("k", st["k"]))
            sys_msg += "\n\n" + format_chain_fact(rec, free=(mode == "free"))
            if mode == "constraint":
                attach = "约束模式（可复现）｜" + rc.CHAIN_BAR + "｜数值内核已计算 Top-5：" + (
                    rec.get("constraint_desc") or "按推荐排序分排序")
            else:
                attach = "自由推理模式（不保证可复现）｜" + rc.CHAIN_BAR + "｜大模型在数值内核参考结果上自行推理，正文结论可能与下方内核排序不同"
        meas = req.get("measure")
        if isinstance(meas, dict):
            mtxt = format_measure_fact(meas)
            if mtxt:
                sys_msg += "\n\n" + mtxt
        sys_msg += "\n\n" + ek.format_expert_context()
        if ek.load_entries():
            esum = ek.describe_parsed(expert_parsed)
            attach += ("｜专家知识默认生效（%d 条%s）" %
                       (len(ek.load_entries()), ("：" + esum) if esum else "，仅作背景知识"))
        msgs = fit_context([dict(role="system", content=sys_msg)] + req.get("messages", []))
        txt, timings = CLIENT.chat(msgs, max_tokens=CLIENT.max_tokens,
                                   temperature=mcfg["temperature"], timeout=300)
        order_ok = None
        facts_ok = None
        chain_ok = None
        if rec:
            order_ok = verify_order(txt, rec)
            facts_ok = verify_numbers(txt, rec)
            chain_ok = rc.verify_chain(txt, rec)
            if mode == "constraint" and enforce_order and not (order_ok and facts_ok and chain_ok):
                txt = template_reply(rec)
        rec_out = dict(rec, chat_mode=mode, reproducible=reproducible) if rec else None
        self._send(200, dict(content=txt, attach=attach, rec_out=rec_out, timings=timings,
                             order_ok=order_ok, facts_ok=facts_ok, chain_ok=chain_ok,
                             chain_steps=[dict(step=s, label=l, react=r) for s, l, r in rc.STEPS],
                             library=st["name"], mode=mode, reproducible=reproducible))


def main():
    global STATE
    STATE = load_state()
    print("案例库：%s（参考 %d 例，k=%d，metric=%s）| 大模型：%s (%s)" %
          (STATE["name"], STATE["n_ref"], STATE["k"], STATE["metric"],
           CLIENT.label, CLIENT.base_url), flush=True)
    print("打开浏览器访问 http://127.0.0.1:%d （端口由环境变量 PORT 控制）" % PORT, flush=True)
    srv = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    srv.serve_forever()


if __name__ == "__main__":
    main()
