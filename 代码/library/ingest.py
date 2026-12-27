# -*- coding: utf-8 -*-
"""上传文件解析（严格口径）。

两类输入：
1) 单案例查询 CSV（推荐用）：列 segment, sample_idx(可选), 变量...；
   segment 取值 normal_train / to_detect_before_fault / to_detect_after_fault。
2) 历史数据 Excel/CSV（建案例库用）：在上面的列基础上多一列 case_id（或每个 sheet 一个案例），
   每行一个采样点，多个案例纵向堆叠。支持 .xlsx / .xls / .csv。

这里只做严格解析；格式不符时的检查、大模型诊断与自动修复见 repair.py。
"""
import io
import os

import numpy as np
import pandas as pd

from .columns import detect_uninformative_columns, describe_excluded

CASE_COLS = ("case_id", "caseid", "case", "案例", "案例编号", "案例名称")
SEG_COLS = ("segment", "segment_name", "阶段", "段")
IDX_COLS = ("sample_idx", "sample_index", "sample", "时间点", "序号")
LABEL_COLS = ("label", "is_fault", "anomaly", "y", "标签")

KNOWN_SEG = {
    "normal_train": "train", "train": "train", "normal": "train",
    "正常": "train", "训练": "train", "正常训练": "train", "正常段": "train",
    "to_detect_before_fault": "before", "before_fault": "before", "before": "before",
    "pre_fault": "before", "normal_test": "before", "故障前": "before", "待检测正常": "before",
    "to_detect_after_fault": "after", "after_fault": "after", "after": "after",
    "fault": "after", "anomaly": "after", "故障": "after", "故障段": "after", "异常": "after",
    "to_detect": "detect", "test": "detect", "待检测": "detect",
}


def parse_query_csv(txt):
    """单案例查询 CSV -> (train数组, test数组, 数据概况)。"""
    lines = [l for l in (txt or "").replace("\ufeff", "").strip().splitlines() if l.strip()]
    if len(lines) < 3:
        raise ValueError("文件行数不足")
    head = [h.strip() for h in lines[0].split(",")]
    if "segment" not in head:
        raise ValueError("查询文件缺少 segment 列（应为 normal_train / to_detect_before_fault / to_detect_after_fault）")
    seg_i = head.index("segment")
    idx_i = head.index("sample_idx") if "sample_idx" in head else -1
    lab_i = head.index("label") if "label" in head else -1
    vcols = [i for i, h in enumerate(head) if i not in (seg_i, idx_i, lab_i)]
    parsed = []
    for line in lines[1:]:
        r = line.split(",")
        if len(r) < len(head):
            continue
        vals = [float(r[i]) if r[i] not in ("", "nan", "NaN") else np.nan for i in vcols]
        seg = r[seg_i].strip()
        lab = float(r[lab_i]) if lab_i >= 0 and r[lab_i] not in ("", "nan", "NaN") else np.nan
        try:
            si = float(r[idx_i]) if idx_i >= 0 else len(parsed)
        except ValueError:
            si = len(parsed)
        parsed.append((si, seg, vals, lab))
    if idx_i >= 0:
        parsed.sort(key=lambda x: x[0])
    vnames = [head[i] for i in vcols]
    varr = np.asarray([x[2] for x in parsed], float) if parsed else np.empty((0, len(vcols)))
    keep, excluded = detect_uninformative_columns(vnames, varr,
                                                  reserved=("segment", "sample_idx", "case_id", "label"))
    if idx_i >= 0:
        excluded.insert(0, dict(column=head[idx_i], index=idx_i,
                                reason="采样序号列，不参与特征提取"))
    tr_rows, te_rows, te_segs = [], [], []
    for _, seg, vals, lab in parsed:
        v = [0.0 if not np.isfinite(vals[k]) else vals[k] for k in keep]
        if seg == "normal_train":
            tr_rows.append(v)
        else:
            if seg == "to_detect" and np.isfinite(lab):
                seg = "to_detect_after_fault" if lab > 0.5 else "to_detect_before_fault"
            te_rows.append(v)
            te_segs.append(seg)
    if not tr_rows or not te_rows:
        raise ValueError("缺少 normal_train 或待检测段，无法提取过程特征")
    if len(keep) < 2:
        raise ValueError("可用变量列不足 2 列")
    tr = np.asarray(tr_rows, float)
    te = np.asarray(te_rows, float)
    after = [i for i, sg in enumerate(te_segs) if sg == "to_detect_after_fault"]
    if after:
        fs, fe = int(after[0]), int(after[-1]) + 1
    else:
        fs, fe = None, None
    return tr, te, dict(vars=tr.shape[1], raw_vars=len(vcols),
                        excluded_columns=excluded, excluded_desc=describe_excluded(excluded),
                        n_train=len(tr), n_test=len(te),
                        fault_start=fs, fault_end=fe, n_after_fault=len(after))


def parse_query_frame(df):
    """规范化（含 segment 列）的 DataFrame -> (train数组, test数组, 数据概况)。"""
    if df is None or len(df) == 0:
        raise ValueError("数据为空")
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    if "segment" not in df.columns:
        raise ValueError("缺少 segment 列")
    if "sample_idx" in df.columns:
        df = df.sort_values("sample_idx", kind="mergesort")
    seg = df["segment"].astype(str).str.strip()
    vcols = [c for c in df.columns if c not in ("segment", "sample_idx", "case_id", "label")]
    vdf = df[vcols].apply(pd.to_numeric, errors="coerce")
    keep, excluded = detect_uninformative_columns(vcols, vdf.to_numpy(float),
                                                  reserved=("segment", "sample_idx", "case_id", "label"))
    if "sample_idx" in df.columns:
        excluded.insert(0, dict(column="sample_idx", index=-1,
                                reason="采样序号列，不参与特征提取"))
    keep = [vcols[j] for j in keep]
    extra = [c for c in vcols if c not in keep and vdf[c].notna().sum() == 0]
    if len(keep) < 2:
        raise ValueError("可用变量列不足 2 列")
    te_mask = seg != "normal_train"
    if "label" in df.columns and (seg == "to_detect").any():
        lab = pd.to_numeric(df.loc[te_mask, "label"], errors="coerce").to_numpy()
        seg_te = seg.loc[te_mask].to_numpy().copy()
        for pos in np.where(seg_te == "to_detect")[0]:
            if np.isfinite(lab[pos]):
                seg_te[pos] = "to_detect_after_fault" if lab[pos] > 0.5 else "to_detect_before_fault"
        seg.loc[te_mask] = seg_te
    tr_df = vdf.loc[seg == "normal_train", keep]
    te_df = vdf.loc[te_mask, keep]
    if len(tr_df) == 0 or len(te_df) == 0:
        raise ValueError("缺少 normal_train 或待检测段")
    tr = np.nan_to_num(tr_df.to_numpy(float), nan=0.0, posinf=0.0, neginf=0.0)
    te = np.nan_to_num(te_df.to_numpy(float), nan=0.0, posinf=0.0, neginf=0.0)
    seg_te = seg.loc[te_mask].to_numpy()
    after = np.where(seg_te == "to_detect_after_fault")[0]
    if len(after):
        fs, fe = int(after[0]), int(after[-1]) + 1
    else:
        fs, fe = None, None
    return tr, te, dict(vars=len(keep), raw_vars=len(vcols),
                        excluded_columns=excluded, excluded_desc=describe_excluded(excluded),
                        n_train=len(tr), n_test=len(te),
                        fault_start=fs, fault_end=fe, n_after_fault=int(len(after)))


def _read_csv_bytes(data, header_row=0):
    for enc in ("utf-8-sig", "gbk", "utf-8"):
        try:
            return pd.read_csv(io.BytesIO(data), encoding=enc, header=header_row)
        except (UnicodeDecodeError, LookupError):
            continue
    return pd.read_csv(io.BytesIO(data), encoding="utf-8", encoding_errors="ignore", header=header_row)


def read_sheets(data, filename, header_row=0):
    """返回 [(sheet名, DataFrame)]。header_row 为表头所在行（0 开始）。"""
    hdr = max(0, int(header_row or 0))
    ext = os.path.splitext(filename or "")[1].lower()
    if ext in (".xlsx", ".xlsm"):
        try:
            xl = pd.ExcelFile(io.BytesIO(data), engine="openpyxl")
        except Exception as ex:
            raise ValueError("无法读取文件：不是有效的 xlsx 工作簿或文件已损坏（%s）" % ex)
        return [(s, xl.parse(s, header=hdr)) for s in xl.sheet_names]
    if ext == ".xls":
        try:
            xl = pd.ExcelFile(io.BytesIO(data), engine="xlrd")
        except Exception as ex:
            raise ValueError("读取 .xls 文件失败，请另存为 .xlsx 后重试（%s）" % ex)
        return [(s, xl.parse(s, header=hdr)) for s in xl.sheet_names]
    if ext in (".csv", ".txt"):
        return [("", _read_csv_bytes(data, header_row=hdr))]
    raise ValueError("仅支持 .xlsx / .xls / .csv 文件")


def parse_history_bytes(data, filename):
    """解析历史数据文件（严格模式）-> (cases, warnings)。"""
    sheets = read_sheets(data, filename)
    stem = os.path.splitext(os.path.basename(filename or "历史数据"))[0]
    return parse_history_frames(sheets, stem)


def parse_history_frames(sheets, stem="历史数据"):
    """解析若干 (工作表名, DataFrame) -> (cases, warnings)。

    DataFrame 可以是原始别名列名（case_id/案例、segment/阶段、label 等），
    也可以是 repair.py 规范化后的标准列（case_id、segment、sample_idx + 变量列）。
    """
    cases, warnings, errors = [], [], []
    seen = set()

    for sheet_name, df in sheets:
        if df is None or len(df) == 0:
            continue
        df = df.copy()
        df.columns = [str(c).strip() for c in df.columns]
        lower = {c.lower(): c for c in df.columns}
        seg_col = next((lower[k] for k in SEG_COLS if k in lower), None)
        if seg_col is None:
            warnings.append("工作表「%s」缺少 segment 列，已跳过" % (sheet_name or stem))
            continue
        case_col = next((lower[k] for k in CASE_COLS if k in lower), None)
        idx_col = next((lower[k] for k in IDX_COLS if k in lower), None)
        label_col = next((lower[k] for k in LABEL_COLS if k in lower), None)
        reserved = {seg_col, case_col, idx_col, label_col} - {None}
        raw_vars = [c for c in df.columns if c not in reserved]

        if case_col:
            keys = list(pd.unique(df[case_col].astype(str)))
        else:
            keys = [sheet_name or stem]

        for key in keys:
            key = str(key).strip()
            if not key or key.lower() == "nan":
                continue
            d = df[df[case_col].astype(str) == key] if case_col else df
            if len(d) == 0:
                continue
            if idx_col is not None:
                d = d.sort_values(idx_col, kind="mergesort")
            vdf = d[raw_vars].apply(pd.to_numeric, errors="coerce")
            keep_idx, excluded = detect_uninformative_columns(raw_vars, vdf.to_numpy(float),
                                                             reserved=reserved)
            var_cols = [raw_vars[j] for j in keep_idx]
            if excluded and key == keys[0]:
                warnings.append("已自动排除无关列：" + describe_excluded(excluded))
            name = key
            base, n = name, 2
            while name in seen:
                name = "%s_%d" % (base, n)
                n += 1
            seen.add(name)
            try:
                if len(var_cols) < 2:
                    raise ValueError("可用数值变量不足 2 列")
                seg_raw = d[seg_col].astype(str).str.strip().str.lower()
                kinds = seg_raw.map(lambda v: KNOWN_SEG.get(v))
                unknown = d.loc[kinds.isna(), seg_col].astype(str).unique()[:3]
                if len(unknown):
                    raise ValueError("segment 取值无法识别：%s（可用 normal_train / to_detect_before_fault / to_detect_after_fault）"
                                     % "、".join(unknown))
                labels = None
                if label_col is not None:
                    labels = pd.to_numeric(d[label_col], errors="coerce").fillna(0).to_numpy()
                is_train = (kinds == "train").to_numpy()
                is_test = ~is_train
                train_df = vdf.loc[is_train, var_cols]
                test_df = vdf.loc[is_test, var_cols]
                k_test = kinds[is_test].reset_index(drop=True)
                if len(train_df) < 20:
                    raise ValueError("normal_train 段仅 %d 行，至少需要 20 行" % len(train_df))
                if len(test_df) < 20:
                    raise ValueError("待检测段仅 %d 行，至少需要 20 行" % len(test_df))
                if (k_test == "detect").any():
                    if labels is None:
                        raise ValueError("segment 含 to_detect 但缺少 label 列（0 正常 / 1 故障）")
                    lab_test = labels[is_test]
                    kind_pos = np.where(k_test == "detect")[0]
                    for pos in kind_pos:
                        k_test.iat[pos] = "after" if lab_test[pos] > 0.5 else "before"
                y = np.where(k_test.to_numpy() == "after", 1, 0)
                if y.sum() == 0:
                    raise ValueError("没有故障段（to_detect_after_fault 为空）")
                s = int(np.argmax(y == 1))
                e = len(y)
                if e - s < 5:
                    raise ValueError("故障段仅 %d 个点，至少需要 5 个点" % (e - s))
                train = train_df.to_numpy(float)
                test = test_df.to_numpy(float)
                c = dict(name=name, train=train, test=test, fault_start=s, fault_end=e,
                         n_train_raw=int(len(train)), n_test_raw=int(len(test)),
                         D_raw=int(train.shape[1]))
                if len(train) < 100:
                    warnings.append("案例「%s」训练段仅 %d 行，建议 ≥100 行" % (name, len(train)))
                if int(y.sum()) < 20:
                    warnings.append("案例「%s」故障段仅 %d 个点，评估波动会较大" % (name, int(y.sum())))
                cases.append(c)
            except Exception as ex:
                errors.append("案例「%s」：%s" % (name, ex))

    if errors:
        msg = "；".join(errors[:5])
        if len(errors) > 5:
            msg += "；…共 %d 个问题" % len(errors)
        raise ValueError("历史数据格式检查未通过：" + msg)
    if not cases:
        raise ValueError("未解析到任何历史案例。请确认文件包含 segment 列（normal_train / to_detect_before_fault / to_detect_after_fault）"
                         + ("；" + "；".join(warnings) if warnings else ""))
    return cases, warnings
