# -*- coding: utf-8 -*-
"""本机设备信息自动检测（Windows 用注册表 + 系统 API，不依赖 PowerShell；Linux/macOS 有回退）。

检测项：整机型号/系统、CPU 型号与物理核数/线程/频率、物理内存总量与当前可用、
独立显卡与显存、核显。结果写入 模型/edge_hardware.json，供约束重排与大模型提示使用。
"""
import ctypes
import json
import os
import platform
import re
import shutil
import subprocess
import time

from .config import HARDWARE_FILE


def _reg_values(path):
    if os.name != "nt":
        return {}
    try:
        import winreg
    except Exception:
        return {}
    out = {}
    try:
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, path) as k:
            i = 0
            while True:
                try:
                    name, val, _ = winreg.EnumValue(k, i)
                    out[name] = val
                    i += 1
                except OSError:
                    break
    except Exception:
        pass
    return out


def _reg_subkeys(path):
    if os.name != "nt":
        return []
    try:
        import winreg
    except Exception:
        return []
    keys = []
    try:
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, path) as k:
            i = 0
            while True:
                try:
                    keys.append(winreg.EnumKey(k, i))
                    i += 1
                except OSError:
                    break
    except Exception:
        pass
    return keys


class _MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]


def _mem_bytes():
    """返回 (物理内存总字节, 当前可用字节)。"""
    if os.name == "nt":
        try:
            st = _MEMORYSTATUSEX()
            st.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
                return int(st.ullTotalPhys), int(st.ullAvailPhys)
        except Exception:
            pass
    try:
        vals = {}
        with open("/proc/meminfo", encoding="utf-8", errors="ignore") as f:
            for line in f:
                k, v = line.split(":", 1)
                vals[k.strip()] = int(v.strip().split()[0]) * 1024
        return int(vals.get("MemTotal", 0)), int(vals.get("MemAvailable", vals.get("MemFree", 0)))
    except Exception:
        return 0, 0


def _physical_cores():
    """Windows: GetLogicalProcessorInformation 数 ProcessorCore 关系项。"""
    if os.name != "nt":
        return None
    try:
        size = 64 * 1024
        buf = (ctypes.c_byte * size)()
        length = ctypes.c_uint(size)
        ok = ctypes.windll.kernel32.GetLogicalProcessorInformation(ctypes.byref(buf), ctypes.byref(length))
        if not ok:
            return None

        class _SLPI(ctypes.Structure):
            _fields_ = [("ProcessorMask", ctypes.c_size_t), ("Relationship", ctypes.c_int),
                        ("pad", ctypes.c_byte * 16)]

        esz = ctypes.sizeof(_SLPI)
        n = length.value // esz
        arr = (_SLPI * n).from_buffer(buf)
        return sum(1 for i in range(n) if arr[i].Relationship == 0) or None
    except Exception:
        return None


def _clean_cpu_name(name):
    s = str(name or "").strip()
    s = re.sub(r"\((R|TM)\)", "", s, flags=re.I)
    s = re.sub(r"\bCPU\b", "", s, flags=re.I)
    s = re.sub(r"@\s*[\d.]+\s*GHz", "", s, flags=re.I)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _fmt_num(x):
    try:
        xf = float(x)
    except (TypeError, ValueError):
        return None
    return int(round(xf)) if abs(xf - round(xf)) < 1e-6 else round(xf, 1)


def _nvidia_smi():
    exe = shutil.which("nvidia-smi")
    if not exe and os.path.exists(r"C:\Windows\System32\nvidia-smi.exe"):
        exe = r"C:\Windows\System32\nvidia-smi.exe"
    if not exe:
        return ""
    try:
        p = subprocess.run([exe, "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                           stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=5)
        out = (p.stdout or b"").decode("utf-8", errors="ignore").strip()
        return out.splitlines()[0] if out else ""
    except Exception:
        return ""


def _win_gpus():
    """枚举显示适配器注册表项 -> [(名称, 显存字节或None)]。"""
    base = r"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}"
    out = []
    for sub in sorted(k for k in _reg_subkeys(base) if k.isdigit()):
        d = _reg_values(base + "\\" + sub)
        name = _clean_cpu_name(str(d.get("DriverDesc") or "").strip())
        if not name:
            continue
        vram = d.get("HardwareInformation.qwMemorySize") or d.get("HardwareInformation.MemorySize")
        try:
            vram = int(vram) if vram not in (None, "") else None
        except (TypeError, ValueError):
            vram = None
        if vram is not None and vram <= 0:
            vram = None
        out.append((name, vram))
    return out


def _linux_facts():
    cpu = ""
    try:
        with open("/proc/cpuinfo", encoding="utf-8", errors="ignore") as f:
            for line in f:
                if line.lower().startswith("model name"):
                    cpu = line.split(":", 1)[1].strip()
                    break
    except Exception:
        pass
    caption = ""
    try:
        with open("/etc/os-release", encoding="utf-8", errors="ignore") as f:
            for line in f:
                if line.startswith("PRETTY_NAME="):
                    caption = line.split("=", 1)[1].strip().strip('"')
                    break
    except Exception:
        pass
    return cpu, caption


def detect_hardware():
    """采集当前机器硬件信息，返回与 edge_hardware.json 同结构的字典。"""
    # ---- 整机与系统 ----
    if os.name == "nt":
        si = _reg_values(r"SYSTEM\CurrentControlSet\Control\SystemInformation")
        osv = _reg_values(r"SOFTWARE\Microsoft\Windows NT\CurrentVersion")
        mfr = str(si.get("SystemManufacturer") or "").strip()
        model = str(si.get("SystemProductName") or "").strip()
        brand_map = {"LENOVO": "Lenovo", "LENOVO GROUP": "Lenovo", "DELL INC.": "Dell", "HP": "HP",
                     "ASUSTEK COMPUTER INC.": "ASUS", "HUAWEI": "HUAWEI"}
        mfr = brand_map.get(mfr.upper(), mfr)
        ed = str(osv.get("EditionID") or "")
        ed_cn = {"Core": "家庭版", "CoreSingleLanguage": "家庭版", "CoreCountrySpecific": "家庭版",
                 "Professional": "专业版", "ProfessionalN": "专业版", "Enterprise": "企业版",
                 "Education": "教育版", "IoTEnterprise": "企业版"}.get(ed, "")
        ver = platform.release() or ""
        try:
            if int(platform.version().split(".")[-1]) >= 22000:
                ver = "11"
        except Exception:
            pass
        caption = ("Windows %s %s" % (ver, ed_cn)).strip() if ed_cn else (str(osv.get("ProductName") or "Windows %s" % ver)).strip()
        cpu_reg = _reg_values(r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
        cpu_name = _clean_cpu_name(cpu_reg.get("ProcessorNameString") or platform.processor() or "未知 CPU")
        mhz = cpu_reg.get("~MHz")
        try:
            ghz = round(float(mhz) / 1000.0, 1) if mhz else None
        except (TypeError, ValueError):
            ghz = None
        gpus_raw = _win_gpus()
        smi = _nvidia_smi()
        smi_name, smi_vram = "", None
        if smi:
            parts = [p.strip() for p in smi.split(",")]
            smi_name = parts[0]
            if len(parts) > 1:
                try:
                    smi_vram = round(float(parts[1]) / 1024.0, 1)
                except ValueError:
                    pass
    else:
        cpu_name, caption = _linux_facts()
        cpu_name = _clean_cpu_name(cpu_name or platform.processor() or "未知 CPU")
        ghz = None
        mfr, model = platform.node(), ""
        gpus_raw, smi_name, smi_vram = [], "", None

    label_base = ("%s %s" % (mfr, model)).strip() or platform.node() or "本机"
    label = "%s（%s）" % (label_base, caption)

    # ---- CPU ----
    cores = _physical_cores()
    threads = os.cpu_count()
    parts = []
    if cores:
        parts.append("%d 核" % int(cores))
    if threads:
        parts.append("%d 线程" % int(threads))
    if ghz:
        parts.append("%s GHz" % _fmt_num(ghz))
    cpu = cpu_name + ("（%s）" % "，".join(parts) if parts else "")

    # ---- 内存 ----
    total_b, avail_b = _mem_bytes()
    ram_vis = round(total_b / (1024 ** 3), 1) if total_b else 0.0
    ram_gb = int(round(ram_vis)) if ram_vis else 0
    ram_free = round(avail_b / (1024 ** 3), 1) if avail_b else 0.0

    # ---- 显卡 ----
    gpu_name, vram_gb, igpu = "", None, ""
    if smi_name:
        gpu_name, vram_gb = smi_name, smi_vram
    for name, vram in gpus_raw:
        if not gpu_name and re.search(r"NVIDIA|GeForce|RTX|GTX|Quadro|Radeon RX|Radeon Pro", name, re.I):
            gpu_name = name
            if vram and 0.2e9 < vram < 128e9:
                vram_gb = round(vram / (1024 ** 3), 1)
        if not igpu and name != gpu_name and (
                re.search(r"Intel|UHD|Iris", name, re.I)
                or (re.search(r"Radeon", name, re.I) and not re.search(r"\bRX\b|Pro", name))):
            igpu = name
    if smi_name:
        # nvidia-smi 给出准确显存，补上核显名称
        for name, _ in gpus_raw:
            if name.lower() != smi_name.lower() and re.search(r"Intel|UHD|Iris", name, re.I):
                igpu = igpu or name
    if not gpu_name:
        gpu_name = gpus_raw[0][0] if gpus_raw else "未检测到独立显卡"
        if gpus_raw and gpus_raw[0][0] == igpu:
            igpu = ""

    vram_txt = ("%s GB" % _fmt_num(vram_gb)) if vram_gb is not None else "显存未知"
    summary = ("部署硬件：%s，%s，%s GB 内存（当前可用 %s GB）、%s %s 显存；"
               "27 个候选模型峰值内存 0.9–17 MB，远小于本机内存，实时性主要受单样本耗时（2.4–506 ms）约束。"
               % (label, cpu, _fmt_num(ram_gb) or ram_vis, ram_free, gpu_name, vram_txt))
    return dict(
        label=label, cpu=cpu, cores=int(cores) if cores else None,
        threads=int(threads) if threads else None, freq_ghz=_fmt_num(ghz) if ghz else None,
        ram_gb=ram_gb, ram_visible_gb=ram_vis, ram_free_gb=ram_free,
        gpu=gpu_name, vram_gb=vram_gb, igpu=igpu,
        note="自动检测采集（%s）：整机/CPU/显卡来自系统注册表与 nvidia-smi，内存与核数来自系统 API。"
             "27 个候选模型为轻量统计/子空间方法，峰值内存 0.9–17 MB，边缘瓶颈是单样本耗时（2.4–506 ms）而非内存容量。"
             % time.strftime("%Y-%m-%d %H:%M:%S"),
        summary_line=summary, source="auto", measured_at=time.strftime("%Y-%m-%d %H:%M:%S"))


def save_hardware(info, path=None):
    path = path or HARDWARE_FILE
    with open(path, "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=2)
    return path
