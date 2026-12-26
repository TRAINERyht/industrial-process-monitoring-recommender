# -*- coding: utf-8 -*-
"""可插拔大模型接口层：任意 OpenAI 兼容接口（云端或本地服务）。

配置优先级：环境变量 > 本目录 llm_config.json。
推荐器、39 维特征、模型画像、约束重排、事实包核验均不依赖具体提供商，
换模型只需要改 base_url / api_key / model（网页右上角可直接改）。
"""
import os
import json
import urllib.request
import urllib.error

HERE = os.path.dirname(os.path.abspath(__file__))
CFG_PATH = os.path.join(HERE, "llm_config.json")
PRESETS_PATH = os.path.join(HERE, "presets.json")

DEFAULT_CFG = dict(
    base_url="",
    api_key="",
    model="",
    label="未配置大模型",
    max_tokens=900,
)

DEFAULT_PRESETS = [
    dict(name="DeepSeek（deepseek-chat）", label="DeepSeek",
         base_url="https://api.deepseek.com/v1", model="deepseek-chat", max_tokens=900),
    dict(name="腾讯混元（hunyuan-turbos-latest）", label="腾讯混元",
         base_url="https://api.hunyuan.cloud.tencent.com/v1", model="hunyuan-turbos-latest", max_tokens=900),
]


def _clean_presets(items):
    out = []
    for p in items if isinstance(items, list) else []:
        if not isinstance(p, dict):
            continue
        name = str(p.get("name") or "").strip()
        base_url = str(p.get("base_url") or "").strip().rstrip("/")
        model = str(p.get("model") or "").strip()
        if not (name and base_url and model):
            continue
        try:
            mt = max(64, min(int(p.get("max_tokens") or 900), 8192))
        except (TypeError, ValueError):
            mt = 900
        out.append(dict(name=name, label=str(p.get("label") or name).strip() or name,
                        base_url=base_url, model=model, max_tokens=mt))
    return out


def load_presets():
    """读取可编辑的模型预设（代码/llm/presets.json）；文件不存在时用内置默认。"""
    if not os.path.exists(PRESETS_PATH):
        return [dict(p) for p in DEFAULT_PRESETS]
    try:
        with open(PRESETS_PATH, encoding="utf-8") as f:
            data = json.load(f)
    except Exception:
        return [dict(p) for p in DEFAULT_PRESETS]
    return _clean_presets(data)


def save_presets(presets):
    clean = _clean_presets(presets)
    with open(PRESETS_PATH, "w", encoding="utf-8") as f:
        json.dump(clean, f, ensure_ascii=False, indent=2)
    return clean


def load_config():
    cfg = dict(DEFAULT_CFG)
    if os.path.exists(CFG_PATH):
        with open(CFG_PATH, encoding="utf-8") as f:
            cfg.update(json.load(f))
    for k in ("base_url", "api_key", "model", "label"):
        env = os.environ.get("LLM_" + k.upper())
        if env is not None:
            cfg[k] = env
    if os.environ.get("LLM_MAX_TOKENS"):
        cfg["max_tokens"] = int(os.environ["LLM_MAX_TOKENS"])
    cfg["base_url"] = str(cfg.get("base_url") or "").strip().rstrip("/")
    return cfg


class LLMClient:
    def __init__(self, cfg=None):
        self.cfg = cfg or load_config()
        self.base_url = str(self.cfg.get("base_url") or "").strip().rstrip("/")
        self.api_key = self.cfg.get("api_key", "")
        self.model = str(self.cfg.get("model") or "")
        self.label = self.cfg.get("label") or self.model or "未配置大模型"
        self.max_tokens = int(self.cfg.get("max_tokens", 900))

    def _check_ready(self):
        if not self.base_url or not self.model:
            raise RuntimeError("大模型未配置：请点右上角「模型设置」，选择预设或填写接口地址与模型名后保存")

    def _headers(self):
        h = {"Content-Type": "application/json"}
        if self.api_key:
            h["Authorization"] = "Bearer " + self.api_key
        return h

    def _post(self, path, payload, timeout=300):
        self._check_ready()
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(self.base_url + path, data=body,
                                     headers=self._headers())
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            raw = e.read().decode("utf-8", "ignore")
            try:
                obj = json.loads(raw).get("error", {})
                msg = obj.get("message", raw) if isinstance(obj, dict) else str(obj)
            except Exception:
                msg = raw
            raise RuntimeError("大模型接口返回 %d：%s" % (e.code, msg))

    def chat(self, messages, max_tokens=None, temperature=0.3, timeout=300):
        """统一对话契约：返回 (content, timings)。"""
        d = self._post("/chat/completions", dict(
            model=self.model, messages=messages,
            temperature=temperature,
            max_tokens=max_tokens or self.max_tokens,
        ), timeout=timeout)
        msg = d["choices"][0]["message"]
        content = msg.get("content") or ""
        if not content and msg.get("reasoning_content"):
            raise RuntimeError("模型只返回了思考内容，建议提高 max_tokens 或换非 reasoning 模型")
        return content, d.get("timings")

    def models(self, timeout=10):
        self._check_ready()
        req = urllib.request.Request(self.base_url + "/models", headers=self._headers())
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def info(self):
        return dict(label=self.label, model=self.model, base_url=self.base_url,
                    has_key=bool(self.api_key), max_tokens=self.max_tokens)
