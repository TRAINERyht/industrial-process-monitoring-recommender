# -*- coding: utf-8 -*-
"""全局路径与默认配置。所有模块都从这里取路径，不各自拼相对路径。"""
import os
import sys

os.environ.setdefault("MPLBACKEND", "Agg")   # 必须在任何 matplotlib 导入之前

CODE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(CODE_DIR)
LIBRARY_DIR = os.path.join(ROOT_DIR, "案例库")
MODEL_DIR = os.path.join(ROOT_DIR, "模型")
TEST_DATA_DIR = os.path.join(ROOT_DIR, "测试数据")
DOC_DIR = os.path.join(ROOT_DIR, "文档")
LLM_CONFIG = os.path.join(CODE_DIR, "llm", "llm_config.json")
MODEL_PROFILE = os.path.join(MODEL_DIR, "model_profile.json")
HARDWARE_FILE = os.path.join(MODEL_DIR, "edge_hardware.json")
WEB_UI = os.path.join(CODE_DIR, "server", "web.html")
REGISTRY_FILE = os.path.join(LIBRARY_DIR, "registry.json")
HISTORY_EXAMPLE = os.path.join(TEST_DATA_DIR, "历史数据建库示例.xlsx")
EXAMPLES_FILE = os.path.join(TEST_DATA_DIR, "示例提示词.json")

# 特征归一化基准库：不同过程的数据都以 TEP H 块 100 例为固定参照
NORM_REF = {"library": "TEP基础库", "blocks": ["H"]}
DEFAULT_LIBRARY = "TEP基准扩展库"
PORT = int(os.environ.get("PORT", "8767"))

if MODEL_DIR not in sys.path:
    sys.path.insert(0, MODEL_DIR)
if CODE_DIR not in sys.path:
    sys.path.insert(0, CODE_DIR)
