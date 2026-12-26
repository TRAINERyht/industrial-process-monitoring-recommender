# -*- coding: utf-8 -*-
"""启动入口：python run.py 或双击 启动服务.bat。"""
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from 代码.server.app import main  # noqa: E402

if __name__ == "__main__":
    main()
