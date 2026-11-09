# -*- coding: utf-8 -*-
"""경로 공통 정의. 산출 폴더는 환경변수 NEXUS_OUT으로 바꿀 수 있다(검증용 outputs_pipeline/ 등)."""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # 정기세션/
DATA = os.path.join(ROOT, "data")
PROC = os.path.join(DATA, "processed")
OUT = os.environ.get("NEXUS_OUT") or os.path.join(ROOT, "outputs")
FIG = os.path.join(OUT, "figures")
