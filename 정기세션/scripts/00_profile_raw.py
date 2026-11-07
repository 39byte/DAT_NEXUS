# -*- coding: utf-8 -*-
"""원자료 프로파일링 — 컬럼 구조, 호선 목록, 대상 역 수록 여부 확인."""
import sys, io, glob, os
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
import pandas as pd

DATA = os.path.join(os.path.dirname(__file__), "..", "data")
TARGET = ["올림픽공원", "한성백제", "몽촌토성", "강동구청", "둔촌동", "방이", "개롱", "거여"]

for path in sorted(glob.glob(os.path.join(DATA, "sub_*.csv"))):
    name = os.path.basename(path)
    print("=" * 60)
    print(name)
    enc = None
    for e in ("cp949", "utf-8-sig", "utf-8"):
        try:
            head = pd.read_csv(path, encoding=e, nrows=5)
            enc = e
            break
        except Exception:
            continue
    print("  encoding:", enc)
    print("  columns :", list(head.columns))

    df = pd.read_csv(path, encoding=enc)
    print("  rows    :", len(df))

    datecol = "수송일자" if "수송일자" in df.columns else "날짜"
    gubun = "승하차구분" if "승하차구분" in df.columns else "구분"
    print("  기간    :", df[datecol].min(), "~", df[datecol].max())
    print("  호선    :", sorted(df["호선"].astype(str).unique().tolist()))
    print("  구분값  :", df[gubun].unique().tolist())

    print("  -- 대상 역 수록 여부 --")
    for st in TARGET:
        sub = df[df["역명"].astype(str).str.contains(st, na=False)]
        if len(sub) == 0:
            print(f"    {st:8s} : 없음")
        else:
            lines = sorted(sub["호선"].astype(str).unique().tolist())
            names = sorted(sub["역명"].astype(str).unique().tolist())
            print(f"    {st:8s} : {len(sub):6d}행  호선={lines}  역명={names}")
