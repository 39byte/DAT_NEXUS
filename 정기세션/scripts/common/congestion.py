# -*- coding: utf-8 -*-
"""서울교통공사 지하철 혼잡도 정보(분기 파일) 읽기 (24번에서 옮김). 호선 표기는 2025년부터 '5호선'이라 숫자만 뽑아 비교한다."""
import glob
import os

import numpy as np
import pandas as pd


def load_congestion(ext_dir, period_end, line="5"):
    rows = []
    for f in sorted(glob.glob(os.path.join(ext_dir, "congestion", "*.csv"))):
        stamp = pd.Timestamp(os.path.basename(f).split("_")[-1][:8])
        if stamp > period_end + pd.Timedelta(days=62):   # 분석 기간 분기만
            continue
        for enc in ["utf-8-sig", "cp949"]:
            try:
                d = pd.read_csv(f, encoding=enc); break
            except UnicodeDecodeError:
                continue
        d = d[d["호선"].astype(str).str.extract(r"(\d+)")[0] == line].copy()
        d["분기"] = stamp.date()
        rows.append(d)
    c = pd.concat(rows, ignore_index=True)
    slots = [k for k in c.columns if "시" in k and "분" in k]
    for k in slots:
        c[k] = pd.to_numeric(c[k].astype(str).str.strip(), errors="coerce")
    c["역번호"] = pd.to_numeric(c["역번호"], errors="coerce")
    return c, slots


def cong_at(c, code, updn, daytype, hour):
    x = c[(c["역번호"] == code) & (c["상하구분"] == updn) & (c["요일구분"] == daytype)]
    cols = [k for k in [f"{hour}시00분", f"{hour}시30분"] if k in x.columns]
    return float(x[cols].mean(axis=1).mean()) if len(x) and cols else np.nan
