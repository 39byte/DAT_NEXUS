# -*- coding: utf-8 -*-
"""
서울교통공사 지하철 혼잡도 정보(1~8호선, 30분 단위, 분기 파일)에서 5호선 평소 혼잡도를 링크 값으로 쓴다 (v10-2 A7).

- 파일: data/external/congestion/서울교통공사_지하철혼잡도정보_YYYYMMDD.csv. 정원 대비 승차 인원 비율(%), 좌석이 다 찬 상태 = 34%
  (1칸 160명 기준, 8칸 1,280명 = 100%).
- 메인: 2023-12-31판과 2024년 분기 4판(2024-03-31·06-30·09-30·12-31) 평균(분석 기간과 같은 시기). 나머지는 확인용.
- 방향: 상선 = 방화 방면(상선 방화 값이 0), 하선 = 하남검단산·마천 방면(하선 마천·하남검단산 값이 0). 시각표 UP = 상선(32번과 같음).
  21번 A7에서 다시 검증한다.
- 역 값 → 링크 값: 9호선과 같이 출발역 기준(링크 a→b = a의 값). 강동은 본선 행(2549)과 마천 지선 행(9005 '강동(마천)')이 따로 있다.
  상선 강동→천호는 2549(마천 지선 행의 상선은 늘 0), 하선 강동→둔촌동(마천 지선)은 9005, 하선 강동→길동은 2549를 쓴다.
- 주말 = 토요일·일요일 값 평균(32번 5호선 검증과 같은 정의). 0은 결측(운행 없음/종착역).

스위치: NEXUS_LINE5_SOURCE = official | estimate32 (기본 official).
        NEXUS_LINE5_AGG = median | mean (기본 median, v10-3 A7'): 메인 5판을 칸별로 묶는 방법. 조사일이 공개되지 않아 한 분기에 행사가 섞여도
        덜 흔들리도록 중앙값을 메인으로 한다.
"""
import glob
import os

import numpy as np
import pandas as pd

from common import paths
from common.network import norm_name

DIR = os.path.join(paths.DATA, "external", "congestion")
MAIN_FILES = ("20231231", "20240331", "20240630", "20240930", "20241231")
CAP5 = 8 * 160


def source():
    v = os.environ.get("NEXUS_LINE5_SOURCE", "official").strip()
    if v not in ("official", "estimate32"):
        raise ValueError(f"NEXUS_LINE5_SOURCE={v} (official|estimate32)")
    return v


def agg_choice():
    v = os.environ.get("NEXUS_LINE5_AGG", "median").strip()
    if v not in ("median", "mean"):
        raise ValueError(f"NEXUS_LINE5_AGG={v} (median|mean)")
    return v


def _slot(c):
    h, m = c.replace("분", "").split("시")
    v = int(h) * 60 + int(m)
    return v + 1440 if v < 240 else v


def read_all(line="5"):
    rows = []
    for f in sorted(glob.glob(os.path.join(DIR, "*.csv"))):
        stamp = os.path.basename(f).split("_")[-1][:8]
        for enc in ["utf-8-sig", "cp949"]:
            try:
                d = pd.read_csv(f, encoding=enc)
                break
            except UnicodeDecodeError:
                continue
        d = d.rename(columns={"구분": "요일구분", "역명": "출발역"})
        d["요일구분"] = d["요일구분"].astype(str).str.strip()
        d = d[d["호선"].astype(str).str.extract(r"(\d+)")[0] == line]
        slots = [c for c in d.columns if "시" in c and "분" in c]
        x = d.melt(id_vars=["요일구분", "역번호", "출발역", "상하구분"], value_vars=slots, var_name="구간", value_name="혼잡도(%)")
        x["혼잡도(%)"] = pd.to_numeric(x["혼잡도(%)"].astype(str).str.strip(), errors="coerce")
        x["구간시작(분)"] = x["구간"].map(_slot)
        x["파일"] = stamp
        x["역번호"] = pd.to_numeric(x["역번호"], errors="coerce").astype("Int64")
        x["상하구분"] = x["상하구분"].astype(str).str.strip()
        x["역"] = x["출발역"].map(norm_name)
        rows.append(x)
    return pd.concat(rows, ignore_index=True)


class Official5:
    def __init__(self, files=MAIN_FILES, long=None, agg=None):
        self.agg = agg_choice() if agg is None else agg
        d = (long if long is not None else read_all()).copy()
        d = d[d["파일"].isin(files)]
        d.loc[d["혼잡도(%)"] == 0, "혼잡도(%)"] = np.nan
        d["요일"] = d["요일구분"].map({"평일": "평일", "토요일": "토", "일요일": "일"})
        self.v = d.groupby(["역번호", "상하구분", "요일", "구간시작(분)"])["혼잡도(%)"].agg(self.agg).to_dict()
        self.code = {}
        for (c, nm) in d.drop_duplicates("역번호")[["역번호", "역"]].itertuples(index=False):
            if int(c) != 9005:
                self.code.setdefault(nm, int(c))
        self.files = files

    def _code(self, a, b, updn):
        if a == "강동" and updn == "하선" and b == "둔촌동":
            return 9005
        return self.code.get(a)

    def pct(self, daytype, a, b, t_min, updn):
        """링크 a→b, 열차 출발 시각 t_min, updn '상선'|'하선' → 공식 혼잡도(%). 주말 = 토·일 평균."""
        c = self._code(a, b, updn)
        if c is None:
            return np.nan
        slot = int(t_min // 30 * 30)
        days = ["평일"] if daytype == "평일" else ["토", "일"]
        vals = [self.v.get((c, updn, dd, slot), np.nan) for dd in days]
        vals = [x for x in vals if not np.isnan(x)]
        return float(np.mean(vals)) if vals else np.nan

    def hour_pct(self, daytype, a, b, hour, updn):
        vals = [self.pct(daytype, a, b, hour * 60 + k, updn) for k in (0, 30)]
        vals = [x for x in vals if not np.isnan(x)]
        return float(np.mean(vals)) if vals else np.nan


_O5 = {}


def official5(files=MAIN_FILES, agg=None):
    agg = agg_choice() if agg is None else agg
    if (files, agg) not in _O5:
        _O5[(files, agg)] = Official5(files, agg=agg)
    return _O5[(files, agg)]
