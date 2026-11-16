# -*- coding: utf-8 -*-
"""
서울시메트로9호선 공식 혼잡도(역별·30분, 6칸 922명 = 100%)를 읽고, 링크·열차 단위 평소 탑승 인원으로 바꾼다 (v10 A).

자료: data/external/congestion_line9/{2023,2024,2025,2026}년 ... .xlsx (시트 8개 = 상선·하선 × 일반·급행 × 평일·휴일).
- 1행: 기준일자(조사 기간), 2행: '구분' + 30분 칸(평일 05:30~00:59 38칸, 휴일 05:30~23:59 36칸), 3행부터 역별 값(%).
- 하선 = 중앙보훈병원 → 개화 = 시각표 '방향' DOWN = 올림픽공원에서 한성백제(강남) 방면. 상선 = 개화 → 중앙보훈병원 = UP. (21번 A1에서 검증)
- 공식 값은 '30분간 그 역을 지나는 열차들의 평균 혼잡도'다. 메인 규칙은 그 역을 출발해 다음 역으로 가는 링크의 값으로 본다(출발역 기준).
  민감도 규칙(rule='avg')은 링크 앞뒤 두 역 값의 평균이다.
- 급행: 급행 정차역 s에서 다음 급행 정차역까지의 모든 링크(사이 통과역 포함)에 s의 급행 값을 쓴다(rule='avg'면 s와 다음 정차역의 평균).
- 값 0: 운행이 없거나(종착역의 출발 방향, 첫차 전 급행 등) 측정이 없는 칸이다. 정확히 0인 값은 결측으로 둔다(0% 혼잡도는 승객이 한 명이라도
  있으면 나올 수 없다). 21번 보고서에 시각표와 대조한 사유 분포를 낸다.

설정 스위치(환경변수, 기본값 = v10 메인):
- NEXUS_LINE9_SOURCE = official | estimate32   9호선 평소 혼잡도 출처(공식 / 32번 간접 추정)
- NEXUS_LINE9_CAP    = 922 | 960               9호선 1편성 정원(공식 정의 / 이전 가정 6칸 × 160)
- NEXUS_LINE9_YEAR   = main | 2025 | 2026      공식 값 연도(main = 2023·2024 평균). 15번 민감도용.
- NEXUS_LINE9_RULE   = dep | avg               역 값 → 링크 값 대응(출발역 기준 / 앞뒤 평균). D 민감도용.
- NEXUS_LINE9_EVENT_CORR = observed | none | weekday_scaled   조사일 행사 오염 보정(v10-2 A6). 기본 weekday_scaled(v10-3 A6' 규칙:
  p 채택값으로 보정해도 휴일 퇴장 칸 비율이 0.8~1.25를 벗어나 주말 메인을 weekday_scaled로; 평일은 이 모드에서도 observed 보정).
    observed: 21번이 만든 21_event_correction.csv(조사일 관측 초과 → 열차당 %p, 행사일 수 ÷ 조사일 수 반영)를 해마다 빼고 0 미만은 0으로 자른다.
    none: 보정 없음(공식 값 그대로).
    weekday_scaled: observed 보정 뒤, 휴일 값을 '평일 값 × 휴일/평일 비율(18:00~19:29, 방향·종류·역별, 같은 해)'로 바꾼다(주말 민감도).
    2026은 패널(2023~2025)이 없어 observed 보정을 할 수 없다(보정 없이 쓴다, 21번 보고서에 명시).
"""
import glob
import os
import re

import numpy as np
import pandas as pd

from common import paths
from common.network import norm_name

DIR = os.path.join(paths.DATA, "external", "congestion_line9")
OFFICIAL_CAP = 922            # 공식 정의: 6칸 922명 = 100%
YEARS = [2023, 2024, 2025, 2026]
MAIN_YEARS = (2023, 2024)
DIR_OF = {"상선": "UP", "하선": "DOWN"}
KIND_OF = {"일반": "완행", "급행": "급행"}
DAY_OF = {"평일": "평일", "휴일": "주말"}


def source():
    v = os.environ.get("NEXUS_LINE9_SOURCE", "official").strip()
    if v not in ("official", "estimate32"):
        raise ValueError(f"NEXUS_LINE9_SOURCE={v} (official|estimate32)")
    return v


def cap9():
    v = int(os.environ.get("NEXUS_LINE9_CAP", "922"))
    if v not in (922, 960):
        raise ValueError(f"NEXUS_LINE9_CAP={v} (922|960)")
    return v


def year_choice():
    v = os.environ.get("NEXUS_LINE9_YEAR", "main").strip()
    return "main" if v == "main" else int(v)


def corr_choice():
    v = os.environ.get("NEXUS_LINE9_EVENT_CORR", "weekday_scaled").strip()
    if v not in ("observed", "none", "weekday_scaled"):
        raise ValueError(f"NEXUS_LINE9_EVENT_CORR={v} (observed|none|weekday_scaled)")
    return v


SCALE_SLOTS = (1080, 1110)       # 휴일/평일 비율 계산 칸(18:00~19:29, 퇴장 전)
KEYS = ["연도", "방향", "열차종류", "요일", "역", "구간시작(분)"]


def corrected_long(long=None, corr=None, corr_table=None):
    """연도별 긴 형식에 행사 오염 보정을 적용한 표(0 → 결측 처리 포함). 반환: (표, 0으로 자른 칸 수)."""
    corr = corr_choice() if corr is None else corr
    d = (long if long is not None else long_table()).copy()
    d.loc[d["혼잡도(%)"] == 0, "혼잡도(%)"] = np.nan          # 0 = 운행 없음/측정 없음 → 결측
    d["보정전(%)"] = d["혼잡도(%)"]
    clipped = 0
    if corr in ("observed", "weekday_scaled"):
        if corr_table is None:
            p = os.path.join(paths.OUT, "21_event_correction.csv")
            if not os.path.exists(p):
                raise FileNotFoundError("21_event_correction.csv가 없다: 21번을 먼저 실행하거나 NEXUS_LINE9_EVENT_CORR=none")
            corr_table = pd.read_csv(p, encoding="utf-8-sig")
        c = corr_table.groupby(KEYS)["차감(%p)"].sum()
        d = d.merge(c.rename("차감(%p)").reset_index(), on=KEYS, how="left")
        d["차감(%p)"] = d["차감(%p)"].fillna(0.0)
        v = d["혼잡도(%)"] - d["차감(%p)"]
        neg = v < 0
        clipped = int(neg.sum())
        d["혼잡도(%)"] = v.where(~neg, 0.0)
    if corr == "weekday_scaled":
        base = d[d["구간시작(분)"].isin(SCALE_SLOTS)].groupby(["연도", "방향", "열차종류", "요일", "역"])["혼잡도(%)"].mean().unstack("요일")
        ratio = (base["휴일"] / base["평일"]).rename("비율").reset_index()
        wd = d[d["요일"] == "평일"][["연도", "방향", "열차종류", "역", "구간시작(분)", "혼잡도(%)"]].rename(columns={"혼잡도(%)": "평일값"})
        h = d["요일"] == "휴일"
        x = d[h].drop(columns=["혼잡도(%)"]).merge(wd, on=["연도", "방향", "열차종류", "역", "구간시작(분)"], how="left").merge(
            ratio, on=["연도", "방향", "열차종류", "역"], how="left")
        x["혼잡도(%)"] = x["평일값"] * x["비율"]
        d = pd.concat([d[~h], x.drop(columns=["평일값", "비율"])], ignore_index=True)
    return d, clipped


def rule_choice():
    v = os.environ.get("NEXUS_LINE9_RULE", "dep").strip()
    if v not in ("dep", "avg"):
        raise ValueError(f"NEXUS_LINE9_RULE={v} (dep|avg)")
    return v


# =============================================================
# A0 읽기
# =============================================================
def _slot_min(lbl):
    """'22:00~22:29' → 1320, '00:30~00:59' → 1470(자정 넘김은 +1440)."""
    h, m = map(int, lbl.split("~")[0].split(":"))
    v = h * 60 + m
    return v + 1440 if v < 240 else v


def _period(txt):
    """'(기준일자 : `23.11.20.(월)~11.24.(금))' → (Timestamp 시작, Timestamp 끝, 원문)."""
    s = str(txt)
    y = re.search(r"`(\d{2})\.", s)
    md = re.findall(r"(\d{1,2})\.(\d{1,2})\.\(", s)
    if not y or len(md) < 2:
        return pd.NaT, pd.NaT, s
    yy = 2000 + int(y.group(1))
    a = pd.Timestamp(yy, int(md[0][0]), int(md[0][1]))
    b = pd.Timestamp(yy, int(md[1][0]), int(md[1][1]))
    return a, b, s


def read_year(path, year):
    import openpyxl
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    rows = []
    for ws in wb.worksheets:
        m = re.match(r"(상선|하선)(일반|급행)\((평일|휴일)\)", ws.title)
        if not m:
            continue
        updn, kind, day = m.groups()
        it = ws.iter_rows(values_only=True)
        r0 = next(it)
        hdr = next(it)
        p0, p1, ptxt = _period(next((c for c in r0 if c is not None), ""))
        cols = [(j, c) for j, c in enumerate(hdr) if isinstance(c, str) and "~" in c]
        order, blank = 0, 0
        for row in it:
            if row is None or row[0] is None:
                blank += 1
                if blank >= 3:
                    break
                continue
            blank = 0
            order += 1
            for j, c in cols:
                v = row[j] if j < len(row) else None
                rows.append({"연도": year, "조사기간": ptxt.strip("() "), "조사시작": p0, "조사끝": p1, "방향": updn, "시각표방향": DIR_OF[updn],
                             "열차종류": kind, "요일": day, "역_원문": row[0], "역": norm_name(row[0]), "시트순서": order,
                             "구간": c, "구간시작(분)": _slot_min(c), "혼잡도(%)": float(v) if v is not None else np.nan})
    return pd.DataFrame(rows)


def read_all(years=YEARS):
    out = []
    for y in years:
        f = [p for p in glob.glob(os.path.join(DIR, f"{y}년*.xlsx"))]
        if len(f) != 1:
            raise FileNotFoundError(f"{y}년 9호선 혼잡도 파일: {f}")
        out.append(read_year(f[0], y))
    return pd.concat(out, ignore_index=True)


_LONG = None


def long_table():
    """긴 형식 표(캐시: outputs/21_line9_official_long.csv가 있으면 그것을 읽는다)."""
    global _LONG
    if _LONG is None:
        p = os.path.join(paths.OUT, "21_line9_official_long.csv")
        if os.path.exists(p):
            _LONG = pd.read_csv(p, encoding="utf-8-sig", parse_dates=["조사시작", "조사끝"])
        else:
            _LONG = read_all()
    return _LONG


# =============================================================
# 역 값 → 링크·열차 값
# =============================================================
class Official:
    """공식 혼잡도 조회. year: 'main'(2023·2024 평균) 또는 연도. rule: 'dep'(출발역 기준) | 'avg'(앞뒤 평균).
    corr: 'observed' | 'none' | 'weekday_scaled'(조사일 행사 오염 보정, corrected_long 참고)."""

    def __init__(self, year=None, rule=None, long=None, corr=None, corr_table=None):
        self.year = year_choice() if year is None else year
        self.rule = rule_choice() if rule is None else rule
        self.corr = corr_choice() if corr is None else corr
        d, self.clipped = corrected_long(long, self.corr, corr_table)
        if self.year == "main":
            d = d[d["연도"].isin(MAIN_YEARS)]
            # 두 해 평균. 한 해만 값이 있으면 그 해 값(결측을 0으로 채우지 않음).
            v = d.groupby(["방향", "열차종류", "요일", "역", "구간시작(분)"])["혼잡도(%)"].mean()
        else:
            v = d[d["연도"] == int(self.year)].groupby(["방향", "열차종류", "요일", "역", "구간시작(분)"])["혼잡도(%)"].mean()
        self.v = v.to_dict()
        base = d[(d["방향"] == "상선") & (d["열차종류"] == "일반")].drop_duplicates("역").sort_values("시트순서")
        self.order = base["역"].tolist()                          # 개화 → 중앙보훈병원 (서→동)
        self.pos = {s: i for i, s in enumerate(self.order)}
        self.exp_stops = d[d["열차종류"] == "급행"].drop_duplicates("역").sort_values("시트순서")["역"].tolist()

    def direction(self, a, b):
        return "하선" if self.pos[b] < self.pos[a] else "상선"

    def _seq(self, updn):
        return self.order[::-1] if updn == "하선" else self.order

    def _exp_seg(self, a, updn):
        """급행: 링크 출발역 a가 속한 급행 구간의 (앞 정차역, 다음 정차역). 진행 방향 기준."""
        seq = self._seq(updn)
        i = seq.index(a)
        prev = next((s for s in seq[i::-1] if s in self.exp_stops), None)
        nxt = next((s for s in seq[i + 1:] if s in self.exp_stops), None)
        return prev, nxt

    def pct(self, daytype, a, b, t_min, kind):
        """링크 a→b(인접 역), 열차 출발 시각 t_min(자정 넘김 +1440), kind '급행'|'완행' → 공식 혼잡도(%) 또는 NaN."""
        if a not in self.pos or b not in self.pos:
            return np.nan
        updn = self.direction(a, b)
        day = "평일" if daytype == "평일" else "휴일"
        slot = int(t_min // 30 * 30)
        if kind == "급행":
            s0, s1 = self._exp_seg(a, updn)
            if s0 is None:
                return np.nan
            x = self.v.get((updn, "급행", day, s0, slot), np.nan)
            if self.rule == "avg":
                y = self.v.get((updn, "급행", day, s1, slot), np.nan) if s1 else np.nan
                return float(np.nanmean([x, y])) if not (np.isnan(x) and np.isnan(y)) else np.nan
            return x
        x = self.v.get((updn, "일반", day, a, slot), np.nan)
        if self.rule == "avg":
            y = self.v.get((updn, "일반", day, b, slot), np.nan)
            return float(np.nanmean([x, y])) if not (np.isnan(x) and np.isnan(y)) else np.nan
        return x

    def load(self, daytype, a, b, t_min, kind):
        """열차 한 대의 평소 탑승 인원(명) = 공식 혼잡도(%) × 922 ÷ 100."""
        return self.pct(daytype, a, b, t_min, kind) * OFFICIAL_CAP / 100.0

    def hour_pct(self, daytype, a, b, hour, kind):
        """시간 h(24 = 자정 이후) 두 30분 칸 평균(시간 단위 11·13번용)."""
        h = hour * 60
        vals = [self.pct(daytype, a, b, h + k, kind) for k in (0, 30)]
        vals = [v for v in vals if not np.isnan(v)]
        return float(np.mean(vals)) if vals else np.nan


_OFF = {}


def official(year=None, rule=None, corr=None):
    k = (year_choice() if year is None else year, rule_choice() if rule is None else rule, corr_choice() if corr is None else corr)
    if k not in _OFF:
        _OFF[k] = Official(k[0], k[1], corr=k[2])
    return _OFF[k]


def normal_load(daytype, a, b, t_min, kind, year=None, rule=None):
    """열차 한 대의 평소 탑승 인원(명). daytype '평일'|'주말', 링크 a→b(인접 역, 정규화 역명), t_min 열차 출발 시각(분, 자정 넘김 +1440),
    kind '급행'|'완행'. 30분 칸은 열차 출발 시각이 속한 칸. 값이 없으면 NaN."""
    return official(year, rule).load(daytype, a, b, t_min, kind)
