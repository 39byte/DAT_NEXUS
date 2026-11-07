# -*- coding: utf-8 -*-
"""
서울 전체 변동 대조군 (20번 스크립트 load_control과 같은 정의).

대조군 = sub_*.csv의 1·2·3·4·6·7호선 역 중 5·8·9호선과 환승되는 역을 뺀 역들의 합계 (date × hour).
5·8호선 환승역은 원자료의 5·8호선 역명으로, 9호선 환승역은 9호선 전 노선 역명(노선도 기준)으로 판정한다.
"""
import glob
import os

import pandas as pd

from .raw_panel import slot_hour

CONTROL_LINES = ["1호선", "2호선", "3호선", "4호선", "6호선", "7호선"]
LINE9_ALL = ["개화", "김포공항", "공항시장", "신방화", "마곡나루", "양천향교", "가양", "증미", "등촌", "염창", "신목동",
             "선유도", "당산", "국회의사당", "여의도", "샛강", "노량진", "노들", "흑석", "동작", "구반포", "신반포",
             "고속터미널", "사평", "신논현", "언주", "선정릉", "삼성중앙", "봉은사", "종합운동장", "삼전", "석촌고분",
             "석촌", "송파나루", "한성백제", "올림픽공원", "둔촌오륜", "중앙보훈병원"]


def _read(raw_dir):
    for p in sorted(glob.glob(os.path.join(raw_dir, "sub_*.csv"))):
        df = pd.read_csv(p, encoding="cp949", thousands=",")
        df = df.rename(columns={"수송일자": "date", "날짜": "date", "승하차구분": "kind", "구분": "kind", "역명": "station_raw"})
        df = df[df["date"].astype(str).str.match(r"^\d{4}-\d{2}-\d{2}$")]
        df["base"] = df["station_raw"].astype(str).str.split("(").str[0]
        yield df


def control_series(raw_dir, kind="하차"):
    """반환: (date × hour 합계 DataFrame, 대조군 (호선, 역) 집합, 제외한 (호선, 역) 집합)."""
    frames = list(_read(raw_dir))
    excl = set(LINE9_ALL)
    for df in frames:
        excl |= set(df.loc[df["호선"].isin(["5호선", "8호선"]), "base"])
    out, kept, dropped = [], set(), set()
    for df in frames:
        d = df[df["호선"].isin(CONTROL_LINES) & (df["kind"] == kind)]
        drop = d["base"].isin(excl)
        dropped |= set(zip(d.loc[drop, "호선"], d.loc[drop, "base"]))
        d = d[~drop]
        kept |= set(zip(d["호선"], d["base"]))
        slots = [c for c in d.columns if slot_hour(c) is not None
                 and c not in ("연번", "date", "호선", "station_raw", "역번호", "kind", "base")]
        m = d.melt(id_vars=["date"], value_vars=slots, var_name="slot", value_name="n")
        m["hour"] = m["slot"].map(slot_hour)
        m["n"] = pd.to_numeric(m["n"], errors="coerce").fillna(0)
        out.append(m.groupby(["date", "hour"], as_index=False)["n"].sum())
    c = pd.concat(out)
    c["date"] = pd.to_datetime(c["date"])
    return c.pivot_table(index="date", columns="hour", values="n", aggfunc="sum").sort_index(), kept, dropped
