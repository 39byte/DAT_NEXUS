# -*- coding: utf-8 -*-
"""
원자료(sub_*.csv, sub9_*.csv) → 역·날짜·시간·승하차 패널. 19번 스크립트의 로더를 노선 인자를 받도록 일반화한 것.

08번(panel_all.parquet 생성)은 1~8호선 파일을 역명으로만 걸러 오금(3·5호선)이 합산됐다.
여기서는 (호선, 역명) 쌍으로 걸러 해당 노선 값만 담는다.
시간 버킷 규칙은 08번과 같다: '06시이전'→5, '24시이후'→24, 9호선 '00시-01시'→0.
sub9 2024(6~12월)·2025(2~4월) 파일은 1,000 이상 값에 천 단위 쉼표('2,734')가 있어 thousands=','로 읽는다
(37번: 예전에는 숫자 변환 실패 → 0으로 채워져 8,030칸이 0이 됐다).
또 2024-03-21·06-21 순하차 행이 다음 날짜로 적혀 있어 fix_sub9_dates로 전날로 돌린다.
"""
import glob
import os
import re

import pandas as pd

# 08번 표준 역명 → (원자료 호선, 원자료 역명)
STATIONS_18 = {
    "올림픽공원(5)": ("5호선", "올림픽공원(한국체대)"), "몽촌토성(8)": ("8호선", "몽촌토성(평화의문)"),
    "둔촌동(5)": ("5호선", "둔촌동"), "방이(5)": ("5호선", "방이"), "오금(5)": ("5호선", "오금"),
    "강동구청(8)": ("8호선", "강동구청"), "거여(5)": ("5호선", "거여"), "개롱(5)": ("5호선", "개롱"),
    "마천(5)": ("5호선", "마천"), "강동(5)": ("5호선", "강동"),
}
STATIONS_9 = {"올림픽공원(9)": "올림픽공원", "한성백제(9)": "한성백제", "둔촌오륜(9)": "둔촌오륜",
              "중앙보훈병원(9)": "중앙보훈병원", "송파나루(9)": "송파나루", "석촌(9)": "석촌"}
# 08번 ROLE 그대로
ROLE = {"올림픽공원(5+9)": "주접근", "올림픽공원(5)": "주접근-5호선", "올림픽공원(9)": "주접근-9호선",
        "한성백제(9)": "도보권", "몽촌토성(8)": "도보권",
        "둔촌동(5)": "인접대조", "방이(5)": "인접대조", "오금(5)": "인접대조",
        "강동구청(8)": "인접대조", "둔촌오륜(9)": "인접대조", "송파나루(9)": "인접대조",
        "석촌(9)": "원거리대조", "중앙보훈병원(9)": "원거리대조",
        "거여(5)": "원거리대조", "개롱(5)": "원거리대조",
        "마천(5)": "원거리대조", "강동(5)": "원거리대조"}


def slot_hour(col):  # 08·19번과 동일
    c = col.replace(" ", "")
    if c.startswith("06시이전"):
        return 5
    if c.startswith("24시이후"):
        return 24
    m = re.match(r"^(\d{2})", c)
    return int(m.group(1)) if m else None


def load_line18(raw_dir, wanted):
    """wanted: {표준역명: (호선, 원자료역명)}. 2024년 헤더 차이는 08번과 같은 rename으로 처리."""
    pairs = {v: k for k, v in wanted.items()}
    out = []
    for p in sorted(glob.glob(os.path.join(raw_dir, "sub_*.csv"))):
        df = pd.read_csv(p, encoding="cp949", thousands=",")
        df = df.rename(columns={"수송일자": "date", "날짜": "date", "승하차구분": "kind", "구분": "kind", "역명": "station_raw"})
        df = df[df["date"].notna() & df["date"].astype(str).str.match(r"^\d{4}-\d{2}-\d{2}$")]
        key = list(zip(df["호선"], df["station_raw"]))
        df = df[[k in pairs for k in key]].copy()
        df["station"] = [pairs[k] for k in zip(df["호선"], df["station_raw"])]
        df["date"] = pd.to_datetime(df["date"])
        slots = [c for c in df.columns if slot_hour(c) is not None
                 and c not in ("연번", "date", "호선", "station_raw", "역번호", "kind", "station")]
        m = df.melt(id_vars=["date", "station", "kind"], value_vars=slots, var_name="slot", value_name="n")
        m["hour"] = m["slot"].map(slot_hour)
        m["n"] = pd.to_numeric(m["n"], errors="coerce").fillna(0)
        out.append(m.groupby(["date", "station", "kind", "hour"], as_index=False)["n"].sum())
    return pd.concat(out, ignore_index=True)


def fix_sub9_dates(df):
    """sub9 원자료의 날짜 오기 보정(37번): 어떤 날의 순승차/순하차 행이 없고 다음 날에 같은 구분 행이 역마다 두 번 있으면,
    연번이 앞선 행을 전날 값으로 돌린다 (2024-03-21·06-21 순하차가 22일로 적혀 있음). 반환: (보정된 df, 옮긴 행 수)."""
    df = df.copy()
    d = pd.to_datetime(df["날짜"], errors="coerce")
    moved = 0
    for kind in df["구분"].dropna().unique():
        cnt = df[df["구분"] == kind].groupby(d[df["구분"] == kind]).size()
        n_st = int(cnt.median())
        for day, n in cnt.items():
            prev = day - pd.Timedelta(days=1)
            if n == 2 * n_st and cnt.get(prev, 0) == 0:
                rows = df[(d == day) & (df["구분"] == kind)].copy()
                rows["_o"] = pd.to_numeric(rows["연번"].astype(str).str.replace(",", ""), errors="coerce")
                first = rows.sort_values("_o").groupby("역사명").head(1).index
                df.loc[first, "날짜"] = prev.strftime("%Y-%m-%d")
                moved += len(first)
    return df, moved


def load_line9(raw_dir, wanted):
    inv = {v: k for k, v in wanted.items()}
    out = []
    for p in sorted(glob.glob(os.path.join(raw_dir, "sub9_*.csv"))):
        df, _ = fix_sub9_dates(pd.read_csv(p, encoding="cp949", thousands=","))
        df = df.rename(columns={"날짜": "date", "역사명": "station_raw", "구분": "kind"})
        df = df[df["date"].notna() & df["station_raw"].isin(inv)].copy()
        df["date"] = pd.to_datetime(df["date"])
        df["kind"] = df["kind"].map({"순승차": "승차", "순하차": "하차"})
        df["station"] = df["station_raw"].map(inv)
        slots = [c for c in df.columns if re.match(r"^\d{2}시-\d{2}시$", c.replace(" ", ""))]
        m = df.melt(id_vars=["date", "station", "kind"], value_vars=slots, var_name="slot", value_name="n")
        m["hour"] = m["slot"].str.replace(" ", "").str[:2].astype(int)
        m["n"] = pd.to_numeric(m["n"], errors="coerce").fillna(0)
        out.append(m.groupby(["date", "station", "kind", "hour"], as_index=False)["n"].sum())
    return pd.concat(out, ignore_index=True)


def build_panel_v2(raw_dir):
    """panel_all.parquet과 같은 17개 역·같은 스키마. 오금(5)만 5호선 값."""
    panel = pd.concat([load_line18(raw_dir, STATIONS_18), load_line9(raw_dir, STATIONS_9)], ignore_index=True)
    comb = (panel[panel.station.isin(["올림픽공원(5)", "올림픽공원(9)"])]
            .groupby(["date", "kind", "hour"], as_index=False)["n"].sum())
    comb["station"] = "올림픽공원(5+9)"
    panel = pd.concat([panel, comb], ignore_index=True)
    panel["role"] = panel["station"].map(ROLE)
    panel["n"] = panel["n"].astype("int64")
    return panel.sort_values(["station", "date", "kind", "hour"]).reset_index(drop=True)
