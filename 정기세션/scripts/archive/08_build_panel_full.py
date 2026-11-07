# -*- coding: utf-8 -*-
"""
5·8·9호선 통합 패널 생성 (2023~2025).

9호선 2·3단계 구간은 서울교통공사가 직접 운영하며 1~8호선 자료와 별도 파일로 제공된다.
올림픽공원역은 5호선과 9호선이 각각 별도 집계되므로, 합산 역을 따로 만든다.

산출물
  data/processed/panel_all.parquet
    역명 규칙 — 올림픽공원(5), 올림픽공원(9), 올림픽공원(5+9), 한성백제(9), 몽촌토성(8), 대조군…
"""
import sys, io, os, re, glob
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
import pandas as pd
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RAW = os.path.join(ROOT, "data")
PROC = os.path.join(RAW, "processed")

# 9호선 파일에서 가져올 역 → 표준 역명
NINE = {"올림픽공원": "올림픽공원(9)", "한성백제": "한성백제(9)",
        "둔촌오륜": "둔촌오륜(9)", "중앙보훈병원": "중앙보훈병원(9)",
        "송파나루": "송파나루(9)", "석촌": "석촌(9)"}
# 1~8호선 파일에서 가져올 역 → 표준 역명
EIGHT = {"올림픽공원(한국체대)": "올림픽공원(5)", "몽촌토성(평화의문)": "몽촌토성(8)",
         "둔촌동": "둔촌동(5)", "방이": "방이(5)", "오금": "오금(5)",
         "강동구청": "강동구청(8)", "거여": "거여(5)", "개롱": "개롱(5)",
         "마천": "마천(5)", "강동": "강동(5)"}

ROLE = {"올림픽공원(5+9)": "주접근", "올림픽공원(5)": "주접근-5호선", "올림픽공원(9)": "주접근-9호선",
        "한성백제(9)": "도보권", "몽촌토성(8)": "도보권",
        "둔촌동(5)": "인접대조", "방이(5)": "인접대조", "오금(5)": "인접대조",
        "강동구청(8)": "인접대조", "둔촌오륜(9)": "인접대조", "송파나루(9)": "인접대조",
        "석촌(9)": "원거리대조", "중앙보훈병원(9)": "원거리대조",
        "거여(5)": "원거리대조", "개롱(5)": "원거리대조",
        "마천(5)": "원거리대조", "강동(5)": "원거리대조"}


def slot_hour(col):
    c = col.replace(" ", "")
    if c.startswith("06시이전"):
        return 5
    if c.startswith("24시이후"):
        return 24
    m = re.match(r"^(\d{2})", c)
    return int(m.group(1)) if m else None


def load_line9():
    out = []
    for p in sorted(glob.glob(os.path.join(RAW, "sub9_*.csv"))):
        df = pd.read_csv(p, encoding="cp949")
        df = df.rename(columns={"날짜": "date", "역사명": "station", "구분": "kind"})
        df = df[df["date"].notna()]
        df["date"] = pd.to_datetime(df["date"])
        df["kind"] = df["kind"].map({"순승차": "승차", "순하차": "하차"})
        slots = [c for c in df.columns if re.match(r"^\d{2}시-\d{2}시$", c.replace(" ", ""))]
        df = df[df["station"].isin(NINE)]
        m = df.melt(id_vars=["date", "station", "kind"], value_vars=slots,
                    var_name="slot", value_name="n")
        m["hour"] = m["slot"].str.replace(" ", "").str[:2].astype(int)
        m["n"] = pd.to_numeric(m["n"], errors="coerce").fillna(0)
        m["station"] = m["station"].map(NINE)
        out.append(m.groupby(["date", "station", "kind", "hour"], as_index=False)["n"].sum())
        print(f"  {os.path.basename(p)}: {m['date'].nunique()}일")
    return pd.concat(out, ignore_index=True)


def load_line18():
    out = []
    for p in sorted(glob.glob(os.path.join(RAW, "sub_*.csv"))):
        df = pd.read_csv(p, encoding="cp949")
        df = df.rename(columns={"수송일자": "date", "날짜": "date",
                                "승하차구분": "kind", "구분": "kind", "역명": "station"})
        df = df[df["date"].notna()]
        df = df[df["date"].astype(str).str.match(r"^\d{4}-\d{2}-\d{2}$")]
        df["date"] = pd.to_datetime(df["date"])
        slots = [c for c in df.columns if slot_hour(c) is not None
                 and c not in ("연번", "date", "호선", "station", "역번호", "kind")]
        df = df[df["station"].isin(EIGHT)]
        m = df.melt(id_vars=["date", "station", "kind"], value_vars=slots,
                    var_name="slot", value_name="n")
        m["hour"] = m["slot"].map(slot_hour)
        m["n"] = pd.to_numeric(m["n"], errors="coerce").fillna(0)
        m["station"] = m["station"].map(EIGHT)
        out.append(m.groupby(["date", "station", "kind", "hour"], as_index=False)["n"].sum())
        print(f"  {os.path.basename(p)}: {m['date'].nunique()}일")
    return pd.concat(out, ignore_index=True)


def main():
    print("9호선 로드");  n9 = load_line9()
    print("1~8호선 로드"); n8 = load_line18()
    panel = pd.concat([n8, n9], ignore_index=True)

    # 올림픽공원 5+9 합산 역 생성
    comb = (panel[panel.station.isin(["올림픽공원(5)", "올림픽공원(9)"])]
            .groupby(["date", "kind", "hour"], as_index=False)["n"].sum())
    comb["station"] = "올림픽공원(5+9)"
    panel = pd.concat([panel, comb], ignore_index=True)
    panel["role"] = panel["station"].map(ROLE)
    panel["n"] = panel["n"].astype("int64")
    panel = panel.sort_values(["station", "date", "kind", "hour"])
    panel.to_parquet(os.path.join(PROC, "panel_all.parquet"), index=False)

    print(f"\npanel_all.parquet — {len(panel):,}행")
    print(f"기간 {panel.date.min().date()} ~ {panel.date.max().date()}")
    print("\n역별 일수 / 일평균 승차")
    g = panel[panel["kind"] == "승차"]
    for st, r in sorted(ROLE.items(), key=lambda x: x[1]):
        s = g[g.station == st]
        if len(s) == 0:
            print(f"  {st:18s} 없음")
            continue
        print(f"  {st:18s} {s['date'].nunique():5d}일  "
              f"{s.groupby('date')['n'].sum().mean():8,.0f}명/일   [{r}]")


if __name__ == "__main__":
    main()
