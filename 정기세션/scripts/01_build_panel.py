# -*- coding: utf-8 -*-
"""
원자료(sub_23/24/25.csv) → 분석용 롱 포맷 패널 생성.

산출물
  data/processed/panel_stations.parquet : 대상역 × 일자 × 시간대 × 승하차 롱 포맷
  data/processed/citywide_daily.parquet : 서울 1~8호선 전체 일자 × 시간대 총승하차 (광역 요인 통제용)
  data/processed/calendar.csv           : 일자별 요일·공휴일·요일유형

주의
  - 원자료는 서울교통공사 1~8호선. **9호선은 포함되지 않는다.**
    → 올림픽공원역은 5호선분만, 한성백제역(9호선 전용)은 아예 없음.
  - 연도별로 컬럼명이 다르다(수송일자/날짜, 승하차구분/구분, '06-07시간대'/'06시-07시').
"""
import sys, io, os, glob, re
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
import pandas as pd
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RAW = os.path.join(ROOT, "data")
OUT = os.path.join(ROOT, "data", "processed")
os.makedirs(OUT, exist_ok=True)

# ── 대상 역 ────────────────────────────────────────────────────────────────
# role: main=주 접근역, alt=도보권 대체역, near=인접 대조군, far=원거리 대조군
STATIONS = {
    "올림픽공원(한국체대)": ("5호선", "main"),
    "몽촌토성(평화의문)":   ("8호선", "alt"),
    "둔촌동":              ("5호선", "near"),
    "방이":                ("5호선", "near"),
    "강동구청":            ("8호선", "near"),
    "오금":                ("5호선", "near"),
    "개롱":                ("5호선", "far"),
    "거여":                ("5호선", "far"),
    "마천":                ("5호선", "far"),
    "강동":                ("5호선", "far"),
}

# ── 시간대 컬럼 → 시각(hour) 매핑 ──────────────────────────────────────────
def slot_to_hour(col: str):
    """'06-07시간대' / '06시-07시' → 6,  '06시이전'/'06시 이전' → 5,  '24시이후' → 24"""
    c = col.replace(" ", "")
    if c.startswith("06시이전"):
        return 5          # 05시대 이전 전체를 5로 대표
    if c.startswith("24시이후"):
        return 24
    m = re.match(r"^(\d{2})", c)
    return int(m.group(1)) if m else None


def load_year(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, encoding="cp949")
    df = df.rename(columns={"수송일자": "date", "날짜": "date",
                            "승하차구분": "kind", "구분": "kind",
                            "호선": "line", "역명": "station", "역번호": "station_id"})
    # 연도 파일 끝의 빈 행 제거
    df = df[df["date"].notna()].copy()
    df = df[df["date"].astype(str).str.match(r"^\d{4}-\d{2}-\d{2}$")]
    df["date"] = pd.to_datetime(df["date"])

    slot_cols = [c for c in df.columns if slot_to_hour(c) is not None
                 and c not in ("연번", "date", "line", "station", "station_id", "kind")]
    for c in slot_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0)
    return df, slot_cols


def main():
    panels, city = [], []
    for path in sorted(glob.glob(os.path.join(RAW, "sub_*.csv"))):
        df, slot_cols = load_year(path)
        print(f"{os.path.basename(path)}: {len(df):,}행, 슬롯 {len(slot_cols)}개")

        # (1) 광역 통제용 — 전 노선 합계
        c = (df.groupby(["date", "kind"])[slot_cols].sum()
               .reset_index()
               .melt(id_vars=["date", "kind"], var_name="slot", value_name="citywide"))
        c["hour"] = c["slot"].map(slot_to_hour)
        city.append(c.groupby(["date", "kind", "hour"], as_index=False)["citywide"].sum())

        # (2) 대상역
        sub = df[df["station"].isin(STATIONS.keys())].copy()
        m = (sub.melt(id_vars=["date", "line", "station", "kind"],
                      value_vars=slot_cols, var_name="slot", value_name="n"))
        m["hour"] = m["slot"].map(slot_to_hour)
        m = m.groupby(["date", "line", "station", "kind", "hour"], as_index=False)["n"].sum()
        panels.append(m)

    panel = pd.concat(panels, ignore_index=True).sort_values(["station", "date", "kind", "hour"])
    panel["role"] = panel["station"].map(lambda s: STATIONS[s][1])
    panel["n"] = panel["n"].astype("int64")

    cw = pd.concat(city, ignore_index=True).sort_values(["date", "kind", "hour"])

    # ── 달력 ──────────────────────────────────────────────────────────────
    dates = pd.DataFrame({"date": pd.date_range("2023-01-01", "2025-12-31", freq="D")})
    dates["dow"] = dates["date"].dt.dayofweek            # 0=월
    dates["is_holiday"] = dates["date"].dt.strftime("%Y-%m-%d").isin(HOLIDAYS)
    dates["daytype"] = np.where(dates["is_holiday"] | (dates["dow"] == 6), "일·공휴일",
                        np.where(dates["dow"] == 5, "토", "평일"))

    panel.to_parquet(os.path.join(OUT, "panel_stations.parquet"), index=False)
    cw.to_parquet(os.path.join(OUT, "citywide_daily.parquet"), index=False)
    dates.to_csv(os.path.join(OUT, "calendar.csv"), index=False, encoding="utf-8-sig")

    print("\n== panel_stations ==")
    print(f"  행 수     : {len(panel):,}")
    print(f"  기간      : {panel['date'].min().date()} ~ {panel['date'].max().date()}")
    print(f"  역        : {sorted(panel['station'].unique())}")
    print(f"  시각 슬롯 : {sorted(panel['hour'].unique())}")
    print("\n  역별 일평균 승차(전 시간대 합):")
    tot = (panel[panel["kind"] == "승차"].groupby(["station", "date"])["n"].sum()
           .groupby("station").mean().sort_values(ascending=False))
    for s, v in tot.items():
        print(f"    {s:22s} {v:9,.0f}  [{STATIONS[s][1]}]")

    print("\n== 결측 점검 ==")
    for st in STATIONS:
        d = panel[panel["station"] == st]["date"].nunique()
        print(f"    {st:22s} {d}일 (기대 1096일)")


# 2023~2025 대한민국 공휴일 (하드코딩 — 사용 전 검증 권장)
HOLIDAYS = {
    # 2023
    "2023-01-01", "2023-01-21", "2023-01-22", "2023-01-23", "2023-01-24",
    "2023-03-01", "2023-05-05", "2023-05-27", "2023-05-29", "2023-06-06",
    "2023-08-15", "2023-09-28", "2023-09-29", "2023-09-30", "2023-10-02",
    "2023-10-03", "2023-10-09", "2023-12-25",
    # 2024
    "2024-01-01", "2024-02-09", "2024-02-10", "2024-02-11", "2024-02-12",
    "2024-03-01", "2024-04-10", "2024-05-05", "2024-05-06", "2024-05-15",
    "2024-06-06", "2024-08-15", "2024-09-16", "2024-09-17", "2024-09-18",
    "2024-10-01", "2024-10-03", "2024-10-09", "2024-12-25",
    # 2025
    "2025-01-01", "2025-01-27", "2025-01-28", "2025-01-29", "2025-01-30",
    "2025-03-01", "2025-03-03", "2025-05-05", "2025-05-06", "2025-06-03",
    "2025-06-06", "2025-08-15", "2025-10-03", "2025-10-05", "2025-10-06",
    "2025-10-07", "2025-10-08", "2025-10-09", "2025-12-25",
}

if __name__ == "__main__":
    main()
