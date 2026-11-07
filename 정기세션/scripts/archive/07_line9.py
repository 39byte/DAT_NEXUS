# -*- coding: utf-8 -*-
"""
9호선(2025년) 통합 — 올림픽공원역 9호선분과 한성백제역을 붙여 초과량 규모를 다시 잰다.

지금까지의 분석은 서울교통공사 1~8호선 자료만 썼으므로 올림픽공원역의 5호선분만 보였다.
9호선이 붙으면 "실제로 몇 명이 더 몰렸는가"의 규모가 얼마나 달라지는지 확인한다.
2025년만 확보되어 있으므로 이 절은 2025년 한정이다.
"""
import sys, io, os, re
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
import pandas as pd
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PROC = os.path.join(ROOT, "data", "processed")
EVENING = [19, 20, 21, 22, 23]
MIN_REF, W = 6, 140


def load9():
    df = pd.read_csv(os.path.join(ROOT, "data", "sub9_25.csv"), encoding="cp949")
    df = df.rename(columns={"날짜": "date", "역사명": "station", "구분": "kind"})
    df["date"] = pd.to_datetime(df["date"])
    df["kind"] = df["kind"].map({"순승차": "승차", "순하차": "하차"})
    slots = [c for c in df.columns if re.match(r"^\d{2}시-\d{2}시$", c.replace(" ", ""))]
    m = df.melt(id_vars=["date", "station", "kind"], value_vars=slots,
                var_name="slot", value_name="n")
    m["hour"] = m["slot"].str.replace(" ", "").str[:2].astype(int)
    m["n"] = pd.to_numeric(m["n"], errors="coerce").fillna(0)
    m["line"] = "9호선"
    return m.groupby(["date", "line", "station", "kind", "hour"], as_index=False)["n"].sum()


def baseline(p, cal, exclude, station, kind):
    g = p[(p.station == station) & (p["kind"] == kind)]
    wide = g.pivot_table(index="date", columns="hour", values="n", aggfunc="sum").sort_index()
    dates, vals = wide.index, wide.to_numpy(float)
    dt = cal.set_index("date").loc[dates, "daytype"].to_numpy()
    dn = (dates - dates[0]).days.to_numpy()
    ok = ~np.asarray(dates.isin(exclude))
    med = np.full_like(vals, np.nan); nref = np.zeros(len(dates), int)
    for i in range(len(dates)):
        s = ok & (dt == dt[i]) & (np.abs(dn - dn[i]) <= W); s[i] = False
        if s.sum() < MIN_REF:
            continue
        med[i] = np.nanmedian(vals[s], axis=0); nref[i] = s.sum()
    o = pd.DataFrame({"date": np.repeat(dates, vals.shape[1]),
                      "hour": np.tile(wide.columns, len(dates)),
                      "n": vals.ravel(), "median": med.ravel(),
                      "n_ref": np.repeat(nref, vals.shape[1])})
    o["excess"] = o["n"] - o["median"]
    return o


def evening_daily(b, cal, ed):
    d = (b[b.hour.isin(EVENING)].groupby("date", as_index=False)
         .agg(excess=("excess", "sum"), n=("n", "sum"),
              med=("median", "sum"), nref=("n_ref", "min")))
    d = d.merge(cal[["date", "daytype"]], on="date")
    d["is_event"] = d["date"].isin(ed)
    return d[d.nref >= MIN_REF]


def main():
    cal = pd.read_csv(os.path.join(PROC, "calendar.csv"), parse_dates=["date"])
    ev = pd.read_csv(os.path.join(PROC, "events_all.csv"), parse_dates=["date"])
    ed = pd.DatetimeIndex(ev["date"].unique())
    p9 = load9()
    p9.to_parquet(os.path.join(PROC, "panel_line9_2025.parquet"), index=False)

    p58 = pd.read_parquet(os.path.join(PROC, "panel_stations.parquet"))
    p58 = p58[p58.date.dt.year == 2025]
    cal25 = cal[cal.date.dt.year == 2025]

    print("=" * 74)
    print("9호선 2025 — 대상역 일평균 승차 (전 시간대)")
    for st in ["올림픽공원", "한성백제"]:
        v = p9[(p9.station == st) & (p9["kind"] == "승차")].groupby("date")["n"].sum().mean()
        print(f"  {st:10s} {v:8,.0f}명/일")
    v5 = (p58[(p58.station == "올림픽공원(한국체대)") & (p58["kind"] == "승차")]
          .groupby("date")["n"].sum().mean())
    print(f"  {'올림픽공원 5호선':10s} {v5:8,.0f}명/일")
    v9 = p9[(p9.station == "올림픽공원") & (p9["kind"] == "승차")].groupby("date")["n"].sum().mean()
    print(f"\n  → 올림픽공원역 전체 중 5호선 비중 {v5/(v5+v9)*100:.1f}%, "
          f"9호선 {v9/(v5+v9)*100:.1f}%")

    print("\n" + "=" * 74)
    print("행사일 저녁(19~23시) 초과 승차 — 노선·역별 (2025년)")
    rows = []
    for label, panel, st in [
        ("올림픽공원 5호선", p58, "올림픽공원(한국체대)"),
        ("올림픽공원 9호선", p9, "올림픽공원"),
        ("한성백제 9호선", p9, "한성백제"),
        ("몽촌토성 8호선", p58, "몽촌토성(평화의문)"),
    ]:
        d = evening_daily(baseline(panel, cal25, ed, st, "승차"), cal25, ed)
        E, N = d[d.is_event], d[~d.is_event]
        rows.append((label, len(E), E.excess.median(), (E.n / E.med).median(),
                     N.excess.median(), d))
        print(f"  {label:16s} 행사일 {len(E):3d}일  초과 중앙값 {E.excess.median():+7,.0f}명  "
              f"배수 {(E.n/E.med).median():5.2f}   비행사일 {N.excess.median():+5,.0f}명")

    tot_ev = sum(r[2] for r in rows[:3])
    print(f"\n  올림픽공원역 5+9호선 합산 행사일 초과 중앙값 ≈ {rows[0][2]+rows[1][2]:+,.0f}명")
    print(f"  한성백제 포함 3개역 합산                    ≈ {tot_ev:+,.0f}명")
    print(f"  → 5호선만 보던 기존 수치({rows[0][2]:+,.0f}명)의 "
          f"약 {tot_ev/rows[0][2]:.1f}배")

    print("\n" + "=" * 74)
    print("2025년 저녁 초과 승차 상위 15일 — 5호선 vs 9호선 (올림픽공원역)")
    d5 = rows[0][5].set_index("date"); d9 = rows[1][5].set_index("date")
    dh = rows[2][5].set_index("date")
    j = d5[["excess", "is_event"]].join(d9[["excess"]], rsuffix="_9").join(
        dh[["excess"]], rsuffix="_hsbj")
    j.columns = ["ex5", "is_event", "ex9", "exH"]
    j["합계"] = j[["ex5", "ex9", "exH"]].sum(axis=1)
    names = ev.groupby("date")["event_name"].apply(lambda s: " / ".join(s.unique())[:38])
    j = j.join(names)
    print(f"  {'날짜':11s} {'5호선':>7s} {'9호선':>7s} {'한성백제':>7s} {'합계':>8s}  행사")
    for dt, r in j.sort_values("합계", ascending=False).head(15).iterrows():
        print(f"  {dt.date()} {r.ex5:7,.0f} {r.ex9:7,.0f} {r.exH:7,.0f} {r['합계']:8,.0f}  "
              f"{r.get('event_name') if isinstance(r.get('event_name'), str) else '(행사 미확인)'}")


if __name__ == "__main__":
    main()
