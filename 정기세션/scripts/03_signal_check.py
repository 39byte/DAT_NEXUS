# -*- coding: utf-8 -*-
"""
이상치 날짜에 대한 신호 성격 검증.

세 가지를 본다.
  (1) 승하차 비대칭  — 관객은 행사 전에 '내리고' 행사 후에 '탄다'.
                       이 시간 순서가 보이면 단순 상관을 넘어선 근거가 된다.
  (2) 광역 요인 배제 — 같은 날 서울 1~8호선 전체가 붐볐다면 행사 때문이 아니다.
  (3) 거리 감쇠      — 주 접근역에서 멀어질수록 초과가 줄어야 행사 귀속이 성립한다.
"""
import sys, io, os
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
import pandas as pd
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PROC = os.path.join(ROOT, "data", "processed")

MAIN = "올림픽공원(한국체대)"
DATES = ["2023-10-20", "2024-07-12", "2024-05-12", "2024-05-31", "2023-03-20",
         "2023-09-24", "2024-09-27"]


def hourly_profile(base, date, station):
    d = base[(base["date"] == pd.Timestamp(date)) & (base["station"] == station)]
    piv = d.pivot_table(index="hour", columns="kind", values=["n", "median"])
    rows = []
    for h in range(12, 25):
        if h not in piv.index:
            continue
        r = {"hour": h}
        for k in ("승차", "하차"):
            try:
                a, m = piv.loc[h, ("n", k)], piv.loc[h, ("median", k)]
            except KeyError:
                a = m = np.nan
            r[f"{k}_실제"] = a
            r[f"{k}_평상"] = m
            r[f"{k}_초과"] = a - m
        rows.append(r)
    return pd.DataFrame(rows)


def main():
    base = pd.read_parquet(os.path.join(PROC, "baseline.parquet"))
    cw = pd.read_parquet(os.path.join(PROC, "citywide_daily.parquet"))
    cal = pd.read_csv(os.path.join(PROC, "calendar.csv"), parse_dates=["date"])

    # ── 광역 기준선 (요일유형별 ±56일 중앙값) ───────────────────────────
    cwd = (cw[cw["kind"] == "승차"].groupby("date", as_index=False)["citywide"].sum()
           .merge(cal[["date", "daytype"]], on="date"))
    med, sig = [], []
    dn = (cwd["date"] - cwd["date"].min()).dt.days.to_numpy()
    v = cwd["citywide"].to_numpy(float)
    dt = cwd["daytype"].to_numpy()
    for i in range(len(cwd)):
        s = (dt == dt[i]) & (np.abs(dn - dn[i]) <= 56)
        s[i] = False
        b = v[s]
        m = np.median(b)
        med.append(m)
        sig.append(1.4826 * np.median(np.abs(b - m)))
    cwd["cw_med"], cwd["cw_sig"] = med, sig
    cwd["cw_z"] = (cwd["citywide"] - cwd["cw_med"]) / cwd["cw_sig"]

    for date in DATES:
        ts = pd.Timestamp(date)
        dow = "월화수목금토일"[ts.dayofweek]
        cwr = cwd[cwd["date"] == ts].iloc[0]
        print("=" * 74)
        print(f"■ {date} ({dow})   서울 1~8호선 전체 승차 z = {cwr['cw_z']:+.2f}"
              f"  ({cwr['citywide']:,.0f} vs 평상 {cwr['cw_med']:,.0f})")

        prof = hourly_profile(base, date, MAIN)
        print(f"\n  {MAIN} 시간대별")
        print(f"  {'시각':>4s} | {'하차실제':>7s} {'하차평상':>7s} {'하차초과':>7s} | "
              f"{'승차실제':>7s} {'승차평상':>7s} {'승차초과':>7s}")
        for _, r in prof.iterrows():
            mark = ""
            if r["하차_초과"] > 300: mark += " ←하차"
            if r["승차_초과"] > 300: mark += " ←승차"
            print(f"  {int(r['hour']):3d}시 | {r['하차_실제']:7,.0f} {r['하차_평상']:7,.0f} "
                  f"{r['하차_초과']:+7,.0f} | {r['승차_실제']:7,.0f} {r['승차_평상']:7,.0f} "
                  f"{r['승차_초과']:+7,.0f}{mark}")

        # 거리 감쇠
        day = base[(base["date"] == ts) & (base["kind"] == "승차")]
        agg = (day[day["hour"].between(19, 24)]
               .groupby("station", as_index=False)
               .agg(초과=("excess", "sum"), 실제=("n", "sum"), 평상=("median", "sum")))
        agg["배수"] = agg["실제"] / agg["평상"]
        m = agg.loc[agg["station"] == MAIN, "초과"].iloc[0]
        agg["감쇠"] = agg["초과"] / m if m else np.nan
        agg = agg.sort_values("초과", ascending=False)
        print(f"\n  역별 19~24시 초과 승차 (주 접근역 대비 감쇠)")
        for _, r in agg.iterrows():
            print(f"    {r['station']:22s} {r['초과']:+7,.0f}  배수 {r['배수']:5.2f}  "
                  f"감쇠 {r['감쇠']:5.2f}")
        print()


if __name__ == "__main__":
    main()
