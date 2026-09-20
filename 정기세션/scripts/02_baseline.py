# -*- coding: utf-8 -*-
"""
평상시 기준선 산출 + 이상치 날짜 탐색 (일정 데이터 없이 수행하는 역순 확인).

기준선 정의
  같은 역·같은 승하차구분·같은 시각·같은 요일유형의 날들 중,
  대상일 기준 ±56일 창(窓) 안의 날들로 중앙값과 로버스트 표준편차를 계산한다.
  - 창을 쓰는 이유: 3년 전체 평균은 코로나 이후 이용객 증가 추세와 계절 변동을 뭉갠다.
  - 중앙값·MAD를 쓰는 이유: 창 안에 행사일이 섞여 있어도 기준선이 끌려가지 않는다.
    (아직 행사 일정이 없으므로 이 내성이 필수다. 일정 확보 후 비행사일만으로 재산출한다.)

산출물
  data/processed/baseline.parquet      : 일자×역×구분×시각별 기준선(중앙값·시그마)과 초과값
  outputs/top_days_<역>.csv            : 저녁 초과 승차 상위 날짜
"""
import sys, io, os
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
import pandas as pd
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PROC = os.path.join(ROOT, "data", "processed")
OUT = os.path.join(ROOT, "outputs")
os.makedirs(OUT, exist_ok=True)

WINDOW_DAYS = 56          # ±8주
MIN_SAMPLES = 12          # 이보다 표본이 적으면 기준선을 신뢰하지 않는다
EVENING = [20, 21, 22, 23]   # 공연 종료 직후 시간대


def robust_sigma(a: np.ndarray, axis=0):
    """MAD 기반 표준편차 추정. 정규분포 가정 하에 1.4826*MAD ≈ σ"""
    med = np.nanmedian(a, axis=axis, keepdims=True)
    mad = np.nanmedian(np.abs(a - med), axis=axis)
    return 1.4826 * mad


def build_baseline(panel: pd.DataFrame, cal: pd.DataFrame) -> pd.DataFrame:
    panel = panel.merge(cal[["date", "daytype", "dow", "is_holiday"]], on="date", how="left")
    rows = []

    for (station, kind), g in panel.groupby(["station", "kind"], sort=False):
        wide = g.pivot_table(index="date", columns="hour", values="n", aggfunc="sum")
        wide = wide.sort_index()
        dates = wide.index.to_numpy()
        vals = wide.to_numpy(dtype=float)                 # [n_date, n_hour]
        hours = wide.columns.to_numpy()
        daytype = cal.set_index("date").loc[wide.index, "daytype"].to_numpy()
        day_num = (wide.index - wide.index[0]).days.to_numpy()

        med = np.full_like(vals, np.nan)
        sig = np.full_like(vals, np.nan)
        cnt = np.zeros(len(dates), dtype=int)

        for i in range(len(dates)):
            same = (daytype == daytype[i]) & (np.abs(day_num - day_num[i]) <= WINDOW_DAYS)
            same[i] = False                               # 자기 자신 제외
            if same.sum() < MIN_SAMPLES:
                continue
            block = vals[same]
            med[i] = np.nanmedian(block, axis=0)
            sig[i] = robust_sigma(block, axis=0)
            cnt[i] = same.sum()

        df = pd.DataFrame({
            "date": np.repeat(dates, len(hours)),
            "hour": np.tile(hours, len(dates)),
            "n": vals.ravel(),
            "median": med.ravel(),
            "sigma": sig.ravel(),
            "n_ref": np.repeat(cnt, len(hours)),
        })
        df["station"] = station
        df["kind"] = kind
        rows.append(df)

    out = pd.concat(rows, ignore_index=True)
    out["excess"] = out["n"] - out["median"]
    # 시그마가 0이면(변동이 거의 없는 심야 등) z를 정의하지 않는다
    out["z"] = np.where(out["sigma"] > 0, out["excess"] / out["sigma"], np.nan)
    out["ratio"] = np.where(out["median"] > 0, out["n"] / out["median"], np.nan)
    return out


def main():
    panel = pd.read_parquet(os.path.join(PROC, "panel_stations.parquet"))
    cal = pd.read_csv(os.path.join(PROC, "calendar.csv"), parse_dates=["date"])

    print("기준선 산출 중 (±%d일 창, 최소표본 %d)..." % (WINDOW_DAYS, MIN_SAMPLES))
    base = build_baseline(panel, cal)
    base = base.merge(cal[["date", "daytype", "dow"]], on="date", how="left")
    base.to_parquet(os.path.join(PROC, "baseline.parquet"), index=False)
    print("  → baseline.parquet  %d행" % len(base))

    print("\n== 기준선 표본 수 점검 (시각당 참조일 수) ==")
    print(base.groupby("daytype")["n_ref"].describe()[["min", "25%", "50%", "max"]].to_string())

    # ── 저녁 초과 승차 상위 날짜 ──────────────────────────────────────────
    ev = base[(base["kind"] == "승차") & (base["hour"].isin(EVENING))]
    daily = (ev.groupby(["station", "date", "daytype"], as_index=False)
               .agg(excess=("excess", "sum"),
                    actual=("n", "sum"),
                    med=("median", "sum"),
                    zmax=("z", "max")))
    daily["ratio"] = daily["actual"] / daily["med"]

    for st in ["올림픽공원(한국체대)", "몽촌토성(평화의문)"]:
        d = daily[daily["station"] == st].sort_values("excess", ascending=False)
        fn = os.path.join(OUT, f"top_days_{st.split('(')[0]}.csv")
        d.to_csv(fn, index=False, encoding="utf-8-sig")
        print(f"\n{'='*72}\n{st} — 저녁({EVENING[0]}~{EVENING[-1]}시) 초과 승차 상위 25일")
        print(f"{'날짜':12s} {'요일':4s} {'유형':8s} {'실제':>7s} {'평상시':>7s} {'초과':>7s} {'배수':>5s} {'최대z':>6s}")
        for _, r in d.head(25).iterrows():
            dow = "월화수목금토일"[r["date"].dayofweek]
            print(f"{r['date'].date()}  {dow}   {r['daytype']:8s} "
                  f"{r['actual']:7,.0f} {r['med']:7,.0f} {r['excess']:7,.0f} "
                  f"{r['ratio']:5.2f} {r['zmax']:6.1f}")

    print("\n분포 참고 — 올림픽공원 저녁 초과 승차")
    d = daily[daily["station"] == "올림픽공원(한국체대)"]["excess"]
    for q in [0.5, 0.9, 0.95, 0.99, 0.999, 1.0]:
        print(f"  상위 {(1-q)*100:5.1f}% 지점: {d.quantile(q):8,.0f}명")


if __name__ == "__main__":
    main()
