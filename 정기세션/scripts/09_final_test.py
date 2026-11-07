# -*- coding: utf-8 -*-
"""
최종 검정 — 올림픽공원역 5+9호선 합산, 2023~2025 전 기간.

앞선 검정(06)은 5호선분만 보았다. 9호선 3개년이 확보되어 주 접근역의 전체 이용객을
처음으로 온전히 본다. 9호선 인접역(한성백제·둔촌오륜)이 대조군에 들어오면서
"9호선 노선 전체가 붐빈 것인가, 올림픽공원역만인가"도 구분할 수 있게 되었다.
"""
import sys, io, os
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
import pandas as pd
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PROC = os.path.join(ROOT, "data", "processed")
OUT = os.path.join(ROOT, "outputs")

MAIN = "올림픽공원(5+9)"
EVENING = [19, 20, 21, 22, 23]
W, MIN_REF = 140, 6
rng = np.random.default_rng(42)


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


def evening(b, cal, ed):
    d = (b[b.hour.isin(EVENING)].groupby("date", as_index=False)
         .agg(excess=("excess", "sum"), n=("n", "sum"),
              med=("median", "sum"), nref=("n_ref", "min")))
    d = d.merge(cal[["date", "daytype"]], on="date")
    d["is_event"] = d["date"].isin(ed)
    d["ratio"] = d["n"] / d["med"]
    return d[d.nref >= MIN_REF]


def auc(pos, neg):
    r = pd.Series(np.concatenate([pos, neg])).rank().to_numpy()
    return (r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def perm_p(x, y, n=5000):
    obs = np.median(x) - np.median(y)
    a = np.concatenate([x, y]); k = len(x); c = 0
    for _ in range(n):
        p = rng.permutation(len(a))
        if abs(np.median(a[p[:k]]) - np.median(a[p[k:]])) >= abs(obs):
            c += 1
    return obs, c / n


def main():
    panel = pd.read_parquet(os.path.join(PROC, "panel_all_v2.parquet"))
    cal = pd.read_csv(os.path.join(PROC, "calendar.csv"), parse_dates=["date"])
    ev = pd.read_csv(os.path.join(PROC, "events_all_v2.csv"), parse_dates=["date"])
    ed = pd.DatetimeIndex(ev["date"].unique())

    d = evening(baseline(panel, cal, ed, MAIN, "승차"), cal, ed)
    d.to_csv(os.path.join(OUT, "daily_excess_5plus9.csv"), index=False, encoding="utf-8-sig")

    print("=" * 78)
    print(f"1. 행사일 vs 비행사일 — {MAIN} 저녁(19~23시) 초과 승차")
    for dtl in ["평일", "토", "일·공휴일"]:
        s = d[d.daytype == dtl]
        E, N = s[s.is_event], s[~s.is_event]
        if len(E) < 5 or len(N) < 5:
            print(f"  [{dtl}] 표본 부족"); continue
        obs, p = perm_p(E.excess.to_numpy(), N.excess.to_numpy())
        tag = "   ← 주 분석" if dtl == "평일" else ""
        print(f"\n  [{dtl}] 행사일 {len(E)}일 / 비행사일 {len(N)}일{tag}")
        print(f"    초과 중앙값  행사일 {E.excess.median():+8,.0f}명   "
              f"비행사일 {N.excess.median():+6,.0f}명   차이 {obs:+,.0f}명")
        print(f"    평상시 배수  행사일 {E.ratio.median():5.2f}배   비행사일 {N.ratio.median():5.2f}배")
        print(f"    AUC {auc(E.excess.to_numpy(), N.excess.to_numpy()):.3f}   p = {p:.4f}   "
              f"초과>3000 비율 행사일 {(E.excess>3000).mean()*100:.1f}% / "
              f"비행사일 {(N.excess>3000).mean()*100:.1f}%")

    print("\n" + "=" * 78)
    print("2. 연도별 (평일 행사일 초과 중앙값)")
    dd = d[d.daytype == "평일"].copy(); dd["year"] = dd.date.dt.year
    print(dd.groupby(["year", "is_event"])["excess"].agg(["count", "median"])
          .round(0).to_string())

    print("\n" + "=" * 78)
    print("3. 위약 검정 (평일 비행사일 → 가짜 행사일)")
    f = d[(d.daytype == "평일") & (~d.is_event)].sample(200, random_state=42)
    print(f"  가짜 행사일 200일 → 초과 중앙값 {f.excess.median():+,.0f}명, "
          f"초과>3000 비율 {(f.excess>3000).mean()*100:.1f}%")

    print("\n" + "=" * 78)
    print("4. 상위 초과일 중 행사일 비율")
    s = d.sort_values("excess", ascending=False)
    for k in (10, 25, 50, 100, 200):
        print(f"  상위 {k:3d}일 중 행사일 {s.head(k).is_event.sum():3d}일 "
              f"({s.head(k).is_event.mean()*100:5.1f}%)")

    print("\n" + "=" * 78)
    print("5. 거리 감쇠 — 평일 행사일 초과 중앙값 (9호선 대조군 포함)")
    order = ["올림픽공원(5+9)", "올림픽공원(9)", "올림픽공원(5)", "한성백제(9)", "둔촌오륜(9)",
             "몽촌토성(8)", "둔촌동(5)", "방이(5)", "송파나루(9)", "강동구청(8)",
             "오금(5)", "중앙보훈병원(9)", "석촌(9)", "거여(5)", "마천(5)", "개롱(5)", "강동(5)"]
    ref = None
    for st in order:
        x = evening(baseline(panel, cal, ed, st, "승차"), cal, ed)
        x = x[x.daytype == "평일"]
        me, mn = x[x.is_event].excess.median(), x[~x.is_event].excess.median()
        rt = x[x.is_event].ratio.median()
        ref = me if ref is None else ref
        star = " ★" if st == MAIN else ""
        print(f"  {st:16s} 행사일 {me:+8,.0f}  비행사일 {mn:+6,.0f}  "
              f"배수 {rt:5.2f}  감쇠 {me/ref:6.3f}{star}")

    print("\n" + "=" * 78)
    print("6. 승하차 비대칭 — 평일 행사일 시간대별 초과 중앙값")
    ba = baseline(panel, cal, ed, MAIN, "하차")
    bb = baseline(panel, cal, ed, MAIN, "승차")
    wd = d[(d.daytype == "평일") & d.is_event].date
    print(f"  {'시각':>4s} | {'하차 초과':>9s} | {'승차 초과':>9s}")
    for h in range(13, 25):
        x = ba[(ba.date.isin(wd)) & (ba.hour == h)].excess.median()
        y = bb[(bb.date.isin(wd)) & (bb.hour == h)].excess.median()
        print(f"  {h:3d}시 | {x:+9,.0f} | {y:+9,.0f}  {'▮'*int(max(0,y)/200)}")

    print("\n" + "=" * 78)
    print("7. 행사 DB 누락 후보 — 초과 상위인데 행사 기록이 없는 날")
    miss = s[(~s.is_event)].head(15)
    print(f"  {'날짜':11s} {'요일':3s} {'유형':8s} {'초과':>8s} {'배수':>6s}")
    for _, r in miss.iterrows():
        print(f"  {r.date.date()}  {'월화수목금토일'[r.date.dayofweek]}   "
              f"{r.daytype:8s} {r.excess:8,.0f} {r.ratio:6.2f}")

    print("\n" + "=" * 78)
    print("8. 최대 부하일 상위 12일")
    names = ev.groupby("date")["event_name"].apply(lambda x: " / ".join(x.unique())[:44])
    top = s.head(12).join(names, on="date")
    print(f"  {'날짜':11s} {'요일':3s} {'실제':>7s} {'평상':>7s} {'초과':>8s} {'배수':>5s}  행사")
    for _, r in top.iterrows():
        nm = r.event_name if isinstance(r.event_name, str) else "(행사 미확인)"
        print(f"  {r.date.date()}  {'월화수목금토일'[r.date.dayofweek]}  {r.n:7,.0f} "
              f"{r.med:7,.0f} {r.excess:8,.0f} {r.ratio:5.2f}  {nm}")


if __name__ == "__main__":
    main()
