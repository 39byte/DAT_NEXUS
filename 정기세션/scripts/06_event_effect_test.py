# -*- coding: utf-8 -*-
"""
핵심 검정 — 행사는 초과 승객의 발생으로 이어지는가?

설계상의 제약 (먼저 확인된 사실)
  올림픽공원은 주말에 거의 상시 행사가 있다. 3년간 비행사 토요일은 24일뿐이다.
  따라서 같은 요일유형의 비행사일로 기준선을 만드는 방식은 주말에서 표본이 마른다.
  → **평일을 주 분석으로 삼고, 주말은 보조 분석으로 분리해 보고한다.**
     평일은 비행사일이 647일로 넉넉해 기준선이 매우 안정적이다.

기준선
  같은 역·시각·요일유형의 **비행사일**만 참조. ±W일 창 안 중앙값.
  창 폭 W를 56/140 두 값으로 각각 돌려 결론이 바뀌지 않는지 확인한다.
"""
import sys, io, os
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
import pandas as pd
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PROC = os.path.join(ROOT, "data", "processed")
OUT = os.path.join(ROOT, "outputs")

MAIN = "올림픽공원(한국체대)"
EVENING = [19, 20, 21, 22, 23, 24]
MIN_REF = 6
rng = np.random.default_rng(42)


def baseline(panel, cal, exclude, station, kind, W):
    g = panel[(panel.station == station) & (panel["kind"] == kind)]
    wide = g.pivot_table(index="date", columns="hour", values="n", aggfunc="sum").sort_index()
    dates, vals = wide.index, wide.to_numpy(float)
    dt = cal.set_index("date").loc[dates, "daytype"].to_numpy()
    dn = (dates - dates[0]).days.to_numpy()
    ok = ~np.asarray(dates.isin(exclude))

    med = np.full_like(vals, np.nan)
    nref = np.zeros(len(dates), int)
    for i in range(len(dates)):
        s = ok & (dt == dt[i]) & (np.abs(dn - dn[i]) <= W)
        s[i] = False
        if s.sum() < MIN_REF:
            continue
        med[i] = np.nanmedian(vals[s], axis=0)
        nref[i] = s.sum()
    out = pd.DataFrame({"date": np.repeat(dates, vals.shape[1]),
                        "hour": np.tile(wide.columns, len(dates)),
                        "n": vals.ravel(), "median": med.ravel(),
                        "n_ref": np.repeat(nref, vals.shape[1])})
    out["excess"] = out["n"] - out["median"]
    return out


def daily(b, cal, edates):
    d = (b[b.hour.isin(EVENING)].groupby("date", as_index=False)
         .agg(excess=("excess", "sum"), n=("n", "sum"),
              med=("median", "sum"), nref=("n_ref", "min")))
    d = d.merge(cal[["date", "daytype", "dow"]], on="date")
    d["is_event"] = d["date"].isin(edates)
    d["ratio"] = d["n"] / d["med"]
    return d[d.nref >= MIN_REF]


def auc(pos, neg):
    r = pd.Series(np.concatenate([pos, neg])).rank().to_numpy()
    n1, n0 = len(pos), len(neg)
    return (r[:n1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def perm_p(x, y, n=5000):
    obs = np.median(x) - np.median(y)
    a = np.concatenate([x, y])
    k = len(x)
    cnt = 0
    for _ in range(n):
        p = rng.permutation(len(a))
        if abs(np.median(a[p[:k]]) - np.median(a[p[k:]])) >= abs(obs):
            cnt += 1
    return obs, cnt / n


def main():
    panel = pd.read_parquet(os.path.join(PROC, "panel_stations.parquet"))
    cal = pd.read_csv(os.path.join(PROC, "calendar.csv"), parse_dates=["date"])
    ev = pd.read_csv(os.path.join(PROC, "events_all.csv"), parse_dates=["date"])
    edates = pd.DatetimeIndex(ev["date"].unique())

    print("=" * 76)
    print("0. 표본 구조")
    cal2 = cal.assign(is_event=cal.date.isin(edates))
    print(pd.crosstab(cal2.daytype, cal2.is_event).rename(
        columns={False: "비행사일", True: "행사일"}).to_string())
    print("\n  → 비행사 토요일이 24일뿐이다. 주말 기준선은 구조적으로 표본이 얇다.")

    res = {}
    for W in (56, 140):
        b = baseline(panel, cal, edates, MAIN, "승차", W)
        res[W] = daily(b, cal, edates)
    res[140].to_csv(os.path.join(OUT, "daily_excess_main.csv"),
                    index=False, encoding="utf-8-sig")

    for W in (56, 140):
        d = res[W]
        print("\n" + "=" * 76)
        print(f"■ 창 ±{W}일 기준  (분석가능 {len(d)}일 = 행사일 {d.is_event.sum()} + "
              f"비행사일 {(~d.is_event).sum()})")

        for dtl in ["평일", "토", "일·공휴일"]:
            s = d[d.daytype == dtl]
            E, N = s[s.is_event].excess, s[~s.is_event].excess
            if len(E) < 5 or len(N) < 5:
                print(f"  {dtl:8s} 표본 부족 (행사일 {len(E)}, 비행사일 {len(N)})")
                continue
            obs, p = perm_p(E.to_numpy(), N.to_numpy())
            tag = "  ← 주 분석" if dtl == "평일" else ""
            print(f"\n  [{dtl}] 행사일 {len(E)}일 / 비행사일 {len(N)}일{tag}")
            print(f"    초과 승차 중앙값   행사일 {E.median():+7,.0f}명   "
                  f"비행사일 {N.median():+6,.0f}명   차이 {obs:+,.0f}명")
            print(f"    평상시 대비 배수   행사일 {s[s.is_event].ratio.median():5.2f}배   "
                  f"비행사일 {s[~s.is_event].ratio.median():5.2f}배")
            print(f"    AUC {auc(E.to_numpy(), N.to_numpy()):.3f}   순열검정 p = {p:.4f}")
            print(f"    초과>1000 비율     행사일 {(E>1000).mean()*100:5.1f}%   "
                  f"비행사일 {(N>1000).mean()*100:5.1f}%")

    # ── 이하 창 ±140일 기준 ────────────────────────────────────────────
    d = res[140]
    print("\n" + "=" * 76)
    print("1. 위약 검정 — 비행사일을 '가짜 행사일'로 넣으면 초과가 사라지는가")
    for dtl in ["평일", "토", "일·공휴일"]:
        s = d[(d.daytype == dtl) & (~d.is_event)]
        if len(s) < 10:
            continue
        f = s.sample(min(200, len(s)), random_state=42)
        print(f"  [{dtl:8s}] 가짜 행사일 {len(f):3d}일 → 초과 중앙값 {f.excess.median():+6,.0f}명, "
              f"초과>1000 비율 {(f.excess>1000).mean()*100:4.1f}%")

    print("\n" + "=" * 76)
    print("2. 상위 초과일 중 행사일 비율 (정밀도)")
    s = d.sort_values("excess", ascending=False)
    for k in (10, 25, 50, 100, 200):
        print(f"  상위 {k:3d}일 중 행사일 {s.head(k).is_event.sum():3d}일 "
              f"({s.head(k).is_event.mean()*100:5.1f}%)")

    print("\n" + "=" * 76)
    print("3. 승하차 비대칭 — 행사일 평균 시간대 프로파일 (평일 행사일만)")
    ba = baseline(panel, cal, edates, MAIN, "하차", 140)
    bb = baseline(panel, cal, edates, MAIN, "승차", 140)
    wd_ev = d[(d.daytype == "평일") & (d.is_event)].date
    print(f"  {'시각':>4s} | {'하차 초과':>9s} | {'승차 초과':>9s}")
    for h in range(13, 25):
        x = ba[(ba.date.isin(wd_ev)) & (ba.hour == h)].excess.median()
        y = bb[(bb.date.isin(wd_ev)) & (bb.hour == h)].excess.median()
        bar = "▮" * int(max(0, y) / 60)
        print(f"  {h:3d}시 | {x:+9,.0f} | {y:+9,.0f}  {bar}")

    print("\n" + "=" * 76)
    print("4. 관객 규모와 초과량 (KSPO DOME 단독 개최일)")
    park_dates = set(ev[ev.venue != "KSPO DOME"].date)
    sc = (ev[(ev.venue == "KSPO DOME") & (~ev.date.isin(park_dates))]
          .groupby("date", as_index=False).agg(scale=("scale", "max")))
    m = d.merge(sc, on="date").dropna(subset=["scale"])
    print(f"  대상 {len(m)}일   Spearman 상관 = "
          f"{m['scale'].corr(m['excess'], method='spearman'):.3f}")
    m["grp"] = pd.cut(m.scale, [0, 6000, 9000, 12000, 1e9],
                      labels=["~6천", "6~9천", "9~1.2만", "1.2만~"])
    print(m.groupby("grp", observed=True)["excess"]
          .agg(["count", "median"]).round(0).to_string())

    print("\n" + "=" * 76)
    print("5. 거리 감쇠 — 평일 행사일 초과 중앙값")
    ref = None
    for st in ["올림픽공원(한국체대)", "몽촌토성(평화의문)", "둔촌동", "방이",
               "강동구청", "오금", "거여", "마천", "개롱", "강동"]:
        dd = daily(baseline(panel, cal, edates, st, "승차", 140), cal, edates)
        dd = dd[dd.daytype == "평일"]
        me = dd[dd.is_event].excess.median()
        mn = dd[~dd.is_event].excess.median()
        ref = me if ref is None else ref
        print(f"  {st:22s} 행사일 {me:+7,.0f}   비행사일 {mn:+6,.0f}   감쇠 {me/ref:5.2f}")


if __name__ == "__main__":
    main()
