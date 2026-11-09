# -*- coding: utf-8 -*-
"""
18 '행사 관객도 같은 비율로 내린다' 가정 검증 (v9 G3). **메인 추정은 바꾸지 않는다.**

1. 일별 안정성: 구조 추정 9일(평일 3·주말 6)을 하나씩 뺀 역별 이탈 비율과 링크 f.
2. 행사 특성별 차이: 9일을 공연장·유형·규모로 나눈 비교(2025 6일은 참고).
3. 시간대 가정: 하류 역 패널 초과 하차를 퇴장 구간과 그 밖으로 나눠 OD 일 비율과 비교.
4. 27번 불일치(OD 개찰구 0.073 대 패널 0.024) 진단: 단위·기준선·개찰구 집계·일반 승객 섞임.
5. 결과 민감도: 이탈 비율을 (i) 행사일 추정 (ii) 평상시 비율 (iii) leave-one-out으로 바꿔 관심 구간 링크 혼잡도(11번)와 15번 추천(C30 메인)을 다시 낸다.
   11·15번 코드는 그대로 불러 입력(링크 f, 역별 이탈)만 교체한다. 기본 시나리오는 15번 산출과 같아야 한다(assert).
(ii)는 39번 평상시 비율을 쓴다(첫 링크 비율은 그대로, 39번 방식). 마천 방면은 39번 범위 밖이라 (ii)에서 바꾸지 않는다.

실행 (프로젝트 루트): .venv/bin/python 정기세션/scripts/pipeline/18_exit_ratio_checks.py
산출: outputs/g3_report.md, g3_lodo_station.csv, g3_lodo_day.csv, g3_groups.csv, g3_timing.csv, g3_mismatch.csv, g3_link_sensitivity.csv, g3_rec_sensitivity.csv
"""
import copy
import importlib.util
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import paths  # noqa: E402
from common.baselines import group_keys, holiday_eves  # noqa: E402
from common.control import control_series  # noqa: E402
from common.network import load_timetable  # noqa: E402
from common.od import daily_excess  # noqa: E402
from common.pipeline import CORRIDOR_ROUTES, TT23, Params, TotalModel, predict_event, risk  # noqa: E402
from common.stage2 import DEV_YEARS, HOURS, k_excess  # noqa: E402

warnings.filterwarnings("ignore")
T0 = time.time()
OUT, PROC = paths.OUT, paths.PROC
ODD = os.path.join(PROC, "od")
ROUTE9, ROUTE5, ROUTE_M = "9호선 강남 방면(→언주)", "5호선 방화 방면 본선(→방화)", "5호선 마천 방면(→마천)"
KEY_LINKS = {ROUTE9: [("석촌", "석촌고분"), ("종합운동장", "봉은사"), ("선정릉", "언주"), ("노량진", "샛강"), ("국회의사당", "당산")],
             ROUTE5: [("올림픽공원", "둔촌동"), ("천호", "광나루"), ("왕십리", "마장"), ("신금호", "청구")]}
DOWN = {"9호선 한성백제~석촌": ("9호선", "9", ["한성백제", "송파나루", "석촌"], "9호선"),
        "5호선 둔촌동·강동": ("5호선", "5", ["둔촌동", "강동"], "5호선"),
        "5호선 방이·오금": ("5호선", "5", ["방이", "오금"], "5호선")}
ROUTE_OF = {"9호선 한성백제~석촌": ROUTE9, "5호선 둔촌동·강동": ROUTE5, "5호선 방이·오금": ROUTE_M}
ORIGIN_OD = "올림픽공원(한국체대)"
lines = []


def say(s=""):
    print(s, flush=True)
    lines.append(s)


def fmt_ratio(num, den):
    return num / den if den else np.nan


def station_exit(x):
    """x: 31번 행(같은 역, 여러 날) → 합산 이탈 비율(39번 정의: (개찰구+환승) / 기점 노선 초과 E)."""
    return (x["개찰구_하차"].sum() + x["환승_이탈"].sum()) / x["기점노선_초과E"].sum()


def link_f(x):
    return x["유입"].sum() / x["기점노선_초과E"].sum()


def load_flows():
    fl = pd.read_csv(os.path.join(OUT, "31_station_flows_by_day.csv"), parse_dates=["date"])
    return fl[fl["경로"].isin(CORRIDOR_ROUTES)]


def lodo(fl, cor_st):
    """1. leave-one-day-out."""
    say("## 1. 일별 안정성 (leave-one-day-out, 구조 추정 9일)")
    dev = fl[fl["용도"] == "구조"]
    rows, day_rows = [], []
    for (g, r), gd in dev.groupby(["요일유형", "경로"]):
        days = sorted(gd["date"].unique())
        for (k, st), x in gd.groupby(["순서", "역"]):
            if (r, g, st) not in cor_st:
                continue
            base = station_exit(x)
            vals = {d: station_exit(x[x["date"] != d]) for d in days}
            bf, fv = link_f(x), {d: link_f(x[x["date"] != d]) for d in days}
            rows.append({"요일유형": g, "경로": r, "순서": k, "역": st, "이탈비율": base, "LODO_최소": min(vals.values()), "LODO_최대": max(vals.values()),
                         "범위": max(vals.values()) - min(vals.values()), "f": bf, "f_LODO_최소": min(fv.values()), "f_LODO_최대": max(fv.values()),
                         "최대영향일": max(vals, key=lambda d: abs(vals[d] - base)), "최대영향": max(abs(v - base) for v in vals.values()), "행사일수": len(days)})
            for d, v in vals.items():
                day_rows.append({"요일유형": g, "경로": r, "역": st, "date": d, "뺀 뒤 비율": v, "기준": base, "변화": v - base})
    t, dd = pd.DataFrame(rows), pd.DataFrame(day_rows)
    t.to_csv(os.path.join(OUT, "g3_lodo_station.csv"), index=False, encoding="utf-8-sig")
    infl = dd.assign(abs_=dd["변화"].abs()).groupby(["요일유형", "경로", "date"]).agg(최대변화=("abs_", "max"), 평균변화=("abs_", "mean")).reset_index()
    infl.to_csv(os.path.join(OUT, "g3_lodo_day.csv"), index=False, encoding="utf-8-sig")
    say("\n**역별 이탈 비율이 크게 바뀌는 역(범위 ≥ 0.05):**\n")
    say("| 요일 | 경로 | 역 | 이탈 비율 | LODO 범위 | 범위 폭 | 최대 영향일(행사일수) |")
    say("|---|---|---|---|---|---|---|")
    big = t[t["범위"] >= 0.05].sort_values(["경로", "요일유형", "순서"])
    for _, r in big.iterrows():
        say(f"| {r['요일유형']} | {r['경로']} | {r['역']} | {r['이탈비율']:.3f} | {r['LODO_최소']:.3f}~{r['LODO_최대']:.3f} | {r['범위']:.3f} | {pd.Timestamp(r['최대영향일']).date()} ({r['행사일수']}일) |")
    say(f"\n- 전체 {len(t)}개 역·요일 중 범위 ≥ 0.05: {len(big)}개, 범위 중앙값 {t['범위'].median():.3f}. 평일은 3일이라 빼면 2일만 남아 불안정하다.")
    say("\n**날별 영향(그날을 뺐을 때 역 이탈 비율 변화의 최대·평균):**\n")
    say("| 요일 | 경로 | 뺀 날 | 최대 변화 | 평균 변화 |")
    say("|---|---|---|---|---|")
    for _, r in infl.sort_values(["경로", "요일유형", "최대변화"], ascending=[True, True, False]).iterrows():
        say(f"| {r['요일유형']} | {r['경로']} | {pd.Timestamp(r['date']).date()} | {r['최대변화']:.3f} | {r['평균변화']:.3f} |")
    return t, infl


def groups_cmp(fl, de):
    """2. 행사 특성별 비교(9일, 2025 6일 참고)."""
    say("\n## 2. 행사 특성별 차이")
    all_days = fl.drop_duplicates(["date", "용도"]).merge(de[["date", "venue", "event_type"]], on="date", how="left")
    E = fl[fl["경로"].isin([ROUTE9])].drop_duplicates("date").set_index("date")["기점노선_초과E"]
    all_days["E9"] = all_days["date"].map(E)
    d9 = all_days[all_days["용도"] == "구조"]
    medE = d9["E9"].median()
    grp = {}
    for _, r in all_days.iterrows():
        grp[r["date"]] = {"공연장": "KSPO DOME" if r["venue"] == "KSPO DOME" else "기타 공연장", "유형": "콘서트" if r["event_type"] == "콘서트" else "페스티벌·팬미팅",
                          "규모(기점 9호선 초과)": f"큰 쪽(≥ {medE:,.0f})" if r["E9"] >= medE else "작은 쪽"}
    rows = []
    for key in ["공연장", "유형", "규모(기점 9호선 초과)"]:
        for use, lab in [("구조", "2023~24 9일"), ("확인", "2025 6일(참고)")]:
            for gv in sorted({v[key] for v in grp.values()}):
                ds = [d for d, v in grp.items() if v[key] == gv and d in set(fl.loc[fl["용도"] == use, "date"])]
                if not ds:
                    continue
                for r_, pairs in KEY_LINKS.items():
                    for a, b in pairs:
                        x = fl[(fl["경로"] == r_) & (fl["date"].isin(ds)) & (fl["역"] == b)]
                        rows.append({"구분": key, "집단": gv, "자료": lab, "일수": len(ds), "경로": r_, "링크": f"{a}→{b}", "f": link_f(x)})
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(OUT, "g3_groups.csv"), index=False, encoding="utf-8-sig")
    say("\n**9호선 강남 방면 링크 남은 비율 f(도착역 기준):**\n")
    say("| 구분 | 집단 | 자료 | 일수 | 석촌→석촌고분 | 종합운동장→봉은사 | 선정릉→언주 | 노량진→샛강 | 국회의사당→당산 |")
    say("|---|---|---|---|---|---|---|---|---|")
    p = t[t["경로"] == ROUTE9].pivot_table(index=["구분", "집단", "자료", "일수"], columns="링크", values="f").reset_index()
    for _, r in p.iterrows():
        say(f"| {r['구분']} | {r['집단']} | {r['자료']} | {r['일수']} | " + " | ".join(f"{r[f'{a}→{b}']:.3f}" for a, b in KEY_LINKS[ROUTE9]) + " |")
    say(f"- **확정 불가(표본 부족):** 9일 중 KSPO DOME이 아닌 날 1일, 콘서트 아닌 날 3일이다. 차이가 보여도 행사 특성 때문이라고 말할 수 없다. 규모는 기점 9호선 OD 초과로 나눈 사후 값이라 예측에 쓸 수 없다.")
    return t


def station_panel(p, name, line):
    x = p[p["station"] == name].copy()
    if line == "9":
        x.loc[x["hour"].between(0, 4), "hour"] = 24
    x = x.groupby(["date", "kind", "hour"], as_index=False)["n"].sum()
    x["date"] = pd.to_datetime(x["date"])
    return x.assign(station=name)


def timing(fl):
    """3·4. 패널 시간대 하차 vs OD 일 비율, 27번 불일치."""
    say("\n## 3. 시간대 가정 (일 OD 비율을 퇴장 구간에 그대로 쓰는가)")
    cal = pd.read_csv(os.path.join(PROC, "calendar.csv"), parse_dates=["date"])
    ev = pd.read_csv(os.path.join(PROC, "events_all_v2.csv"), parse_dates=["date"])
    exc = pd.read_csv(os.path.join(PROC, "excluded_dates.csv"), parse_dates=["date"])
    base_events = pd.DatetimeIndex(sorted(set(ev["date"]) | set(exc["date"])))
    ctrl, _, _ = control_series(paths.DATA, kind="하차")
    ctrl = ctrl[[h for h in HOURS if h in ctrl.columns]]
    p = pd.read_parquet(os.path.join(PROC, "panel_all_v2.parquet"))
    de = pd.read_csv(os.path.join(OUT, "stage2_event_days.csv"), parse_dates=["date"])
    dev = de[de["y"].notna() & ~de["psy_excluded"] & de["year"].isin(DEV_YEARS)].reset_index(drop=True)
    wk = lambda s: np.where(s == "평일", "평일", "주말")
    tot = pd.read_parquet(os.path.join(ODD, "seoul_od_daily_total.parquet")).set_index("date")["총_승객수"]
    days9 = fl.loc[fl["용도"] == "구조", ["date", "요일유형"]].drop_duplicates().set_index("date")["요일유형"]
    kx = lambda df, nm, kind, mode="past", wide=(4, 5, 6): k_excess(df[df["hour"].isin(HOURS)], cal, base_events, ctrl, mode, wide, station=nm, kind=kind)[0]
    orig = {"9호선": ("올림픽공원(9)", "9"), "5호선": ("올림픽공원(5)", "5")}
    dex = {L: kx(station_panel(p, nm, ln), nm, "승차") for L, (nm, ln) in orig.items()}
    dex_s = {L: kx(station_panel(p, nm, ln), nm, "승차", "symmetric", (5, 6)) for L, (nm, ln) in orig.items()}

    def daily_panel(names, kind):
        w = p[p["station"].isin(names) & (p["kind"] == kind)].groupby(["date", "station"])["n"].sum().unstack()
        w.index = pd.to_datetime(w.index)
        return w
    pd_b = {L: daily_panel([nm], "승차").rename(columns={nm: L}) for L, (nm, _) in orig.items()}
    od_all = pd.read_parquet(os.path.join(ODD, "station_od_monthend_all.parquet"))
    od_all = od_all[od_all["date"] <= "2025-12-31"]
    key, eve = group_keys(cal), holiday_eves(cal)
    refs = [d for d in sorted(od_all["date"].unique()) if d not in base_events and not bool(eve.get(d, False))]
    rows, mism = [], []
    res = {}
    for seg, (L, ln, sts, odl) in DOWN.items():
        names = [f"{s}({ln})" for s in sts]
        sex, sex_s = ({nm: kx(station_panel(p, nm, ln), nm, "하차", m, w) for nm in names} for m, w in [("past", (4, 5, 6)), ("symmetric", (5, 6))])
        ww = daily_panel(names, "하차")
        de_panel, _, _ = daily_excess(ww, cal, base_events, tot)
        base_panel = ww - de_panel
        oe, _, _ = daily_excess(pd_b[L], cal, base_events, tot)
        oe_d = oe[L]
        od_st = od_all[(od_all["하차_호선"] == odl) & od_all["하차_역"].isin(sts)].groupby(["date", "하차_역"])["총_승객수"].sum().unstack()
        r_st = {s: float((od_st[s] / ww[f"{s}({ln})"]).reindex(refs).median()) for s in sts}
        for d, g in days9.items():
            hr = dev.loc[dev["date"] == d, ["win_lo", "win_hi"]]
            if hr.empty:
                hr = de.loc[de["date"] == d, ["win_lo", "win_hi"]]
            lo, hi = int(hr["win_lo"].iloc[0]), int(hr["win_hi"].iloc[0])
            A_w, A_ws, A_e, B_w, B_ws = 0.0, 0.0, 0.0, 0.0, 0.0
            cols_a, cols_b = list(range(lo, min(hi + 1, 24) + 1)), list(range(lo, hi + 1))
            for nm in names:
                A_w += sex[nm].loc[d, cols_a].sum()
                A_ws += sex_s[nm].loc[d, cols_a].sum()
                A_e += sex[nm].loc[d, HOURS].sum()
            B_w, B_ws = dex[L].loc[d, cols_b].sum(), dex_s[L].loc[d, cols_b].sum()
            x = fl[(fl["date"] == d) & (fl["경로"] == ROUTE_OF[seg]) & fl["역"].isin(sts)]
            E = float(x["기점노선_초과E"].iloc[0])
            gate = float(x["개찰구_하차"].sum())
            A_od_all = float(sum(od_st.loc[d, s] - base_panel.loc[d, f"{s}({ln})"] * r_st[s] for s in sts))
            mism.append({"구간": seg, "date": d, "요일유형": g, "OD 기점 초과 E": E, "OD 기점발 개찰구 하차": gate, "패널 퇴장 구간 초과 하차": A_w, "패널 퇴장 구간(대칭 기준선)": A_ws,
                         "패널 17~24시 초과 하차": A_e, "패널 일 초과 하차": float(de_panel.loc[d, names].sum()), "OD 전체 출발 초과 하차": A_od_all,
                         "패널 기점 퇴장 구간 초과 승차": B_w, "패널 기점 퇴장 구간(대칭)": B_ws, "패널 기점 일 초과 승차": float(oe_d.loc[d])})
        for i, r in dev.iterrows():
            d = r["date"]
            if not bool(r.get("signal", True)) or pd.isna(r["win_lo"]) or d not in dex[L].index:
                continue
            cols_a, cols_b = list(range(int(r["win_lo"]), min(int(r["win_hi"]) + 1, 24) + 1)), list(range(int(r["win_lo"]), int(r["win_hi"]) + 1))
            for nm, st in zip(names, sts):
                if d not in sex[nm].index:
                    continue
                rows.append({"구간": seg, "역": st, "date": d, "요일유형": wk(pd.Series([r["daytype"]]))[0], "A_퇴장": sex[nm].loc[d, cols_a].sum(), "A_밖": sex[nm].loc[d, HOURS].sum() - sex[nm].loc[d, cols_a].sum(), "B_퇴장": dex[L].loc[d, cols_b].sum()})
        res[seg] = r_st
    m = pd.DataFrame(mism)
    m.to_csv(os.path.join(OUT, "g3_mismatch.csv"), index=False, encoding="utf-8-sig")
    t = pd.DataFrame(rows)
    say("\n**역별: OD 개찰구 일 비율 vs 패널 퇴장 구간 비율(분모 = 같은 노선 기점 초과 승차):**\n")
    say("| 요일 | 역 | OD 일 비율(9일) | 패널 퇴장 구간 비율(9일) | 패널 퇴장 구간 비율(2023~24 신호일) | 패널 초과 하차 중 퇴장 구간 몫(2023~24) |")
    say("|---|---|---|---|---|---|")
    tb = []
    for g in ["평일", "주말"]:
        for seg, (L, ln, sts, _) in DOWN.items():
            r_ = ROUTE_OF[seg]
            for st in sts:
                x = fl[(fl["용도"] == "구조") & (fl["요일유형"] == g) & (fl["경로"] == r_) & (fl["역"] == st)]
                od_r = x["개찰구_하차"].sum() / x["기점노선_초과E"].sum()
                z = t[(t["요일유형"] == g) & (t["역"] == st)]
                z9 = z[z["date"].isin(days9.index)]
                pw9 = z9["A_퇴장"].sum() / z9["B_퇴장"].sum() if len(z9) else np.nan
                pwa = z["A_퇴장"].sum() / z["B_퇴장"].sum()
                share = z["A_퇴장"].sum() / (z["A_퇴장"].sum() + z["A_밖"].sum())
                tb.append({"요일유형": g, "역": st, "OD 일 비율": od_r, "패널 퇴장 구간 비율(9일)": pw9, "패널 퇴장 구간 비율(전체)": pwa, "퇴장 구간 몫": share, "신호일수": z["date"].nunique()})
                say(f"| {g} | {st} | {od_r:.3f} | {pw9:.3f} | {pwa:.3f} | {share:.2f} |")
    pd.DataFrame(tb).to_csv(os.path.join(OUT, "g3_timing.csv"), index=False, encoding="utf-8-sig")
    say("\n- '퇴장 구간 몫'이 음수이거나 1을 넘는 칸은 분모(퇴장 구간+그 밖 초과 하차 합)가 0에 가까운 경우다. 해석하지 않는다.")
    say(f"- 분모는 해당 역 노선의 기점 초과 승차다(패널은 퇴장 구간, OD는 일). 하류 역 패널 초과 하차에는 행사 관객 외 인원이 섞이고, 5호선 둔촌동·강동은 값이 음수인 날이 많아 비율이 불안정하다(27번과 같은 한계).")
    say("- **시간대별 비율을 패널로 따로 추정할 수 있는 역은 9호선 한성백제·송파나루·석촌뿐이다.** 그래도 환승 이탈은 패널로 볼 수 없어 전체 경로 비율을 시간대별로 검증하지는 못한다(확정 불가).")

    say("\n## 4. 27번 불일치 진단 (OD 개찰구 0.073 대 패널 0.024, 9호선 한성백제~석촌)")
    x = m[m["구간"] == "9호선 한성백제~석촌"]
    rt = []
    for g, gg in list(x.groupby("요일유형")) + [("전체(9일)", x)]:
        rt.append({"요일": g, "일수": len(gg), "① OD 기점발 개찰구 / OD E(27번 값)": gg["OD 기점발 개찰구 하차"].sum() / gg["OD 기점 초과 E"].sum(),
                   "② 패널 일 초과 하차 / 패널 일 초과 승차": gg["패널 일 초과 하차"].sum() / gg["패널 기점 일 초과 승차"].sum(),
                   "③ OD 전체 출발 초과 하차 / OD E": gg["OD 전체 출발 초과 하차"].sum() / gg["OD 기점 초과 E"].sum(),
                   "④ 패널 퇴장 구간 하차 / 퇴장 구간 승차": gg["패널 퇴장 구간 초과 하차"].sum() / gg["패널 기점 퇴장 구간 초과 승차"].sum(),
                   "⑤ ④의 대칭 기준선": gg["패널 퇴장 구간(대칭 기준선)"].sum() / gg["패널 기점 퇴장 구간(대칭)"].sum(),
                   "⑥ 패널 17~24시 하차 / 일 승차": gg["패널 17~24시 초과 하차"].sum() / gg["패널 기점 일 초과 승차"].sum()})
    rtd = pd.DataFrame(rt)
    say("| 요일 | 일수 | ① OD 기점발 개찰구/E | ② 패널 일 하차/일 승차 | ③ OD 전체 출발 초과 하차/E | ④ 패널 퇴장 구간 | ⑤ ④ 대칭 기준선 | ⑥ 패널 17~24시/일 승차 |")
    say("|---|---|---|---|---|---|---|---|")
    for _, r in rtd.iterrows():
        vs = [r[c] for c in rtd.columns[2:]]
        say(f"| {r['요일']} | {r['일수']} | " + " | ".join(f"{v:.3f}" for v in vs) + " |")
    oth = x["OD 전체 출발 초과 하차"].sum() - x["OD 기점발 개찰구 하차"].sum()
    say(f"\n- **9일 합계(명):** OD 기점발 개찰구 하차 {x['OD 기점발 개찰구 하차'].sum():,.0f}, OD 전체 출발 초과 하차 {x['OD 전체 출발 초과 하차'].sum():,.0f}, 차이(다른 역 출발 승객의 변화) {oth:+,.0f}, 패널 일 초과 하차 {x['패널 일 초과 하차'].sum():,.0f}.")
    say(f"- 역별 OD ÷ 패널 일 하차 비율(비행사 말일 중앙값, 집계 차이 점검): {res['9호선 한성백제~석촌']}.")
    return rtd, x, oth, res


def build_scenarios(fl, t39):
    """시나리오별 링크 f와 역별 이탈(15번용). 반환 {이름: {'g': 평일|주말|None(둘 다), 'f': {(g,r,k): f}, 'days': 뺀 날, 'normal': bool}}"""
    dev = fl[fl["용도"] == "구조"]
    scen = {"(i) 행사일 추정": {"g": None, "drop": None, "normal": False}, "(ii) 평상시 비율": {"g": None, "drop": None, "normal": True}}
    for g in ["평일", "주말"]:
        for d in sorted(dev.loc[dev["요일유형"] == g, "date"].unique()):
            scen[f"(iii) LOO {pd.Timestamp(d).date()}"] = {"g": g, "drop": pd.Timestamp(d), "normal": False}
    return scen


def f_scn(fl, t39, spec, params):
    dev = fl[fl["용도"] == "구조"]
    out = {}
    if spec["normal"]:
        for (r, g), x in t39.groupby(["경로", "요일유형"]):
            x = x.sort_values("순서")
            s0 = float(params.point[g][("f", r, 1)])
            rem = s0
            for k, ratio in zip(x["순서"], x["평상시_비율"]):
                out[(g, r, int(k))] = rem
                rem -= float(ratio)
    elif spec["drop"] is not None:
        for (g, r, k), x in dev[(dev["요일유형"] == spec["g"]) & (dev["date"] != spec["drop"])].groupby(["요일유형", "경로", "순서"]):
            out[(g, r, int(k))] = link_f(x)
    return out


def scn_params(params, over):
    p = copy.copy(params)
    p.boot = {g: dict(v) for g, v in params.boot.items()}
    p.point = {g: dict(v) for g, v in params.point.items()}
    for (g, r, k), v in over.items():
        key = ("f", r, k)
        if key not in p.point[g] or p.point[g][key] == 0:
            continue
        ratio = v / p.point[g][key]
        p.boot[g][key] = p.boot[g][key] * ratio
        p.point[g][key] = v
    return p


def sensitivity(fl, t39):
    say("\n## 5. 결과 민감도 (이탈 비율 교체)")
    spec = importlib.util.spec_from_file_location("m15", os.path.join(os.path.dirname(os.path.abspath(__file__)), "15_train_level_sim.py"))
    m15 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m15)
    tt, tt26 = load_timetable(TT23), load_timetable(m15.TT26, enc="cp949")
    params, model = Params(), TotalModel("메인")
    nl = pd.read_csv(os.path.join(OUT, "32_normal_link_load.csv"))
    normal = {(r["요일유형"], str(r["호선"]), r["출발역"], r["도착역"], int(r["시간"])): (r["평상시_혼잡도(%)"], r["시간_부하(명)"], r["통과열차"]) for _, r in nl.iterrows()}
    orig_exit = m15.route_exit_groups
    t39d = {(r, g, st): v for (r, g, st), v in t39.set_index(["경로", "요일유형", "역"])["평상시_비율"].items()}
    SC = build_scenarios(fl, t39)
    ref_rec = pd.read_csv(os.path.join(OUT, "15_recommendations.csv")).set_index(["시나리오", "행선지"])
    link_rows, rec_rows = [], []
    MAIN = m15.MAIN

    def exit_df(name, sp, g, exp_stops):
        a = orig_exit(g, exp_stops)
        if sp["drop"] is not None and sp["g"] == g:
            x = fl[(fl["경로"] == ROUTE9) & (fl["용도"] == "구조") & (fl["요일유형"] == g) & (fl["date"] != sp["drop"])]
            b = x.groupby(["순서", "역"], sort=True)[["유입", "개찰구_하차", "환승_이탈"]].sum().reset_index().sort_values("순서")
            b["r"] = ((b["개찰구_하차"] + b["환승_이탈"]) / float(b["유입"].iloc[0])).clip(lower=0)
            b["r"] = b["r"] / b["r"].sum()
            b["급행역"] = b["역"].isin(exp_stops)
            return b
        if sp["normal"]:
            s0 = float(params.point[g][("f", ROUTE9, 1)])
            raw = a["r"].copy()
            b = a.copy()
            corr = [t39d.get((ROUTE9, g, st), np.nan) / s0 for st in b["역"]]
            corr = pd.Series(corr, index=b.index)
            m_ = corr.notna()
            tail = raw[~m_].sum()
            b["r"] = corr.where(m_, raw * (max(1.0 - corr[m_].sum(), 0.0) / tail if tail > 0 else 0.0)).clip(lower=0)
            b["r"] = b["r"] / b["r"].sum()
            return b
        return a

    for lab, h0, end_h, info in m15.SCEN:
        print(f"[{lab}] 망 구축 ...", flush=True)
        S = m15.Sim(lab, h0, end_h, info, tt, tt26, params, model, normal)
        exp_stops = set(tt26[(tt26["호선"] == "9") & (tt26["급행여부"] == "1")]["역명"])
        g = S.g
        for name, sp in SC.items():
            if sp["g"] not in (None, g):
                continue
            over = f_scn(fl, t39, sp, params)
            P = scn_params(params, over)
            S.params = P
            S.o = predict_event(info, 1000, model, P)
            S.ex = exit_df(name, sp, g, exp_stops)
            sim = S.run(*MAIN)
            for _, r in S.o[(S.o["열차종류"] == "전체") & (S.o["시간"] == h0)].iterrows():
                link_rows.append({"시나리오": name, "요일유형": g, "시간": h0, "경로": r["경로"], "순서": r["순서"], "링크": r["링크"], "증가_0.8(%p)": r["증가_0.8(%p)"], "위험등급": risk(r["증가_0.8(%p)"])})
            for d in m15.DESTS:
                res = S.recommend(sim, MAIN[0], d)
                b_, r_ = res["기본"], res["추천"]
                rec_rows.append({"시나리오": name, "요일유형": g, "구분": lab, "행선지": d, "추천": res["결과"], "기본 등급번호": b_.get("등급번호", -1), "기본 최대 혼잡도": b_.get("최대 혼잡도", np.nan),
                                 "추천 등급번호": r_["등급번호"] if r_ else -1, "추천 최대 혼잡도": r_["최대 혼잡도"] if r_ else np.nan})
            if name == "(i) 행사일 추정":
                for d in m15.DESTS:
                    assert rec_rows[-(len(m15.DESTS) - list(m15.DESTS).index(d))]["추천"] == ref_rec.loc[(lab, d), "추천"], f"15번과 불일치: {lab} {d}"
    L, R = pd.DataFrame(link_rows), pd.DataFrame(rec_rows)
    return L, R, SC


def report_sens(L, R, SC):
    base_name = "(i) 행사일 추정"
    l0 = L[L["시나리오"] == base_name].set_index(["요일유형", "경로", "순서"])
    lr = []
    for (g, r, k, lk), x in L.groupby(["요일유형", "경로", "순서", "링크"]):
        b = float(l0.loc[(g, r, k), "증가_0.8(%p)"])
        nx = x[x["시나리오"] == "(ii) 평상시 비율"]["증가_0.8(%p)"]
        lo = x[x["시나리오"].str.startswith("(iii)")]["증가_0.8(%p)"]
        lr.append({"요일유형": g, "경로": r, "순서": k, "링크": lk, "기본": b, "평상시": float(nx.iloc[0]) if len(nx) else np.nan, "LOO 최소": lo.min(), "LOO 최대": lo.max(),
                   "등급(기본)": risk(b), "등급(평상시)": risk(float(nx.iloc[0])) if len(nx) else "", "등급(LOO 최소)": risk(lo.min()), "등급(LOO 최대)": risk(lo.max())})
    lt = pd.DataFrame(lr).sort_values(["경로", "요일유형", "순서"])
    lt.to_csv(os.path.join(OUT, "g3_link_sensitivity.csv"), index=False, encoding="utf-8-sig")
    R.to_csv(os.path.join(OUT, "g3_rec_sensitivity.csv"), index=False, encoding="utf-8-sig")
    say("**관심 구간 주요 링크 혼잡도 증가분 0.8 분위수(%p, 평일 22시·주말 20시):**\n")
    say("| 요일 | 경로 | 링크 | 기본(i) | 평상시(ii) | LOO 최소~최대 | 등급 바뀜 |")
    say("|---|---|---|---|---|---|---|")
    n = 0
    for _, r in lt.iterrows():
        pair = tuple(r["링크"].split("→"))
        if pair not in KEY_LINKS.get(r["경로"], []):
            continue
        ch = sorted({r["등급(평상시)"], r["등급(LOO 최소)"], r["등급(LOO 최대)"]} - {r["등급(기본)"]})
        say(f"| {r['요일유형']} | {r['경로']} | {r['링크']} | {r['기본']:.1f} | {r['평상시']:.1f} | {r['LOO 최소']:.1f}~{r['LOO 최대']:.1f} | {'없음' if not ch else '→'.join([r['등급(기본)']] + ch)} |")
    nch = sum((set([r["등급(평상시)"], r["등급(LOO 최소)"], r["등급(LOO 최대)"]]) - {r["등급(기본)"], ""} != set()) for _, r in lt.iterrows())
    say(f"\n- 관심 구간 전체 링크(시간 × 요일 고정) {len(lt)}개 중 이탈 비율을 바꿨을 때 위험 등급이 달라지는 링크 {nch}개. 최대 변화: 평상시(ii) {(lt['평상시'] - lt['기본']).abs().max():.1f}%p, LOO {max((lt['LOO 최대'] - lt['기본']).max(), (lt['기본'] - lt['LOO 최소']).max()):.1f}%p.")
    say("\n**15번 추천(C30 메인) 12쌍:**\n")
    say("| 구분 | 행선지 | 기본(i) 추천 | 평상시(ii) | LOO 결과(기본과 같음 / 전체) | 판정 |")
    say("|---|---|---|---|---|---|")
    base = R[R["시나리오"] == base_name].set_index(["구분", "행선지"])
    verdict = []
    for (g_, dst), x in R.groupby(["구분", "행선지"], sort=False):
        b = base.loc[(g_, dst), "추천"]
        nv = x[x["시나리오"] == "(ii) 평상시 비율"]["추천"].iloc[0]
        lo = x[x["시나리오"].str.startswith("(iii)")]["추천"]
        same = (lo == b).sum()
        changed = nv != b or same < len(lo)
        verdict.append({"구분": g_, "행선지": dst, "변화": changed, "기본 추천": b})
        say(f"| {g_} | {dst} | {b} | {nv} | {same}/{len(lo)}" + (f" (다른 결과: {', '.join(sorted(set(lo[lo != b])))})" if same < len(lo) else "") + f" | {'**조건부로 내림**' if changed else '영향 없음'} |")
    return pd.DataFrame(verdict), lt


def write_report(summary):
    with open(os.path.join(OUT, "g3_report.md"), "w", encoding="utf-8") as f:
        f.write(f"# G3 보고서 — '같은 비율로 내린다' 가정 검증\n\n- 실행: `.venv/bin/python 정기세션/scripts/pipeline/18_exit_ratio_checks.py` / 걸린 시간 {time.time() - T0:.0f}초\n\n" + "\n".join(summary + [""] + lines) + "\n")
    print(f"\n저장: {os.path.join(OUT, 'g3_report.md')} ({time.time() - T0:.0f}초)")


if __name__ == "__main__":
    fl_ = load_flows()
    t39_ = pd.read_csv(os.path.join(OUT, "39_exit_ratio_comparison.csv"))
    cor = set(zip(t39_["경로"], t39_["요일유형"], t39_["역"]))
    de_ = pd.read_csv(os.path.join(OUT, "stage2_event_days.csv"), parse_dates=["date"])
    t1, inf = lodo(fl_, cor)
    t2 = groups_cmp(fl_, de_)
    rtd_, x_, oth_, res_ = timing(fl_)
    L_, R_, SC_ = sensitivity(fl_, t39_)
    v_, lt_ = report_sens(L_, R_, SC_)
    print(rtd_.round(3).to_string())
    print(v_.to_string())
    r9 = rtd_.set_index("요일")
    all9 = r9.loc["전체(9일)"]
    col = {k: [c for c in rtd_.columns if c.startswith(k)][0] for k in ["①", "②", "③", "④", "⑤", "⑥"]}
    pk = t1[(t1["요일유형"] == "평일") & (t1["경로"] == ROUTE9) & t1["역"].isin(["석촌", "종합운동장"])].set_index("역")
    nch = sum((set([r["등급(평상시)"], r["등급(LOO 최소)"], r["등급(LOO 최대)"]]) - {r["등급(기본)"], ""} != set()) for _, r in lt_.iterrows())
    summary = [
        "## 한 페이지 요약",
        "- **메인 추정은 바꾸지 않았다.** 11·15번 코드는 그대로 불러 입력만 교체했고, 기본 시나리오가 15번 메인 추천 12쌍과 같음을 확인했다.",
        f"- **1. 일별 안정성:** 72개 역·요일 중 이탈 비율 LOO 범위 ≥ 0.05는 2개뿐(범위 중앙값 {t1['범위'].median():.3f}). 그 2개가 모두 평일 9호선이고 같은 날(2024-05-31, 서울재즈페스티벌 돔 스테이지)이 좌우한다: 석촌 {pk.loc['석촌', '이탈비율']:.3f}({pk.loc['석촌', 'LODO_최소']:.3f}~{pk.loc['석촌', 'LODO_최대']:.3f}), 종합운동장 {pk.loc['종합운동장', '이탈비율']:.3f}({pk.loc['종합운동장', 'LODO_최소']:.3f}~{pk.loc['종합운동장', 'LODO_최대']:.3f}). 평일 추정은 3일 기반이라 불안정하다(조건부).",
        "- **2. 행사 특성별:** 표본이 작아(KSPO 외 1일, 콘서트 외 3일) **확정 불가**.",
        "- **3. 시간대 가정:** 9호선 하류 3역의 패널 퇴장 구간 비율은 역별로 OD 일 비율의 약 40~50%다(2023~24 신호일 평일 한성백제 0.008 대 0.019, 송파나루 0.009 대 0.023, 석촌 0.015 대 0.030). 9일 합계로는 0.023 대 0.075로 약 3분의 1이다. 일 OD 비율을 퇴장 구간에 그대로 쓰는 가정은 가까운 역 개찰구 하차를 과대평가한다. 환승 이탈은 패널로 볼 수 없어 **전체 경로 비율의 시간대 검증은 확정 불가**.",
        f"- **4. 27번 불일치 진단:** 같은 9일에서 OD 기점발 개찰구/E {all9[col['①']]:.3f}, 패널 일 단위 {all9[col['②']]:.3f}, OD 전체 출발 {all9[col['③']]:.3f}로 일 단위끼리는 대체로 맞고(평일 3일은 0.073 대 0.109로 차이가 더 크다), 패널 퇴장 구간만 {all9[col['④']]:.3f}(대칭 기준선 {all9[col['⑤']]:.3f})로 낮다. 판정: **주원인은 단위 차이(일 vs 퇴장 구간)**. 후보별 근거: 기준선 차이는 전체 {all9[col['④']]:.3f} 대 {all9[col['⑤']]:.3f}로 작다(주말은 0.009 대 0.019로 2배). 개찰구 집계 차이는 OD ÷ 패널 비행사일 비율이 1.000으로 **기각**. 일반 승객 섞임은 다른 역 출발 승객 변화가 {oth_:+,.0f}명(OD 전체 출발의 {oth_ / x_['OD 전체 출발 초과 하차'].sum() * 100:.0f}%)이고 방향이 양수라 주원인이 아니다(패널 17~24시 값이 {all9[col['⑥']]:.3f}로 0 근처인 것은 저녁 시간대에 평소 승객 감소가 섞일 수 있음을 뜻한다, 조건부).",
        f"- **5. 결과 민감도(가장 중요):** 12쌍 추천은 (ii) 평상시 비율과 (iii) LOO(평일 3·주말 6회) 어디서도 **바뀌지 않았다** → 이 가정은 추천 결론에 영향이 작다. 다만 추천을 좌우하는 것은 도착 모양(15번 C30)이고, 그 6건은 이미 조건부다. 링크 혼잡도 변화는 최대 평상시 {(lt_['평상시'] - lt_['기본']).abs().max():.1f}%p·LOO {max((lt_['LOO 최대'] - lt_['기본']).max(), (lt_['기본'] - lt_['LOO 최소']).max()):.1f}%p이고, 76개 링크 중 {nch}개는 위험 등급 경계를 넘으므로 그 링크의 등급은 **조건부**다(g3_link_sensitivity.csv).",
        "- **시간대 보정 영향(계산 없이 환산):** 하류 3역 이탈이 일 비율 0.07 대신 퇴장 구간 0.02라면 그 뒤 링크 f가 약 +0.05 커진다(첫 링크 증가분 28%p 기준 하류 약 +1.4%p). 메인에는 넣지 않았다.",
        "- **G5 질문:** 메인 이탈 추정을 바꿀지. 근거는 추천 불변이라 바꿀 필요가 크지 않으나, 평일 3일 불안정과 시간대 불일치는 남는다.",
    ]
    write_report(summary)
