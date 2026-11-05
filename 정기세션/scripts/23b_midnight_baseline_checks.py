# -*- coding: utf-8 -*-
"""
23b_midnight_baseline_checks.py — 23번 후속 점검 (24번 전 단계)

1. 메인 기준선 고정: 통일 기준선 × 대조군 k(모든 날, 보완 k일에는 중복 적용 안 함). 평일에서 20번 조합 ④와 비교.
2. 9호선 '00시-01시' 정의 확인 → 같은 날짜 밤의 자정 이후(5호선 '24시이후'와 같은 운행일 기준)이면 시간 라벨을 24로 바꿔
   퇴장 구간·누적 R을 다시 계산 (특히 23번에서 퇴장 피크가 23시였던 평일).
3. 퇴장 구간이 안 잡힌 행사일 점검 (공연장·수용 인원·행사 유형·시작 시각 출처별), 대형 공연장 미검출일은 날짜 오류 후보로 목록화.
   이 날들은 행사일 목록에서 빼지 않는다.
4. 지연 예측: 다항 로지스틱(확률 출력) 채택 → 행사일별 확률 저장.

기준선 정의(이 스크립트 이후 메인): "같은 요일(평일 공휴일은 일요일 집단) 비행사일·공휴일 전날 제외·±140일 중앙값
(주말은 부족 시 ±365일, 그래도 부족하면 주말 통합 참조) × 대조군(1·2·3·4·6·7호선 비환승역) 하차 보정계수 k"

실행 (프로젝트 루트에서):  python 정기세션/scripts/23b_midnight_baseline_checks.py
"""
import importlib.util
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd

T0 = time.time()
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from common.baselines import METHOD_CONTROL, METHOD_WIDE, holiday_eves  # noqa: E402
from common.control import control_series  # noqa: E402

_spec = importlib.util.spec_from_file_location("s23", os.path.join(ROOT, "scripts", "23_exit_window_delay.py"))
s23 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(s23)
s20, s19 = s23.s20, s23.s19
OUT, FIG = s23.OUT, s23.FIG
ROUTES, ORIGIN = s23.ROUTES, s23.ORIGIN
EXCL_METHODS = {METHOD_CONTROL, METHOD_WIDE}   # 전파 분석 메인에서 제외 (23번 판정 유지)
BIG_VENUES = {"KSPO DOME", "88잔디마당"}
MAIN_DEF = ("메인 기준선 = 같은 요일(평일 공휴일은 일요일 집단) 비행사일·공휴일 전날 제외·±140일 중앙값 "
            "(주말은 부족 시 ±365일, 그래도 부족하면 주말 통합 참조) × 대조군(1·2·3·4·6·7호선 비환승역) 하차 보정계수 k")


def win_sum_all(ex, code, kind, hours, d):
    """23번 win_sum과 같되 9호선 24시 버킷을 막지 않는다 (라벨 수정 후 9호선에도 24시가 있음)."""
    e = ex.get((code, kind))
    if e is None or d not in e.index:
        return np.nan
    hh = [h for h in hours if h in e.columns]
    if not hh:
        return np.nan
    v = e.loc[d, hh].to_numpy(float)
    return np.nan if np.isnan(v).any() else v.sum()


def build_panel(relabel_9_midnight):
    p5, _ = s19.load_line5_all()
    p9 = s19.load_line9_all()
    if relabel_9_midnight:   # 9호선 00~04시 → 같은 날짜 24시 버킷 (5호선 '24시이후'와 같은 정의)
        late = p9["hour"].between(0, 4)
        p9 = pd.concat([p9[~late], p9[late].assign(hour=24)])
        p9 = p9.groupby(["date", "역번호", "station_raw", "kind", "hour", "line", "station"], as_index=False)["n"].sum()
    panel = pd.concat([p5, p9], ignore_index=True)
    names = panel.drop_duplicates("역번호").set_index("역번호")["station"].to_dict()
    comb = (panel[panel["역번호"].isin([ORIGIN["5호선"], ORIGIN["9호선"]])]
            .groupby(["date", "kind", "hour"], as_index=False)["n"].sum())
    comb["역번호"], comb["station"] = "5+9", "올림픽공원(5+9)"
    return pd.concat([panel, comb], ignore_index=True), names


def main():
    lines = []
    say = lambda s="": (print(s), lines.append(s))
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    _, _, cal, ev, event_dates, timing = s23.load_all()
    ctrl, _, _ = control_series(s23.RAW, kind="하차")
    ctrl = ctrl[[h for h in s23.HOURS if h in ctrl.columns]]
    c = cal.set_index("date")
    key = c["dow"].astype(int).copy()
    key[(c["is_holiday"].astype(bool)) & (key < 5)] = 6
    dow_of = key.to_dict()
    hol_eve = holiday_eves(cal).reindex(c.index).fillna(False)
    ev_in = [d for d in event_dates if d in c.index]

    say(f"- **기준선 정의:** {MAIN_DEF}. 창 확대일·k 보완일은 전파 분석 메인에서 제외.")

    # ---------- 2-a. 9호선 00시 정의 확인 (원자료)
    p9raw = s19.load_line9_all()
    p5raw, _ = s19.load_line5_all()
    o9 = p9raw[(p9raw["역번호"] == ORIGIN["9호선"]) & (p9raw["kind"] == "승차")].pivot_table(index="date", columns="hour", values="n")
    o5 = p5raw[(p5raw["역번호"] == ORIGIN["5호선"]) & (p5raw["kind"] == "승차")].pivot_table(index="date", columns="hour", values="n")
    d0 = pd.DataFrame({"h0": o9[0], "h23": o9[23], "h24_5": o5[24]})
    evs = set(event_dates)
    d0["당일행사"] = d0.index.isin(evs)
    d0["전날행사"] = (d0.index - pd.Timedelta(days=1)).isin(evs)
    nxt = d0["h0"].shift(-1)
    say("\n## 1. 9호선 '00시-01시' 정의 확인 (올림픽공원 9호선 승차)")
    say("| 지표 | 같은 날짜 행 | 다음 날짜 행 |")
    say("|---|---|---|")
    say(f"| 5호선 '24시이후'(같은 날)와 상관 | {d0['h24_5'].corr(d0['h0']):.3f} | {d0['h24_5'].corr(nxt):.3f} |")
    say(f"| 9호선 23시(같은 날)와 상관 | {d0['h23'].corr(d0['h0']):.3f} | {d0['h23'].corr(nxt):.3f} |")
    m = lambda s: d0.loc[s, "h0"].mean()
    say(f"- 00시 평균 승차: 평소 {m(~d0['당일행사'] & ~d0['전날행사']):.1f}명, **당일 행사** {m(d0['당일행사'] & ~d0['전날행사']):.1f}명, "
        f"전날 행사 {m(d0['전날행사'] & ~d0['당일행사']):.1f}명. 요일별: 금요일 행 {d0[c.reindex(d0.index)['dow'].to_numpy() == 4]['h0'].mean():.1f}명, "
        f"토요일 행 {d0[c.reindex(d0.index)['dow'].to_numpy() == 5]['h0'].mean():.1f}명.")
    say("- **판단:** 날짜 D 행의 00시 값은 D 밤의 자정 이후(D+1 새벽 00~01시) 승차다. 같은 날 행사에서 커지고, 같은 날 5호선 '24시이후'와 "
        "상관 0.97이며, 금요일 행은 크고 토요일 행(=금요일 밤 다음 날 새벽이 아니라 토요일 밤)은 거의 0이다. 즉 '전날 막차'가 아니라 "
        "**그 날짜의 막차 시간대**이므로 날짜는 옮기지 않고 시간 라벨만 0 → 24로 바꾼다(01~04시 버킷도 24로 합산, 평균 0.4명). "
        "08번 이후 패널은 이 값을 새벽 0시로 라벨링해 저녁 분석에서 빠뜨렸다.")

    # ---------- 기준선 계산 (라벨 수정 전 / 후)
    res = {}
    for tag, relabel in [("수정 전", False), ("수정 후", True)]:
        print(f"[{tag}] 패널·기준선 계산...")
        panel, names = build_panel(relabel)
        ex_u, base_u, method = s23.unified_excess(panel, cal, event_dates, ctrl)
        wides = s23.wides_of(panel)
        ex_uk = s23.unified_k_excess(wides, base_u, method, cal, event_dates, ctrl)
        ex_4 = s23.combo4_excess(wides, cal, event_dates, ctrl) if not relabel else None
        s23.win_sum = s23.win_sum if not relabel else win_sum_all
        ew = s23.exit_windows(ex_uk, method, cal, event_dates)
        res[tag] = dict(panel=panel, names=names, ex_uk=ex_uk, ex_4=ex_4, method=method, ew=ew, win_sum=s23.win_sum)
    orig_win_sum = res["수정 전"]["win_sum"]
    names = res["수정 후"]["names"]
    segs = s20.segment_codes(names)
    method = res["수정 후"]["method"]
    meth = method.reindex(ev_in)

    # ---------- 1. 통일×k vs ④ (평일, 라벨 수정 전 — 기준선만 다름)
    s23.win_sum = orig_win_sum
    wd_days = [d for d in ev_in if dow_of[d] < 5 and not hol_eve[d]]
    say("\n## 2. 메인 기준선(통일×k) vs 20번 조합 ④ — 평일 행사일, 고정 21~23시 기점 ΔB")
    say("| 노선 | 행사일 | ④ 중앙값 | 통일×k 중앙값 | 일별 차이 중앙값 | 일별 절대 차이 중앙값 | 일치 일수(±0.5명) |")
    say("|---|---|---|---|---|---|---|")
    for line in ["9호선", "5호선"]:
        a = np.array([s23.win_sum(res["수정 전"]["ex_4"], ORIGIN[line], "승차", s23.FIXED_B, d) for d in wd_days])
        b = np.array([s23.win_sum(res["수정 전"]["ex_uk"], ORIGIN[line], "승차", s23.FIXED_B, d) for d in wd_days])
        ok = ~np.isnan(a) & ~np.isnan(b)
        dd = b[ok] - a[ok]
        say(f"| {line} | {ok.sum()} | {np.median(a[ok]):,.0f} | {np.median(b[ok]):,.0f} | {np.median(dd):+,.1f} | {np.median(np.abs(dd)):,.1f} | "
            f"{int((np.abs(dd) <= 0.5).sum())} |")
    pool_wd = [d for d in c.index if dow_of[d] < 5 and d not in evs and not hol_eve[d]]
    cmp4 = pd.concat([
        s23.propagate(res["수정 전"]["ex_4"], segs, names, wd_days, {}, "fixed", pool_wd, dow_of, "평일 ④ 고정 21~24시"),
        s23.propagate(res["수정 전"]["ex_uk"], segs, names, wd_days, {}, "fixed", pool_wd, dow_of, "평일 통일×k 고정 21~24시")])
    e4 = cmp4.groupby(["분석", "경로"], sort=False).last()["누적R"].unstack(0)
    say("- 경로 끝 누적 R (고정 21~24시): " + "; ".join(f"{r.split(' ')[0]} {r.split(' ')[1]} ④ {v.iloc[0]:.3f} / 통일×k {v.iloc[1]:.3f}"
                                                for r, v in e4.iterrows()))
    say("- 차이 원인: 통일 기준선은 평일 공휴일을 일요일 집단으로 옮기므로 평일 참조일에서 평일 공휴일이 빠지고, k의 분모(대조군 기준선)도 "
        "같은 규칙으로 만든다. 그 밖의 정의(요일별·공휴일 전날 제외·±140일·하차 k)는 ④와 같다.")

    # ---------- 2-b. 라벨 수정 효과: 퇴장 구간
    ew0, ew1 = res["수정 전"]["ew"], res["수정 후"]["ew"]
    j = ew0[["date", "weekend", "signal", "exit_start_hour", "exit_end_hour", "exit_peak_hour", "coverage"]].merge(
        ew1[["date", "signal", "exit_start_hour", "exit_end_hour", "exit_peak_hour", "coverage"]], on="date", suffixes=("_전", "_후"))
    say("\n## 3. 9호선 24시 라벨 수정 효과 — 퇴장 구간 (메인 기준선)")
    for lab, sel in [("평일", ~j["weekend"]), ("주말·공휴일", j["weekend"])]:
        g = j[sel]
        say(f"- {lab}: 퇴장 구간 확인 {int(g['signal_전'].sum())} → {int(g['signal_후'].sum())}일, 피크 시간 변경 "
            f"{int((g['exit_peak_hour_전'] != g['exit_peak_hour_후']).sum())}일, 구간 끝 변경 {int((g['exit_end_hour_전'] != g['exit_end_hour_후']).sum())}일")
    p23 = pd.read_csv(os.path.join(OUT, "23_exit_windows.csv"))
    d23 = p23[(~p23["weekend"]) & (p23["exit_peak_hour"] == 23) & p23["signal"]]["date"].tolist()
    k23 = j[j["date"].astype(str).isin(d23)]
    say(f"- 23번에서 퇴장 피크가 23시였던 평일 {len(d23)}일 (메인 기준선 수정 전 → 후):")
    say("| 날짜 | 구간(전) | 피크(전) | 덮은 비율(전) | 구간(후) | 피크(후) | 덮은 비율(후) |")
    say("|---|---|---|---|---|---|---|")
    fmt = lambda r, s: f"{int(r['exit_start_hour_' + s])}~{int(r['exit_end_hour_' + s])}시" if r["signal_" + s] else "미검출"
    for _, r in k23.sort_values("date").iterrows():
        say(f"| {r['date']} | {fmt(r, '전')} | {r['exit_peak_hour_전']:.0f}시 | {r['coverage_전']:.0%} | {fmt(r, '후')} | "
            f"{r['exit_peak_hour_후']:.0f}시 | {r['coverage_후']:.0%} |")
    sched = s23.primary_schedule(ev, timing)
    ew1 = ew1.merge(sched, on="date", how="left")
    ew1["delay_bucket"] = ew1["exit_peak_hour"] - np.floor(ew1["scheduled_end"])
    ew1["delay_hours_cont"] = (ew1["exit_peak_hour"] + 0.5) - ew1["scheduled_end"]
    ew1.loc[~ew1["signal"].astype(bool), ["delay_bucket", "delay_hours_cont"]] = np.nan
    ew1.to_csv(os.path.join(OUT, "23b_exit_windows_v2.csv"), index=False, encoding="utf-8-sig")

    # ---------- 2-c. 라벨 수정 효과: 누적 R (메인 기준선)
    s23.win_sum = win_sum_all
    windows = {pd.Timestamp(r["date"]): (int(r["exit_start_hour"]), int(r["exit_end_hour"])) for _, r in ew1[ew1["signal"].astype(bool)].iterrows()}
    win0 = {pd.Timestamp(r["date"]): (int(r["exit_start_hour"]), int(r["exit_end_hour"])) for _, r in ew0[ew0["signal"].astype(bool)].iterrows()}
    we_main = [d for d in ev_in if dow_of[d] >= 5 and meth[d] not in EXCL_METHODS]
    we_all = [d for d in ev_in if dow_of[d] >= 5]
    pool_we = [d for d in c.index if dow_of[d] >= 5 and d not in evs and method.get(d) not in EXCL_METHODS]
    sched_missing = set(pd.to_datetime(sched.loc[sched["schedule_missing"], "date"]))
    print("[전파] 부트스트랩...")
    s23.win_sum = orig_win_sum
    before = pd.concat([
        s23.propagate(res["수정 전"]["ex_uk"], segs, names, wd_days, win0, "exit", pool_wd, dow_of, "평일 메인 퇴장 구간 (라벨 수정 전)"),
        s23.propagate(res["수정 전"]["ex_uk"], segs, names, we_main, win0, "exit", pool_we, dow_of, "주말 메인 퇴장 구간 (라벨 수정 전)")])
    s23.win_sum = win_sum_all
    ex1 = res["수정 후"]["ex_uk"]
    after = pd.concat([
        s23.propagate(ex1, segs, names, wd_days, windows, "exit", pool_wd, dow_of, "평일 메인 퇴장 구간"),
        s23.propagate(ex1, segs, names, wd_days, windows, "fixed", pool_wd, dow_of, "평일 메인 고정 21~24시"),
        s23.propagate(ex1, segs, names, [d for d in wd_days if d not in sched_missing], windows, "exit", pool_wd, dow_of, "평일 메인 퇴장 구간, 일정 missing 제외"),
        s23.propagate(ex1, segs, names, we_main, windows, "exit", pool_we, dow_of, "주말 메인 퇴장 구간"),
        s23.propagate(ex1, segs, names, we_all, windows, "exit", pool_we, dow_of, "주말 퇴장 구간, 보완 기준선 날 포함 (민감도)")])
    prop = pd.concat([before, after], ignore_index=True)
    lam_rows = []
    for lab, days, pool in [("평일 메인 퇴장 구간", wd_days, pool_wd), ("주말 메인 퇴장 구간", we_main, pool_we)]:
        for line in ["9호선", "5호선"]:
            lam_rows.append({"분석": lab, "노선": line, **s23.lambda_ratio(ex1, days, windows, pool, dow_of, "exit", line)})
    lam = pd.DataFrame(lam_rows)
    lam.to_csv(os.path.join(OUT, "23b_lambda.csv"), index=False, encoding="utf-8-sig")
    lmap = {(r["분석"], r["노선"]): r["λ"] for _, r in lam.iterrows()}
    prop["λ"] = [lmap.get((a.split(",")[0], ROUTES[r][0]), np.nan) for a, r in zip(prop["분석"], prop["경로"])]
    prop["누적R/λ"] = np.where(prop["λ"] < s23.LAMBDA_OK, prop["누적R"] / prop["λ"], prop["누적R"])
    prop.to_csv(os.path.join(OUT, "23b_propagation.csv"), index=False, encoding="utf-8-sig")
    say("\n## 4. 경로 끝 누적 R — 메인 기준선, 9호선 24시 라벨 수정 전후")
    cols = list(dict.fromkeys(prop["분석"]))
    say("| 경로 | " + " | ".join(cols) + " |")
    say("|---|" + "---|" * len(cols))
    for rname in ROUTES:
        cells = []
        for a in cols:
            g = prop[(prop["분석"] == a) & (prop["경로"] == rname)]
            if g.empty:
                cells.append("-"); continue
            e = g.iloc[-1]
            sig = g[g["신호판정_Holm"] == "신호 있음"]
            cells.append(f"{e['누적R']:.3f} [{e['누적R_CI95_하']:.3f}, {e['누적R_CI95_상']:.3f}] n={int(e['행사일수'])}, 신호 {len(sig)}/{len(g)}")
        say(f"| {rname} | " + " | ".join(cells) + " |")
    say("\n| 분석 | 노선 | λ [95% CI] | 판정 |")
    say("|---|---|---|---|")
    for _, r in lam.iterrows():
        say(f"| {r['분석']} | {r['노선']} | {r['λ']:.3f} [{r['λ_CI95_하']:.3f}, {r['λ_CI95_상']:.3f}] | "
            + ("과소추정 5% 이내" if r["λ"] >= s23.LAMBDA_OK else f"β/λ 보정 (×{1 / r['λ']:.3f})") + " |")

    # ---------- 3. 퇴장 구간 미검출일 점검
    ns = ew1[~ew1["signal"].astype(bool)].copy()
    evd = ev.groupby("date").agg(공연장=("venue", lambda s: "/".join(sorted(set(s)))), 행사명=("event_name", lambda s: " / ".join(s)[:60]),
                                  수용인원=("capacity", "sum"), 행사유형=("event_type", lambda s: "/".join(sorted(set(s.dropna())))),
                                  관객수=("scale_total", lambda s: s.sum(min_count=1)))
    ns["date"] = pd.to_datetime(ns["date"])
    ns = ns.merge(evd, left_on="date", right_index=True, how="left")
    pk = res["수정 후"]["ex_uk"][("5+9", "승차")][s23.EVENING]
    ns["저녁_최대초과"] = [pk.loc[d].max() if d in pk.index else np.nan for d in ns["date"]]
    ns["전날_최대초과"] = [pk.loc[d - pd.Timedelta(days=1)].max() if d - pd.Timedelta(days=1) in pk.index else np.nan for d in ns["date"]]
    ns["다음날_최대초과"] = [pk.loc[d + pd.Timedelta(days=1)].max() if d + pd.Timedelta(days=1) in pk.index else np.nan for d in ns["date"]]
    ns["인접일_행사"] = [("전날" if d - pd.Timedelta(days=1) in evs else "") + ("다음날" if d + pd.Timedelta(days=1) in evs else "") for d in ns["date"]]
    ns["대형공연장"] = ns["공연장"].fillna("").apply(lambda v: any(b in v for b in BIG_VENUES))
    ns["날짜오류_후보"] = ns["대형공연장"] & ((ns["전날_최대초과"] > 3 * ns["저녁_최대초과"].clip(lower=100)) |
                                             (ns["다음날_최대초과"] > 3 * ns["저녁_최대초과"].clip(lower=100)))
    keep = ["date", "daytype", "공연장", "행사명", "행사유형", "수용인원", "관객수", "start_source", "reason", "저녁_최대초과",
            "전날_최대초과", "다음날_최대초과", "인접일_행사", "대형공연장", "날짜오류_후보"]
    ns[keep].sort_values("date").to_csv(os.path.join(OUT, "23b_no_signal_days.csv"), index=False, encoding="utf-8-sig")
    say(f"\n## 5. 퇴장 구간이 안 잡힌 행사일 {len(ns)}일 점검 (라벨 수정 후, 행사일 목록에서는 빼지 않음)")
    allev = ew1.merge(evd, left_on=pd.to_datetime(ew1["date"]), right_index=True, how="left")
    for col, lab in [("공연장", "공연장"), ("행사유형", "행사 유형"), ("start_source", "시작 시각 출처"), ("daytype", "요일유형")]:
        t = allev.groupby(col)["signal"].agg(["count", lambda s: int((~s.astype(bool)).sum())])
        t.columns = ["행사일", "미검출"]
        t["미검출 비율"] = t["미검출"] / t["행사일"]
        say(f"- {lab}: " + ", ".join(f"{i} {int(r['미검출'])}/{int(r['행사일'])}" for i, r in t.sort_values("미검출", ascending=False).iterrows()))
    cap_bin = pd.cut(allev["수용인원"], [0, 5000, 10000, 15000, 1e9], labels=["~5천", "5천~1만", "1만~1.5만", "1.5만~"])
    t = allev.groupby(cap_bin, observed=True)["signal"].agg(["count", lambda s: int((~s.astype(bool)).sum())])
    say("- 수용 인원 합: " + ", ".join(f"{i} {int(r.iloc[1])}/{int(r.iloc[0])}" for i, r in t.iterrows()))
    big = ns[ns["대형공연장"]].sort_values("date")
    say(f"\n### 대형 공연장(KSPO DOME·88잔디마당) 미검출 {len(big)}일 — 날짜 오류 후보 = 전날 또는 다음날 저녁 최대 초과가 당일의 3배 이상")
    say("| 날짜 | 요일유형 | 행사 | 저녁 최대 초과 | 전날 | 다음날 | 인접일 행사 | 날짜 오류 후보 |")
    say("|---|---|---|---|---|---|---|---|")
    for _, r in big.iterrows():
        say(f"| {r['date'].date()} | {r['daytype']} | {r['행사명']} | {r['저녁_최대초과']:,.0f} | {r['전날_최대초과']:,.0f} | {r['다음날_최대초과']:,.0f} | "
            f"{r['인접일_행사'] or '-'} | {'**후보**' if r['날짜오류_후보'] else ''} |")

    # ---------- 4. 지연 예측 (다항 로지스틱 채택)
    from sklearn.linear_model import LogisticRegression
    dd = ew1[ew1["signal"].astype(bool) & ew1["scheduled_end"].notna()].copy()
    dd["weekend"] = dd["weekend"].astype(bool)
    comp, _, ntr, nte = s23.delay_model(dd, say)
    dd["cls"] = dd["delay_bucket"].map(s23.delay_class)
    dd["is_kspo"] = (dd["venue"] == "KSPO DOME").astype(int)
    dd["year"] = pd.to_datetime(dd["date"]).dt.year
    X = lambda x: np.column_stack([x["scheduled_end"], x["weekend"].astype(int), x["is_kspo"]])
    tr = dd[dd["year"] < 2025]
    lr = LogisticRegression(max_iter=2000, C=1.0).fit(X(tr), tr["cls"])
    allp = ew1[ew1["scheduled_end"].notna()].copy()
    allp["weekend"] = allp["weekend"].astype(bool)
    allp["is_kspo"] = (allp["venue"] == "KSPO DOME").astype(int)
    P = lr.predict_proba(X(allp))
    out = allp[["date", "venue", "event_name", "scheduled_end", "weekend", "exit_peak_hour", "signal"]].copy()
    for i, cl in enumerate(lr.classes_):
        out[f"P(피크=예정종료버킷{cl:+d})"] = P[:, i]
    out["학습표본여부"] = pd.to_datetime(out["date"]).dt.year < 2025
    out.to_csv(os.path.join(OUT, "23b_delay_model_probs.csv"), index=False, encoding="utf-8-sig")
    say(f"\n## 6. 지연 예측 — 다항 로지스틱 채택 (라벨 수정 후 퇴장 피크, 학습 2023~2024 {ntr}일 → 2025 {nte}일)")
    say("| 모델 | 로그 손실 | Brier | 최빈 클래스 정확도 | 80% 예측집합 적중 |")
    say("|---|---|---|---|---|")
    for _, r in comp.iterrows():
        say(f"| {r['모델']} | {r['로그 손실']:.3f} | {r['Brier']:.3f} | {r['최빈 클래스 정확도(%)']:.0f}% | {r['80% 예측집합 적중(%)']:.0f}% |")
    say("- 채택: 다항 로지스틱(예정 종료 시각, 주말 여부, KSPO DOME 여부). 계수: " + "; ".join(
        f"버킷{cl:+d}: 절편 {lr.intercept_[i]:+.2f}, 종료시각 {lr.coef_[i][0]:+.2f}, 주말 {lr.coef_[i][1]:+.2f}, KSPO {lr.coef_[i][2]:+.2f}"
        for i, cl in enumerate(lr.classes_)))
    say("- 행사일별 확률은 outputs/23b_delay_model_probs.csv (2023~2024는 학습 표본 안 값이라 2단계 피처로 쓸 때는 시점 분리 필요).")

    say("\n## 7. 결론")
    pa = prop[prop["분석"] == "평일 메인 퇴장 구간"].groupby("경로").last()
    pb = prop[prop["분석"] == "평일 메인 퇴장 구간 (라벨 수정 전)"].groupby("경로").last()
    g = "9호선 강남 방면(→언주)"
    say(f"- **확정:** 9호선 '00시-01시'는 그 날짜 밤의 자정 이후 버킷이다(5호선 '24시이후'와 같은 운행일 기준). 24시로 라벨을 고치면 "
        f"평일 9호선 강남 방면 언주까지 누적 R(메인 기준선)은 {pb.loc[g, '누적R']:.3f} → {pa.loc[g, '누적R']:.3f}"
        f" [{pa.loc[g, '누적R_CI95_하']:.3f}, {pa.loc[g, '누적R_CI95_상']:.3f}]이다.")
    say("- **확정:** 메인 기준선은 이제 모든 요일에서 '통일 기준선 × k'다. 평일에서 20번 조합 ④와의 차이는 2절 표 크기(평일 공휴일 처리 차이)다.")
    say("- **조건부:** 대형 공연장 미검출일 중 '날짜 오류 후보'는 인접일에 훨씬 큰 저녁 초과가 있는 날이다. 행사 DB 날짜를 확인하기 전까지 "
        "행사일 목록에서 빼지 않는다.")
    say("- **확정 불가:** 지연 예측은 표본이 작아(2025 평가일수 표) 확률 분포가 거칠다.")
    say("\n## 8. 지시에 없어 정한 부분")
    say("- 9호선 01~04시 버킷(평균 0.4명)도 5호선 '24시이후' 정의에 맞춰 24시에 합쳤다.")
    say("- 날짜 오류 후보 기준: 대형 공연장 미검출일 중 전날 또는 다음날 저녁 최대 초과가 당일(최소 100명으로 하한)의 3배 이상.")
    say("- 라벨 수정 후 퇴장 구간 추정도 메인 기준선(통일×k)으로 했다(23번은 통일 기준선, k 없음).")
    head = (f"# 23b 보고서 — 메인 기준선 고정, 9호선 자정 이후 복구, 미검출일 점검, 지연 모델 채택\n\n"
            f"- 실행: `python 정기세션/scripts/23b_midnight_baseline_checks.py`\n- 걸린 시간: {time.time() - T0:.0f}초\n")
    with open(os.path.join(OUT, "23b_report.md"), "w", encoding="utf-8") as f:
        f.write(head + "\n" + "\n".join(lines) + "\n")
    print(f"\n저장: outputs/23b_report.md ({time.time() - T0:.0f}초)")


if __name__ == "__main__":
    main()
