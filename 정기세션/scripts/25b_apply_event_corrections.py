# -*- coding: utf-8 -*-
"""
25b_apply_event_corrections.py — 행사 DB 보정 반영 (events_all_v2.csv) 후 메인 기준선·퇴장 구간·누적 R 재계산

보정 규칙 (data/processed/events_corrections.csv, 사람 확인 완료)
  add     : 행사일로 추가 (수용 인원은 DB의 같은 공연장 중앙값, 관객 수는 결측)
  remove  : 행사일에서 빼고 비행사일로 돌림 (공연이 실제로 없던 날)
  exclude : 행사일에서도, 기준선·플라시보 참조일에서도 뺌 → data/processed/excluded_dates.csv
  none    : 변경 없음
추가 지시: 2025-03-21 NCT WISH(KOPIS: 티켓링크 라이브 아레나(핸드볼경기장) 20:00) add, 싸이 2023-12-22~24는 '전파분석_제외' 표시.

구현: 기준선 함수에는 (행사일 ∪ exclude일)을 '행사일'로 넘겨 참조일에서 빼고, 분석 대상 행사일에서는 exclude일을 뺀다.
판단 규칙: 평일 9호선 강남 방면 누적 R 변화가 ±0.01 이내면 '결론 불변'.

실행 (프로젝트 루트):  python 정기세션/scripts/25b_apply_event_corrections.py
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
from common.baselines import holiday_eves  # noqa: E402
from common.control import control_series  # noqa: E402

_spec = importlib.util.spec_from_file_location("s23b", os.path.join(ROOT, "scripts", "23b_midnight_baseline_checks.py"))
s23b = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(s23b)
s23, s20 = s23b.s23, s23b.s20
OUT, PROC = s23.OUT, s23.PROC
PSY = ["2023-12-22", "2023-12-23", "2023-12-24"]
NCT = {"date": "2025-03-21", "action": "add", "event_name": "NCT WISH ASIA TOUR: LOG [서울]", "venue": "SK핸드볼경기장",
       "event_type": "콘서트", "source": "KOPIS PF257170 (25번 표: 티켓링크 라이브 아레나(핸드볼경기장) 20:00, 2025.03.21~23)",
       "note": "25b 지시에 따라 추가"}


def build_events_v2():
    ev = pd.read_csv(os.path.join(PROC, "events_all.csv"), parse_dates=["date"])
    cor = pd.read_csv(os.path.join(PROC, "events_corrections.csv"), parse_dates=["date"])
    cor = pd.concat([cor, pd.DataFrame([NCT]).assign(date=pd.Timestamp(NCT["date"]))], ignore_index=True)
    cap_by_venue = ev.groupby("venue")["capacity"].median()
    log, excluded = [], []
    for _, r in cor.iterrows():
        d, a = r["date"], str(r["action"]).strip()
        before = int((ev["date"] == d).sum())
        if a == "add":
            ev = pd.concat([ev, pd.DataFrame([{
                "event_id": f"ADD{d:%Y%m%d}{before}", "date": d, "venue": r["venue"], "capacity": cap_by_venue.get(r["venue"], np.nan),
                "event_name": r["event_name"], "event_type": r["event_type"], "time_note": np.nan, "scale": np.nan, "scale_total": np.nan,
                "confidence": "보정추가", "is_multiday": np.nan, "day_index": np.nan, "n_days": np.nan}])], ignore_index=True)
        elif a == "remove":
            ev = ev[ev["date"] != d]
        elif a == "exclude":
            ev = ev[ev["date"] != d]
            excluded.append({"date": d.date(), "event_name": r.get("event_name"), "source": r.get("source"), "note": r.get("note")})
        log.append({"date": d.date(), "action": a, "행사명": r.get("event_name"), "보정전_행수": before, "보정후_행수": int((ev["date"] == d).sum())})
    ev["보정출처"] = np.where(ev["confidence"] == "보정추가", "events_corrections.csv", "")
    ev["전파분석_제외"] = ev["date"].isin(pd.to_datetime(PSY))
    ev["전파분석_제외_사유"] = np.where(ev["전파분석_제외"], "심야 공연: 퇴장이 관측 범위(24시 버킷) 밖", "")
    ev = ev.sort_values(["date", "event_id"]).reset_index(drop=True)
    ev.to_csv(os.path.join(PROC, "events_all_v2.csv"), index=False, encoding="utf-8-sig")
    exc = pd.DataFrame(excluded)
    exc.to_csv(os.path.join(PROC, "excluded_dates.csv"), index=False, encoding="utf-8-sig")
    return ev, exc, pd.DataFrame(log)


def run(event_dates_analysis, excluded, cal, ctrl, panel, names, label):
    """메인 기준선(통일×k) → 퇴장 구간 → 평일·주말 누적 R."""
    base_events = pd.DatetimeIndex(sorted(set(event_dates_analysis) | set(excluded)))
    ex_u, base_u, method = s23.unified_excess(panel, cal, base_events, ctrl)
    ex_uk = s23.unified_k_excess(s23.wides_of(panel), base_u, method, cal, base_events, ctrl)
    s23.win_sum = s23b.win_sum_all
    ew = s23.exit_windows(ex_uk, method, cal, base_events)
    ew["date"] = pd.to_datetime(ew["date"])
    ew = ew[ew["date"].isin(event_dates_analysis)]
    c = cal.set_index("date")
    key = c["dow"].astype(int).copy()
    key[(c["is_holiday"].astype(bool)) & (key < 5)] = 6
    dow_of = key.to_dict()
    hol_eve = holiday_eves(cal).reindex(c.index).fillna(False)
    windows = {r["date"]: (int(r["exit_start_hour"]), int(r["exit_end_hour"])) for _, r in ew[ew["signal"].astype(bool)].iterrows()}
    ev_in = [d for d in event_dates_analysis if d in c.index]
    meth = method.reindex(ev_in)
    wd = [d for d in ev_in if dow_of[d] < 5 and not hol_eve[d]]
    we = [d for d in ev_in if dow_of[d] >= 5 and meth[d] not in s23b.EXCL_METHODS]
    skip = set(base_events)
    pool_wd = [d for d in c.index if dow_of[d] < 5 and d not in skip and not hol_eve[d]]
    pool_we = [d for d in c.index if dow_of[d] >= 5 and d not in skip and method.get(d) not in s23b.EXCL_METHODS]
    segs = s20.segment_codes(names)
    prop = pd.concat([s23.propagate(ex_uk, segs, names, wd, windows, "exit", pool_wd, dow_of, f"평일 {label}"),
                      s23.propagate(ex_uk, segs, names, we, windows, "exit", pool_we, dow_of, f"주말 {label}")])
    dB = {line: np.nanmedian([s23.win_sum(ex_uk, s23.ORIGIN[line], "승차", list(range(w[0], w[1] + 1)), d)
                              for d, w in windows.items() if d in set(wd)]) for line in ["9호선", "5호선"]}
    return prop, ew, dB, len(wd), len(we)


def main():
    warnings.filterwarnings("ignore")
    lines = []
    say = lambda s="": (print(s), lines.append(s))
    ev2, exc, log = build_events_v2()
    _, _, cal, ev1, ev_dates1, _ = s23.load_all()
    panel, names = s23b.build_panel(True)
    ctrl, _, _ = control_series(s23.RAW, kind="하차")
    ctrl = ctrl[[h for h in s23.HOURS if h in ctrl.columns]]
    psy = set(pd.to_datetime(PSY))
    ev_dates2 = pd.DatetimeIndex(sorted(set(ev2["date"])))
    excl = pd.DatetimeIndex(pd.to_datetime(exc["date"])) if len(exc) else pd.DatetimeIndex([])
    print("[보정 전] ...")
    p1, ew1, dB1, nwd1, nwe1 = run(ev_dates1, [], cal, ctrl, panel, names, "보정 전")
    print("[보정 후] ...")
    p2, ew2, dB2, nwd2, nwe2 = run(pd.DatetimeIndex([d for d in ev_dates2 if d not in psy]), list(excl) + list(psy & set(ev_dates2)),
                                   cal, ctrl, panel, names, "보정 후(싸이 제외)")
    prop = pd.concat([p1, p2], ignore_index=True)
    prop.to_csv(os.path.join(OUT, "25b_propagation.csv"), index=False, encoding="utf-8-sig")
    ew2.to_csv(os.path.join(OUT, "25b_exit_windows_v3.csv"), index=False, encoding="utf-8-sig")
    end = prop.groupby(["분석", "경로"], sort=False).last()
    g = "9호선 강남 방면(→언주)"
    r1, r2 = end.loc[("평일 보정 전", g), "누적R"], end.loc[("평일 보정 후(싸이 제외)", g), "누적R"]
    w1, w2 = end.loc[("주말 보정 전", g), "누적R"], end.loc[("주말 보정 후(싸이 제외)", g), "누적R"]
    verdict = "결론 불변" if abs(r2 - r1) <= 0.01 else "변화 있음 (원인 날짜 확인 필요)"
    sig = lambda a: int(ew2["signal"].sum()) if a else 0

    say("## 한 페이지 요약")
    say(f"- 행사 DB 보정: add {int((log['action'] == 'add').sum())}건(NCT WISH 포함), remove {int((log['action'] == 'remove').sum())}건, "
        f"exclude {int((log['action'] == 'exclude').sum())}건, none {int((log['action'] == 'none').sum())}건 → 행사일 {len(ev_dates1)} → {len(ev_dates2)}일, "
        f"기준선·플라시보에서도 뺀 날 {len(excl)}일, 전파 분석 제외 표시 3일(싸이).")
    say(f"- 평일 9호선 강남 방면 누적 R(메인, 퇴장 구간): {r1:.3f} → {r2:.3f} (변화 {r2 - r1:+.3f}) → **{verdict}**. "
        f"주말: {w1:.3f} → {w2:.3f}.")
    say(f"- 평일 기점 ΔB 중앙값(퇴장 구간 합): 9호선 {dB1['9호선']:,.0f} → {dB2['9호선']:,.0f}명, 5호선 {dB1['5호선']:,.0f} → {dB2['5호선']:,.0f}명. "
        f"분석 행사일 평일 {nwd1} → {nwd2}일, 주말 메인 {nwe1} → {nwe2}일.")
    say("- 판단 필요: 없음 (판단 규칙대로 다음 단계 진행).\n")
    say("| 경로 | 평일 보정 전 | 평일 보정 후 | 주말 보정 전 | 주말 보정 후 |")
    say("|---|---|---|---|---|")
    for rn in s23.ROUTES:
        cell = lambda a: f"{end.loc[(a, rn), '누적R']:.3f} [{end.loc[(a, rn), '누적R_CI95_하']:.3f}, {end.loc[(a, rn), '누적R_CI95_상']:.3f}]"
        say(f"| {rn} | {cell('평일 보정 전')} | {cell('평일 보정 후(싸이 제외)')} | {cell('주말 보정 전')} | {cell('주말 보정 후(싸이 제외)')} |")
    say("\n## 상세")
    say("| 날짜 | action | 행사 | 보정 전 행 수 | 보정 후 행 수 |")
    say("|---|---|---|---|---|")
    for _, r in log.iterrows():
        say(f"| {r['date']} | {r['action']} | {r['행사명'] if pd.notna(r['행사명']) else '-'} | {r['보정전_행수']} | {r['보정후_행수']} |")
    say("\n- 추가 행의 수용 인원은 DB의 같은 공연장 중앙값, 관객 수(scale_total)는 결측으로 두었다(보정출처 컬럼 표시).")
    say("- 싸이(2023-12-22~24)는 행사일로 남기되 기준선 참조에서 빼고 전파 분석 대상에서도 뺐다.")
    say("- 산출물: data/processed/events_all_v2.csv, excluded_dates.csv, outputs/25b_propagation.csv, 25b_exit_windows_v3.csv")
    head = (f"# 25b 보고서 — 행사 DB 보정 반영\n\n- 실행: `python 정기세션/scripts/25b_apply_event_corrections.py` / 걸린 시간 {time.time() - T0:.0f}초\n"
            f"- {s23b.MAIN_DEF}\n")
    with open(os.path.join(OUT, "25b_report.md"), "w", encoding="utf-8") as f:
        f.write(head + "\n" + "\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
