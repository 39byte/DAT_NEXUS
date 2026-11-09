# -*- coding: utf-8 -*-
"""
01 데이터 수정: sub9 천 단위 쉼표·날짜 오기 수정과 panel_all_v2 생성(37), 행사 DB 보정 → events_all_v2(25b)

단계: 37, 25b
각 run_* 함수는 원본 스크립트 코드를 그대로 옮긴 것이다(경로만 common/paths.py 기준: 산출은 NEXUS_OUT 또는 outputs/).
실행: python 정기세션/scripts/pipeline/01_data_fix.py [단계 ...]   (단계를 빼면 이 파일의 모든 단계를 차례로)
전체 실행은 run_all.py(파일 번호 순서 = 실행 순서).
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import paths  # noqa: E402,F401

def run_37():
    """원본: scripts/37_fix_sub9_and_rerun.py 중 sub9 점검과 panel_all_v2 생성 부분(과거 산출과의 비교·재실행은 뺌)."""
    import glob
    import time
    import pandas as pd
    from common.raw_panel import build_panel_v2, fix_sub9_dates
    T0 = time.time()
    raw = paths.DATA
    rows = []
    for p in sorted(glob.glob(os.path.join(raw, "sub9_*.csv"))):
        d = pd.read_csv(p, encoding="cp949", dtype=str)
        slots = [c for c in d.columns if c.replace(" ", "")[:3].endswith("시") and "-" in c]
        v = d[slots].stack()
        comma = v.str.contains(",", na=False)
        bad = pd.to_numeric(v.str.replace(",", "", regex=False).str.strip(), errors="coerce").isna()
        dd = pd.to_datetime(d.loc[comma[comma].index.get_level_values(0), "날짜"])
        rows.append({"파일": os.path.basename(p), "시간 칸": len(v), "쉼표 칸": int(comma.sum()), "쉼표 제거 후 숫자 아님": int(bad.sum()),
                     "쉼표 기간": f"{dd.min().date()}~{dd.max().date()}" if len(dd) else "-",
                     "쉼표 역 수": int(d.loc[comma[comma].index.get_level_values(0), "역사명"].nunique()),
                     "날짜 오기 보정 행": fix_sub9_dates(d)[1]})
    rc = pd.DataFrame(rows)
    assert rc["쉼표 제거 후 숫자 아님"].sum() == 0, "sub9에 숫자가 아닌 칸(진짜 결측)이 있음 — 0으로 채우지 말고 확인"
    new = build_panel_v2(raw)
    new.to_parquet(os.path.join(paths.PROC, "panel_all_v2.parquet"), index=False)
    os.makedirs(paths.OUT, exist_ok=True)
    rc.to_csv(os.path.join(paths.OUT, "01_sub9_raw_check.csv"), index=False, encoding="utf-8-sig")
    lines = ["# 01 데이터 수정 — sub9 원자료 점검과 panel_all_v2 생성\n",
             f"- 실행: `python 정기세션/scripts/pipeline/01_data_fix.py` / 걸린 시간 {time.time() - T0:.0f}초",
             "- 산출: data/processed/panel_all_v2.parquet, 01_sub9_raw_check.csv (행사 DB 보정은 25b_report.md)\n",
             "## 한 페이지 요약",
             f"- sub9 원자료의 천 단위 쉼표 칸 {int(rc['쉼표 칸'].sum()):,}개를 숫자로 읽고(common/raw_panel.py, thousands=','), "
             f"03-21·06-21 순하차 날짜 오기 {int(rc['날짜 오기 보정 행'].sum())}행을 전날로 돌렸다(fix_sub9_dates).",
             f"- 쉼표를 지워도 숫자가 아닌 칸은 {int(rc['쉼표 제거 후 숫자 아님'].sum())}개라 결측 처리는 없다.",
             f"- panel_all_v2: {len(new):,}행, {new['station'].nunique()}개 역(올림픽공원 5+9 합산 포함), "
             f"{new['date'].min().date()}~{new['date'].max().date()}.",
             "- 수정 전후 비교 수치는 docs/DECISIONS.md에 있다.\n",
             "| 파일 | 시간 칸 | 쉼표 칸 | 쉼표 제거 후 숫자 아님 | 쉼표 기간 | 쉼표 역 수 | 날짜 오기 보정 행 |",
             "|---|---|---|---|---|---|---|"]
    lines += [f"| {r['파일']} | {r['시간 칸']:,} | {r['쉼표 칸']:,} | {r['쉼표 제거 후 숫자 아님']} | {r['쉼표 기간']} | {r['쉼표 역 수']} | "
              f"{r['날짜 오기 보정 행']} |" for _, r in rc.iterrows()]
    with open(os.path.join(paths.OUT, "01_data_fix_report.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))


def run_25b():
    """원본: scripts/25b_apply_event_corrections.py (코드 그대로)"""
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

    실행 (프로젝트 루트):  python 정기세션/scripts/pipeline/01_data_fix.py
    """
    import os
    import sys
    import time
    import warnings

    import numpy as np
    import pandas as pd

    T0 = time.time()
    ROOT = paths.ROOT
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    from common.baselines import holiday_eves  # noqa: E402
    from common.control import control_series  # noqa: E402
    from common import propagation as cprop  # noqa: E402

    OUT, PROC = cprop.OUT, cprop.PROC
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
        ex_u, base_u, method = cprop.unified_excess(panel, cal, base_events, ctrl)
        ex_uk = cprop.unified_k_excess(cprop.wides_of(panel), base_u, method, cal, base_events, ctrl)
        cprop.win_sum = cprop.win_sum_all
        ew = cprop.exit_windows(ex_uk, method, cal, base_events)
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
        we = [d for d in ev_in if dow_of[d] >= 5 and meth[d] not in cprop.EXCL_METHODS]
        skip = set(base_events)
        pool_wd = [d for d in c.index if dow_of[d] < 5 and d not in skip and not hol_eve[d]]
        pool_we = [d for d in c.index if dow_of[d] >= 5 and d not in skip and method.get(d) not in cprop.EXCL_METHODS]
        segs = cprop.segment_codes(names)
        prop = pd.concat([cprop.propagate(ex_uk, segs, names, wd, windows, "exit", pool_wd, dow_of, f"평일 {label}"),
                          cprop.propagate(ex_uk, segs, names, we, windows, "exit", pool_we, dow_of, f"주말 {label}")])
        dB = {line: np.nanmedian([cprop.win_sum(ex_uk, cprop.ORIGIN[line], "승차", list(range(w[0], w[1] + 1)), d)
                                  for d, w in windows.items() if d in set(wd)]) for line in ["9호선", "5호선"]}
        return prop, ew, dB, len(wd), len(we)


    def main():
        warnings.filterwarnings("ignore")
        lines = []
        say = lambda s="": (print(s), lines.append(s))
        ev2, exc, log = build_events_v2()
        _, _, cal, ev1, ev_dates1, _ = cprop.load_all()
        panel, names = cprop.build_panel(True)
        ctrl, _, _ = control_series(cprop.RAW, kind="하차")
        ctrl = ctrl[[h for h in cprop.HOURS if h in ctrl.columns]]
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
        for rn in cprop.ROUTES:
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
        head = (f"# 25b 보고서 — 행사 DB 보정 반영\n\n- 실행: `python 정기세션/scripts/pipeline/01_data_fix.py` / 걸린 시간 {time.time() - T0:.0f}초\n"
                f"- {cprop.MAIN_DEF}\n")
        with open(os.path.join(OUT, "25b_report.md"), "w", encoding="utf-8") as f:
            f.write(head + "\n" + "\n".join(lines) + "\n")
    main()


STEPS = {"37": run_37, "25b": run_25b}


if __name__ == "__main__":
    for k in (sys.argv[1:] or list(STEPS)):
        print(f"\n########## 01_data_fix.py : {k} ##########", flush=True)
        STEPS[k]()
