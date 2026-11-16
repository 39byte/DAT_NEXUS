# -*- coding: utf-8 -*-
"""
22 조사일 공식 혼잡도로 급행 선택 비율 p 추정 (v10-3 P)

9호선 공식 혼잡도 휴일 시트의 조사일(2023·2024 추정용, 2025 확인용)은 모두 올림픽공원 행사일이다.
그 퇴장 칸의 (공식값 − 평소 기준값)을 열차 종류별로 구해, 40번 방식(급행 정차역 행선지의 p가 급행)으로 예측한 초과와 맞춰 p를 고른다.

- 평소 기준값(메인): 같은 휴일 시트에서 퇴장 칸 앞(18:00~18:59)과 뒤(퇴장 칸이 끝난 뒤 22:30~23:29 중 퇴장과 겹치지 않는 칸) 평균을 선형 보간.
  뒤 칸이 없는 해(2023: 퇴장 구간이 23:59까지)는 민감도 방법 값으로 대신한다(보고서에 표시).
- 평소 기준값(민감도): 같은 해 평일 시트 × 휴일/평일 비율(18:00~18:59).
- 예측: 그날 올림픽공원(5+9) 시간대별 관측 초과 승차(21번 survey_excess, 25b 정의) × 9호선 몫 × 링크 남은 비율 f × 급행/일반 몫(p) ÷ (30분 칸 열차 수 × 922) × 100,
  한 시간 초과는 두 30분 칸에 반씩(21번 A6와 같은 가정), 조사 기간 평균이므로 ÷ 조사일 수.
- 맞춤: p = 0.00~1.00(0.05 간격), 급행·일반 칸을 함께 넣은 제곱오차 합 최소. 구간 메인 = 올림픽공원~종합운동장(출발역 6개), 민감도 = 관심 구간 전체(→당산).
- 불확실성: 관측 단위는 조사 기간(해)이다(공식값은 조사일 평균이라 날짜별로 나눌 수 없음). '날짜 부트스트랩'은 추정용 조사 기간 2개(2023·2024)를 복원 추출한다.
  참고로 칸(역 × 30분 칸) 부트스트랩도 낸다(채택 규칙에는 쓰지 않음).
- 채택 규칙(고정): 95% 구간 폭 ≤ 0.3이고 2025 최적 p가 그 안 → 추정 p 메인. 아니면 0.85 유지, 방향만 보고.

실행 순서: 22 → 21(A6'가 22_p_result.json의 p로 보정) → 11·13·15(급행 몫 p = NEXUS_P_EXPRESS, 기본 22번 값).
실행 (프로젝트 루트):  python 정기세션/scripts/pipeline/22_p_from_survey.py
산출: 22_p_cells.csv, 22_p_sse.csv, 22_p_result.json, 22_report.md
"""
import importlib.util
import json
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from common import paths  # noqa: E402
from common.line9_official import OFFICIAL_CAP, read_all  # noqa: E402
from common.network import load_timetable  # noqa: E402
from common.pipeline import TT23, Params  # noqa: E402

warnings.filterwarnings("ignore")
T0 = time.time()
OUT = paths.OUT
P_GRID = np.round(np.arange(0, 1.0001, 0.05), 2)
P_MAIN_OLD = 0.85
EST_YEARS, CHK_YEAR = (2023, 2024), 2025
LEFT = (1080, 1110)                # 18:00~18:59 (퇴장 전)
RIGHT_CAND = (1350, 1380)          # 22:30~23:29 (23:30 칸은 막차라 급행 0이 많아 뺌)
lines = []


def say(s=""):
    print(s, flush=True)
    lines.append(s)


def _m21():
    sp = importlib.util.spec_from_file_location("p21", os.path.join(HERE, "21_line9_official_congestion.py"))
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


def build_cells(m21, tt23, params, long_raw):
    """조사일(휴일·평일) 퇴장 칸의 관측 초과(%p)와 p별 예측의 기초값(급행 몫 계수 a·b: 예측 = a + b·p)을 칸별로 만든다."""
    ROUTE9 = m21.ROUTE9
    se = m21.survey_events()
    ew = pd.read_csv(os.path.join(OUT, "25b_exit_windows_v3.csv"), parse_dates=["date"]).set_index("date")
    ex40 = pd.read_csv(os.path.join(OUT, "40_express_local.csv"))
    ex40 = ex40[np.isclose(ex40["p"], 0.85)]
    rho = {(r["요일유형"], r["링크"]): r["급행_비율"] / 0.85 / r["남은비율_전체"] for _, r in ex40.iterrows()}   # 남은 인원 중 급행 정차역 행선지 몫
    links = params.links[params.links["경로"] == ROUTE9].sort_values("순서")
    exp_stops = set(long_raw.loc[long_raw["열차종류"] == "급행", "역"])
    ev_days = []
    for y, (a, b) in m21.SURVEY.items():
        for dd in pd.date_range(a, b):
            day = "평일" if dd.weekday() < 5 else "휴일"
            r = se[(se["연도"] == y) & (se["요일"] == day)].iloc[0]
            if pd.Timestamp(dd).strftime("%m-%d") in str(r["행사"]):
                ev_days.append((y, day, dd, int(r["조사일 수"])))
    exc, meth = m21.survey_excess([x[2] for x in ev_days])
    # 퇴장 칸(조사 기간 안 행사일 퇴장 구간의 합집합)
    win = {}
    for y, day, dd, n in ev_days:
        w = ew.loc[dd]
        if bool(w["signal"]):
            hrs = list(range(int(w["exit_start_hour"]), int(w["exit_end_hour"]) + 1))
            win.setdefault((y, day), set()).update(h * 60 + m for h in hrs for m in (0, 30))
    # 평소 기준값
    L = long_raw[(long_raw["방향"] == "하선") & long_raw["연도"].isin([*EST_YEARS, CHK_YEAR])].copy()
    L.loc[L["혼잡도(%)"] == 0, "혼잡도(%)"] = np.nan
    val = L.set_index(["연도", "요일", "열차종류", "역", "구간시작(분)"])["혼잡도(%)"]
    rows = []
    for (y, day), slots in win.items():
        g = "평일" if day == "평일" else "주말"
        slots = sorted(slots)
        right = [s for s in RIGHT_CAND if s > max(slots)]
        for _, lk in links.iterrows():
            a_, k_ = lk["출발역"], int(lk["순서"])
            f = params.point[g][("f", ROUTE9, k_)]
            rh = rho.get((g, lk["링크"]), np.nan)
            for kind in ("급행", "일반"):
                if kind == "급행" and a_ not in exp_stops:
                    continue
                get = lambda dy, s: val.get((y, dy, kind, a_, s), np.nan)
                lv = np.nanmean([get(day, s) for s in LEFT])
                rv = np.nanmean([get(day, s) for s in right]) if right else np.nan
                lt, rt = np.mean(LEFT) + 15, (np.mean(right) + 15 if right else np.nan)
                # 민감도: 평일 × 휴일/평일 비율(18:00~18:59)
                if day == "휴일":
                    ratio = lv / np.nanmean([get("평일", s) for s in LEFT])
                for s in slots:
                    obs = get(day, s)
                    if pd.isna(obs):
                        continue
                    n_tr = m21.slot_trains(tt23, "하선", kind, day, a_, s)
                    if n_tr == 0:
                        continue
                    sc = get("평일", s) * ratio if day == "휴일" else np.nan
                    if day == "평일":       # 참고용: 행사 없는 2024 평일 같은 칸 × (2023/2024 비율, 21:00~21:59)
                        r24 = np.nanmean([get("평일", q) for q in (1260, 1290)]) / np.nanmean([val.get((2024, "평일", kind, a_, q), np.nan) for q in (1260, 1290)])
                        base_i = val.get((2024, "평일", kind, a_, s), np.nan) * r24
                        src = "2024 평일×비율"
                    elif right:
                        base_i = lv + (rv - lv) * (s + 15 - lt) / (rt - lt)
                        src = "보간"
                    else:
                        base_i = sc if day == "휴일" else np.nan
                        src = "평일×비율(뒤 칸 없음)"
                    # 예측 = Σ_d E_dh/2 × s9 × f × 몫(p) ÷ (n_tr × 922) × 100 ÷ n_days; 급행 몫 = p·ρ, 일반 몫 = 1 − p·ρ
                    tot = 0.0
                    n_days = None
                    for y2, day2, dd, nd in ev_days:
                        if (y2, day2) != (y, day):
                            continue
                        n_days = nd
                        w = ew.loc[dd]
                        if not bool(w["signal"]):
                            continue
                        h = s // 60
                        if not (int(w["exit_start_hour"]) <= h <= int(w["exit_end_hour"])):
                            continue
                        e = exc[dd].get(h, np.nan)
                        if pd.notna(e):
                            tot += e / 2
                    unit = tot * params.point[g]["share9"] * f / (n_tr * OFFICIAL_CAP) * 100 / n_days
                    a0, b0 = (0.0, unit * rh) if kind == "급행" else (unit, -unit * rh)
                    rows.append({"연도": y, "요일": day, "열차종류": kind, "출발역": a_, "순서": k_, "구간시작(분)": s, "열차 수": n_tr,
                                 "공식값(%)": obs, "평소_보간(%)": base_i, "평소_평일비율(%)": sc, "평소 출처": src,
                                 "관측 초과_메인(%p)": obs - base_i, "관측 초과_민감도(%p)": obs - sc if day == "휴일" else np.nan,
                                 "예측 a": a0, "예측 b": b0, "급행 행선지 몫 ρ": rh, "f": f})
    return pd.DataFrame(rows), ev_days, meth, win


def fit(c, col):
    c = c.dropna(subset=[col])
    sse = np.array([((c[col] - (c["예측 a"] + c["예측 b"] * p)) ** 2).sum() for p in P_GRID])
    return float(P_GRID[int(np.argmin(sse))]), sse


def main():
    m21 = _m21()
    tt23 = load_timetable(TT23)
    prev = os.environ.get("NEXUS_LINE9_EVENT_CORR")
    os.environ["NEXUS_LINE9_EVENT_CORR"] = "none"
    params = Params(n_boot=10)
    if prev is None:
        os.environ.pop("NEXUS_LINE9_EVENT_CORR")
    else:
        os.environ["NEXUS_LINE9_EVENT_CORR"] = prev
    long_raw = read_all()            # 원본 공식 혼잡도(21번 산출에 기대지 않음: 21번 A6'가 이 결과의 p를 읽는다)
    cells, ev_days, meth, win = build_cells(m21, tt23, params, long_raw)
    cells.to_csv(os.path.join(OUT, "22_p_cells.csv"), index=False, encoding="utf-8-sig")
    front = ["올림픽공원", "한성백제", "송파나루", "석촌", "석촌고분", "삼전"]
    say("## P. 조사일 공식 혼잡도로 p 추정")
    say("- 대상: 9호선 하선 휴일 시트 조사일(2023·2024 추정용, 2025 확인용, 모두 올림픽공원 행사일), 평일 2023(5일 중 1일 행사)은 참고.")
    say("| 연도 | 요일 | 행사일 | 퇴장 칸(합집합) | 평소 기준 뒤 칸 |")
    say("|---|---|---|---|---|")
    for (y, day), sl in sorted(win.items()):
        ds = [str(dd.date()) for y2, d2, dd, _ in ev_days if (y2, d2) == (y, day)]
        right = [s for s in RIGHT_CAND if s > max(sl)]
        say(f"| {y} | {day} | {', '.join(ds)} | {min(sl) // 60}:{min(sl) % 60:02d}~{(max(sl) + 29) // 60}:{(max(sl) + 29) % 60:02d} | "
            + (", ".join(f"{s // 60}:{s % 60:02d}" for s in right) if right else "없음 → 평일×비율로 대신") + " |")
    say("- 예측 식: 급행 칸 초과 = U × p × ρ, 일반 칸 초과 = U × (1 − p × ρ). U = (그날 퇴장 시간 초과 승차 ÷ 2) × 9호선 몫 × f ÷ (그 칸 그 종류 열차 수 × 922) × 100 ÷ 조사일 수, "
        "ρ = 그 링크 뒤에 남은 인원 중 급행 정차역에서 내리는 몫(40번, 31·39번 채택 이탈).")

    res, sse_rows = {}, []
    specs = [("메인", "관측 초과_메인(%p)", front), ("구간 전체", "관측 초과_메인(%p)", None), ("평소=평일×비율", "관측 초과_민감도(%p)", front)]
    say("\n**최적 p (제곱오차 최소, 급행·일반 함께)**")
    say("| 기준 | 구간 | 2023 | 2024 | 2023+2024 | 2025(확인) | 평일 2023(참고) | 칸 수(2023+2024 휴일) |")
    say("|---|---|---|---|---|---|---|---|")
    for lab, col, st in specs:
        sub = cells if st is None else cells[cells["출발역"].isin(st)]
        hol = sub[sub["요일"] == "휴일"]
        r = {}
        for key, q in [("2023", hol[hol["연도"] == 2023]), ("2024", hol[hol["연도"] == 2024]), ("2023+2024", hol[hol["연도"].isin(EST_YEARS)]),
                       ("2025", hol[hol["연도"] == CHK_YEAR]), ("평일2023", sub[(sub["요일"] == "평일") & (sub["연도"] == 2023)])]:
            if q[col].notna().sum() == 0:
                r[key] = (np.nan, None)
                continue
            p, sse = fit(q, col)
            r[key] = (p, sse)
            for pp, s in zip(P_GRID, sse):
                sse_rows.append({"기준": lab, "자료": key, "p": pp, "제곱오차 합": s})
        res[lab] = r
        say(f"| {lab} | {'올림픽공원~종합운동장' if st else '올림픽공원~당산'} | " + " | ".join(f"{r[k][0]:.2f}" if pd.notna(r[k][0]) else "-" for k in
                                                                           ["2023", "2024", "2023+2024", "2025", "평일2023"]) + f" | {int(hol[hol['연도'].isin(EST_YEARS)][col].notna().sum())} |")
    pd.DataFrame(sse_rows).to_csv(os.path.join(OUT, "22_p_sse.csv"), index=False, encoding="utf-8-sig")

    # 부트스트랩(메인)
    rng = np.random.default_rng(20261112)
    main = cells[cells["출발역"].isin(front) & (cells["요일"] == "휴일")]
    col = "관측 초과_메인(%p)"
    yb = []
    for _ in range(2000):
        ys = rng.choice(list(EST_YEARS), size=len(EST_YEARS), replace=True)
        q = pd.concat([main[main["연도"] == y] for y in ys])
        yb.append(fit(q, col)[0])
    lo, hi = np.percentile(yb, [2.5, 97.5])
    est = res["메인"]["2023+2024"][0]
    p25 = res["메인"]["2025"][0]
    cb = []
    e = main[main["연도"].isin(EST_YEARS)].dropna(subset=[col]).reset_index(drop=True)
    grp = e.groupby(["연도", "출발역", "구간시작(분)"]).ngroup()
    ng = grp.max() + 1
    for _ in range(2000):
        pick = rng.integers(0, ng, ng)
        q = pd.concat([e[grp == g] for g in pick])
        cb.append(fit(q, col)[0])
    clo, chi = np.percentile(cb, [2.5, 97.5])
    width = hi - lo
    adopt = bool(width <= 0.3 and lo <= p25 <= hi)
    say(f"\n- **추정(메인, 2023+2024): p = {est:.2f}.** 조사 기간(해) 부트스트랩 95% 구간 [{lo:.2f}, {hi:.2f}](폭 {width:.2f}; 단위가 2개라 사실상 두 해 값의 범위). "
        f"참고: 칸(연도·역·30분 칸) 부트스트랩 95% 구간 [{clo:.2f}, {chi:.2f}](칸끼리 독립이 아니라 좁게 나온다, 규칙에 쓰지 않음).")
    say(f"- 확인용 2025 최적 p = {p25:.2f}.")
    say("- **부트스트랩 단위 2개 — 구간은 참고용.** 공식값은 조사 기간 평균이라 날짜별로 나눌 수 없어, 추정용 단위가 2023·2024 조사 기간 둘뿐이다. 위 구간은 두 해 값의 범위일 뿐 통계적 신뢰구간이 아니다.")
    say(f"- **평일 근거 약함.** 추정은 휴일 조사일(해마다 2일)에서 나왔다. 평일 근거는 2023 조사 기간의 행사일 1일(5일 평균에 1/5만 섞임)뿐이고 그 최적 p는 "
        f"{res['메인']['평일2023'][0]:.2f}(참고)다. 휴일 추정을 평일에 쓰는 것은 외삽이라, 11·13·15는 평일 p를 메인 {est if adopt else P_MAIN_OLD:.2f}로 두고 시나리오 0.85를 함께 본다"
        "(평일 결론은 두 값에서 같을 때만 '견고', v10-5 Q1).")
    say(f"- **채택 규칙(고정): 폭 ≤ 0.3 {'충족' if width <= 0.3 else '미충족'}, 2025가 구간 안 {'예' if lo <= p25 <= hi else '아니오'} → "
        + (f"추정 p = {est:.2f}를 메인으로, 시나리오 {lo:.2f} / {est:.2f} / {hi:.2f}.**" if adopt else
           f"메인 0.85 유지. 추정 방향: 0.85보다 {'낮음' if est < 0.85 else '높음' if est > 0.85 else '같음'}.**"))
    # 맞춤 품질 표
    say("\n**맞춤 점검(메인 구간, 2023+2024 휴일): 열차 종류별 관측 초과 평균 대 예측 평균(%p)**")
    say("| 열차 | 칸 수 | 관측 평균 | 예측 p=0.85 | 예측 p=추정 | 예측 p=0.5 |")
    say("|---|---|---|---|---|---|")
    for kind in ("급행", "일반"):
        q = e[e["열차종류"] == kind]
        pr = lambda p: (q["예측 a"] + q["예측 b"] * p).mean()
        say(f"| {kind} | {len(q)} | {q[col].mean():+.1f} | {pr(0.85):+.1f} | {pr(est):+.1f} | {pr(0.5):+.1f} |")
    say("- 한계: 조사일이 해마다 휴일 2일뿐이고 조사 기간 평균이라 날짜별로 나눌 수 없다. 휴일 평소값은 보간(2023은 뒤 칸이 없어 평일×비율)이라 불확실하다. "
        "공식 혼잡도는 조사 방식이 공개되지 않은 30분 평균이다. 급행이 이미 붐벼서 급행을 포기하는 반응도 p 안에 섞인다(실제 행동이라 맞는 정의). "
        "급행·일반 총량(차감 총량)은 관측 초과 승차와 이탈 비율에 기대므로, 그 총량 오차가 p로 흡수될 수 있다.")
    out = {"p_est": est, "ci_year": [float(lo), float(hi)], "ci_cell": [float(clo), float(chi)], "p_2025": p25, "adopted": adopt,
           "p_main": est if adopt else P_MAIN_OLD, "scenarios": [float(lo), est, float(hi)] if adopt else [0.7, 0.85, 1.0],
           "by_spec": {k: {kk: (None if pd.isna(vv[0]) else vv[0]) for kk, vv in v.items()} for k, v in res.items()}}
    with open(os.path.join(OUT, "22_p_result.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    head = (f"# 22번 보고서 — 조사일 공식 혼잡도로 급행 선택 비율 p 추정 (v10-3 P)\n\n- 실행: `python 정기세션/scripts/pipeline/22_p_from_survey.py` / 걸린 시간 {time.time() - T0:.0f}초\n"
            "- 산출: 22_p_cells.csv(칸별 관측·예측 계수), 22_p_sse.csv(p별 제곱오차), 22_p_result.json\n")
    with open(os.path.join(OUT, "22_report.md"), "w", encoding="utf-8") as f:
        f.write(head + "\n" + "\n".join(lines) + "\n")
    print(f"저장 ({time.time() - T0:.0f}초)")


if __name__ == "__main__":
    main()
