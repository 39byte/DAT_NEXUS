# -*- coding: utf-8 -*-
"""
21 9호선 공식 혼잡도 반영 (v10 A)

서울시메트로9호선 공식 혼잡도(2023~2026, 역별 30분, 6칸 922명 = 100%)를 읽어
A0 긴 형식·결측/0 점검·역명 대응, A1 방향 검증, A2 역 값 → 링크 값 대응 규칙, A3 평소 혼잡도 메인 값(2023·2024 평균)과 연도 비교·조사 기간 행사일,
A4 32번 간접 추정과 비교, A5 급행 정차역 목록 점검을 한다. 파이프라인 연결은 common/line9_official.py(스위치 NEXUS_LINE9_SOURCE·NEXUS_LINE9_CAP).

실행 (프로젝트 루트):  python 정기세션/scripts/pipeline/21_line9_official_congestion.py
입력: data/external/congestion_line9/*.xlsx, 시각표 2023·2026판, events_all_v2.csv·events_2026_holdout.csv, 32_normal_link_load.csv,
      24_link_congestion.csv, 38_study_corridor.csv
산출: 21_line9_official_long.csv, 21_zero_check.csv, 21_station_match.csv, 21_direction_check.csv, 21_year_compare.csv,
      21_survey_events.csv, 21_vs_estimate32.csv, 21_report.md
"""
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import paths  # noqa: E402
from common.line9_official import OFFICIAL_CAP, Official, corrected_long, read_all  # noqa: E402
from common.line5_official import MAIN_FILES as L5_MAIN, Official5, read_all as read5  # noqa: E402
from common.network import Network, load_timetable  # noqa: E402
from common.pipeline import DAYCODE, TT23, Params, link_train_counts  # noqa: E402

warnings.filterwarnings("ignore")
T0 = time.time()
OUT = paths.OUT
TT26 = os.path.join(paths.DATA, "external", "timetable", "서울교통공사_서울 도시철도 열차운행시각표_20260901.csv")
CORR = ["올림픽공원", "한성백제", "송파나루", "석촌", "석촌고분", "삼전", "종합운동장", "봉은사", "삼성중앙", "선정릉", "언주", "신논현", "사평",
        "고속터미널", "신반포", "구반포", "동작", "흑석", "노들", "노량진", "샛강", "여의도", "국회의사당", "당산"]   # 하선 관심 구간 역 순서
TRAIN_VENUES = ["KSPO DOME", "88잔디마당", "SK핸드볼경기장", "올림픽홀"]   # 14번과 같은 학습 공연장
lines = []


def say(s=""):
    print(s, flush=True)
    lines.append(s)


def f1(v, nd=1):
    return "-" if pd.isna(v) else f"{v:.{nd}f}"


# =============================================================
# A0
# =============================================================
def slot_trains(tt, updn, kind, day, station, slot):
    """시각표에서 그 방향·종류 열차가 그 역을 30분 칸 안에 지나는(출발) 횟수."""
    x = tt[(tt["호선"] == "9") & (tt["주중주말"] == DAYCODE["평일" if day == "평일" else "주말"]) & (tt["방향"] == {"상선": "UP", "하선": "DOWN"}[updn])
           & (tt["급행여부"] == ("1" if kind == "급행" else "0")) & (tt["역명"] == station) & tt["t"].notna()]
    m = x["t"] / 60.0
    m = np.where(m < 240, m + 1440, m)
    return int(((m >= slot) & (m < slot + 30)).sum())


def a0(d, tt23, tt26):
    say("## A0. 읽기")
    n = d.groupby(["연도", "요일"]).agg(조사기간=("조사기간", "first"), 시트=("방향", lambda s: 0), 행=("혼잡도(%)", "size")).reset_index()
    say("| 연도 | 요일 | 조사 기간(파일 1행 원문) | 값 칸 수 |")
    say("|---|---|---|---|")
    for _, r in n.iterrows():
        say(f"| {r['연도']} | {r['요일']} | {r['조사기간']} | {r['행']:,} |")
    say("- 휴일 시트에도 1행에 기준일자가 있다: 2023 11-25(토)~26(일), 2024 11-23(토)~24(일), 2025 11-22(토)~23(일). "
        "2026은 평일·휴일 시트 모두 '7.6.(월)~7.31.(금)'으로 같다(그 기간의 토·일로 본다). 지시서의 '휴일 조사 날짜가 파일에 없다'는 2023~2025에는 해당하지 않는다.")
    say("- 30분 칸: 평일 05:30~00:59(38칸), 휴일 05:30~23:59(36칸). 휴일 시트에는 자정 이후 칸이 없다.")
    # 결측·0
    blank = d[d["혼잡도(%)"].isna()]
    z = d[d["혼잡도(%)"] == 0].copy()
    term = {("하선", "일반"): "개화", ("상선", "일반"): "중앙보훈병원", ("하선", "급행"): "김포공항", ("상선", "급행"): "중앙보훈병원"}
    why = []
    for _, r in z.iterrows():
        if term[(r["방향"], r["열차종류"])] == r["역"]:
            why.append("종착역(그 방향 출발 링크 없음)")
            continue
        tt = tt23 if r["연도"] <= 2024 else tt26
        k = slot_trains(tt, r["방향"], r["열차종류"], r["요일"], r["역"], r["구간시작(분)"])
        why.append("운행 없음(시각표 0회)" if k == 0 else f"운행 있음(시각표 {k}회) → 측정 없음 의심")
    z["사유"] = why
    zc = z.assign(사유분류=z["사유"].str.replace(r"\(시각표 \d+회\)", "", regex=True))
    zc.to_csv(os.path.join(OUT, "21_zero_check.csv"), index=False, encoding="utf-8-sig")
    say(f"\n- 빈 칸(값 없음) {len(blank)}개: " + (", ".join(f"{r['연도']} {r['방향']}{r['열차종류']}({r['요일']}) {r['역']} {r['구간']}" for _, r in blank.head(14).iterrows()) or "없음"))
    say(f"- 값이 정확히 0인 칸 {len(z):,}개 (전체 {len(d):,}칸의 {len(z) / len(d) * 100:.1f}%). 시각표(2023·2024 → 2023판, 2025·2026 → 2026판; 휴일 → 토요일 SAT)와 대조한 사유:")
    t = zc.groupby(["사유분류", "연도"]).size().unstack(fill_value=0)
    say("| 사유 | " + " | ".join(str(c) for c in t.columns) + " |")
    say("|---|" + "---|" * len(t.columns))
    for i, r in t.iterrows():
        say(f"| {i} | " + " | ".join(str(v) for v in r) + " |")
    s26 = z[(z["연도"] == 2026) & (z["방향"] == "상선") & (z["열차종류"] == "급행") & (z["요일"] == "휴일") & (z["구간시작(분)"] >= 1380)]
    say(f"- 2026 상선급행(휴일) 23시대 0: {len(s26)}칸 — " + ", ".join(f"{r['역']} {r['구간']} [{r['사유']}]" for _, r in s26.iterrows()) + ".")
    ins = zc[zc["사유분류"].str.startswith("운행 있음")]
    say(f"- '운행 있음인데 0' {len(ins)}칸은 주로 " + ", ".join(f"{k} {v}칸" for k, v in ins.groupby(["방향", "열차종류"]).size().sort_values(ascending=False).head(4).items())
        + ". 대부분 첫차·막차 칸(05:30, 23:30, 00:30)이다(21_zero_check.csv).")
    say("- **판단: 0은 결측으로 둔다.** 근거: (1) 0의 대부분은 종착역의 출발 방향이나 시각표상 그 칸에 해당 열차가 없는 칸(운행 없음)이다. "
        "(2) 열차가 다니는 칸의 정확한 0은 승객이 한 명만 있어도 나올 수 없으므로 측정 없음으로 본다. 결측은 채우지 않고, 쓰는 곳에서 결측으로 드러낸다.")
    # 역명 대응
    tt9 = set(tt23.loc[tt23["호선"] == "9", "역명"]) | set(tt26.loc[tt26["호선"] == "9", "역명"])
    m = d.drop_duplicates("역_원문")[["역_원문", "역"]].assign(시각표_대응=lambda x: x["역"].isin(tt9))
    m.to_csv(os.path.join(OUT, "21_station_match.csv"), index=False, encoding="utf-8-sig")
    bad = m[~m["시각표_대응"]]
    say(f"- 역명 대응(common.network.norm_name): 공식 {len(m)}개 역 중 시각표 9호선 역명과 대응 {int(m['시각표_대응'].sum())}개, 대응 안 됨 {len(bad)}개"
        + (": " + ", ".join(bad["역_원문"]) if len(bad) else "") + " (21_station_match.csv).")


# =============================================================
# A1
# =============================================================
def a1(d):
    say("\n## A1. 방향 검증 (하선 = 강남 방면 = 시각표 DOWN, 중앙보훈병원 → 개화)")
    say("- 9호선 역 순서(서→동): 개화 … 당산 … 노량진 … 고속터미널 … 종합운동장 … 석촌 … 올림픽공원 … 중앙보훈병원. 올림픽공원에서 강남(한성백제·석촌) 쪽은 서쪽 = 개화 방향이다.")
    x = d.copy()
    x.loc[x["혼잡도(%)"] == 0, "혼잡도(%)"] = np.nan
    am = x[(x["요일"] == "평일") & x["구간시작(분)"].between(420, 539)]
    st = ["당산", "노량진", "고속터미널", "종합운동장", "석촌", "올림픽공원"]
    t = am.groupby(["방향", "열차종류", "역"])["혼잡도(%)"].mean().unstack("역")[st]
    say("\n**(a) 평일 아침 07:00~08:59 평균 혼잡도(%), 네 해 평균**")
    say("| 방향 | 열차 | " + " | ".join(st) + " | 당산 ÷ 종합운동장 |")
    say("|---|---|" + "---|" * (len(st) + 1))
    rows = []
    for (u, k), r in t.iterrows():
        ratio = r["당산"] / r["종합운동장"]
        rows.append({"근거": "(a) 아침 07~09시", "방향": u, "열차종류": k, **{s: r[s] for s in st}, "당산/종합운동장": ratio})
        say(f"| {u} | {k} | " + " | ".join(f1(r[s], 0) for s in st) + f" | {ratio:.2f} |")
    up_ok = (t.loc["상선"]["당산"] > t.loc["상선"]["종합운동장"]).all()
    dn_ok = (t.loc["하선"]["노량진"] > t.loc["하선"]["당산"]).all() and (t.loc["하선"]["종합운동장"] > t.loc["하선"]["올림픽공원"]).all()
    a_ok = bool(up_ok and dn_ok)
    say(f"- 상선은 당산·노량진에서 높고 종합운동장 이후 낮다(김포·가양에서 타서 여의도·강남에서 내림 = 동쪽으로 가는 흐름). "
        f"하선은 올림픽공원 → 석촌 → 종합운동장 → 노량진으로 갈수록 커지고 여의도를 지난 당산에서 줄어든다(송파에서 타서 강남·여의도에서 내림 = 서쪽으로 가는 흐름). "
        f"→ **(a) 하선 = 서쪽(개화) 방향 = 올림픽공원에서 강남 방면을 지지: {'예' if a_ok else '아니오'}.**")
    # (b) 32번 링크 부하(31번 망 배정)와의 방향 비대칭 상관
    nl = pd.read_csv(os.path.join(OUT, "32_normal_link_load.csv"))
    nl = nl[(nl["호선"] == 9) & (nl["요일유형"] == "평일") & (nl["시간"] == 22)]
    est = nl.groupby(["방향", "출발역"])["일_통과인원"].first()
    order = x[(x["방향"] == "상선") & (x["열차종류"] == "일반")].drop_duplicates("역").sort_values("시트순서")["역"].tolist()
    mid = order[1:-1]
    say("\n**(b) 32번 평상시 링크 부하(평소 일 OD를 31번 망에 배정, 시각표 방향 표기)와 공식 값의 방향 비대칭 상관**")
    say("- 역마다 공식 (하선 − 상선) 혼잡도와 32번 (DOWN − UP) 링크 일 통과 인원을 비교했다(양 끝 종착역 제외 36개 역, 일반 열차, 평일, 2023·2024). "
        "레벨 상관은 도심 구간이 두 방향 모두 높아 방향을 가르지 못하므로 비대칭(차이)으로 본다.")
    say("| 공식 값 시간 창 | 가정 | 비대칭 상관 | 부호 일치 비율 |")
    say("|---|---|---|---|")
    b_rows = {}
    for lab, win in [("하루 전체(05:30~00:59)", (330, 1499)), ("저녁 20:00~23:59(참고)", (1200, 1439))]:
        ev = x[(x["요일"] == "평일") & x["구간시작(분)"].between(*win) & (x["열차종류"] == "일반") & x["연도"].isin([2023, 2024])]
        off = ev.groupby(["방향", "역"])["혼잡도(%)"].mean()
        A = off["하선"].reindex(mid) - off["상선"].reindex(mid)
        for hyp, (p, q) in {"하선 = DOWN": ("DOWN", "UP"), "하선 = UP": ("UP", "DOWN")}.items():
            B = est[p].reindex(mid) - est[q].reindex(mid)
            k = A.notna() & B.notna()
            r_, s_ = A[k].corr(B[k]), float((np.sign(A[k]) == np.sign(B[k])).mean())
            b_rows[(lab, hyp)] = (r_, s_)
            rows.append({"근거": f"(b) {lab}", "방향": hyp, "비대칭 상관": r_, "부호 일치": s_, "역 수": int(k.sum())})
            say(f"| {lab} | {hyp} | {r_:+.2f} | {s_ * 100:.0f}% |")
    b_ok = b_rows[("하루 전체(05:30~00:59)", "하선 = DOWN")][0] > 0
    say("- 32번 시간 부하는 '일 통과 인원 × 시간대 비율(방향 공통)'이라 시간대별 방향 정보가 없다. 그래서 일 단위 32번 값은 하루 전체 공식 값과 비교하는 것이 맞다(메인). "
        "저녁 창은 퇴근 귀가 흐름이 아침과 반대라 일 단위 비대칭과 부호가 뒤집히는 것이 자연스럽다(참고).")
    say(f"- → **(b) 하루 전체 기준 '하선 = DOWN' 비대칭 상관 {b_rows[('하루 전체(05:30~00:59)', '하선 = DOWN')][0]:+.2f}"
        f"(부호 일치 {b_rows[('하루 전체(05:30~00:59)', '하선 = DOWN')][1] * 100:.0f}%), 지지: {'예' if b_ok else '아니오'}.** 상관 크기는 중간이다.")
    # (c) 종착역 0
    z = d[d["혼잡도(%)"] == 0]
    c_tab = {(u, k, s): (z[(z["방향"] == u) & (z["열차종류"] == k) & (z["역"] == s)].shape[0], d[(d["방향"] == u) & (d["열차종류"] == k) & (d["역"] == s)].shape[0])
             for u, k, s in [("하선", "일반", "개화"), ("상선", "일반", "중앙보훈병원"), ("상선", "일반", "개화"), ("하선", "일반", "중앙보훈병원"),
                             ("하선", "급행", "김포공항"), ("상선", "급행", "김포공항")]}
    say("\n**(c) 추가 근거: 종착역 값** (역 값이 '그 역을 출발하는 열차'의 값이면, 그 방향의 종착역은 늘 0이어야 한다)")
    say("| 방향 | 열차 | 역 | 0인 칸 / 전체 칸 |")
    say("|---|---|---|---|")
    for (u, k, s), (a_, b_) in c_tab.items():
        say(f"| {u} | {k} | {s} | {a_} / {b_} |")
        rows.append({"근거": "(c) 종착역 0", "방향": u, "열차종류": k, "역": s, "0칸": a_, "전체칸": b_})
    say("- 하선 개화·하선급행 김포공항·상선 중앙보훈병원이 (거의) 늘 0이다 → 하선의 종착역은 개화(급행은 김포공항)다. 즉 하선 = 중앙보훈병원 → 개화 = 시각표 DOWN.")
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "21_direction_check.csv"), index=False, encoding="utf-8-sig")
    verdict = a_ok or b_ok
    say(f"\n- **A1 판정: (a) {'지지' if a_ok else '불지지'}, (b) {'지지' if b_ok else '불지지'}, (c) 지지 → 하선 = 강남 방면(시각표 DOWN) 유지. [정지] 조건(둘 다 불지지)에 해당하지 {'않는다' if verdict else '한다'}.**")
    return verdict


# =============================================================
# A2 · A3
# =============================================================
def a2(offm, offa):
    say("\n## A2. 역 값 → 링크 값 대응 규칙")
    say("- **완행(일반):** 링크 a→b(인접 역)의 값 = 역 a의 공식 값(출발역 기준, 메인). 민감도 = (a 값 + b 값) ÷ 2.")
    say("- **급행:** 급행 정차역 s에서 다음 급행 정차역 s'까지의 모든 링크(사이 통과역 포함)에 s의 급행 값(메인). 민감도 = (s 값 + s' 값) ÷ 2. 급행은 사이 역에서 타고 내리지 않기 때문이다.")
    say("- **30분 칸:** 열차가 그 링크의 출발역을 떠나는 시각이 속한 칸. 시간 단위(11·13번)는 그 시간 두 칸의 평균.")
    say("- **값 0·빈 칸:** 결측(A0). 결측 칸을 쓰는 링크는 평소 값 없음으로 둔다.")
    say("- 예시(평일 22:00~22:29, 2023·2024 평균, 하선):")
    say("| 링크 | 완행 출발역 기준 | 완행 앞뒤 평균 | 급행 출발역 기준 | 급행 앞뒤 평균 |")
    say("|---|---|---|---|---|")
    for a, b in zip(CORR[:8], CORR[1:9]):
        say(f"| {a}→{b} | {f1(offm.pct('평일', a, b, 1320, '완행'))} | {f1(offa.pct('평일', a, b, 1320, '완행'))} | "
            f"{f1(offm.pct('평일', a, b, 1320, '급행'))} | {f1(offa.pct('평일', a, b, 1320, '급행'))} |")
    say("- 메인과 민감도의 차이가 최종 추천을 바꾸는지는 D에서 본다.")


def survey_events():
    e = pd.read_csv(os.path.join(paths.PROC, "events_all_v2.csv"), parse_dates=["date"])
    h = pd.read_csv(os.path.join(paths.PROC, "events_2026_holdout.csv"), parse_dates=["date"])
    h = h[h["venue"].isin(TRAIN_VENUES)]
    periods = {2023: ("2023-11-20", "2023-11-24", "2023-11-25", "2023-11-26"), 2024: ("2024-11-18", "2024-11-22", "2024-11-23", "2024-11-24"),
               2025: ("2025-11-17", "2025-11-21", "2025-11-22", "2025-11-23"), 2026: ("2026-07-06", "2026-07-31", "2026-07-06", "2026-07-31")}
    cal = pd.concat([pd.read_csv(os.path.join(paths.PROC, f), parse_dates=["date"]) for f in ["calendar.csv", "calendar_2026.csv"]])
    hol = set(cal.loc[cal.get("is_holiday", pd.Series(False, index=cal.index)).astype(bool), "date"]) if "is_holiday" in cal.columns else set()
    rows = []
    for y, (w0, w1, h0, h1) in periods.items():
        for day, (a, b) in [("평일", (w0, w1)), ("휴일", (h0, h1))]:
            ds = pd.date_range(a, b)
            ds = [x for x in ds if (x.weekday() < 5 and x not in hol)] if day == "평일" else [x for x in ds if (x.weekday() >= 5 or x in hol)]
            src = e if y <= 2025 else h
            ev = src[src["date"].isin(ds)]
            evd = sorted(ev["date"].unique())
            names = "; ".join(f"{pd.Timestamp(dd).strftime('%m-%d')} " + ", ".join(sorted(set(f"{r['venue']} {str(r['event_name'])[:24]}"
                              + (f" (종료 {r['scheduled_end']:.1f}시)" if 'scheduled_end' in r and pd.notna(r.get('scheduled_end')) else "")
                              for _, r in ev[ev['date'] == dd].iterrows()))) for dd in evd)
            rows.append({"연도": y, "요일": day, "조사일 수": len(ds), "행사일 수": len(evd), "행사일 비율": len(evd) / len(ds) if ds else np.nan, "행사": names})
    return pd.DataFrame(rows)


def a3(d, offs, offm):
    say("\n## A3. 평소 혼잡도 메인 값과 연도 비교")
    say("- **메인 = 2023·2024 두 해 평균**(분석·학습 기간, 시각표 2023판과 같은 시기). 2025·2026은 비교만 한다. 두 해 중 한 해만 값이 있으면 그 해 값(결측을 0으로 채우지 않음).")
    rows = []
    for lab, g, slots in [("평일 22시", "평일", (1320, 1350)), ("주말 20시", "주말", (1200, 1230))]:
        for yk, o in offs.items():
            for sl in slots:
                lo, ex = o.pct(g, "올림픽공원", "한성백제", sl, "완행"), o.pct(g, "올림픽공원", "한성백제", sl, "급행")
                rows.append({"시나리오": lab, "연도": yk, "30분 칸": f"{sl // 60:02d}:{sl % 60:02d}", "첫 링크 완행(%)": lo, "첫 링크 급행(%)": ex, "m = 급행/완행": ex / lo if lo else np.nan})
    yc = pd.DataFrame(rows)
    say("\n**연도별 첫 링크(올림픽공원→한성백제, 하선) 값과 m**")
    say("| 시나리오 | 30분 칸 | " + " | ".join(f"{y} 완행 / 급행 / m" for y in offs) + " |")
    say("|---|---|" + "---|" * len(offs))
    for (s, sl), g in yc.groupby(["시나리오", "30분 칸"], sort=False):
        say(f"| {s} | {sl} | " + " | ".join(f"{f1(r['첫 링크 완행(%)'])} / {f1(r['첫 링크 급행(%)'])} / {f1(r['m = 급행/완행'], 2)}" for _, r in g.iterrows()) + " |")
    # 급행 정차역별 m
    st = ["올림픽공원", "석촌", "종합운동장", "봉은사", "선정릉", "신논현", "고속터미널", "동작", "노량진", "여의도", "당산"]
    mrows = []
    for yk, o in offs.items():
        for g, sl in [("평일", 1320), ("주말", 1200)]:
            day = "평일" if g == "평일" else "휴일"
            for s in st:
                lo = o.v.get(("하선", "일반", day, s, sl), np.nan)
                ex = o.v.get(("하선", "급행", day, s, sl), np.nan)
                mrows.append({"연도": yk, "요일": g, "칸": f"{sl // 60}:00", "역": s, "일반": lo, "급행": ex, "m": ex / lo if lo else np.nan})
    mt = pd.DataFrame(mrows)
    yc.to_csv(os.path.join(OUT, "21_year_compare.csv"), index=False, encoding="utf-8-sig")
    mt.to_csv(os.path.join(OUT, "21_express_ratio_by_station.csv"), index=False, encoding="utf-8-sig")
    say("\n**급행 정차역별 하선 m(급행 ÷ 일반), 평일 22:00~22:29 칸**")
    piv = mt[mt["요일"] == "평일"].pivot_table(index="연도", columns="역", values="m", sort=False)[st]
    say("| 연도 | " + " | ".join(st) + " |")
    say("|---|" + "---|" * len(st))
    for y, r in piv.iterrows():
        say(f"| {y} | " + " | ".join(f1(r[s], 2) for s in st) + " |")
    g26 = mt[(mt["연도"] == 2026) & (mt["요일"] == "평일")].set_index("역")
    say(f"- 지시서의 2026 사전 확인값(올림픽공원 1.23, 석촌 1.48, 종합운동장 2.14, 신논현 2.10, 고속터미널 2.36, 노량진 3.19)과 비교: 이 표 2026 = "
        + ", ".join(f"{s} {g26.loc[s, 'm']:.2f}" for s in ["올림픽공원", "석촌", "종합운동장", "신논현", "고속터미널", "노량진"]) + ".")
    gx = mt[(mt["연도"] == "main") & (mt["요일"] == "평일")].set_index("역")
    say(f"- 메인(2023·2024) 평일 22시 칸 고속터미널 급행 {f1(gx.loc['고속터미널', '급행'], 0)}%, 노량진 급행 {f1(gx.loc['노량진', '급행'], 0)}%, 일반 {f1(gx.loc['고속터미널', '일반'], 0)}%·{f1(gx.loc['노량진', '일반'], 0)}%. "
        "급행/일반 비율 m은 정차역마다 1.2~3배로 다르다: 이전의 '모든 구간 m = 1.0(메인)·1.3(민감도)' 가정은 실측과 맞지 않았다.")
    # 조사 기간 행사일
    se = survey_events()
    lc = pd.read_csv(os.path.join(OUT, "24_link_congestion.csv"))
    lc = lc[(lc["경로"] == "9호선 강남 방면(→언주)") & (lc["구간"].str.startswith("한성백제~석촌"))].set_index("요일")
    dC = {"평일": float(lc.loc["평일", "ΔC_개찰구반영(%p)"]) * 960 / OFFICIAL_CAP, "휴일": float(lc.loc["주말", "ΔC_개찰구반영(%p)"]) * 960 / OFFICIAL_CAP}
    pk = {"평일": int(lc.loc["평일", "피크시간"]), "휴일": int(lc.loc["주말", "피크시간"])}
    se["피크시간"] = se["요일"].map(pk)
    se["행사일 평균 초과(%p, 922명 기준)"] = se["요일"].map(dC)
    se["평소값 부풀림 상한(%p)"] = se["행사일 비율"] * se["행사일 평균 초과(%p, 922명 기준)"]
    se.to_csv(os.path.join(OUT, "21_survey_events.csv"), index=False, encoding="utf-8-sig")
    say("\n**조사 기간 중 올림픽공원 행사일** (2023~2025: events_all_v2.csv, 2026: events_2026_holdout.csv의 학습 공연장 4곳)")
    say("| 연도 | 요일 | 조사일 | 행사일 | 비율 | 부풀림 상한(피크 시간, %p) | 행사 |")
    say("|---|---|---|---|---|---|---|")
    for _, r in se.iterrows():
        say(f"| {r['연도']} | {r['요일']} | {r['조사일 수']} | {r['행사일 수']} | {r['행사일 비율'] * 100:.0f}% | +{r['평소값 부풀림 상한(%p)']:.1f} ({r['피크시간']}시) | {r['행사'] or '-'} |")
    say(f"- 상한 = 행사일 수 ÷ 조사일 수 × 행사일 피크 시간 첫 구간 평균 초과(24번 관측 ΔC, 평일 22시 {dC['평일']:.1f}%p·주말 20시 {dC['휴일']:.1f}%p, 960명 → 922명 기준 환산). "
        "1단계 값(평일 22시 승차 초과 +3,010명/h)과 같은 계열의 패널 관측이다. 보정하지 않고 크기만 보고한다.")
    say("- **휴일 시트는 네 해 모두 조사일 전부가 행사일이다**(2023 NCT 127, 2024 조용필, 2025 임영웅, 2026 7월 주말 KSPO DOME·올림픽홀 공연). "
        "실제로 휴일 하선 올림픽공원·한성백제의 20:00~21:29 칸이 앞뒤 칸보다 크게 튄다(예: 2024 급행 올림픽공원 20:30 칸 "
        f"{f1(offs[2024].v.get(('하선', '급행', '휴일', '올림픽공원', 1230)), 0)}% vs 18:30 칸 {f1(offs[2024].v.get(('하선', '급행', '휴일', '올림픽공원', 1110)), 0)}%). "
        "**주말 평소값(메인 2023·2024 평균)에는 행사 인파가 섞여 있어, 주말 20시 시나리오에서 행사 증가분을 더하면 일부가 이중으로 들어간다.** 크기는 상한 표와 같다.")
    r26 = se[(se["연도"] == 2026) & (se["요일"] == "평일")].iloc[0]
    say(f"- 2026(7월 4주) 평일 {r26['조사일 수']}일(공휴일 제외) 중 행사일 {r26['행사일 수']}일. 2026 평일 22:00~22:59 칸 첫 링크 값이 2023·2024보다 높은 것은 이 행사일 섞임과 계절(7월) 차이가 겹친 결과일 수 있다(구분 불가).")
    say("- 휴일 시트는 주말 시나리오(20시)에 쓴다. 휴일 조사 날짜는 2023~2025는 파일에 있고(위), 2026은 기간만 있다.")
    return se


# =============================================================
# A4
# =============================================================
def a4(offm, tt):
    say("\n## A4. 32번 간접 추정과 비교 (하선 관심 구간 올림픽공원 → 당산)")
    nl = pd.read_csv(os.path.join(OUT, "32_normal_link_load.csv"))
    nl = nl[(nl["호선"] == 9) & (nl["방향"] == "DOWN")]
    cnt = {}
    for g in ["평일", "주말"]:
        net = Network(tt, DAYCODE[g])
        for (line, a, b, h, e), v in link_train_counts(tt, net, DAYCODE[g], lines=("9",)).items():
            cnt[(g, a, b, h, "급행" if e == "1" else "완행")] = v
    rows = []
    for g, hours in [("평일", [21, 22, 23]), ("주말", [19, 20, 21])]:
        for a, b in zip(CORR[:-1], CORR[1:]):
            for h in hours:
                ne, nl_ = cnt.get((g, a, b, h, "급행"), 0), cnt.get((g, a, b, h, "완행"), 0)
                ce, cl = offm.hour_pct(g, a, b, h, "급행"), offm.hour_pct(g, a, b, h, "완행")
                w = [(ce, ne), (cl, nl_)]
                w = [(c, n) for c, n in w if n > 0 and not np.isnan(c)]
                off = sum(c * n for c, n in w) / sum(n for _, n in w) if w else np.nan
                r = nl[(nl["요일유형"] == g) & (nl["출발역"] == a) & (nl["도착역"] == b) & (nl["시간"] == h)]
                est = float(r["평상시_혼잡도(%)"].iloc[0]) * 960 / OFFICIAL_CAP if len(r) else np.nan
                rows.append({"요일유형": g, "시간": h, "링크": f"{a}→{b}", "급행 열차": ne, "완행 열차": nl_, "공식 급행(%)": ce, "공식 완행(%)": cl,
                             "공식 가중(%)": off, "32번 추정(%, 922명 환산)": est, "차이(%p, 추정−공식)": est - off, "비율(추정/공식)": est / off if off else np.nan})
    v = pd.DataFrame(rows)
    v.to_csv(os.path.join(OUT, "21_vs_estimate32.csv"), index=False, encoding="utf-8-sig")
    say("- 공식 값 = 2023·2024 평균, 그 시간 두 30분 칸 평균, 일반·급행을 그 시간 링크 통과 열차 수(2023판 시각표)로 가중 평균. 32번 값은 960명 기준을 922명 기준으로 환산(× 960/922).")
    say("- 32번은 20~23시만 있어 주말 19시는 비교할 수 없다.")
    say("| 요일 | 시간 | 링크 수 | MAE(%p) | 차이 중앙값(%p) | 비율 중앙값 [10~90%] | 상관 |")
    say("|---|---|---|---|---|---|---|")
    for (g, h), x in v.groupby(["요일유형", "시간"], sort=False):
        x = x.dropna(subset=["공식 가중(%)", "32번 추정(%, 922명 환산)"])
        if not len(x):
            say(f"| {g} | {h} | 0 | - | - | - | - |")
            continue
        say(f"| {g} | {h} | {len(x)} | {x['차이(%p, 추정−공식)'].abs().mean():.1f} | {x['차이(%p, 추정−공식)'].median():+.1f} | "
            f"{x['비율(추정/공식)'].median():.2f} [{x['비율(추정/공식)'].quantile(.1):.2f}~{x['비율(추정/공식)'].quantile(.9):.2f}] | "
            f"{x['공식 가중(%)'].corr(x['32번 추정(%, 922명 환산)']):.2f} |")
    vv = v.dropna(subset=["공식 가중(%)", "32번 추정(%, 922명 환산)"])
    say(f"- 전체 MAE {vv['차이(%p, 추정−공식)'].abs().mean():.1f}%p, 비율 중앙값 {vv['비율(추정/공식)'].median():.2f}.")
    say("- 크게 틀린 곳(차이 절댓값 상위 8개):")
    say("| 요일 | 시간 | 링크 | 32번 추정 | 공식 가중 | 차이 |")
    say("|---|---|---|---|---|---|")
    for _, r in vv.reindex(vv["차이(%p, 추정−공식)"].abs().sort_values(ascending=False).index).head(8).iterrows():
        say(f"| {r['요일유형']} | {r['시간']} | {r['링크']} | {r['32번 추정(%, 922명 환산)']:.0f}% | {r['공식 가중(%)']:.0f}% | {r['차이(%p, 추정−공식)']:+.0f}%p |")
    seg = vv.assign(구간=np.where(vv["링크"].str.split("→").str[0].isin(CORR[:7]), "올림픽공원~종합운동장(송파)",
                               np.where(vv["링크"].str.split("→").str[0].isin(CORR[7:14]), "봉은사~고속터미널(강남)", "신반포~당산(동작·여의도)")))
    t = seg.groupby(["요일유형", "구간"], sort=False)["차이(%p, 추정−공식)"].mean().unstack()
    say("- 구간별 평균 차이(%p, 추정 − 공식): " + "; ".join(f"{g} " + ", ".join(f"{c} {r[c]:+.0f}" for c in t.columns if pd.notna(r[c])) for g, r in t.iterrows()) + ".")
    return v


# =============================================================
# A5
# =============================================================
def a5(tt23, tt26, offm):
    say("\n## A5. 파이프라인 연결")
    sat23 = set(tt23[(tt23["호선"] == "9") & (tt23["급행여부"] == "1") & (tt23["주중주말"] == "SAT")]["역명"])
    day26 = set(tt26[(tt26["호선"] == "9") & (tt26["급행여부"] == "1") & (tt26["주중주말"] == "DAY")]["역명"])
    day23 = set(tt23[(tt23["호선"] == "9") & (tt23["급행여부"] == "1") & (tt23["주중주말"] == "DAY")]["역명"])
    off = set(offm.exp_stops)
    say("- **급행 정차역 목록 점검:**")
    say(f"  - 2023판 평일(DAY) 급행 행: {len(day23)}개 역(통과역까지 시각이 있어 정차역 목록으로 쓸 수 없음, 15번 주석과 같음).")
    say(f"  - 2023판 토요일(SAT) 급행 행(건너뛰기 행 = 정차역만): {len(sat23)}개 — {', '.join(sorted(sat23))}")
    say(f"  - 2026판 평일 급행 행: {len(day26)}개. 공식 혼잡도 급행 시트: {len(off)}개.")
    same = sat23 == day26 == off
    say(f"  - 세 목록이 {'같다' if same else '다르다'}" + ("" if same else f" (2023판 SAT만: {sorted(sat23 - day26)}, 2026판만: {sorted(day26 - sat23)}, 공식만: {sorted(off - day26)})")
        + ". " + ("2023판 기준으로 맞출 필요가 없다(15번은 2026판 목록을 그대로 쓴다)." if same else "2023판(SAT) 목록으로 맞춘다."))
    say("- **함수:** `common/line9_official.py`의 `normal_load(요일유형, 출발역, 도착역, 열차 출발 시각(분), 열차종류)` → 열차 한 대의 평소 탑승 인원(명) = 공식 혼잡도(%) × 922 ÷ 100. "
        "시간 단위는 `Official.hour_pct`(두 30분 칸 평균). 급행·완행 값을 각각 직접 쓰므로 m 가정은 없다(m은 보고용 파생값).")
    say("- **스위치:** `NEXUS_LINE9_SOURCE=official|estimate32`(기본 official), `NEXUS_LINE9_CAP=922|960`(기본 922). `common/pipeline.py`의 `CAP['9']`는 이 스위치 값을 읽는다. "
        "민감도용 `NEXUS_LINE9_YEAR=main|2025|2026`, `NEXUS_LINE9_RULE=dep|avg`도 같은 방식으로 둔다. estimate32·960이면 이전(v9) 계산 경로를 그대로 탄다.")
    say("- **5호선:** 바꾸지 않는다(정원 1,280명, 평소 값은 지금처럼 32번 산출을 쓴다). 참고: 지금 파이프라인의 5호선 평소 값은 서울교통공사 공식 혼잡도 자체가 아니라 "
        "32번의 같은 방법 추정이고, 공식 값은 32번에서 검증에만 쓴다. 지시서의 '5호선은 지금처럼 공식 혼잡도'와 다르다.")
    say("- **혼잡도 등급 경계(34/80/130%)는 그대로다.** 이제 9호선도 공식 정의(6칸 922명 = 100%) 기준이다(5호선은 8칸 1,280명 = 100%, 서울교통공사 정의는 1칸 160명 기준).")
    say("- **9호선 시각표:** 메인은 2023판(분석 기간과 같음). 공식 값 메인(2023·2024 평균)과 시기가 맞는다.")
    return same, sorted(sat23)


# =============================================================
# A6 조사일 행사 오염 보정 (v10-2)
# =============================================================
ROUTE9 = "9호선 강남 방면(→언주)"
SURVEY = {2023: ("2023-11-20", "2023-11-26"), 2024: ("2024-11-18", "2024-11-24"), 2025: ("2025-11-17", "2025-11-23")}


def survey_excess(dates):
    """올림픽공원(5+9) 시간대별 관측 초과 승차(통일 기준선 대칭 창 × 대조군 k, 25b와 같은 정의). 반환 {date: {hour: 초과}}, 기준선 방법."""
    from common.baselines import METHOD_CONTROL, unified_baseline
    from common.control import control_series
    panel = pd.read_parquet(os.path.join(paths.PROC, "panel_all_v2.parquet"))
    cal = pd.read_csv(os.path.join(paths.PROC, "calendar.csv"), parse_dates=["date"])
    ev = pd.read_csv(os.path.join(paths.PROC, "events_all_v2.csv"), parse_dates=["date"])
    exc = pd.to_datetime(pd.read_csv(os.path.join(paths.PROC, "excluded_dates.csv"))["date"])
    base_events = pd.DatetimeIndex(sorted(set(ev["date"]) | set(exc)))
    hours = list(range(17, 25))
    ctrl, _, _ = control_series(paths.DATA, kind="하차")
    ctrl = ctrl[[h for h in hours if h in ctrl.columns]]
    p = panel[panel["hour"].isin(hours)]
    u = unified_baseline(p, cal, base_events, "올림픽공원(5+9)", "승차", mode="symmetric", control=ctrl)
    cl = ctrl.stack().reset_index()
    cl.columns = ["date", "hour", "n"]
    cb = unified_baseline(cl.assign(station="대조군", kind="하차"), cal, base_events, "대조군", "하차", mode="symmetric", control=ctrl)
    k = ctrl / cb.pivot_table(index="date", columns="hour", values="baseline_n", aggfunc="first").reindex(index=ctrl.index, columns=ctrl.columns)
    meth = u.drop_duplicates("date").set_index("date")["baseline_method"]
    out = {}
    for d in dates:
        x = u[u["date"] == d].set_index("hour")
        kk = 1.0 if meth.get(d) == METHOD_CONTROL else k.loc[d] if d in k.index else pd.Series(np.nan, index=hours)
        out[d] = {h: float(x.loc[h, "actual_n"] - x.loc[h, "baseline_n"] * (kk if np.isscalar(kk) else kk.get(h, np.nan))) for h in hours if h in x.index}
    return out, meth


def p_for_correction():
    """A6' 보정에 쓰는 p: NEXUS_P_CORR(지정 시) > 22_p_result.json의 p_main > 0.85."""
    if os.environ.get("NEXUS_P_CORR"):
        return float(os.environ["NEXUS_P_CORR"])
    jp = os.path.join(OUT, "22_p_result.json")
    if os.path.exists(jp):
        import json
        return float(json.load(open(jp, encoding="utf-8"))["p_main"])
    return 0.85


A6_CHECK = {}


def a6(d, tt23):
    say("\n## A6. 조사일 행사 오염 보정 (메인: 관측 초과 차감)")
    say(f"- **v10-3 A6': 급행/일반 배분 p = {p_for_correction():.2f}** (22번 P 채택값, 이전 A6는 0.85). 2026은 패널이 없어 보정하지 않고 확인용으로만 쓴다.")
    prev = os.environ.get("NEXUS_LINE9_EVENT_CORR")
    os.environ["NEXUS_LINE9_EVENT_CORR"] = "none"     # 보정표를 만드는 단계라 Params의 평소값은 쓰지 않는다(f·몫·열차 수만 쓴다)
    params = Params(n_boot=10)
    if prev is None:
        os.environ.pop("NEXUS_LINE9_EVENT_CORR")
    else:
        os.environ["NEXUS_LINE9_EVENT_CORR"] = prev
    se = survey_events()
    ew = pd.read_csv(os.path.join(OUT, "25b_exit_windows_v3.csv"), parse_dates=["date"]).set_index("date")
    ex40 = pd.read_csv(os.path.join(OUT, "40_express_local.csv"))
    ex40 = ex40[np.isclose(ex40["p"], 0.85)]
    p_c = p_for_correction()
    # v10-3 A6': 급행 몫 = p × ρ (ρ = 남은 인원 중 급행 정차역 행선지 몫, 40번). p는 22번(P) 채택값.
    phi = {(r["요일유형"], r["링크"]): p_c * (r["급행_비율"] / 0.85) / r["남은비율_전체"] for _, r in ex40.iterrows()}
    links = params.links[params.links["경로"] == ROUTE9].sort_values("순서")
    exp_stops = set(d.loc[d["열차종류"] == "급행", "역"])
    ev_days = []
    for y, (a, b) in SURVEY.items():
        for dd in pd.date_range(a, b):
            day = "평일" if dd.weekday() < 5 else "휴일"
            r = se[(se["연도"] == y) & (se["요일"] == day)].iloc[0]
            if pd.Timestamp(dd).strftime("%m-%d") in str(r["행사"]):
                ev_days.append((y, day, dd, int(r["조사일 수"])))
    exc, meth = survey_excess([x[2] for x in ev_days])
    rows, drows = [], []
    for y, day, dd, n_days in ev_days:
        g = "평일" if day == "평일" else "주말"
        w = ew.loc[dd] if dd in ew.index else None
        if w is None or not bool(w["signal"]):
            drows.append({"연도": y, "요일": day, "날짜": dd.date(), "퇴장 구간": "신호 없음(보정 안 함)", "기준선": meth.get(dd)})
            continue
        hrs = list(range(int(w["exit_start_hour"]), int(w["exit_end_hour"]) + 1))
        E = {h: exc[dd].get(h, np.nan) for h in hrs}
        drows.append({"연도": y, "요일": day, "날짜": dd.date(), "퇴장 구간": f"{hrs[0]}~{hrs[-1] + 1}시", "기준선": meth.get(dd),
                      "퇴장 구간 초과(5+9, 명)": sum(v for v in E.values() if pd.notna(v)), "조사일 수": n_days})
        s9 = params.point[g]["share9"]
        for _, lk in links.iterrows():
            a_, k_ = lk["출발역"], int(lk["순서"])
            f = params.point[g][("f", ROUTE9, k_)]
            ph = phi.get((g, lk["링크"]), np.nan)
            for kind, share in [("급행", ph), ("일반", 1 - ph)]:
                if kind == "급행" and a_ not in exp_stops:
                    continue
                for h in hrs:
                    if pd.isna(E[h]):
                        continue
                    for half in (0, 30):
                        slot = h * 60 + half
                        n_tr = slot_trains(tt23, "하선", kind, day, a_, slot)
                        if n_tr == 0:
                            continue
                        pp = E[h] / 2 * s9 * f * share / (n_tr * OFFICIAL_CAP) * 100
                        rows.append({"연도": y, "방향": "하선", "열차종류": kind, "요일": day, "역": a_, "구간시작(분)": slot,
                                     "날짜": dd.date(), "열차 수": n_tr, "열차당 초과(%p)": pp, "조사일 수": n_days, "차감(%p)": pp / n_days})
    ct = pd.DataFrame(rows)
    ct.to_csv(os.path.join(OUT, "21_event_correction.csv"), index=False, encoding="utf-8-sig")
    dt = pd.DataFrame(drows)
    dt.to_csv(os.path.join(OUT, "21_event_correction_days.csv"), index=False, encoding="utf-8-sig")
    say("- 방법: 조사일 중 행사일마다 올림픽공원(5+9) 시간대별 관측 초과 승차(통일 기준선 대칭 창 × 대조군 k, 25b 정의) → × 9호선 몫(31번 OD 비율) "
        f"× 링크 남은 비율 f(31·39번 채택) × 급행/일반 몫(40번 방식, p = {p_c:.2f}) → 그 30분 칸 열차 종류별 열차 수(2023판 시각표, 하선)로 나눠 열차당 %p(922명 기준). "
        "한 시간 초과는 두 30분 칸에 반씩 나눴다(가정). 조사 기간 평균에 들어간 몫(÷ 조사일 수)을 공식 값에서 뺐다. 퇴장 구간(25b) 밖은 빼지 않는다. 9호선 하선 관심 구간(올림픽공원→당산)만 보정한다.")
    say("| 연도 | 요일 | 날짜 | 퇴장 구간 | 기준선 방법 | 퇴장 구간 초과(5+9) | 조사일 수 |")
    say("|---|---|---|---|---|---|---|")
    for _, r in dt.iterrows():
        say(f"| {r['연도']} | {r['요일']} | {r['날짜']} | {r['퇴장 구간']} | {r['기준선']} | {f1(r.get('퇴장 구간 초과(5+9, 명)'), 0)} | {f1(r.get('조사일 수'), 0)} |")
    say("- 2026(7월)은 패널이 2025년까지라 관측 초과를 구할 수 없어 **보정하지 않았다**(2026 값은 행사 섞임이 남은 확인용).")
    # 효과
    raw, _ = corrected_long(d, "none")
    cor, clipped = corrected_long(d, "observed", ct)
    say(f"- 보정 후 0 미만이 되어 0으로 자른 칸: **{clipped}개**" + (" (과보정 신호, 21_event_correction.csv에서 확인)" if clipped else "") + ".")
    st6 = CORR[:7]
    fig_rows = []
    for lab, x in [("보정 전", raw), ("보정 후", cor)]:
        z = x[x["연도"].isin([2023, 2024]) & (x["방향"] == "하선") & x["역"].isin(st6[:-1]) & x["구간시작(분)"].between(1080, 1439)]
        m = z.groupby(["요일", "열차종류", "구간시작(분)"])["혼잡도(%)"].mean().reset_index().assign(판=lab)
        fig_rows.append(m)
    fm = pd.concat(fig_rows)
    fm.to_csv(os.path.join(OUT, "21_event_correction_profile.csv"), index=False, encoding="utf-8-sig")
    say("\n**점검: 올림픽공원~종합운동장 6개 링크 평균(2023·2024 평균). 튐 칸 ÷ 앞뒤 칸 평균(휴일: 18:30·22:00, 평일: 21:00·23:30)**")
    say("| 요일 | 열차 | 칸 | 보정 전(%) | 보정 후(%) | 앞 칸(보정 후) | 뒤 칸(보정 후) | 보정 전 비율 | 보정 후 비율 |")
    say("|---|---|---|---|---|---|---|---|---|")
    chk = {}
    spec = {"휴일": ((1110, 1320), (1200, 1230, 1260)), "평일": ((1260, 1410), (1320, 1350))}
    for (day, kind), g_ in fm.groupby(["요일", "열차종류"]):
        piv = g_.pivot_table(index="구간시작(분)", columns="판", values="혼잡도(%)")
        refs, sls = spec[day]
        ref = piv.loc[list(refs)].mean()
        for sl in sls:
            bb, aa = piv.loc[sl, "보정 전"], piv.loc[sl, "보정 후"]
            chk[(day, kind, sl)] = (bb / ref["보정 전"], aa / ref["보정 후"])
            say(f"| {day} | {kind} | {sl // 60}:{sl % 60:02d} | {bb:.1f} | {aa:.1f} | {piv.loc[refs[0], '보정 후']:.1f} | {piv.loc[refs[1], '보정 후']:.1f} | "
                f"{bb / ref['보정 전']:.2f} | {aa / ref['보정 후']:.2f} |")
    # 열차 수 가중(급행+일반) 합계로 본 튐
    tw = []
    for lab in ["보정 전", "보정 후"]:
        z = fm[(fm["판"] == lab) & (fm["요일"] == "휴일")].pivot_table(index="구간시작(분)", columns="열차종류", values="혼잡도(%)")
        n = {k: np.mean([slot_trains(tt23, "하선", k, "휴일", "올림픽공원", sl) for sl in (1110, 1200, 1230, 1260, 1320)]) for k in ("급행", "일반")}
        w = (z["급행"] * n["급행"] + z["일반"] * n["일반"]) / (n["급행"] + n["일반"])
        tw.append((lab, w.loc[[1200, 1230, 1260]].mean() / w.loc[[1110, 1320]].mean()))
    say("- 휴일 급행+일반(열차 수 가중) 20:00~21:29 평균 ÷ 앞뒤 평균: " + ", ".join(f"{a} {b:.2f}" for a, b in tw) + ".")
    # A6' 판정(사전 고정): 휴일, 열차 종류별 20:00~21:29 세 칸 평균 ÷ 앞뒤 칸(18:30·22:00) 평균이 0.8~1.25 안인지
    jd = {}
    for kind in ("급행", "일반"):
        piv = fm[(fm["요일"] == "휴일") & (fm["열차종류"] == kind) & (fm["판"] == "보정 후")].set_index("구간시작(분)")["혼잡도(%)"]
        jd[kind] = float(piv.loc[[1200, 1230, 1260]].mean() / piv.loc[[1110, 1320]].mean())
    ok6 = all(0.8 <= v <= 1.25 for v in jd.values())
    A6_CHECK.update(ratio=jd, ok=ok6, clipped=clipped)
    say(f"- **A6' 판정(고정 규칙: 휴일, 종류별 20:00~21:29 평균 ÷ 앞뒤 평균이 모두 0.8~1.25):** 급행 {jd['급행']:.2f}, 일반 {jd['일반']:.2f}, 0으로 자른 칸 {clipped}개 → "
        + ("**통과. 주말 메인 = observed.**" if ok6 else "**벗어남. 주말 메인을 weekday_scaled로 바꾼다.**"))
    plot_a6(fm)
    say("\n![보정 전후](figures/21_event_correction.png)\n")
    hol = {k: v for k, v in chk.items() if k[0] == "휴일"}
    say(f"- 휴일 20:00~21:29 '앞뒤 대비 비율': 급행 보정 전 {min(v[0] for k, v in hol.items() if k[1] == '급행'):.2f}~{max(v[0] for k, v in hol.items() if k[1] == '급행'):.2f} → "
        f"보정 후 {min(v[1] for k, v in hol.items() if k[1] == '급행'):.2f}~{max(v[1] for k, v in hol.items() if k[1] == '급행'):.2f}, "
        f"일반 {min(v[0] for k, v in hol.items() if k[1] == '일반'):.2f}~{max(v[0] for k, v in hol.items() if k[1] == '일반'):.2f} → "
        f"{min(v[1] for k, v in hol.items() if k[1] == '일반'):.2f}~{max(v[1] for k, v in hol.items() if k[1] == '일반'):.2f}. 1에 가까울수록 앞뒤 수준이다.")
    say("- 참고(이전 A6, p = 0.85): 급행 보정 후 비율 0.26~0.76(과보정, 0으로 자른 칸 11개), 일반 0.94~1.61(덜 보정). 이 불일치가 22번 P(p 추정)의 출발점이었다. "
        "차감 총량은 관측이고, 종류별 배분은 p에 기댄다.")
    # 메인 값 변화(첫 링크)
    o_n, o_o, o_w = Official("main", "dep", d, "none"), Official("main", "dep", d, "observed", ct), Official("main", "dep", d, "weekday_scaled", ct)
    say("\n**첫 링크(올림픽공원→한성백제) 메인 값: 보정 없음 / observed / weekday_scaled(주말 민감도)**")
    say("| 요일 | 칸 | 완행 | 급행 |")
    say("|---|---|---|---|")
    for g, sls in [("평일", (1290, 1320, 1350, 1380)), ("주말", (1170, 1200, 1230, 1260, 1290))]:
        for sl in sls:
            say(f"| {g} | {sl // 60}:{sl % 60:02d} | " + " | ".join(" / ".join(f1(o.pct(g, '올림픽공원', '한성백제', sl, k)) for o in (o_n, o_o, o_w)) for k in ("완행", "급행")) + " |")
    say("- weekday_scaled: 휴일 값을 '평일 값(observed 보정 뒤) × 휴일/평일 비율(18:00~19:29, 방향·종류·역별, 같은 해)'로 바꾼 주말 민감도. "
        "평일 저녁 패턴(퇴근 귀가)을 주말에 옮기는 가정이라 주말 고유의 시간 모양은 잃는다.")
    say("- 스위치: `NEXUS_LINE9_EVENT_CORR=observed|none|weekday_scaled`(기본 weekday_scaled — A6' 판정. 평일은 어느 모드든 observed 보정). D에서 주말 추천 변화를 비교한다.")
    return ct


def plot_a6(fm):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["AppleGothic", "Malgun Gothic", "Noto Sans CJK KR", "sans-serif"]
    plt.rcParams["axes.unicode_minus"] = False
    ink, muted, grid, surf = "#0b0b0b", "#52514e", "#e6e5e0", "#fcfcfb"
    cs = {"보정 전": "#eb6834", "보정 후": "#2a78d6"}
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.8), facecolor=surf, sharey=True)
    for ax, ((day, kind), g_) in zip(axes, fm.groupby(["요일", "열차종류"])):
        ax.set_facecolor(surf)
        for lab, x in g_.groupby("판"):
            ax.plot(x["구간시작(분)"], x["혼잡도(%)"], color=cs[lab], marker="o", markersize=5, linewidth=1.8, label=lab, markeredgecolor=surf, markeredgewidth=1.2)
        tk = list(range(1080, 1440, 60))
        ax.set_xticks(tk, [f"{t // 60}:00" for t in tk], fontsize=8, color=muted)
        ax.set_title(f"{day} · {kind}", loc="left", fontsize=11, color=ink)
        ax.grid(axis="y", color=grid, linewidth=0.6)
        for sp in ["top", "right"]:
            ax.spines[sp].set_visible(False)
        for sp in ["left", "bottom"]:
            ax.spines[sp].set_color(grid)
        ax.tick_params(colors=muted, length=0)
    axes[0].set_ylabel("공식 혼잡도(%), 6개 링크 평균", color=muted, fontsize=9)
    h, l_ = axes[0].get_legend_handles_labels()
    fig.legend(h, l_, loc="upper right", frameon=False, fontsize=10, ncol=2)
    fig.suptitle("9호선 하선 올림픽공원~종합운동장 — 조사일 행사 오염 보정 전후 (2023·2024 평균)", x=0.01, ha="left", fontsize=12, color=ink)
    fig.tight_layout(rect=[0, 0, 1, 0.9])
    os.makedirs(paths.FIG, exist_ok=True)
    fig.savefig(os.path.join(paths.FIG, "21_event_correction.png"), dpi=150, facecolor=surf)
    plt.close(fig)


# =============================================================
# A7 5호선 공식 혼잡도
# =============================================================
def a7(tt23):
    say("\n## A7. 5호선 평소값을 서울교통공사 공식 혼잡도로 교체")
    L = read5()
    L.to_csv(os.path.join(OUT, "21_line5_official_long.csv"), index=False, encoding="utf-8-sig")
    say(f"- 파일 {L['파일'].nunique()}개(분기). 메인 = {', '.join(L5_MAIN)} 평균(분석 기간). 2026-06-30·09-30판은 열 이름이 '구분'·'역명'으로 바뀌어 있어 맞춰 읽었다.")
    say("- 산정 정의(공공데이터포털 15071311 설명): 30분 동안 그 역을 지난 열차들의 평균, 정원 대비 승차 인원, 좌석이 다 찬 상태 = 34%(1칸 160명 중 좌석 54석). "
        "→ 8칸 × 160 = **1,280명 = 100%로 현재 정원과 맞다.** 조사 날짜는 파일과 설명 어디에도 없다('행사·폭우·파업 등 특이 상황은 반영되지 않을 수 있음' 문구만 있음).")
    x = L.copy()
    x.loc[x["혼잡도(%)"] == 0, "혼잡도(%)"] = np.nan
    m = x[x["파일"].isin(L5_MAIN)]
    say("\n**방향 검증** (A1과 같은 방식)")
    term = []
    for nm, ud in [("방화", "상선"), ("방화", "하선"), ("하남검단산", "하선"), ("하남검단산", "상선"), ("마천", "하선"), ("마천", "상선")]:
        z = L[L["파일"].isin(L5_MAIN) & (L["역"] == nm) & (L["상하구분"] == ud)]
        term.append(f"{nm} {ud} 0칸 {int((z['혼잡도(%)'] == 0).sum())}/{len(z)}")
    say("- 종착역 0값: " + ", ".join(term) + " → 상선 종착 = 방화, 하선 종착 = 하남검단산·마천. **상선 = 방화 방면 = 시각표 UP**(32번 가정과 같음).")
    am = m[(m["요일구분"] == "평일") & m["구간시작(분)"].between(420, 539)].groupby(["상하구분", "역"])["혼잡도(%)"].mean().unstack("상하구분")
    st = ["오금", "방이", "올림픽공원", "둔촌동", "강동", "천호", "군자", "왕십리", "광화문"]
    say("| 역 | " + " | ".join(st) + " |")
    say("|---|" + "---|" * len(st))
    for ud in ["상선", "하선"]:
        say(f"| {ud} 아침 07~09시(%) | " + " | ".join(f1(am.loc[s_, ud], 0) if s_ in am.index else "-" for s_ in st) + " |")
    say("- 아침에 상선은 강동·천호·군자 쪽(도심 방향)으로 갈수록 크고, 하선은 반대 방향 출근 흐름이라 작다 → 상선 = 서쪽(방화) 방면을 지지. "
        "마천 지선(올림픽공원 → 방이 → 오금)은 하선(마천 종착)이다(마천 하선 0값). **관심 구간: 방화 방면 = 상선, 마천 방면 = 하선.**")
    # 주말 행사 의심 튐
    say("\n**행사 여부 점검** (조사 날짜가 없으므로 값의 튐으로 본다): 상선 올림픽공원·둔촌동, 토요일 19:00~23:29")
    t = x[(x["역"].isin(["올림픽공원", "둔촌동"])) & (x["상하구분"] == "상선") & (x["요일구분"] == "토요일") & x["구간시작(분)"].between(1140, 1409)]
    pv = t.pivot_table(index=["역", "파일"], columns="구간", values="혼잡도(%)")
    cols = [c for c in ["19시00분", "19시30분", "20시00분", "20시30분", "21시00분", "21시30분", "22시00분", "22시30분", "23시00분"] if c in pv.columns]
    say("| 역 | 파일 | " + " | ".join(cols) + " |")
    say("|---|---|" + "---|" * len(cols))
    for (s_, fi), r in pv.iterrows():
        say(f"| {s_} | {fi} | " + " | ".join(f1(r[c], 0) for c in cols) + " |")
    say("- 일부 분기의 토요일 21~22시대 칸이 앞뒤보다 크게 튄다(행사 퇴장 인파로 보인다). 조사 날짜가 없어 A6 방식(조사일 관측 초과 차감)을 쓸 수 없다.")
    # ---- v10-3 A7': 칸별 분기 중앙값
    say("\n**A7'. 분기 파일 중앙값 (메인, `NEXUS_LINE5_AGG=median`)**")
    say(f"- 메인 = 메인 5판({', '.join(L5_MAIN)})의 칸별 중앙값(평일·토·일 각각). 한 분기에 행사가 섞여도 중앙값은 덜 흔들린다. 확인용 = 2025~2026 분기 파일.")
    cor5 = pd.read_csv(os.path.join(OUT, "38_study_corridor.csv"))
    cor5 = cor5[cor5["관심구간_포함"] & cor5["경로"].isin(["5호선 방화 방면 본선(→방화)", "5호선 마천 방면(→마천)"])].drop_duplicates(["경로", "순서"])
    o5_tmp = Official5(L5_MAIN, L, agg="mean")
    keys5 = set()
    for _, lk in cor5.iterrows():
        ud = "상선" if "방화" in lk["경로"] else "하선"
        keys5.add((o5_tmp._code(lk["출발역"], lk["도착역"], ud), ud))
    mm = m.copy()
    mm["요일"] = mm["요일구분"].map({"평일": "평일", "토요일": "토", "일요일": "일"})
    mm = mm[np.array([(int(c), u) in keys5 for c, u in zip(mm["역번호"], mm["상하구분"])]) & mm["구간시작(분)"].between(1080, 1439).to_numpy()]
    g5 = mm.groupby(["역번호", "역", "상하구분", "요일", "구간시작(분)"])["혼잡도(%)"]
    st5 = pd.DataFrame({"중앙값": g5.median(), "평균": g5.mean(), "최댓값": g5.max(), "판 수": g5.count(),
                        "최댓값 분기": g5.apply(lambda q: L.loc[q.idxmax(), "파일"] if q.notna().any() else None)}).reset_index()
    st5["최댓값÷중앙값"] = st5["최댓값"] / st5["중앙값"]
    st5.to_csv(os.path.join(OUT, "21_line5_quarter_spread.csv"), index=False, encoding="utf-8-sig")
    fl = st5[st5["최댓값÷중앙값"] > 1.5].sort_values("최댓값÷중앙값", ascending=False)
    say(f"- 관심 구간 출발역(방화 방면 상선·마천 방면 하선), 18:00~23:59 칸 {len(st5)}개 중 '최댓값 ÷ 중앙값 > 1.5' {len(fl)}개 "
        f"(평일 {int((fl['요일'] == '평일').sum())}, 토 {int((fl['요일'] == '토').sum())}, 일 {int((fl['요일'] == '일').sum())}). 최댓값 분기별 개수: "
        + ", ".join(f"{k} {v}" for k, v in fl["최댓값 분기"].value_counts().items()) + ". 상위 12개:")
    say("| 역 | 방향 | 요일 | 칸 | 중앙값 | 평균 | 최댓값(분기) | 최댓값÷중앙값 |")
    say("|---|---|---|---|---|---|---|---|")
    for _, r in fl.head(12).iterrows():
        say(f"| {r['역']} | {r['상하구분']} | {r['요일']} | {int(r['구간시작(분)']) // 60}:{int(r['구간시작(분)']) % 60:02d} | {r['중앙값']:.0f} | {r['평균']:.0f} | "
            f"{r['최댓값']:.0f} ({r['최댓값 분기']}) | {r['최댓값÷중앙값']:.2f} |")
    om, od_ = Official5(L5_MAIN, L, agg="median"), Official5(L5_MAIN, L, agg="mean")
    conf = tuple(sorted(set(L["파일"]) - set(L5_MAIN)))
    oc = Official5(conf, L, agg="median")
    say("\n**중앙값 대 평균, 첫 링크(올림픽공원→둔촌동 상선, 올림픽공원→방이 하선)와 관심 구간 평균(시간 평균, %)**")
    say("| 요일 | 시간 | 첫 링크 중앙값 | 첫 링크 평균 | 구간 중앙값 | 구간 평균 | 구간 확인용(2025~26 중앙값) | 마천 첫 링크 중앙값 / 평균 |")
    say("|---|---|---|---|---|---|---|---|")
    cmp_rows = []
    for g, hours in [("평일", [21, 22, 23]), ("주말", [19, 20, 21, 22])]:
        for h in hours:
            vals = {}
            for lab, o in [("중앙값", om), ("평균", od_), ("확인", oc)]:
                lst = [o.hour_pct(g, lk["출발역"], lk["도착역"], h, "상선") for _, lk in cor5[cor5["경로"].str.contains("방화")].iterrows()]
                vals[lab] = np.nanmean(lst)
            f_m, f_a = om.hour_pct(g, "올림픽공원", "둔촌동", h, "상선"), od_.hour_pct(g, "올림픽공원", "둔촌동", h, "상선")
            b_m, b_a = om.hour_pct(g, "올림픽공원", "방이", h, "하선"), od_.hour_pct(g, "올림픽공원", "방이", h, "하선")
            cmp_rows.append({"요일": g, "시간": h, "첫링크_중앙값": f_m, "첫링크_평균": f_a, "구간_중앙값": vals["중앙값"], "구간_평균": vals["평균"], "구간_확인": vals["확인"]})
            say(f"| {g} | {h} | {f1(f_m)} | {f1(f_a)} | {f1(vals['중앙값'])} | {f1(vals['평균'])} | {f1(vals['확인'])} | {f1(b_m)} / {f1(b_a)} |")
    cr = pd.DataFrame(cmp_rows)
    say(f"- 평일 중앙값 − 평균(관심 구간 평균): {(cr[cr['요일'] == '평일']['구간_중앙값'] - cr[cr['요일'] == '평일']['구간_평균']).mean():+.1f}%p, "
        f"주말: {(cr[cr['요일'] == '주말']['구간_중앙값'] - cr[cr['요일'] == '주말']['구간_평균']).mean():+.1f}%p. **메인은 중앙값(`NEXUS_LINE5_AGG=median`), 평균은 민감도.**")
    # 32번 추정과 비교
    o5 = Official5(L5_MAIN, L)      # 기본 집계(NEXUS_LINE5_AGG, 기본 median)
    nl = pd.read_csv(os.path.join(OUT, "32_normal_link_load.csv"))
    nl = nl[nl["호선"] == 5]
    cor = pd.read_csv(os.path.join(OUT, "38_study_corridor.csv"))
    cor = cor[cor["관심구간_포함"] & cor["경로"].isin(["5호선 방화 방면 본선(→방화)", "5호선 마천 방면(→마천)"])].drop_duplicates(["경로", "순서"])
    rows = []
    for g, hours in [("평일", [21, 22, 23]), ("주말", [19, 20, 21])]:
        for _, lk in cor.iterrows():
            a_, b_ = lk["출발역"], lk["도착역"]
            r = nl[(nl["요일유형"] == g) & (nl["출발역"] == a_) & (nl["도착역"] == b_)]
            if r.empty:
                continue
            ud = "상선" if r["방향"].iloc[0] == "UP" else "하선"
            for h in hours:
                rr = r[r["시간"] == h]
                est = float(rr["평상시_혼잡도(%)"].iloc[0]) if len(rr) else np.nan
                off = o5.hour_pct(g, a_, b_, h, ud)
                rows.append({"요일유형": g, "시간": h, "경로": lk["경로"], "링크": f"{a_}→{b_}", "방향": ud, "공식(%)": off, "32번 추정(%)": est,
                             "차이(%p)": est - off, "비율(추정/공식)": est / off if off else np.nan})
    v = pd.DataFrame(rows)
    v.to_csv(os.path.join(OUT, "21_line5_vs_estimate32.csv"), index=False, encoding="utf-8-sig")
    say(f"\n**32번 추정과 비교** (관심 구간: 방화 방면 13개·마천 방면 2개 링크, 공식 = 메인 5판 {'중앙값' if o5.agg == 'median' else '평균'}, 주말 = 토·일 평균)")
    say("| 요일 | 시간 | 링크 수 | MAE(%p) | 차이 중앙값(%p) | 비율 중앙값 [10~90%] |")
    say("|---|---|---|---|---|---|")
    for (g, h), z in v.groupby(["요일유형", "시간"], sort=False):
        z = z.dropna(subset=["공식(%)", "32번 추정(%)"])
        if not len(z):
            say(f"| {g} | {h} | 0 | - | - | - |")
            continue
        say(f"| {g} | {h} | {len(z)} | {z['차이(%p)'].abs().mean():.1f} | {z['차이(%p)'].median():+.1f} | "
            f"{z['비율(추정/공식)'].median():.2f} [{z['비율(추정/공식)'].quantile(.1):.2f}~{z['비율(추정/공식)'].quantile(.9):.2f}] |")
    vv = v.dropna(subset=["공식(%)", "32번 추정(%)"])
    say(f"- 전체 MAE {vv['차이(%p)'].abs().mean():.1f}%p, 비율 중앙값 {vv['비율(추정/공식)'].median():.2f}. 32번은 19시 값이 없다. 첫 링크 평일 22시: 공식 "
        f"{f1(o5.hour_pct('평일', '올림픽공원', '둔촌동', 22, '상선'))}% / 32번 "
        f"{f1(vv[(vv['요일유형'] == '평일') & (vv['시간'] == 22) & (vv['링크'] == '올림픽공원→둔촌동')]['32번 추정(%)'].mean())}%.")
    say("- 연결: `common/line5_official.py`, 스위치 `NEXUS_LINE5_SOURCE=official|estimate32`(기본 official), `NEXUS_LINE5_AGG=median|mean`(기본 median). 정원 1,280명 유지. 강동은 상선 본선 행(2549), 하선 마천 지선 링크는 9005 행.")
    return v


def main():
    d = read_all()
    d.to_csv(os.path.join(OUT, "21_line9_official_long.csv"), index=False, encoding="utf-8-sig")
    tt23 = load_timetable(TT23)
    tt26 = load_timetable(TT26, enc="cp949")
    a0(d, tt23, tt26)
    ok = a1(d)
    # A2~A4는 보정 전(공식 값 그대로)으로 보고한다. 보정 효과는 A6.
    offm, offa = Official("main", "dep", d, "none"), Official("main", "avg", d, "none")
    offs = {"main": offm, 2023: Official(2023, "dep", d, "none"), 2024: Official(2024, "dep", d, "none"),
            2025: Official(2025, "dep", d, "none"), 2026: Official(2026, "dep", d, "none")}
    a2(offm, offa)
    se = a3(d, offs, offm)
    v = a4(offm, tt23)
    same, _ = a5(tt23, tt26, offm)
    a6(d, tt23)
    a7(tt23)
    return ok, se, v


def write_report(ok, se, v):
    vv = v.dropna(subset=["공식 가중(%)", "32번 추정(%, 922명 환산)"])
    summ = ["## 한 페이지 요약",
            "- **자료:** 서울시메트로9호선 공식 혼잡도 2023~2026(역별 30분, 6칸 922명 = 100%)를 긴 형식으로 읽었다(21_line9_official_long.csv). 0은 결측으로 둔다(대부분 종착역·운행 없는 칸).",
            f"- **방향(A1):** 하선 = 중앙보훈병원 → 개화 = 시각표 DOWN = 올림픽공원에서 강남 방면. 아침 패턴·32번 비대칭 상관(하루 전체)·종착역 0 모두 지지. {'[정지] 아님.' if ok else '[정지].'}",
            "- **구간 대응(A2):** 출발역 기준(메인), 앞뒤 평균(민감도). 급행은 정차역 값을 다음 정차역까지.",
            "- **평소값(A3):** 메인 = 2023·2024 평균. 급행/일반 비율 m은 역마다 1.2~3배 — m = 1.0·1.3 가정은 실측과 맞지 않았다.",
            f"- **행사일 섞임(A3):** 평일 조사 기간 행사일 비율 " + ", ".join(f"{r['연도']} {r['행사일 비율'] * 100:.0f}%" for _, r in se[se['요일'] == '평일'].iterrows())
            + "; **휴일 시트는 네 해 모두 조사일 전부가 행사일**(주말 평소값에 행사 인파가 섞임, 주말 20시 피크 첫 구간 부풀림 상한 "
            + f"+{se[se['요일'] == '휴일']['평소값 부풀림 상한(%p)'].max():.0f}%p).",
            f"- **조사일 오염 보정(A6·A6'):** 조사일 관측 초과 승차를 p = {p_for_correction():.2f}(22번 P)로 급행/일반에 나눠 뺐다. 휴일 퇴장 칸 '앞뒤 대비 비율' 급행 "
            f"{A6_CHECK.get('ratio', {}).get('급행', float('nan')):.2f}·일반 {A6_CHECK.get('ratio', {}).get('일반', float('nan')):.2f}, 0으로 자른 칸 {A6_CHECK.get('clipped', 0)}개 → "
            + ("통과, 주말 메인 observed." if A6_CHECK.get("ok") else "0.8~1.25를 벗어나 사전 규칙대로 **주말 메인 = weekday_scaled**(평일은 observed). 스위치 기본값 weekday_scaled."),
            f"- **32번 추정과 비교(A4):** 하선 관심 구간 MAE {vv['차이(%p, 추정−공식)'].abs().mean():.1f}%p, 추정/공식 비율 중앙값 {vv['비율(추정/공식)'].median():.2f}. 4절 표.",
            "- **연결(A5):** `common/line9_official.py`, 스위치 NEXUS_LINE9_SOURCE(official|estimate32)·NEXUS_LINE9_CAP(922|960)·NEXUS_LINE9_EVENT_CORR(weekday_scaled|observed|none).",
            "- **5호선(A7·A7'):** 서울교통공사 공식 혼잡도로 교체(NEXUS_LINE5_SOURCE=official). 조사일이 공개되지 않아 분기 5판의 칸별 **중앙값**을 메인(NEXUS_LINE5_AGG=median), 평균은 민감도.",
            "- **판단 필요:** 없음(사전 규칙대로 진행).", ""]
    head = (f"# 21번 보고서 — 9호선 공식 혼잡도 반영 (v10 A)\n\n- 실행: `python 정기세션/scripts/pipeline/21_line9_official_congestion.py` / 걸린 시간 {time.time() - T0:.0f}초\n"
            "- 산출: 21_line9_official_long.csv, 21_zero_check.csv, 21_station_match.csv, 21_direction_check.csv, 21_year_compare.csv, "
            "21_express_ratio_by_station.csv, 21_survey_events.csv, 21_vs_estimate32.csv\n")
    with open(os.path.join(OUT, "21_report.md"), "w", encoding="utf-8") as f:
        f.write(head + "\n" + "\n".join(summ) + "\n" + "\n".join(lines) + "\n")
    print(f"\n저장: {os.path.join(OUT, '21_report.md')} ({time.time() - T0:.0f}초)")


if __name__ == "__main__":
    ok_, se_, v_ = main()
    write_report(ok_, se_, v_)
