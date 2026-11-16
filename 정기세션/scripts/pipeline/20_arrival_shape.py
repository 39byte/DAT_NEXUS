# -*- coding: utf-8 -*-
"""
20 STCIS 15분 단위 OD로 퇴장 도착 모양 검증 (v10 B, v10-2 B0')

단계:
  b0p  B0' 시간 기준·수단 실증 확인(사전 고정 판정 규칙). 결과를 20_b0p_*.csv와 20_report.md에 쓴다.
  (B1~B4는 B0' 판정이 '판단 불가'가 아닐 때만 진행)

API를 쓰므로 run_all 밖에 둔다. 응답은 data/external/stcis_quarterod/에 캐시되어 다시 실행하면 캐시만 읽는다.
실행 (프로젝트 루트):  python 정기세션/scripts/pipeline/20_arrival_shape.py [b0p]
"""
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from common import paths  # noqa: E402
from tools.stcis_quarterod import cache_path, fetch  # noqa: E402

warnings.filterwarnings("ignore")
T0 = time.time()
OUT = paths.OUT
BANGI = "1171011100"
EMD = {"잠실동": "1171010100", "문정동": "1171010800", "여의도동": "1156011000", "마곡동": "1150010500"}
# TOPIS 행정동 → 법정동(이름 규칙). 잠실 행정동 일부는 법정동 신천동에 걸친다(잠실6·7동 등) — 한계로 적는다.
ADMIN = {"방이동": ["방이1동", "방이2동"], "방이동+오륜동": ["방이1동", "방이2동", "오륜동"],
         "잠실동": ["잠실본동", "잠실2동", "잠실3동", "잠실4동", "잠실6동", "잠실7동"], "문정동": ["문정1동", "문정2동"], "여의도동": ["여의동"]}
CHECK1_DAYS = ["2024-03-12", "2024-03-13", "2024-04-16", "2024-06-11", "2024-09-10"]
CHECK2 = [("2024-09-27", "평일", "god 25th Anniversary Chapter 0", 22.5), ("2024-09-28", "주말", "god 25th Anniversary Chapter 0", 20.5),
          ("2023-11-04", "주말", "임영웅 IM HERO TOUR 2023 2주차", 20.5)]
lines = []


def say(s=""):
    print(s, flush=True)
    lines.append(s)


def stcis_series(date, stg, arr):
    """15분 칸별 useStf(분 단위 시작 시각 → 인원)와 useTm(초)."""
    b, _ = fetch(pd.Timestamp(date).strftime("%Y%m%d"), stg, arr)
    r = b.get("result", []) or []
    s = {int(x["tzon"]) * 60 + int(x["quater"]): (float(x["useStf"]), float(x["useTm"])) for x in r}
    return s, b.get("status")


def comparison_days(d, n=2):
    cal = pd.read_csv(os.path.join(paths.PROC, "calendar.csv"), parse_dates=["date"]).set_index("date")
    ev = set(pd.read_csv(os.path.join(paths.PROC, "events_all_v2.csv"), parse_dates=["date"])["date"])
    park = set(pd.read_csv(os.path.join(paths.PROC, "events_park.csv"), parse_dates=["date"])["date"])
    exc = set(pd.to_datetime(pd.read_csv(os.path.join(paths.PROC, "excluded_dates.csv"))["date"]))
    out = []
    for k in range(1, 9):
        for sgn in (-1, 1):
            c = d + pd.Timedelta(weeks=sgn * k)
            nx = c + pd.Timedelta(days=1)
            if c not in cal.index or c in ev or c in park or c in exc or bool(cal.loc[c, "is_holiday"]):
                continue
            if nx in cal.index and bool(cal.loc[nx, "is_holiday"]) and cal.loc[c, "dow"] < 5:
                continue
            out.append(c)
            if len(out) == n:
                return out
    return out


def b0p():
    say("## B0'. STCIS 시간 기준·수단 실증 확인 (판정 규칙 사전 고정)")
    say("- 오륜동: STCIS 지역코드 API(송파구 11710) 목록에 오륜동이 없고, 후보 코드 1171011000('이동')·1171011500은 NOT_FOUND였다. 출발지는 방이동 하나로 한다.")
    say(f"- 추가 호출: 검사 1 = {len(CHECK1_DAYS)}일 × 출발 1 × 도착 3 = {len(CHECK1_DAYS) * 3}건, 검사 2 = (행사일 3 + 비교일 6) × 도착 2 = 18건, 합 {len(CHECK1_DAYS) * 3 + 18}건(지시 예상 48건 안).")
    # ---------- 검사 1
    od = pd.read_parquet(os.path.join(paths.PROC, "od", "dong_mode_od.parquet"))
    rows = []
    for d in CHECK1_DAYS:
        for dest in ["잠실동", "문정동", "여의도동"]:
            s, st = stcis_series(d, BANGI, EMD[dest])
            tot = sum(v[0] for v in s.values())
            for org in ["방이동", "방이동+오륜동"]:
                x = od[(od["date"] == pd.Timestamp(d)) & od["출발_동"].isin(ADMIN[org]) & od["도착_동"].isin(ADMIN[dest])]
                rows.append({"날짜": d, "도착": dest, "TOPIS 출발 묶음": org, "STCIS 합계": tot, "TOPIS 총": x["총_승객수"].sum(),
                             "TOPIS 지하철": x["지하철_승객수"].sum(), "TOPIS 버스": x["버스_승객수"].sum(), "STCIS 상태": st})
    c1 = pd.DataFrame(rows)
    c1["÷ 총"] = c1["STCIS 합계"] / c1["TOPIS 총"]
    c1["÷ 지하철"] = c1["STCIS 합계"] / c1["TOPIS 지하철"]
    c1.to_csv(os.path.join(OUT, "20_b0p_mode_check.csv"), index=False, encoding="utf-8-sig")
    say("\n### 검사 1. 수단 포함 여부 (2024 평일 비행사일 5일, STCIS 방이동 → 도착 법정동 vs TOPIS 행정동 묶음)")
    say("| TOPIS 출발 묶음 | 도착 | STCIS 합 | TOPIS 총 | TOPIS 지하철 | TOPIS 버스 | ÷ 총 | ÷ 지하철 |")
    say("|---|---|---|---|---|---|---|---|")
    agg = c1.groupby(["TOPIS 출발 묶음", "도착"], sort=False)[["STCIS 합계", "TOPIS 총", "TOPIS 지하철", "TOPIS 버스"]].sum()
    for (o, de), r in agg.iterrows():
        say(f"| {o} | {de} | {r['STCIS 합계']:,.0f} | {r['TOPIS 총']:,.0f} | {r['TOPIS 지하철']:,.0f} | {r['TOPIS 버스']:,.0f} | "
            f"{r['STCIS 합계'] / r['TOPIS 총']:.2f} | {r['STCIS 합계'] / r['TOPIS 지하철'] if r['TOPIS 지하철'] else np.nan:.2f} |")
    verdicts = {}
    for o in ["방이동", "방이동+오륜동"]:
        a = agg.loc[o].sum()
        rt, rs = a["STCIS 합계"] / a["TOPIS 총"], a["STCIS 합계"] / a["TOPIS 지하철"]
        if 0.85 <= rt <= 1.15 and abs(rs - 1) > abs(rt - 1):
            v = "버스 포함(전체 수단)"
        elif 0.85 <= rs <= 1.15 and abs(rt - 1) > abs(rs - 1):
            v = "지하철만"
        else:
            v = "판단 불가"
        verdicts[o] = (v, rt, rs)
        say(f"- 세 도착 합계({o}): ÷ 총 {rt:.2f}, ÷ 지하철 {rs:.2f} → **{v}**")
    m1 = verdicts["방이동"][0]
    say(f"- **검사 1 판정(메인 = 출발 묶음 '방이동', STCIS 출발지와 같은 이름 범위): {m1}.** '방이동+오륜동' 묶음은 참고.")
    say("- 행정동 → 법정동 묶음 한계: 잠실6·7동 등 일부 행정동은 법정동 신천동에 걸친다. 문정동·여의도동은 행정동과 법정동 범위가 거의 같다.")
    # ---------- 검사 2
    say("\n### 검사 2. 시간 기준 (거리별 피크 지연)")
    rows, prow = [], []
    for d, g, name, end in CHECK2:
        dd = pd.Timestamp(d)
        comps = comparison_days(dd, 2)
        for dest in ["잠실동", "마곡동"]:
            s_e, _ = stcis_series(dd, BANGI, EMD[dest])
            cs = [stcis_series(c, BANGI, EMD[dest])[0] for c in comps]
            slots = list(range(17 * 60, 24 * 60, 15))
            ev = np.array([s_e.get(t, (0.0, np.nan))[0] for t in slots])
            base = np.mean([[c.get(t, (0.0, np.nan))[0] for t in slots] for c in cs], axis=0)
            exc = ev - base
            i = int(np.argmax(exc))
            tm = np.nanmean([s_e[t][1] for t in slots if t in s_e and s_e[t][0] > 0])
            rows.append({"날짜": d, "요일": g, "행사": name, "예정 종료": end, "도착": dest, "비교일": ", ".join(str(c.date()) for c in comps),
                         "피크 칸": slots[i], "피크 칸 초과": exc[i], "저녁 초과 합(17~24시)": exc[exc > 0].sum(), "평균 통행시간(분, 행사일 저녁)": tm / 60})
            for t, e_, b_ in zip(slots, ev, base):
                prow.append({"날짜": d, "도착": dest, "칸": t, "행사일": e_, "비교일 평균": b_, "초과": e_ - b_})
    c2 = pd.DataFrame(rows)
    pd.DataFrame(prow).to_csv(os.path.join(OUT, "20_b0p_peak_profiles.csv"), index=False, encoding="utf-8-sig")
    # 패널 올림픽공원 시간대 초과 피크
    ew = pd.read_csv(os.path.join(OUT, "25b_exit_windows_v3.csv"), parse_dates=["date"]).set_index("date")
    c2["패널 퇴장 피크 시간"] = [int(ew.loc[pd.Timestamp(d), "exit_peak_hour"]) if pd.Timestamp(d) in ew.index else np.nan for d in c2["날짜"]]
    c2.to_csv(os.path.join(OUT, "20_b0p_time_check.csv"), index=False, encoding="utf-8-sig")
    say("| 날짜 | 행사(예정 종료) | 도착 | 비교일 | 피크 칸 | 피크 칸 초과 | 저녁 초과 합 | 평균 통행시간 | 패널 퇴장 피크 |")
    say("|---|---|---|---|---|---|---|---|---|")
    for _, r in c2.iterrows():
        say(f"| {r['날짜']} ({r['요일']}) | {r['행사']} ({int(r['예정 종료'])}:{int(r['예정 종료'] % 1 * 60):02d}) | {r['도착']} | {r['비교일']} | "
            f"{r['피크 칸'] // 60}:{r['피크 칸'] % 60:02d} | {r['피크 칸 초과']:+.0f} | {r['저녁 초과 합(17~24시)']:.0f} | {r['평균 통행시간(분, 행사일 저녁)']:.0f}분 | {r['패널 퇴장 피크 시간']}시 |")
    piv = c2.pivot_table(index="날짜", columns="도착", values="피크 칸")
    lag = (piv["마곡동"] - piv["잠실동"])
    mean_lag = float(lag.mean())
    if mean_lag >= 30:
        v2 = "하차(도착) 시각 기준"
    elif abs(mean_lag) <= 15:
        v2 = "승차(출발) 시각 기준"
    else:
        v2 = "판단 불가"
    tmd = c2.groupby("도착")["평균 통행시간(분, 행사일 저녁)"].mean()
    say(f"- 날짜별 피크 칸 차이(마곡동 − 잠실동): " + ", ".join(f"{d} {v:+.0f}분" for d, v in lag.items()) + f" → 평균 {mean_lag:+.0f}분. "
        f"평균 통행시간 차이(마곡동 − 잠실동) {tmd['마곡동'] - tmd['잠실동']:.0f}분.")
    say(f"- 규칙: 평균 지연 ≥ 30분 → 하차 기준, |지연| ≤ 15분 → 승차 기준, 그 사이 → 판단 불가. **검사 2 판정: {v2}.**")
    small = c2[c2["피크 칸 초과"] < 20]
    if len(small):
        say(f"- 주의: 피크 칸 초과가 20명 미만인 쌍 {len(small)}개(" + ", ".join(f"{r['날짜']} {r['도착']} {r['피크 칸 초과']:+.0f}" for _, r in small.iterrows())
            + ")는 피크 위치가 잡음에 흔들릴 수 있다.")
    # 참고: 피크 탐색 창을 B3과 같은 '예정 종료 −30분 ~ +120분'으로 좁히면(판정 뒤 계산, 사전 규칙 아님)
    pp = pd.DataFrame(prow)
    alt = {}
    for d, g, name, end in CHECK2:
        for dest in ["잠실동", "마곡동"]:
            x = pp[(pp["날짜"] == d) & (pp["도착"] == dest) & pp["칸"].between(end * 60 - 30, end * 60 + 120)]
            alt[(d, dest)] = int(x.loc[x["초과"].idxmax(), "칸"])
    lag2 = {d: alt[(d, "마곡동")] - alt[(d, "잠실동")] for d, _, _, _ in CHECK2}
    say("- **참고(사후 계산, 판정에 쓰지 않음):** 피크 탐색 창을 B3과 같은 '예정 종료 −30분 ~ +120분'으로 좁히면 지연 = "
        + ", ".join(f"{d} {v:+d}분" for d, v in lag2.items()) + f", 평균 {np.mean(list(lag2.values())):+.0f}분 → 승차 기준 쪽. "
        "17~24시 창의 2023-11-04 잠실동 피크(18:00)는 공연 종료 전(입장 시간대) 칸이라 퇴장과 무관하다. "
        "god 두 날은 통행시간이 47분 다른 두 도착지의 피크가 같은 칸이고 패널 퇴장 피크 시간과도 같다 — 하차 기준이면 마곡동 피크가 3~4칸 늦어야 한다.")
    say(f"- 비교일: 주말 행사일은 ±8주 안 같은 요일 비행사일이 1일씩만 있었다(규칙 2일).")
    say(f"\n**B0' 결정(사전 규칙 그대로): 수단 = {m1}, 시간 기준 = {v2}.** 다만 검사 1은 도착별 비율이 0.55~5.77로 흩어져 합계 0.94는 우연한 일치일 수 있고, "
        "검사 2는 한 날의 입장 시간대 피크 하나가 평균을 끌어올렸다. 두 판정 모두 견고하지 않다.")
    return m1, v2, c1, c2


# =============================================================
# B0'' 시간 기준 확증 (v10-3): 피크 탐색 창을 B3과 같게 고치고 새 날짜로만 판정
# =============================================================
B0P_USED = {"2024-09-27", "2024-09-28", "2023-11-04", "2024-05-31"}   # B0·B0'에서 이미 호출·검토한 행사일
WIN_LO, WIN_HI = -30, 120                                          # 예정 종료 기준 분(B3과 같음)


def _import21():
    import importlib.util
    sp = importlib.util.spec_from_file_location("p21", os.path.join(HERE, "21_line9_official_congestion.py"))
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


def pick_b0pp_days():
    """사전 고정 선택 규칙: 2023~2024, 예정 종료 시각 있음, 저녁 행사(예정 종료 ≥ 18시), 공휴일 전날 아님, B0·B0'에서 쓴 날 제외,
    행사 시리즈(대표 행사명)당 하루(관객 수 같으면 이른 날), 평일·주말 각각 관객 수(scale_day) 큰 순 3일."""
    x = pd.read_csv(os.path.join(OUT, "stage2_event_days.csv"), parse_dates=["date"])
    x = x[x["date"].dt.year.isin([2023, 2024]) & x["scheduled_end"].notna() & (x["scheduled_end"] >= 18) & (x["holiday_eve"] == 0)]
    x = x[~x["date"].dt.strftime("%Y-%m-%d").isin(B0P_USED)]
    out = []
    for wk in (0, 1):
        y = x[x["is_weekend"] == wk].sort_values(["scale_day", "date"], ascending=[False, True]).drop_duplicates("event_name")
        out.append(y.head(3))
    return pd.concat(out)


def b0pp():
    say("## B0''. 시간 기준 확증 (규칙 수정, 새 날짜로만 판정)")
    say("- **규칙 수정 사유:** B0' 검사 2의 피크 탐색 창이 저녁 전체(17~24시)여서 공연 전 입장 시간대 칸(2023-11-04 잠실동 18:00)이 피크로 잡혔다. "
        "B3에서 쓰기로 한 '예정 종료 −30분 ~ +120분' 창과도 맞지 않았다. 규칙 설계 오류이므로 창을 B3과 같게 고친다. "
        "고친 규칙을 이미 본 3일에 적용한 결과(지연 0, 0, −15분)는 판정에 쓰지 않는다.")
    sel = pick_b0pp_days()
    say("- **날짜 선택 규칙(호출 전 고정):** 2023~2024 행사일 중 예정 종료 시각이 있고(stage2_event_days), 저녁 행사(예정 종료 ≥ 18시), 공휴일 전날 아님, "
        "B0·B0'에서 쓴 날(" + ", ".join(sorted(B0P_USED)) + ") 제외, 행사 시리즈당 하루, 평일·주말 각각 관객 수 큰 순 3일.")
    days = []
    for _, r in sel.iterrows():
        comps = comparison_days(r["date"], 2)
        days.append((r, comps))
    n_calls = sum((1 + len(c)) * 2 for _, c in days)
    say(f"- 추가 호출 예정: {len(days)}일 × 도착 2곳(잠실동·마곡동) × (행사일 1 + 비교일 {'/'.join(str(len(c)) for _, c in days)}) = 최대 {n_calls}건(캐시 있으면 호출 안 함, 지시 예상 36건 안팎).")
    say("- 판정(고정): 6일 중 5일 이상에서 먼 곳 지연 ≤ 15분 → 승차 기준, 5일 이상에서 지연 ≥ 30분 → 하차 기준, 그 밖 → 판단 불가.\n")
    say("| 날짜 | 요일 | 행사 | 관객 수 | 예정 종료 | 비교일 | 잠실동 피크 칸(초과) | 마곡동 피크 칸(초과) | 지연(분) | 마곡동 평균 통행시간 | 패널 퇴장 피크 |")
    say("|---|---|---|---|---|---|---|---|---|---|---|")
    ew = pd.read_csv(os.path.join(OUT, "25b_exit_windows_v3.csv"), parse_dates=["date"]).set_index("date")
    rows, prow = [], []
    slots = list(range(17 * 60, 24 * 60, 15))
    for r, comps in days:
        dd, end = r["date"], float(r["scheduled_end"])
        pk = {}
        for dest in ["잠실동", "마곡동"]:
            s_e, st = stcis_series(dd, BANGI, EMD[dest])
            cs = [stcis_series(c, BANGI, EMD[dest])[0] for c in comps]
            ev = np.array([s_e.get(t, (0.0, np.nan))[0] for t in slots])
            base = np.mean([[c.get(t, (0.0, np.nan))[0] for t in slots] for c in cs], axis=0) if cs else np.full(len(slots), np.nan)
            exc = ev - base
            win = [i for i, t in enumerate(slots) if end * 60 + WIN_LO <= t <= end * 60 + WIN_HI]
            i = win[int(np.nanargmax(exc[win]))]
            tm = np.nanmean([s_e[t][1] for t in slots if t in s_e and s_e[t][0] > 0 and t in [slots[j] for j in win]]) / 60
            pk[dest] = (slots[i], exc[i], tm)
            for t, e_, b_ in zip(slots, ev, base):
                prow.append({"날짜": dd.date(), "도착": dest, "칸": t, "행사일": e_, "비교일 평균": b_, "초과": e_ - b_})
        lag = pk["마곡동"][0] - pk["잠실동"][0]
        ph = int(ew.loc[dd, "exit_peak_hour"]) if dd in ew.index and pd.notna(ew.loc[dd, "exit_peak_hour"]) else np.nan
        rows.append({"날짜": dd.date(), "요일": "주말" if r["is_weekend"] else "평일", "행사": r["event_name"], "관객 수": r["scale_day"], "예정 종료": end,
                     "비교일": ", ".join(str(c.date()) for c in comps), "비교일 수": len(comps),
                     "잠실동 피크": pk["잠실동"][0], "잠실동 피크 초과": pk["잠실동"][1], "마곡동 피크": pk["마곡동"][0], "마곡동 피크 초과": pk["마곡동"][1],
                     "지연(분)": lag, "잠실동 통행시간(분)": pk["잠실동"][2], "마곡동 통행시간(분)": pk["마곡동"][2], "패널 퇴장 피크 시간": ph})
        hm = lambda t: f"{t // 60}:{t % 60:02d}"
        say(f"| {dd.date()} | {rows[-1]['요일']} | {r['event_name'][:28]} | {r['scale_day']:,.0f} | {hm(int(round(end * 60)))} | {rows[-1]['비교일']} | "
            f"{hm(pk['잠실동'][0])} ({pk['잠실동'][1]:+.0f}) | {hm(pk['마곡동'][0])} ({pk['마곡동'][1]:+.0f}) | {lag:+d} | {pk['마곡동'][2]:.0f}분 | {ph}시 |")
    c3 = pd.DataFrame(rows)
    c3.to_csv(os.path.join(OUT, "20_b0pp_time_check.csv"), index=False, encoding="utf-8-sig")
    pp = pd.DataFrame(prow)
    pp.to_csv(os.path.join(OUT, "20_b0pp_peak_profiles.csv"), index=False, encoding="utf-8-sig")
    n_le15 = int((c3["지연(분)"].abs() <= 15).sum())
    n_ge30 = int((c3["지연(분)"] >= 30).sum())
    v = "승차(출발) 시각 기준" if n_le15 >= 5 else "하차(도착) 시각 기준" if n_ge30 >= 5 else "판단 불가"
    say(f"\n- 지연 ≤ 15분인 날 {n_le15}/6, 지연 ≥ 30분인 날 {n_ge30}/6. 잠실동·마곡동 평균 통행시간(창 안, 행사일) "
        f"{c3['잠실동 통행시간(분)'].mean():.0f}분·{c3['마곡동 통행시간(분)'].mean():.0f}분(차이 {c3['마곡동 통행시간(분)'].mean() - c3['잠실동 통행시간(분)'].mean():.0f}분 — 하차 기준이면 피크가 이만큼 늦어야 한다).")
    say(f"- **B0'' 판정(고정 규칙): {v}.**")
    weak = c3[(c3["잠실동 피크 초과"] < 20) | (c3["마곡동 피크 초과"] < 20)]
    if len(weak):
        say(f"- 주의: 피크 칸 초과가 20명 미만인 쌍이 있는 날 {len(weak)}일(" + ", ".join(str(d) for d in weak["날짜"]) + ") — 피크 위치가 잡음에 흔들릴 수 있다.")
    if (c3["비교일 수"] < 2).any():
        say("- 비교일이 규칙(2일)보다 적은 날: " + ", ".join(f"{r['날짜']} {r['비교일 수']}일" for _, r in c3[c3["비교일 수"] < 2].iterrows()) + "(±8주 안 같은 요일 비행사일 부족).")
    # ---- 보조 확인: STCIS 시간별 합계(잠실동+마곡동) vs 패널 올림픽공원 시간별 초과 승차, 시차 0·+1시간
    m21 = _import21()
    pex, _ = m21.survey_excess([pd.Timestamp(d) for d in c3["날짜"]])
    say("\n**보조 확인(판정에 쓰지 않음): STCIS 시간별 초과(방이동 → 잠실동+마곡동) vs 패널 올림픽공원(5+9) 시간별 초과 승차, 17~23시**")
    say("| 날짜 | 상관(시차 0) | 상관(STCIS가 패널보다 1시간 늦음) | STCIS 피크 시간 | 패널 피크 시간 |")
    say("|---|---|---|---|---|")
    hrs = list(range(17, 24))
    cr = []
    for d in c3["날짜"]:
        z = pp[pp["날짜"] == d].assign(h=lambda q: q["칸"] // 60).groupby("h")["초과"].sum().reindex(hrs)
        pv = pd.Series(pex[pd.Timestamp(d)]).reindex(hrs + [24])
        c0 = np.corrcoef(z.values, pv.reindex(hrs).values)[0, 1]
        c1 = np.corrcoef(z.values[1:], pv.reindex(hrs).values[:-1])[0, 1]
        cr.append((c0, c1))
        say(f"| {d} | {c0:+.2f} | {c1:+.2f} | {int(z.idxmax())}시 | {int(pv.reindex(hrs).idxmax())}시 |")
    say(f"- 평균 상관: 시차 0 {np.mean([a for a, _ in cr]):+.2f}, 시차 +1시간 {np.mean([b for _, b in cr]):+.2f}.")
    return v, c3


# =============================================================
# B1 도착 법정동 (TOPIS 동별 수단 OD, 30번 방식 초과 → 법정동 묶음)
# =============================================================
SGG = {"종로구": "11110", "중구": "11140", "용산구": "11170", "성동구": "11200", "광진구": "11215", "동대문구": "11230", "중랑구": "11260", "성북구": "11290",
       "강북구": "11305", "도봉구": "11320", "노원구": "11350", "은평구": "11380", "서대문구": "11410", "마포구": "11440", "양천구": "11470", "강서구": "11500",
       "구로구": "11530", "금천구": "11545", "영등포구": "11560", "동작구": "11590", "관악구": "11620", "서초구": "11650", "강남구": "11680", "송파구": "11710",
       "강동구": "11740", "하남시": "41450", "구리시": "41310", "남양주시": "41360", "과천시": "41290"}
ADMIN_TO_LEGAL = {("영등포구", "여의동"): "여의도동", ("송파구", "오륜동"): "오륜동", ("송파구", "잠실6동"): "신천동", ("송파구", "잠실7동"): "신천동",
                  ("강동구", "상일제1동"): "상일동", ("강동구", "상일제2동"): "상일동", ("송파구", "위례동"): "장지동", ("강남구", "일원본동"): "일원동"}
TARGET30 = {"오륜동", "방이2동"}     # 30번과 같은 출발 행정동(올림픽공원)


def legal_name(gu, dong):
    import re
    if (gu, dong) in ADMIN_TO_LEGAL:
        return ADMIN_TO_LEGAL[(gu, dong)]
    n = re.sub(r"제?\d+(·\d+)*(가)?동$", "동", dong)
    n = re.sub(r"본동$", "동", n)
    return n


def b1(max_n=40, share_target=0.60):
    from common.baselines import METHOD_DOW
    from common.od import daily_excess
    from tools.stcis_quarterod import area_codes
    say("\n## B1. 도착 법정동 (TOPIS 동별 수단 OD 행사일 초과 → 법정동)")
    cal = pd.read_csv(os.path.join(paths.PROC, "calendar.csv"), parse_dates=["date"])
    ev = pd.read_csv(os.path.join(paths.PROC, "events_all_v2.csv"), parse_dates=["date"])
    excl = pd.to_datetime(pd.read_csv(os.path.join(paths.PROC, "excluded_dates.csv"))["date"])
    base_events = pd.DatetimeIndex(sorted(set(ev["date"]) | set(excl)))
    dm = pd.read_parquet(os.path.join(paths.PROC, "od", "dong_mode_od.parquet"))
    tot = pd.read_parquet(os.path.join(paths.PROC, "od", "seoul_od_daily_total.parquet")).set_index("date")
    o = dm[(dm["출발_구"] == "송파구") & dm["출발_동"].isin(TARGET30)].copy()
    o["key"] = o["도착_구"] + " " + o["도착_동"]
    t30 = pd.read_csv(os.path.join(OUT, "30_event_od_excess.csv"), parse_dates=["date"])
    main_days = t30[(t30["기준선방법"] == METHOD_DOW) & t30["date"].dt.year.isin([2023, 2024])]["date"]
    vol = o[o["date"].isin(main_days)].groupby("key")["지하철_승객수"].sum().sort_values(ascending=False)
    keys = list(vol.index[:200])                      # 계산량 때문에 행사일 지하철 통행 상위 200개 행정동만 기준선 계산(나머지 몫은 아래에 보고)
    piv = o[o["key"].isin(keys)].pivot_table(index="date", columns="key", values="지하철_승객수", aggfunc="sum").fillna(0)
    exd, _, _ = daily_excess(piv, cal, base_events, tot["총_승객수"])
    s = exd.reindex(main_days).clip(lower=0).sum()
    allx = o[o["date"].isin(main_days)]
    say(f"- 대상: 2023~2024 행사일 중 30번 메인(요일별 기준선) {len(main_days)}일, 출발 행정동 {'·'.join(sorted(TARGET30))}(30번과 같음), 지하철 통행. "
        f"행사일 지하철 통행 상위 200개 행정동이 전체의 {vol.iloc[:200].sum() / vol.sum():.1%}다(나머지는 계산에서 뺌).")
    a = pd.DataFrame({"key": s.index, "초과": s.values})
    a["구"], a["행정동"] = a["key"].str.split(" ").str[0], a["key"].str.split(" ").str[1]
    a["법정동"] = [legal_name(g, d_) for g, d_ in zip(a["구"], a["행정동"])]
    # STCIS 코드 대응
    codes = {}
    for g in sorted(set(a["구"])):
        if g in SGG:
            for r in area_codes(SGG[g]).get("result", []) or []:
                codes[(g, r["emdNm"])] = r["emdCd"]
    a["법정동코드"] = [codes.get((g, n)) for g, n in zip(a["구"], a["법정동"])]
    lg = a.groupby(["구", "법정동"], as_index=False).agg(초과=("초과", "sum"), 행정동=("행정동", lambda x: "·".join(x)), 법정동코드=("법정동코드", "first"))
    lg = lg.sort_values("초과", ascending=False).reset_index(drop=True)
    lg["몫"] = lg["초과"] / a["초과"].sum()
    lg["누적"] = lg["몫"].cumsum()
    a.to_csv(os.path.join(OUT, "20_b1_admin_to_legal.csv"), index=False, encoding="utf-8-sig")
    unm = lg[lg["법정동코드"].isna()]
    sel = lg[lg["법정동코드"].notna()].copy()
    sel["누적(코드 있는 것만)"] = sel["몫"].cumsum()
    n = int(min(max_n, (sel["누적(코드 있는 것만)"] < share_target).sum() + 1))
    sel = sel.head(n)
    lg.to_csv(os.path.join(OUT, "20_b1_destinations.csv"), index=False, encoding="utf-8-sig")
    say(f"- 행정동 → 법정동: 이름 규칙(숫자·'제'·'본' 떼기) + 예외 {len(ADMIN_TO_LEGAL)}건(여의동→여의도동, 잠실6·7동→신천동 등). 전체 대응표 20_b1_admin_to_legal.csv.")
    say(f"- STCIS 지역코드와 대응 안 된 법정동: {len(unm)}개, 초과 몫 {unm['몫'].sum():.1%}" + (" (" + ", ".join(f"{r['구']} {r['법정동']} {r['몫']:.1%}" for _, r in unm.head(8).iterrows()) + ")" if len(unm) else "") + ".")
    say(f"- **선택: 상위 {n}개 법정동, 초과 지하철 통행 몫 누적 {sel['몫'].sum():.1%}** (규칙: 누적 60% 이상까지, 최대 40곳).")
    sel["선택 누적"] = sel["몫"].cumsum()
    sel.to_csv(os.path.join(OUT, "20_b1_selected.csv"), index=False, encoding="utf-8-sig")
    say("| 전체 순위 | 구 | 법정동 | 묶은 행정동 | 초과 몫 | 선택 누적 |")
    say("|---|---|---|---|---|---|")
    for i, r in sel.iterrows():
        say(f"| {i + 1} | {r['구']} | {r['법정동']} | {r['행정동']} | {r['몫']:.1%} | {r['선택 누적']:.1%} |")
    say("- 한계: 출발은 STCIS 법정동 방이동 하나(오륜동 코드 없음), TOPIS 출발은 행정동 오륜동·방이2동. 일부 행정동은 두 법정동에 걸친다(이름 규칙으로 한쪽에 붙임).")
    return sel


# =============================================================
# B2 날짜와 수집
# =============================================================
def pick_days(years, n_each):
    """올림픽공원 저녁 행사일(예정 종료 시각 있음, 예정 종료 ≥ 18시), 평일·주말 각 n_each일, 관객 수 큰 순(같으면 이른 날)."""
    x = pd.read_csv(os.path.join(OUT, "stage2_event_days.csv"), parse_dates=["date"])
    x = x[x["date"].dt.year.isin(years) & x["scheduled_end"].notna() & (x["scheduled_end"] >= 18)]
    return pd.concat([x[x["is_weekend"] == wk].sort_values(["scale_day", "date"], ascending=[False, True]).head(n_each) for wk in (0, 1)])


N_COMP = 2        # v10-5 Q2: 비교일 2일(v10 B2는 3일)
TOP_ROUND1 = 8


def b2_plan():
    est = pick_days([2023, 2024], 15).assign(용도="추정")
    chk = pick_days([2025], 5).assign(용도="확인")
    days = pd.concat([est, chk])
    days["비교일"] = [comparison_days(d, N_COMP) for d in days["date"]]
    dates = sorted(set(days["date"]) | {c for cs in days["비교일"] for c in cs})
    dest = pd.read_csv(os.path.join(OUT, "20_b1_selected.csv"), dtype={"법정동코드": str})
    return days, dates, dest


def b2(collect=True):
    say("\n## B2. 날짜와 호출")
    days, dates, dest = b2_plan()
    assert max(dates) < pd.Timestamp("2026-10-01")
    n = len(dates) * len(dest)
    cached = sum(os.path.exists(cache_path(d.strftime("%Y%m%d"), BANGI, c)) for d in dates for c in dest["법정동코드"])
    say(f"- 추정용(2023~2024) 평일 {int(((days['용도'] == '추정') & (days['is_weekend'] == 0)).sum())}일·주말 {int(((days['용도'] == '추정') & (days['is_weekend'] == 1)).sum())}일, "
        f"확인용(2025) 평일 {int(((days['용도'] == '확인') & (days['is_weekend'] == 0)).sum())}일·주말 {int(((days['용도'] == '확인') & (days['is_weekend'] == 1)).sum())}일. "
        "선택 규칙: 예정 종료 시각이 있는 저녁 행사(예정 종료 ≥ 18시), 관객 수 큰 순.")
    say(f"- 비교일: 같은 요일 비행사일 3일(±8주, 공휴일·평일 공휴일 전날 제외). 3일을 못 채운 행사일 {int((days['비교일'].map(len) < 3).sum())}일"
        + (" (" + ", ".join(f"{r['date'].date()} {len(r['비교일'])}일" for _, r in days[days['비교일'].map(len) < 3].iterrows()) + ")" if (days['비교일'].map(len) < 3).any() else "") + ".")
    say(f"- 호출 수 = 고유 날짜 {len(dates)} × 출발 1(방이동) × 도착 {len(dest)} = {n:,}건(이미 캐시 {cached:,}건). "
        "호출 한도는 명세·오류 코드에 없다. 2초 간격으로 호출하고(연결 실패 시 5분 쉬고 재시도), 한도 오류가 나면 그때까지 모든 날짜를 받은 상위 도착 동만 쓴다(도착 동 순서대로 수집).")
    days.assign(비교일=days["비교일"].map(lambda cs: ", ".join(str(c.date()) for c in cs))).to_csv(os.path.join(OUT, "20_b2_days.csv"), index=False, encoding="utf-8-sig")
    if not collect:
        return
    done_dest = 0
    stop = False
    for _, r in dest.iterrows():
        for d in dates:
            for attempt in range(25):          # 연결 실패(서버 무응답)면 5분 쉬고 다시, 최대 약 2시간
                try:
                    b, _ = fetch(d.strftime("%Y%m%d"), BANGI, r["법정동코드"], interval=2.0)
                    break
                except RuntimeError as e:
                    print(f"  연결 실패({r['법정동']} {d.date()}), 5분 뒤 다시 [{attempt + 1}/25]: {e}", flush=True)
                    time.sleep(300)
            else:
                say(f"- 수집 중단: {r['법정동']} {d.date()}에서 연결 실패가 2시간 넘게 이어짐 — 상위 {done_dest}개 도착 동만 쓴다.")
                stop = True
                break
            if "result" not in b and b.get("status") != "NOT_FOUND":     # NOT_FOUND = 그 날 그 쌍 통행 없음(빈 값으로 둔다)
                say(f"- 수집 중단: {r['법정동']} {d.date()} 응답 이상 {str(b)[:200]} — 상위 {done_dest}개 도착 동만 쓴다.")
                stop = True
                break
        if stop:
            break
        done_dest += 1
        print(f"  [{done_dest}/{len(dest)}] {r['법정동']} 완료 ({time.time() - T0:.0f}초)", flush=True)
    say(f"- 수집 완료 도착 동: {done_dest}/{len(dest)}.")


# =============================================================
# B3 도착 모양 추정, B4 p 간접 신호
# =============================================================
SHAPE_DEF = {"U60": None, "C30": (30, 0.8), "C20": (20, 0.8)}     # 15번과 같은 정의


def assumed_bins(shape, h0, end_h):
    """15번 arrival_curve와 같은 식을 15분 칸 4개로 묶는다."""
    a = np.ones(60) / 60.0
    if SHAPE_DEF[shape] is not None:
        dur, share = SHAPE_DEF[shape]
        start = int(np.clip((end_h * 60 + 30) - h0 * 60, 0, 60 - dur))
        a = np.full(60, (1 - share) / (60 - dur))
        a[start:start + dur] = share / dur
    return a.reshape(4, 15).sum(1)


def complete_dests(days, dates, dest):
    ok = []
    for _, r in dest.iterrows():
        if all(os.path.exists(cache_path(d.strftime("%Y%m%d"), BANGI, r["법정동코드"])) for d in dates):
            ok.append((r["법정동"], r["법정동코드"]))
    return ok


def day_profile(d, comps, codes):
    slots = list(range(18 * 60, 24 * 60, 15))
    ev = np.zeros(len(slots))
    base = np.zeros(len(slots))
    tm_e = {c: {} for c in codes}
    for c in codes:
        s_e, _ = stcis_series(d, BANGI, c)
        ev += [s_e.get(t, (0.0, np.nan))[0] for t in slots]
        cs = [stcis_series(x, BANGI, c)[0] for x in comps]
        base += np.mean([[q.get(t, (0.0, np.nan))[0] for t in slots] for q in cs], axis=0)
    return pd.DataFrame({"칸": slots, "행사일": ev, "비교일 평균": base, "초과": ev - base})


def b3(top=None):
    """top=None: 모든 날짜를 받은 도착 동 전체(메인 결정). top=8: 상위 8개 동 중간 결과(v10-5 Q3, 메인 결정에 쓰지 않음, 산출 접미사 _top8)."""
    sfx = f"_top{top}" if top else ""
    say(f"\n## B3{' (중간: 상위 ' + str(top) + '개 도착 동, 메인 결정에 쓰지 않음)' if top else ''}. 도착 모양 추정 (STCIS 15분 OD, 출발 방이동 → 수집 도착 동 합계)")
    days, dates, dest = b2_plan()
    codes = complete_dests(days, dates, dest.head(top) if top else dest)
    ew = pd.read_csv(os.path.join(OUT, "25b_exit_windows_v3.csv"), parse_dates=["date"]).set_index("date")
    reduced = False
    if codes:
        use = days[days["비교일"].map(len) > 0].copy()
        say(f"- 도착 동: B1 상위 {len(dest)}곳 중 모든 날짜를 받은 {len(codes)}곳(" + ", ".join(n for n, _ in codes) + f"), B1 초과 몫 {dest[dest['법정동'].isin([n for n, _ in codes])]['몫'].sum():.1%}.")
    else:
        reduced = True
        say("- **수집 미완(축소판):** STCIS 서버가 이 세션 중 응답하지 않아(연결 시간 초과, 성공 130건 뒤) B2 목록을 다 받지 못했다. "
            "B0'·B0''에서 이미 받은 행사일 9일 × 도착 2곳(잠실동·마곡동)으로 대신 추정한다. STCIS 시각은 승차 시각(B0'')이라 출발 쪽 퇴장 모양은 도착 동에 크게 기대지 않지만, 표본이 작다.")
        b0 = pd.concat([pd.read_csv(os.path.join(OUT, "20_b0p_time_check.csv")).drop_duplicates("날짜")[["날짜", "요일"]],
                        pd.read_csv(os.path.join(OUT, "20_b0pp_time_check.csv"))[["날짜", "요일"]]])
        ed = pd.read_csv(os.path.join(OUT, "stage2_event_days.csv"), parse_dates=["date"]).set_index("date")
        use = pd.DataFrame({"date": pd.to_datetime(b0["날짜"])}).drop_duplicates()
        use["is_weekend"] = (b0["요일"].values == "주말").astype(int)
        use["scheduled_end"] = [ed.loc[d, "scheduled_end"] for d in use["date"]]
        use["scale_day"] = [ed.loc[d, "scale_day"] for d in use["date"]]
        use["venue"] = [ed.loc[d, "venue"] for d in use["date"]]
        use["event_name"] = [ed.loc[d, "event_name"] for d in use["date"]]
        use["용도"] = "추정"
        use["비교일"] = [comparison_days(d, 2) for d in use["date"]]
        codes = [("잠실동", EMD["잠실동"]), ("마곡동", EMD["마곡동"])]
    rows, prof = [], []
    for _, r in use.iterrows():
        d, end = r["date"], float(r["scheduled_end"])
        pf = day_profile(d, r["비교일"], [c for _, c in codes])
        pf["상대(분)"] = pf["칸"] - end * 60
        h0 = int(ew.loc[d, "exit_peak_hour"]) if d in ew.index and pd.notna(ew.loc[d, "exit_peak_hour"]) else None
        src = "패널 퇴장 피크(25b)"
        if h0 is None:
            w = pf[pf["상대(분)"].between(-30, 120)]
            h0 = int(w.assign(h=w["칸"] // 60).groupby("h")["초과"].sum().idxmax())
            src = "STCIS 초과 최대 시간"
        hb = pf[(pf["칸"] >= h0 * 60) & (pf["칸"] < h0 * 60 + 60)]["초과"].clip(lower=0).to_numpy()
        if len(hb) < 4 or hb.sum() <= 0:
            continue
        obs = hb / hb.sum()
        win = pf[pf["상대(분)"].between(-30, 120)]
        rec = {"날짜": d.date(), "요일": "주말" if r["is_weekend"] else "평일", "용도": r["용도"], "공연장": r["venue"], "행사": r["event_name"], "관객 수": r["scale_day"],
               "예정 종료": end, "피크 시간": h0, "피크 출처": src, "비교일 수": len(r["비교일"]), "피크 1시간 초과(명)": float(hb.sum()),
               "창 안 초과 합(명)": float(win["초과"].clip(lower=0).sum()), "피크 1시간 몫(창 안)": float(hb.sum() / max(win["초과"].clip(lower=0).sum(), 1e-9))}
        for i in range(4):
            rec[f"관측 칸{i + 1}"] = obs[i]
        for sh in SHAPE_DEF:
            ab = assumed_bins(sh, h0, end)
            rec[f"SSE {sh}"] = float(((obs - ab) ** 2).sum())
            for i in range(4):
                rec[f"{sh} 칸{i + 1}"] = ab[i]
        rows.append(rec)
        prof.append(pf.assign(날짜=d.date(), 요일=rec["요일"], 용도=r["용도"]))
    t = pd.DataFrame(rows)
    pd.concat(prof).to_csv(os.path.join(OUT, f"20_b3_profiles{sfx}.csv"), index=False, encoding="utf-8-sig")
    est = t[t["용도"] == "추정"].copy()
    # OBS: 요일유형별 관측 평균 곡선. 사전 결정: 비교 공정성을 위해 SSE는 한 날 빼고 평균(LOO)으로 낸다(제자리 SSE도 함께 보고).
    bins = [f"관측 칸{i + 1}" for i in range(4)]
    obs_curve, loo, ins = {}, [], []
    for g, x in est.groupby("요일"):
        obs_curve[g] = x[bins].mean().to_numpy()
        for i, r in x.iterrows():
            others = x.drop(i)[bins].mean().to_numpy() if len(x) > 1 else np.full(4, np.nan)
            loo.append((i, float(((r[bins].to_numpy(float) - others) ** 2).sum())))
            ins.append((i, float(((r[bins].to_numpy(float) - obs_curve[g]) ** 2).sum())))
    est["SSE OBS(LOO)"] = pd.Series(dict(loo))
    est["SSE OBS(제자리)"] = pd.Series(dict(ins))
    t = t.merge(est[["날짜", "SSE OBS(LOO)", "SSE OBS(제자리)"]], on="날짜", how="left")
    t.to_csv(os.path.join(OUT, f"20_b3_days{sfx}.csv"), index=False, encoding="utf-8-sig")
    say(f"- 추정용 {len(est)}일(평일 {int((est['요일'] == '평일').sum())}, 주말 {int((est['요일'] == '주말').sum())}), 확인용 {int((t['용도'] == '확인').sum())}일. "
        "15분 칸 초과 = 행사일 − 같은 요일 비행사일 평균(18:00~24:00). 피크 1시간 = 그날 패널 올림픽공원 퇴장 피크 시간(25b, 15번의 h0와 같은 시각 단위). "
        "그 안 4칸의 초과(음수는 0)를 합 1로 나눈 비율을 15번 가정(집중 시작 = 예정 종료 + 30분, 피크 시간 안으로 자름)과 비교했다.")
    say("\n**15분 칸 비율: 관측 평균 대 가정 (추정용 2023~2024, 피크 1시간 안 칸1 = :00~:14 … 칸4 = :45~:59)**")
    say("| 요일 | 일수 | 관측 평균 | 관측 10~90% (칸별) | U60 평균 | C30 평균 | C20 평균 |")
    say("|---|---|---|---|---|---|---|")
    for g, x in est.groupby("요일"):
        say(f"| {g} | {len(x)} | " + " / ".join(f"{v:.2f}" for v in x[bins].mean()) + " | "
            + " / ".join(f"{x[b].quantile(.1):.2f}~{x[b].quantile(.9):.2f}" for b in bins) + " | "
            + " | ".join(" / ".join(f"{x[f'{sh} 칸{i + 1}'].mean():.2f}" for i in range(4)) for sh in SHAPE_DEF) + " |")
    sse = {sh: est[f"SSE {sh}"].mean() for sh in SHAPE_DEF}
    sse_obs_loo, sse_obs_in = est["SSE OBS(LOO)"].mean(), est["SSE OBS(제자리)"].mean()
    best = min(sse, key=sse.get)
    main = "OBS" if sse[best] >= 2 * sse_obs_loo else best
    say("\n**제곱오차 평균(날짜별 4칸 합의 평균, 추정용)**")
    say("| 가정 | 전체 | 평일 | 주말 | 2025 확인용 |")
    say("|---|---|---|---|---|")
    chk = t[t["용도"] == "확인"]
    for sh in SHAPE_DEF:
        say(f"| {sh} | {sse[sh]:.4f} | {est[est['요일'] == '평일'][f'SSE {sh}'].mean():.4f} | {est[est['요일'] == '주말'][f'SSE {sh}'].mean():.4f} | "
            + (f"{chk[f'SSE {sh}'].mean():.4f}" if len(chk) else "-") + " |")
    if len(chk):
        chk_obs = np.mean([((r[bins].to_numpy(float) - obs_curve[r["요일"]]) ** 2).sum() for _, r in chk.iterrows() if r["요일"] in obs_curve])
    say(f"| OBS(한 날 빼고 평균) | {sse_obs_loo:.4f} | {est[est['요일'] == '평일']['SSE OBS(LOO)'].mean():.4f} | {est[est['요일'] == '주말']['SSE OBS(LOO)'].mean():.4f} | "
        + (f"{chk_obs:.4f}" if len(chk) else "-") + " |")
    say(f"| OBS(제자리, 참고) | {sse_obs_in:.4f} | - | - | - |")
    say(f"- **사전 규칙:** 세 가정 중 제곱오차가 가장 작은 {best}({sse[best]:.4f}); OBS(한 날 빼고, {sse_obs_loo:.4f})의 2배 {'이상 → OBS를 메인으로.' if main == 'OBS' else '미만 → ' + best + '를 메인으로.'} "
        f"**도착 모양 메인 = {main}.** OBS 곡선(평일·주말)을 15번 입력으로 추가한다(15분 칸 안은 고르게).")
    say(f"- 피크 1시간에 든 몫(창 −30~+120분 안 양의 초과 대비): 중앙값 {est['피크 1시간 몫(창 안)'].median():.2f}(10~90% {est['피크 1시간 몫(창 안)'].quantile(.1):.2f}~{est['피크 1시간 몫(창 안)'].quantile(.9):.2f}). "
        "15번은 피크 1시간 수요만 넣으므로 나머지는 앞뒤 시간으로 흩어진다.")
    # 공연장·규모별
    say("\n**공연장·관객 규모별 SSE(추정용)**")
    say("| 묶음 | 일수 | U60 | C30 | C20 | OBS(LOO) | 판단 |")
    say("|---|---|---|---|---|---|---|")
    med = est["관객 수"].median()
    for lab, x in [("KSPO DOME", est[est["공연장"] == "KSPO DOME"]), ("그 밖 공연장", est[est["공연장"] != "KSPO DOME"]),
                   (f"관객 수 ≥ {med:,.0f}", est[est["관객 수"] >= med]), (f"관객 수 < {med:,.0f}", est[est["관객 수"] < med])]:
        if not len(x):
            continue
        say(f"| {lab} | {len(x)} | " + " | ".join(f"{x[f'SSE {sh}'].mean():.4f}" for sh in SHAPE_DEF) + f" | {x['SSE OBS(LOO)'].mean():.4f} | "
            + ("확정 불가(5일 미만)" if len(x) < 5 else "") + " |")
    say("- 오프셋 주의: 15번 시나리오는 평일 예정 종료 22:00·피크 22시, 주말 19:00·피크 20시다. 관측일의 (피크 시간 − 예정 종료) 분포: "
        + ", ".join(f"{g} " + "/".join(f"{v:+.1f}h" for v in sorted((x['피크 시간'] - x['예정 종료']).round(2))) for g, x in est.groupby("요일")) + ".")
    # v10-5 Q4 사전 규칙: 날짜 부트스트랩(2,000회)에서 메인이 최선인 비율 ≥ 80%면 '실측 확정'.
    rng = np.random.default_rng(20261112)
    cols_sse = {sh: f"SSE {sh}" for sh in SHAPE_DEF}
    cols_sse["OBS"] = "SSE OBS(LOO)"
    wins = 0
    for _ in range(2000):
        bs = est.iloc[rng.integers(0, len(est), len(est))]
        m3 = {sh: bs[c].mean() for sh, c in cols_sse.items() if sh != "OBS"}
        b_ = min(m3, key=m3.get)
        pick = "OBS" if m3[b_] >= 2 * bs[cols_sse["OBS"]].mean() else b_
        wins += pick == main
    stab = wins / 2000
    confirmed = bool(stab >= 0.8 and not reduced and not top)
    # 관측 편차 범위: 피크 1시간 안 무게중심(칸 번호 가중 평균) 하위·상위 20% 날의 평균 곡선(요일유형별)
    est["무게중심"] = (est[bins].to_numpy(float) * np.arange(4)).sum(1)
    early, late = {}, {}
    for g, x in est.groupby("요일"):
        k = max(2, int(round(len(x) * 0.2)))
        xs = x.sort_values("무게중심")
        early[g] = xs.head(k)[bins].mean().to_numpy()
        late[g] = xs.tail(k)[bins].mean().to_numpy()
    say(f"- **실측 확정 판정(사전 규칙: 날짜 부트스트랩 2,000회에서 메인 '{main}'이 다시 뽑히는 비율 ≥ 80%):** {stab:.0%} → "
        + ("**확정.** 15번 도착 모양 축을 '메인 + 관측 이른 쪽·늦은 쪽(무게중심 하위·상위 20% 날 평균)'으로 줄인다." if confirmed else
           ("확정 아님(축소판·중간 결과는 판정 대상 아님)." if (reduced or top) else "**확정 아님.** 15번 도착 모양 축은 U60·C30·C20·OBS를 유지한다.")))
    say("- 관측 이른 쪽/늦은 쪽 곡선: " + "; ".join(f"{g} 이른 " + "/".join(f"{v:.2f}" for v in early[g]) + ", 늦은 " + "/".join(f"{v:.2f}" for v in late[g]) for g in early) + ".")
    js = {"main": main, "confirmed": confirmed, "stability": stab, "obs_early": {g: [float(v) for v in c] for g, c in early.items()},
          "obs_late": {g: [float(v) for v in c] for g, c in late.items()}, "obs": {g: [float(v) for v in c] for g, c in obs_curve.items()}, "sse": {**{k: float(v) for k, v in sse.items()}, "OBS_LOO": float(sse_obs_loo)},
          "n_days": int(len(est)), "reduced": reduced, "dests": [n for n, _ in codes]}
    import json
    with open(os.path.join(OUT, f"20_arrival_obs{sfx}.json"), "w", encoding="utf-8") as f:
        json.dump(js, f, ensure_ascii=False, indent=1)
    plot_b3(pd.read_csv(os.path.join(OUT, f"20_b3_profiles{sfx}.csv")), est, sfx)
    say(f"\n![도착 모양](figures/20_arrival_shape{sfx}.png)\n")
    return js


def plot_b3(pf, est, sfx=""):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["AppleGothic", "Malgun Gothic", "Noto Sans CJK KR", "sans-serif"]
    plt.rcParams["axes.unicode_minus"] = False
    ink, muted, grid, surf = "#0b0b0b", "#52514e", "#e6e5e0", "#fcfcfb"
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), facecolor=surf, sharey=True)
    pf = pf[pf["용도"] == "추정"]
    for ax, g in zip(axes, ["평일", "주말"]):
        ax.set_facecolor(surf)
        x = pf[(pf["요일"] == g) & pf["상대(분)"].between(-30, 120)].copy()
        for d, y in x.groupby("날짜"):
            tot = y["초과"].clip(lower=0).sum()
            ax.plot(y["상대(분)"], y["초과"] / tot if tot > 0 else y["초과"], color="#c9c8c2", linewidth=1)
        x["몫"] = x.groupby("날짜")["초과"].transform(lambda q: q / q.clip(lower=0).sum())
        m = x.groupby("상대(분)")["몫"].mean()
        ax.plot(m.index, m.values, color="#2a78d6", linewidth=2.4, marker="o", markersize=5, markeredgecolor=surf, label="관측 평균")
        ax.axvline(0, color=muted, linewidth=0.8)
        ax.axvline(30, color="#eb6834", linewidth=1, linestyle="--", label="예정 종료 + 30분(15번 집중 시작)")
        ax.set_title(f"{g} (n = {x['날짜'].nunique()})", loc="left", fontsize=11, color=ink)
        ax.set_xlabel("예정 종료 기준 분(15분 칸 시작)", color=muted, fontsize=9)
        ax.grid(axis="y", color=grid, linewidth=0.6)
        for sp in ["top", "right"]:
            ax.spines[sp].set_visible(False)
        for sp in ["left", "bottom"]:
            ax.spines[sp].set_color(grid)
        ax.tick_params(colors=muted, length=0)
    axes[0].set_ylabel("15분 칸 초과 ÷ 창 안 양의 초과 합", color=muted, fontsize=9)
    h, l_ = axes[0].get_legend_handles_labels()
    fig.legend(h, l_, loc="upper right", frameon=False, fontsize=9, ncol=2)
    fig.suptitle("STCIS 15분 OD — 방이동 출발 행사일 초과의 시간 모양 (2023~2024, 날짜별 회색)", x=0.01, ha="left", fontsize=12, color=ink)
    fig.tight_layout(rect=[0, 0, 1, 0.88])
    os.makedirs(paths.FIG, exist_ok=True)
    fig.savefig(os.path.join(paths.FIG, f"20_arrival_shape{sfx}.png"), dpi=150, facecolor=surf)
    plt.close(fig)


def b4():
    say("\n## B4. p 간접 신호 (참고만): 급행이 크게 빠른 도착 동의 평균 통행시간")
    days, dates, dest = b2_plan()
    tg = {"논현동": "신논현", "반포동": "고속터미널", "노량진동": "노량진"}
    have = [(n, dest.loc[dest["법정동"] == n, "법정동코드"].iloc[0]) for n in tg if (dest["법정동"] == n).any()]
    have = [(n, c) for n, c in have if all(os.path.exists(cache_path(d.strftime("%Y%m%d"), BANGI, c)) for d in dates)]
    if not have:
        say("- 자료 없음(수집 미완). p는 바꾸지 않는다.")
        return
    say("| 도착 동(역) | 요일 | 퇴장 피크 1시간 평균 통행시간 행사일 | 비교일 | 차이(분) |")
    say("|---|---|---|---|---|")
    ew = pd.read_csv(os.path.join(OUT, "25b_exit_windows_v3.csv"), parse_dates=["date"]).set_index("date")
    for n, c in have:
        for g, x in days[(days["용도"] == "추정") & (days["비교일"].map(len) > 0)].groupby("is_weekend"):
            te, tb = [], []
            for _, r in x.iterrows():
                d = r["date"]
                if d not in ew.index or pd.isna(ew.loc[d, "exit_peak_hour"]):
                    continue
                h0 = int(ew.loc[d, "exit_peak_hour"])
                s_e, _ = stcis_series(d, BANGI, c)
                sl = [h0 * 60 + k for k in (0, 15, 30, 45)]
                w = [(s_e[t][0], s_e[t][1]) for t in sl if t in s_e]
                if w:
                    te.append(sum(a * b for a, b in w) / sum(a for a, _ in w))
                for q in r["비교일"]:
                    s_b, _ = stcis_series(q, BANGI, c)
                    w = [(s_b[t][0], s_b[t][1]) for t in sl if t in s_b]
                    if w:
                        tb.append(sum(a * b for a, b in w) / sum(a for a, _ in w))
            if te and tb:
                say(f"| {n}({tg[n]}) | {'주말' if g else '평일'} | {np.mean(te) / 60:.1f}분 | {np.mean(tb) / 60:.1f}분 | {(np.mean(te) - np.mean(tb)) / 60:+.1f} |")
    say("- 평균 통행시간에는 대기·환승·수단 섞임이 들어 있어 p를 정할 수 없다. 방향만 본다(행사일에 더 길면 급행을 못 타거나 기다리는 쪽). p는 22번 값을 쓴다.")


def q2(rounds=(1, 2)):
    """v10-5 Q2: 두 바퀴 수집(1바퀴 상위 8개 도착 동, 2바퀴 나머지). 묶음 = 행사일 + 비교일 × 그 바퀴 도착 동."""
    from tools.stcis_quarterod import calls_today, collect
    say("\n## Q2. STCIS 수집 (v10-5)")
    days, dates, dest = b2_plan()
    assert max(dates) < pd.Timestamp("2026-10-01")
    n_all = len(dates) * len(dest)
    cached = sum(os.path.exists(cache_path(d.strftime("%Y%m%d"), BANGI, c)) for d in dates for c in dest["법정동코드"])
    say(f"- 날짜: 행사일 {len(days)}일(추정 {int((days['용도'] == '추정').sum())}·확인 {int((days['용도'] == '확인').sum())}) + 비교일(같은 요일 비행사일 {N_COMP}일) → 고유 날짜 {len(dates)}. "
        f"도착 동 {len(dest)}곳(B1 규칙, 초과 몫 {dest['몫'].sum():.1%}). 총 요청 {n_all:,}건, 캐시 {cached:,}건, 남은 호출 {n_all - cached:,}건(하루 상한 9,000건 안).")
    prog = os.path.join(OUT, "20_collect_progress.csv")
    for rd in rounds:
        sub = dest.head(TOP_ROUND1) if rd == 1 else dest.iloc[TOP_ROUND1:]
        bundles = []
        for _, r in days.iterrows():
            ds = [r["date"]] + list(r["비교일"])
            bundles.append((str(r["date"].date()), [(d.strftime("%Y%m%d"), BANGI, c) for d in ds for c in sub["법정동코드"]]))
        print(f"[{rd}바퀴] 도착 {len(sub)}곳, 묶음 {len(bundles)}", flush=True)
        st, calls, fails = collect(bundles, prog, gap=5.0, daily_cap=9000, label=f"{rd}바퀴")
        say(f"- {rd}바퀴(도착 {len(sub)}곳, 초과 몫 {sub['몫'].sum():.1%}): {st}, 호출 {calls}, 실패 {fails}, 오늘 시도 누계 {calls_today()}.")
        if st != "완료":
            break


STEPS = {"b0p": b0p, "b0pp": b0pp, "b1": b1, "b2": b2, "q2": q2, "b3top8": lambda: b3(top=8), "b3": b3, "b4": b4}


def write_report():
    head = (f"# 20번 보고서 — STCIS 15분 단위 OD로 도착 모양 검증 (v10 B)\n\n- 실행: `python 정기세션/scripts/pipeline/20_arrival_shape.py` / 걸린 시간 {time.time() - T0:.0f}초\n"
            "- API: https://stcis.go.kr/openapi/quarterod.json (키는 .env, 응답은 data/external/stcis_quarterod/ 캐시)\n"
            "- 명세에 있는 것: 요청 변수(apikey·opratDate·stgEmdCd·arrEmdCd), 응답 필드(tzon 시간대, quater 15분단위, useStf 이용인원수, useTm 평균 통행시간), "
            "오류 코드 PARAM_REQUIRED·INVALID_TYPE·INVALID_RANGE·INVALID_KEY. 없는 것: 시간 기준, 수단, 호출 한도(초당 1회·지수 백오프로 호출).\n")
    with open(os.path.join(OUT, "20_report.md"), "w", encoding="utf-8") as f:
        body = []
        for k in STEPS:
            sp = os.path.join(SEC, f"{k}.md")
            if os.path.exists(sp):
                body.append(open(sp, encoding="utf-8").read())
        f.write(head + "\n" + "\n".join(body))
    print(f"\n저장: {os.path.join(OUT, '20_report.md')} ({time.time() - T0:.0f}초)")


SEC = os.path.join(OUT, "_20_sections")


if __name__ == "__main__":
    os.makedirs(SEC, exist_ok=True)
    for k in (sys.argv[1:] or list(STEPS)):
        lines.clear()
        STEPS[k]()
        with open(os.path.join(SEC, f"{k}.md"), "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
    write_report()
