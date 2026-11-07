# -*- coding: utf-8 -*-
"""
39_exit_shrinkage.py — 이탈 비율 안정화: 행사일(9일) 추정과 평상시(비행사 말일) 추정 비교·수축 (v5 39번)

- 역별 이탈 비율 r = (그 역 개찰구 하차 + 그 역에서 다른 노선 환승) / 기점 노선 일 승차(행사일은 초과분).
  관심 구간(38번) 역만 본다. 경로 배정은 31번과 같다(승차 호선 고정, 시각표 20230119판, 환승 3분).
- 행사일: 31번 구조 추정 9일, CI는 행사일 재추출. 평상시: 올림픽공원 출발 비행사 말일 OD(평일 17일, 2023~2025),
  주말은 비행사 주말 말일이 1일(추석)뿐이라 비행사 말일 전체를 합쳐 쓴다(31번과 같은 가정). CI는 말일 재추출.
- 판단 규칙(사전 고정): 관심 구간 역 중 '평상시 비율이 행사일 CI 안'인 역이 80% 이상
    → 수축 추정(분산 역수 가중 평균)을 메인. 아니면 행사일 추정 유지, 평상시는 '행선지 정보 없는 행사' 기본값.
- 2025 확인용 6일: 채택 추정의 CI 안에 2025 비율이 드는 역의 비율(한 번만 비교, 규칙 변경 없음).
실행 (프로젝트 루트):  python 정기세션/scripts/39_exit_shrinkage.py
"""
import os
import sys
import time
import warnings
from collections import defaultdict

import numpy as np
import pandas as pd

T0 = time.time()
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from common.baselines import group_keys, holiday_eves  # noqa: E402
from common.network import Network, load_timetable  # noqa: E402

PROC = os.path.join(ROOT, "data", "processed")
OUT = os.path.join(ROOT, "outputs")
TT23 = os.path.join(ROOT, "data", "external", "timetable", "서울교통공사_서울 도시철도 열차운행시각표_20230119.csv")
ORIGIN_NAME = "올림픽공원(한국체대)"
MAIN = {"9호선 강남 방면(→언주)": "9호선", "5호선 방화 방면 본선(→방화)": "5호선"}
DAYCODE = {"평일": "DAY", "주말": "SAT"}
CAP = {"9호선": 960, "5호선": 1280}
RULE = 0.8
N_BOOT, SEED = 1000, 42


def boot(per_day, rng):
    """per_day: DataFrame(date, x, E). 합산 비율과 재추출 분포."""
    g = per_day.groupby("date")[["x", "E"]].sum()
    r = g["x"].sum() / g["E"].sum()
    idx = np.arange(len(g))
    bs = np.array([g.iloc[p]["x"].sum() / g.iloc[p]["E"].sum() for p in (rng.choice(idx, len(idx)) for _ in range(N_BOOT))])
    return r, bs


def main():
    warnings.filterwarnings("ignore")
    lines = []
    say = lambda s="": (print(s), lines.append(s))
    rng = np.random.default_rng(SEED)
    fl = pd.read_csv(os.path.join(OUT, "31_station_flows_by_day.csv"), parse_dates=["date"])
    cor = pd.read_csv(os.path.join(OUT, "38_study_corridor.csv"))
    l24 = pd.read_csv(os.path.join(OUT, "24_link_congestion.csv"))
    l24 = l24[l24["방향비율_출처"] == "15번 가정"].drop_duplicates(["요일", "경로"])
    dB = {(r["요일"], r["경로"].split(" ")[0]): r["ΔB_피크(명/시)"] for _, r in l24.iterrows()}

    # 평상시 OD 배정 (기점 노선별, 날짜별)
    cal = pd.read_csv(os.path.join(PROC, "calendar.csv"), parse_dates=["date"])
    ev = pd.read_csv(os.path.join(PROC, "events_all_v2.csv"), parse_dates=["date"])
    excl = pd.to_datetime(pd.read_csv(os.path.join(PROC, "excluded_dates.csv"))["date"])
    key, eve = group_keys(cal), holiday_eves(cal)
    base_events = set(ev["date"]) | set(excl)
    od = pd.read_parquet(os.path.join(PROC, "od", "station_od_monthend_all.parquet"))
    od = od[(od["date"] <= "2025-12-31") & (od["승차_역"] == ORIGIN_NAME)]
    refs = sorted(d for d in od["date"].unique() if d not in base_events and not bool(eve.get(d, False)))
    refs_by = {"평일": [d for d in refs if key.get(d, 0) < 5], "주말": refs}
    tt = load_timetable(TT23)
    nets = {wk: Network(tt, DAYCODE[wk], origin_no_transfer={"올림픽공원"}) for wk in DAYCODE}
    normal = []
    for wk, net in nets.items():
        for L in ["9호선", "5호선"]:
            src = (L[0], "올림픽공원")
            sp = net.shortest(src)
            for d in refs_by[wk]:
                x = od[(od["date"] == d) & (od["승차_호선"] == L)].groupby(["하차_호선", "하차_역"])["총_승객수"].sum()
                dem = defaultdict(float)
                for (dl, dn), v in x.items():
                    node = net.dest_node(dl, dn, sp[0])
                    if node is not None and node != src:
                        dem[node] += v
                _, trans, gate, _ = net.assign(src, dem, sp)
                tot = sum(dem.values())
                exits = defaultdict(float)
                for n_, v in gate.items():
                    if n_[0] == L[0]:
                        exits[n_[1]] += v
                for (a, b), v in trans.items():
                    if a[0] == L[0]:
                        exits[a[1]] += v
                for stn, v in exits.items():
                    normal.append({"요일유형": wk, "기점노선": L, "date": d, "역": stn, "x": v, "E": tot})
    nm = pd.DataFrame(normal)

    # 역별 비교
    rows = []
    for rname, L in MAIN.items():
        for wk in ["평일", "주말"]:
            c = cor[(cor["경로"] == rname) & (cor["요일유형"] == wk) & cor["관심구간_포함"]].sort_values("순서")
            for _, link in c.iterrows():
                stn = link["도착역"]
                e = fl[(fl["경로"] == rname) & (fl["요일유형"] == wk) & (fl["역"] == stn)]
                ev_d = e[e["용도"] == "구조"].assign(x=lambda d: d["개찰구_하차"] + d["환승_이탈"], E=lambda d: d["기점노선_초과E"])
                ck_d = e[e["용도"] == "확인"].assign(x=lambda d: d["개찰구_하차"] + d["환승_이탈"], E=lambda d: d["기점노선_초과E"])
                r_ev, bs_ev = boot(ev_d, rng)
                n_d = nm[(nm["요일유형"] == wk) & (nm["기점노선"] == L)]
                n_all = n_d.drop_duplicates("date")[["date", "E"]]
                n_st = n_d[n_d["역"] == stn][["date", "x"]]
                n_st = n_all.merge(n_st, on="date", how="left").fillna({"x": 0.0})   # 그 역 이탈이 없던 날은 0명
                r_nm, bs_nm = boot(n_st, rng)
                lo, hi = np.percentile(bs_ev, [2.5, 97.5])
                v_ev, v_nm = np.var(bs_ev, ddof=1), np.var(bs_nm, ddof=1)
                w_ev, w_nm = 1 / v_ev, 1 / v_nm
                r_sh = (r_ev * w_ev + r_nm * w_nm) / (w_ev + w_nm)
                se_sh = np.sqrt(1 / (w_ev + w_nm))
                r_ck = ck_d["x"].sum() / ck_d["E"].sum() if len(ck_d) else np.nan
                rows.append({"경로": rname, "요일유형": wk, "순서": int(link["순서"]), "역": stn, "행사일_비율": r_ev, "행사일_CI95_하": lo,
                             "행사일_CI95_상": hi, "평상시_비율": r_nm, "평상시_CI95_하": np.percentile(bs_nm, 2.5),
                             "평상시_CI95_상": np.percentile(bs_nm, 97.5), "평상시가_행사일CI_안": lo <= r_nm <= hi,
                             "수축_비율": r_sh, "수축_CI95_하": r_sh - 1.96 * se_sh, "수축_CI95_상": r_sh + 1.96 * se_sh,
                             "행사일_가중치": w_ev / (w_ev + w_nm), "확인_2025_비율": r_ck,
                             "평상시_참조일수": n_all["date"].nunique()})
    t = pd.DataFrame(rows)
    share_in = t["평상시가_행사일CI_안"].mean()
    adopt = "수축" if share_in >= RULE else "행사일"
    t["채택_비율"] = t["수축_비율"] if adopt == "수축" else t["행사일_비율"]
    t["채택_CI95_하"] = t["수축_CI95_하"] if adopt == "수축" else t["행사일_CI95_하"]
    t["채택_CI95_상"] = t["수축_CI95_상"] if adopt == "수축" else t["행사일_CI95_상"]
    t["CI폭_행사일"] = t["행사일_CI95_상"] - t["행사일_CI95_하"]
    t["CI폭_채택"] = t["채택_CI95_상"] - t["채택_CI95_하"]
    t["확인_채택CI_안"] = t["확인_2025_비율"].between(t["채택_CI95_하"], t["채택_CI95_상"])
    t["확인_행사일CI_안"] = t["확인_2025_비율"].between(t["행사일_CI95_하"], t["행사일_CI95_상"])
    t.to_csv(os.path.join(OUT, "39_exit_ratio_comparison.csv"), index=False, encoding="utf-8-sig")

    # 링크 남은 비율·혼잡도 변화 (첫 링크 비율 s_OD는 그대로, 역별 이탈만 바꿈)
    lk = []
    for (rname, wk), g in t.groupby(["경로", "요일유형"], sort=False):
        c = cor[(cor["경로"] == rname) & (cor["요일유형"] == wk) & cor["관심구간_포함"]].sort_values("순서")
        s0 = float(c["남은비율_f"].iloc[0])
        L = MAIN[rname]
        rem_e, rem_a = s0, s0
        for (_, link), (_, st) in zip(c.iterrows(), g.sort_values("순서").iterrows()):
            # 링크 k(→역 k)의 남은 비율 = 첫 링크 비율 − 그 앞 역들의 이탈 합
            cap = link["통과열차"] * CAP[L]
            lk.append({"경로": rname, "요일유형": wk, "링크": link["링크"], "남은비율_행사일": rem_e, "남은비율_채택": rem_a,
                       "ΔC_행사일(%p)": dB[(wk, L)] * rem_e / cap * 100, "ΔC_채택(%p)": dB[(wk, L)] * rem_a / cap * 100,
                       "ΔC_38번(%p)": link["ΔC_OD(%p)"]})
            rem_e -= st["행사일_비율"]
            rem_a -= st["채택_비율"]
    lk = pd.DataFrame(lk)
    lk["변화(%p)"] = lk["ΔC_채택(%p)"] - lk["ΔC_행사일(%p)"]
    lk.to_csv(os.path.join(OUT, "39_link_change.csv"), index=False, encoding="utf-8-sig")
    adopted = t[["경로", "요일유형", "순서", "역", "채택_비율", "채택_CI95_하", "채택_CI95_상", "평상시_비율"]].assign(채택_방식=adopt)
    adopted.to_csv(os.path.join(OUT, "39_adopted_exits.csv"), index=False, encoding="utf-8-sig")

    big = t[t["확인_2025_비율"].notna()]
    say("## 한 페이지 요약")
    say(f"- 관심 구간 역 {len(t)}개(경로·요일 합) 중 평상시 비율이 행사일 CI 안에 드는 역 {int(t['평상시가_행사일CI_안'].sum())}개 "
        f"({share_in:.0%}) → 규칙(≥{RULE:.0%}): **{'수축 추정(분산 역수 가중)을 메인으로 채택' if adopt == '수축' else '행사일 추정 유지, 평상시 비율은 행선지 정보 없는 행사의 기본값'}**.")
    say(f"- CI 폭(중앙값): 행사일 {t['CI폭_행사일'].median():.3f} → 채택 {t['CI폭_채택'].median():.3f}. 링크 혼잡도 증가분 변화 최대 "
        f"{lk['변화(%p)'].abs().max():.1f}%p.")
    say(f"- 2025 확인용 6일(한 번만 비교): 채택 추정 CI 안 {int(big['확인_채택CI_안'].sum())}/{len(big)} ({big['확인_채택CI_안'].mean():.0%}), "
        f"행사일 추정 CI 안 {int(big['확인_행사일CI_안'].sum())}/{len(big)} ({big['확인_행사일CI_안'].mean():.0%}). "
        "31번의 82%는 '유입 대비 환승 이탈' 기준이라 기준이 다르다(여기는 기점 초과 대비 전체 이탈).")
    disagree = t[~t["평상시가_행사일CI_안"]].sort_values("행사일_비율", ascending=False).head(5)
    say("- 행사일과 평상시가 다른 역(상위): " + ", ".join(
        f"{r['요일유형']} {r['역']} 행사일 {r['행사일_비율']:.1%} vs 평상시 {r['평상시_비율']:.1%}" for _, r in disagree.iterrows()))
    say("- 판단 필요: 없음.")
    say("\n## 1. 역별 이탈 비율 (기점 노선 승차 대비)")
    say("| 경로 | 요일 | 역 | 행사일 [CI] | 평상시 [CI] | 평상시가 CI 안 | 수축 [CI] | 채택 | 2025 확인 |")
    say("|---|---|---|---|---|---|---|---|---|")
    for _, r in t.iterrows():
        say(f"| {r['경로'].split('(')[0].strip()} | {r['요일유형']} | {r['역']} | {r['행사일_비율']:.1%} [{r['행사일_CI95_하']:.1%}~{r['행사일_CI95_상']:.1%}] | "
            f"{r['평상시_비율']:.1%} [{r['평상시_CI95_하']:.1%}~{r['평상시_CI95_상']:.1%}] | {'예' if r['평상시가_행사일CI_안'] else '아니오'} | "
            f"{r['수축_비율']:.1%} [{r['수축_CI95_하']:.1%}~{r['수축_CI95_상']:.1%}] | {r['채택_비율']:.1%} | {r['확인_2025_비율']:.1%} |")
    say("\n## 2. 링크 혼잡도 증가분 (피크, 행사일 추정 → 채택 추정)")
    say("| 경로 | 요일 | 링크 | 남은 비율 행사일 → 채택 | ΔC 행사일 → 채택 (%p) |")
    say("|---|---|---|---|---|")
    for _, r in lk.iterrows():
        say(f"| {r['경로'].split('(')[0].strip()} | {r['요일유형']} | {r['링크']} | {r['남은비율_행사일']:.2f} → {r['남은비율_채택']:.2f} | "
            f"{r['ΔC_행사일(%p)']:+.1f} → {r['ΔC_채택(%p)']:+.1f} |")
    say("\n## 3. 가정")
    say(f"- 평상시 참조: 평일 {len(refs_by['평일'])}일, 주말 {len(refs_by['주말'])}일(비행사 말일 전체 합침). 2025년 비행사 말일도 넣었다(지시서의 평일 17일).")
    say("- 수축 CI는 정규 근사(±1.96·표준오차), 분산은 각 재추출 분포의 분산이다.")
    say("- 링크 남은 비율은 첫 링크 비율(OD 방향 비율)에서 앞 역들의 이탈 비율 합을 빼서 다시 만든다.")
    head = (f"# 39번 보고서 — 이탈 비율 안정화\n\n- 실행: `python 정기세션/scripts/39_exit_shrinkage.py` / 걸린 시간 {time.time() - T0:.0f}초\n"
            "- 산출: 39_exit_ratio_comparison.csv, 39_link_change.csv, 39_adopted_exits.csv\n")
    with open(os.path.join(OUT, "39_report.md"), "w", encoding="utf-8") as f:
        f.write(head + "\n" + "\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
