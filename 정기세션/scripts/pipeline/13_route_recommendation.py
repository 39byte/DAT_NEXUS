# -*- coding: utf-8 -*-
"""
13 쾌적 경로 추천 시제품 (v7 S5, 원래 35번)

메인 규칙(v7 S5 개정판, v8 B): 승차 가능한 선택지 중 기본 선택지(가장 빠른 경로)보다 쾌적 등급이 한 단계 이상 좋고 추가 소요 시간 15분 이내면 추천.
  여러 개면 등급이 가장 좋은 것, 같으면 시간이 짧은 것. 쾌적 등급 = 경로 중 가장 붐비는 링크의 혼잡도(0.8 분위수): 쾌적 ≤34%, 보통 34~80%, 혼잡 80~130%, 매우 혼잡 >130%
  (80·130은 가정, ±10%p 민감도, 시간 기준 10·20분 민감도). 아래 φ 일반화 비용은 보조(민감도)다.
일반화 비용 = Σ(링크 차내 시간 × φ(C)) + 대기 시간 × W_WAIT + 도보 시간 × W_WALK + 환승 횟수 × P_TRANSFER (+ 30분 늦게 출발이면 지연 × W_DELAY)
- φ(C) 근거(원문·공식 초록에서 직접 확인한 수치만):
  · Wardman & Whelan (2011), Transport Reviews 31(3):379–398, 영국 철도 17개 연구·208개 가치 메타분석. 공식 초록:
    "The seating multiplier averages 1.19 and the standing multiplier averages 2.32."
    (https://econpapers.repec.org/RePEc:taf:transr:v:31:y:2011:i:3:p:379-398, DOI 10.1080/01441647.2010.519127)
  · 서울교통공사 혼잡도 정의: "승차인과 좌석수가 일치할 경우를 혼잡도 34%로 산정"(서울 열린데이터광장 OA-12928).
  · 한국 연구(참고만): 허은진·김성수(2023), 한국ITS학회논문지 22(1):52–64 — 광역버스 차내 혼잡승수 1.56(2층 버스 도입 시 0.98).
    버스 대상이라 지하철 φ에는 쓰지 않는다.
- φ(C) 형태(가정): C ≤ 34%면 모두 앉음 → φ = 1. C > 34%면 서 있는 비율 s = 1 − 34/C, φ = (1 − s) × 착석 승수 + s × 입석 승수.
  시나리오 격자: 낮음(착석 1.0, 입석 1.5, 가정) / 중간(착석 1.19, 입석 2.32, Wardman & Whelan 2011 평균) / 높음(착석 1.19, 입석 3.0, 가정).
- 가중치(가정, 문헌 수치를 확인하지 못해 고정값으로 두고 명시): 대기 ×2, 도보 ×2, 환승 벌점 5분, 30분 지연 ×1.
- 혼잡 C: 관심 구간 링크 = 32번 평상시 + S3 증가분 추출값(열차 종류별), 그 밖의 5·9호선 링크 = 32번 평상시, 다른 노선 = 자료 없음 → φ = 1(표시).
- 대기: 탑승역에서 다음 정차역 방향으로 그 시간 출발 열차 수의 반 배차(분). 기점(올림픽공원) 탑승은 S4 방식의 승차 가능성
  (수요 / 남은 수용력 > 1이면 놓치는 열차 수 ≈ 비율 − 1, 가정)만큼 배차 간격을 더한다.
- 대안: 올림픽공원 9호선 급행·완행, 올림픽공원 5호선, 대체 승차역(둔촌오륜 9, 한성백제 9 완행, 방이 5, 몽촌토성 8), 30분 늦게 출발.
  버스는 소요 시간 자료가 없어 비용 비교에서 빼고 재차 인원만 보조로 낸다.
- 견고성: S3 몬테카를로 추출(1,000) × φ 시나리오(3)에서 1순위가 유지되는 비율. 80% 이상이면 견고한 추천, 아니면 조건부 추천.

실행 (프로젝트 루트):  python 정기세션/scripts/pipeline/13_route_recommendation.py
입력: stage2_models.joblib·27_hour_calibration.csv(11번), 32_normal_link_load.csv, 시각표 2023-01-19판, bus_load_profiles.parquet(보조)
산출: outputs/35_report.md, 35_all_alternatives.csv(35_costs.csv와 같음), 35_recommendations.csv, 35_bus_reference.csv
"""
import math
import os
import sys
import time
import warnings
from collections import defaultdict

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import paths  # noqa: E402
from common.network import Network, load_timetable  # noqa: E402
from common.pipeline import CAP, DAYCODE, TT23, Params, TotalModel, predict_event  # noqa: E402

warnings.filterwarnings("ignore")
T0 = time.time()
OUT, PROC = paths.OUT, paths.PROC
N_DRAWS = 1000
SEATED_C = 34.0
PHI = {"낮음(가정)": (1.0, 1.5), "중간(Wardman & Whelan 2011 평균)": (1.19, 2.32), "높음(가정)": (1.19, 3.0)}
W_WAIT, W_WALK, P_TRANSFER, W_DELAY = 2.0, 2.0, 5.0, 1.0
LIMIT = 1.5
ROBUST = 0.80
BOUNDS = [(80.0, 130.0), (70.0, 120.0), (90.0, 140.0)]   # 등급 경계(첫째가 메인), ±10%p 민감도
TIME_LIMITS = [15.0, 10.0, 20.0]                        # 추가 시간 기준(첫째가 메인)
GRADE_NAMES = ["쾌적", "보통", "혼잡", "매우 혼잡"]
MIN_KNOWN = 0.5                                         # 혼잡도를 아는 구간이 차내 시간의 이 비율 미만이면 등급 확정 불가(후보 제외)
TRANSFER_MIN = 3.0                                      # 환승 도보(common.network와 같은 값)
COORDS = {"KSPO DOME": (37.51916, 127.127514), "올림픽공원": (37.516143, 127.130871), "한성백제": (37.5166694, 127.1162111),
          "둔촌오륜": (37.5198, 127.1384), "몽촌토성": (37.51750, 127.11278), "방이": (37.50861, 127.12583)}   # 12번과 같은 출처(위키백과)
DESTS = {"잠실(송파구)": "잠실", "강남(강남구)": "강남", "서초(서초구)": "고속터미널", "도심(중구)": "시청", "마포(마포구)": "공덕", "서울 밖(하남)": "하남시청"}
SCEN = [("평일 22시", 22, dict(venue="KSPO DOME", event_type="콘서트", daytype="평일", month=10, n_days=3, day_index=1, price_max=154000,
                              price_min=99000, scheduled_end=22.0, concurrent_count=1, holiday_eve=0, rain_evening=0, temp_evening=15.0)),
        ("주말 20시", 20, dict(venue="KSPO DOME", event_type="콘서트", daytype="토", month=10, n_days=2, day_index=1, price_max=154000,
                              price_min=99000, scheduled_end=19.0, concurrent_count=1, holiday_eve=0, rain_evening=0, temp_evening=15.0))]   # 예정 종료 19시 → 피크 20시(24번 주말 피크)
# (대안 이름, 출발 노드, 망 종류: full/exp/loc, 9호선 열차 종류, 지연(분))
ALTS = [("올림픽공원 9호선 급행", ("9", "올림픽공원"), "exp", "급행", 0), ("올림픽공원 9호선 완행", ("9", "올림픽공원"), "loc", "완행", 0),
        ("올림픽공원 5호선", ("5", "올림픽공원"), "full", "전체", 0), ("둔촌오륜 9호선", ("9", "둔촌오륜"), "full", "전체", 0),
        ("한성백제 9호선 완행", ("9", "한성백제"), "loc", "완행", 0), ("방이 5호선", ("5", "방이"), "full", "전체", 0),
        ("몽촌토성 8호선", ("8", "몽촌토성"), "full", "전체", 0), ("30분 늦게 출발(올림픽공원 최단)", ("9", "올림픽공원"), "free", "전체", 30),
        ("60분 늦게 출발(올림픽공원 최단)", ("9", "올림픽공원"), "free", "전체", 60)]
lines = []


def say(s=""):
    print(s, flush=True)
    lines.append(s)


def walk_min(a, b):
    (la1, lo1), (la2, lo2) = COORDS[a], COORDS[b]
    p1, p2 = math.radians(la1), math.radians(la2)
    d = 2 * 6371 * math.asin(math.sqrt(math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lo2 - lo1) / 2) ** 2))
    return d * 1.3 / 4.0 * 60


def phi(C, scen):
    ms, mt = PHI[scen]
    C = np.asarray(C, float)
    s = np.clip(1 - SEATED_C / np.maximum(C, 1e-9), 0, 1)
    return np.where(C <= SEATED_C, 1.0, (1 - s) * ms + s * mt)


def grade(c, bounds=BOUNDS[0]):
    """혼잡도(%) → 등급 번호(0 쾌적, 1 보통, 2 혼잡, 3 매우 혼잡)."""
    c = np.asarray(c, float)
    return np.select([c <= SEATED_C, c <= bounds[0], c <= bounds[1]], [0, 1, 2], 3)


def rule(times, grades, feasible, limit):
    """메인 규칙. times·grades·feasible: 대안 순서 배열. 반환: (기본 대안 번호, 추천 대안 번호 또는 None)."""
    idx = [i for i, ok in enumerate(feasible) if ok]
    base = min(idx, key=lambda i: times[i])
    cand = [i for i in idx if grades[i] < grades[base] and times[i] - times[base] <= limit]
    if not cand:
        return base, None
    return base, min(cand, key=lambda i: (grades[i], times[i]))


def departures(tt, daycode):
    """(호선, 역, 다음 정차역, 시간) → 출발 열차 수(종류별·전체)."""
    x = tt[(tt["주중주말"] == daycode) & tt["t"].notna()].sort_values(["호선", "열차코드", "방향", "t"])
    cnt = defaultdict(int)
    for (line, code, d), g in x.groupby(["호선", "열차코드", "방향"], sort=False):
        st, t_, ex = g["역명"].to_numpy(), g["t"].to_numpy(), g["급행여부"].to_numpy()
        for i in range(len(st) - 1):
            if st[i] == st[i + 1] or not (0 < t_[i + 1] - t_[i] <= 1200):
                continue
            h = int(t_[i] // 3600)
            h = 24 if h == 0 else h
            k = "급행" if ex[i] == "1" else "완행"
            cnt[(line, st[i], st[i + 1], h, k)] += 1
            cnt[(line, st[i], st[i + 1], h, "전체")] += 1
    return cnt


def nets_for(tt, daycode):
    t9 = tt["호선"] == "9"
    return {"full": Network(tt, daycode, origin_no_transfer={"올림픽공원"}), "free": Network(tt, daycode),
            "exp": Network(tt[~t9 | (tt["급행여부"] == "1")], daycode, origin_no_transfer={"올림픽공원"}),
            "loc": Network(tt[~t9 | (tt["급행여부"] == "0")], daycode, origin_no_transfer={"올림픽공원"})}


def route(net, src, dest_name):
    dist, pred = net.shortest(src)
    nodes = [n for n in net.by_name.get(dest_name, []) if np.isfinite(dist[net.idx[n]])]
    best = min(nodes, key=lambda n: dist[net.idx[n]])
    return net.path(pred, src, best)


def legs(net, path, full):
    """경로 → [(호선, 출발역, 도착역, 분, 건너뛰기 펼친 링크들)] 과 환승 지점. full: 완행 인접 정보가 있는 전체 망(급행만 있는 망은 건너뛰기를 펼칠 수 없음)."""
    out, transfers = [], []
    for a, b in zip(path[:-1], path[1:]):
        if a[1] == b[1] and a[0] != b[0]:
            transfers.append((a, b))
            continue
        out.append((a[0], a[1], b[1], net.edges[(a, b)], [(e[0][1], e[1][1]) for e in full.expand(a, b)]))
    return out, transfers


def main():
    params = Params()
    model = TotalModel("메인")
    tt = load_timetable(TT23)
    nl = pd.read_csv(os.path.join(OUT, "32_normal_link_load.csv"))
    normal = {(r["요일유형"], str(r["호선"]), r["출발역"], r["도착역"], int(r["시간"])): (r["평상시_혼잡도(%)"], r["시간_부하(명)"], r["통과열차"])
              for _, r in nl.iterrows()}
    corridor = set(zip(params.links["호선"], params.links["출발역"], params.links["도착역"]))
    rows, recs = [], []
    for scen_lab, h0, info in SCEN:
        g = "평일" if info["daytype"] == "평일" else "주말"
        print(f"[{scen_lab}] 예측·망 ...", flush=True)
        o = predict_event(info, N_DRAWS, model, params, draws=True)
        dr = o.attrs["draws"]
        dep = departures(tt, DAYCODE[g])
        nets = nets_for(tt, DAYCODE[g])
        for dname, dst in DESTS.items():
            cost, sim = {}, {}
            info_rows = {}
            for alt, src, nk, kind9, delay in ALTS:
                h = min(h0 + (1 if delay else 0), 23)
                hw_list = [(h0, 1.0)] if delay == 0 else ([(h0, 0.5), (min(h0 + 1, 23), 0.5)] if delay == 30 else [(min(h0 + 1, 23), 1.0)])
                net = nets[nk]
                path = route(net, src, dst)
                lg, tr = legs(net, path, nets["full"])
                ivt_w = {s: np.zeros(N_DRAWS) for s in PHI}
                ivt_w0 = {s: 0.0 for s in PHI}
                ivt, ivt_unknown = 0.0, 0.0
                maxC, sumC = None, 0.0
                maxC0 = None
                for line, a, b, mins, sub in lg:
                    per = mins / len(sub)
                    for (x, y) in sub:
                        k = kind9 if line == "9" else "전체"
                        C, c0 = None, None
                        for hh, w in hw_list:
                            n0 = normal.get((g, line, x, y, hh))
                            if n0 is None:
                                C = None
                                break
                            d_ = (dr.get((f"{x}→{y}", hh, k)) or dr.get((f"{x}→{y}", hh, "전체"))) if (line, x, y) in corridor else None
                            one = n0[0] + (d_["증가"] if d_ is not None else 0.0)
                            C = (0.0 if C is None else C) + w * one * np.ones(N_DRAWS)
                            c0 = (0.0 if c0 is None else c0) + w * n0[0]
                        for s in PHI:
                            if C is None:
                                ivt_w[s] += per
                                ivt_w0[s] += per
                            else:
                                ivt_w[s] += per * phi(C, s)
                                ivt_w0[s] += per * float(phi(c0, s))
                        ivt += per
                        ivt_unknown += per if C is None else 0.0
                        if C is not None:
                            maxC = C if maxC is None else np.maximum(maxC, C)
                            maxC0 = c0 if maxC0 is None else max(maxC0, c0)
                            sumC = sumC + per * C
                # 대기: 첫 탑승 + 환승마다 반 배차
                wait, extra = 0.0, np.zeros(N_DRAWS)
                first = lg[0]
                k1 = kind9 if first[0] == "9" else "전체"
                n_dep = dep.get((first[0], first[1], first[2], h, k1), 0) or dep.get((first[0], first[1], first[4][0][1] if len(first[4]) else first[2], h, k1), 0)
                hw = 60.0 / n_dep if n_dep else 30.0
                wait += hw / 2
                board_ratio = 0.0
                if src[1] == "올림픽공원" and first[1] == "올림픽공원":   # 기점 승차 가능성(S4 방식)
                    lk = f"{first[4][0][0]}→{first[4][0][1]}"
                    d_ = dr.get((lk, h, k1)) or dr.get((lk, h, "전체"))
                    up = {"9": ("둔촌오륜", "올림픽공원"), "5": ("방이", "올림픽공원") if first[4][0][1] == "둔촌동" else ("둔촌동", "올림픽공원")}.get(first[0])
                    if d_ is not None and up is not None and (g, first[0], up[0], up[1], h) in normal:
                        _, ul, ut = normal[(g, first[0], up[0], up[1], h)]
                        n_k = params.n_trains(g, first[0], first[4][0][0], first[4][0][1], h, k1)
                        n_all = params.n_trains(g, first[0], first[4][0][0], first[4][0][1], h, "전체")
                        remain = n_k * CAP[first[0]] * LIMIT - ul * (n_k / n_all if n_all else 0)
                        ratio = d_["부하"] / remain if remain > 0 else np.inf * np.ones(N_DRAWS)
                        extra = hw * np.clip(ratio - 1, 0, None)
                        board_ratio = float(np.quantile(ratio, 0.8))
                for a, b in tr:
                    nxt = next((l_ for l_ in lg if l_[0] == b[0] and l_[1] == b[1]), None)
                    n_t = dep.get((b[0], b[1], nxt[4][0][1] if nxt else "", h, "전체"), 0) if nxt else 0
                    wait += (60.0 / n_t if n_t else 10.0) / 2
                walk = walk_min("KSPO DOME", src[1])
                base = W_WAIT * wait + W_WALK * walk + P_TRANSFER * len(tr) + W_DELAY * delay
                for s in PHI:
                    cost[(alt, s)] = ivt_w[s] + base + W_WAIT * extra
                t_total = walk + wait + ivt + TRANSFER_MIN * len(tr) + delay
                known = ivt - ivt_unknown
                cq = {q: (float(np.quantile(maxC, q)) if maxC is not None else np.nan) for q in (0.5, 0.8)}
                mean_c = float(np.quantile(sumC / known, 0.8)) if known > 0 else np.nan
                known_share = known / ivt if ivt > 0 else 0.0
                if known_share < MIN_KNOWN:   # 등급을 믿을 수 없음
                    maxC = None
                gq = int(grade(cq[0.8])) if maxC is not None else -1
                info_rows[alt] = {"경로": " → ".join(f"{n[1]}({n[0]})" for n in path[:: max(1, len(path) // 8)]) + f" … {path[-1][1]}",
                                  "소요 시간(분)": t_total, "차내(분)": ivt, "자료 없는 노선 차내(분)": ivt_unknown, "대기(분)": wait,
                                  "기점 추가 대기 중앙값(분)": float(np.median(extra)), "도보(분)": walk, "환승": len(tr), "지연(분)": delay,
                                  "최대 링크 혼잡도_0.5(%)": cq[0.5], "최대 링크 혼잡도_0.8(%)": cq[0.8], "경로 평균 혼잡도_0.8(%)": mean_c,
                                  "평상시 최대 링크 혼잡도(%)": maxC0 if maxC0 is not None else np.nan,
                                  "등급을 아는 차내 비중": known_share, "쾌적 등급": GRADE_NAMES[gq] if gq >= 0 else "확정 불가(자료 부족)", "등급번호": gq, "승차 수요/남은 수용력_0.8": board_ratio,
                                  "승차 가능": board_ratio <= 1.0, "평상시 비용(중간 φ)": ivt_w0["중간(Wardman & Whelan 2011 평균)"] + base}
                sim[alt] = (maxC, t_total, extra)
            alts = [a[0] for a in ALTS]
            # ---- 메인 규칙(0.8 분위수 등급)
            I = [info_rows[a] for a in alts]
            feas = [r["승차 가능"] and r["등급번호"] >= 0 for r in I]
            times = [r["소요 시간(분)"] + r["기점 추가 대기 중앙값(분)"] for r in I]
            grades = [r["등급번호"] for r in I]
            ib, ir = rule(times, grades, feas, TIME_LIMITS[0])
            base_alt, rec_alt = alts[ib], (alts[ir] if ir is not None else None)
            outcome = rec_alt or "기본 유지"
            # 진단
            better = [i for i, ok in enumerate(feas) if ok and grades[i] < grades[ib]]
            if rec_alt is not None:
                reason = "규칙 충족"
            elif not better:
                reason = "등급이 더 좋은 대안 없음(같은 등급 안의 차이뿐)"
            else:
                j_ = min(better, key=lambda i: times[i])
                reason = f"15분 기준 때문(가장 빠른 더 좋은 등급 대안 {alts[j_]} +{times[j_] - times[ib]:.0f}분)"
            sens = {}
            for L in TIME_LIMITS:
                _, ii = rule(times, grades, feas, L)
                sens[f"시간기준 {L:.0f}분"] = alts[ii] if ii is not None else "기본 유지"
            for B in BOUNDS[1:]:
                g2 = [int(grade(r["최대 링크 혼잡도_0.8(%)"], B)) if r["등급번호"] >= 0 else -1 for r in I]
                _, ii = rule(times, g2, feas, TIME_LIMITS[0])
                sens[f"경계 {B[0]:.0f}/{B[1]:.0f}"] = alts[ii] if ii is not None else "기본 유지"
            # ---- 견고성: 추출 × 경계 × 시간 기준
            same, tot_c = 0, 0
            arr = {a: (sim[a][0] if sim[a][0] is not None else None) for a in alts}
            for d in range(N_DRAWS):
                t_d = [info_rows[a]["소요 시간(분)"] + float(sim[a][2][d]) for a in alts]
                for B in BOUNDS:
                    g_d = [int(grade(arr[a][d], B)) if arr[a] is not None else -1 for a in alts]
                    fe = [g_d[i] >= 0 and info_rows[a]["승차 가능"] for i, a in enumerate(alts)]
                    for L in TIME_LIMITS:
                        _, ii = rule(t_d, g_d, fe, L)
                        same += (alts[ii] if ii is not None else "기본 유지") == outcome
                        tot_c += 1
            keep = same / tot_c
            # ---- 보조: φ 기준
            wins = defaultdict(int)
            for s in PHI:
                M = np.stack([cost[(a, s)] for a in alts])          # (대안, 추출)
                for i in np.argmin(M, axis=0):
                    wins[alts[i]] += 1
            tot_n = N_DRAWS * len(PHI)
            best = max(wins, key=wins.get)
            share = wins[best] / tot_n
            mid = "중간(Wardman & Whelan 2011 평균)"
            for a in alts:
                rows.append({"시나리오": scen_lab, "행선지": dname, "도착역": dst, "대안": a, **info_rows[a],
                             **{f"비용 중앙값_{s}": float(np.median(cost[(a, s)])) for s in PHI},
                             "1순위 비율": wins.get(a, 0) / tot_n})
            normal_best = min(alts, key=lambda a: info_rows[a]["평상시 비용(중간 φ)"])
            r_b = info_rows[base_alt]
            r_r = info_rows[rec_alt] if rec_alt else None
            recs.append({"시나리오": scen_lab, "행선지": dname, "기본 선택지": base_alt, "기본 등급": r_b["쾌적 등급"], "기본 최대 혼잡도_0.8(%)": r_b["최대 링크 혼잡도_0.8(%)"],
                         "기본 소요(분)": times[ib], "추천": rec_alt or "기본 유지", "추천 등급": r_r["쾌적 등급"] if r_r else r_b["쾌적 등급"],
                         "추가 시간(분)": (times[ir] - times[ib]) if ir is not None else 0.0, "유지 비율": keep, "판정": "견고한 추천" if keep >= ROBUST else "조건부 추천",
                         "진단": reason, **sens, "φ 1순위": best, "φ 1순위 유지 비율": share, "φ 판정": "견고한 추천" if share >= ROBUST else "조건부 추천",
                         "φ가 메인과 일치": best == (rec_alt or base_alt), "평상시 1순위(φ)": normal_best, "φ가 평상시와 같음": best == normal_best,
                         "φ 추천 평상시 대비 0.8 분위수(분)": float(np.quantile(cost[(best, mid)], 0.8)) - info_rows[best]["평상시 비용(중간 φ)"],
                         "문구": (f"{rec_alt} 이용 시 '{r_b['쾌적 등급']}'→'{r_r['쾌적 등급']}', +{times[ir] - times[ib]:.0f}분" if rec_alt else "")})
    cdf, rdf = pd.DataFrame(rows), pd.DataFrame(recs)
    cdf.to_csv(os.path.join(OUT, "35_all_alternatives.csv"), index=False, encoding="utf-8-sig")
    cdf.to_csv(os.path.join(OUT, "35_costs.csv"), index=False, encoding="utf-8-sig")
    rdf.to_csv(os.path.join(OUT, "35_recommendations.csv"), index=False, encoding="utf-8-sig")
    bus = bus_reference()
    report(cdf, rdf, bus)


def bus_reference():
    """보조: 올림픽공원 부근 정류장(이름에 '올림픽공원' 포함)을 지나는 노선의 22시·20시 승차·재차(2023~2024 월평균, 소요 시간 없음)."""
    b = pd.read_parquet(os.path.join(PROC, "bus_load_profiles.parquet"))
    b = b[b["year"].isin([2023, 2024]) & b["station_name"].astype(str).str.contains("올림픽공원")]
    rows = []
    for h in [20, 22]:
        x = b.groupby(["route_name"]).agg(**{"승차": (f"board_h{h:02d}", "mean"), "재차": (f"load_h{h:02d}", "mean")}).reset_index()
        x["시간"] = h
        rows.append(x.sort_values("승차", ascending=False).head(5))
    out = pd.concat(rows, ignore_index=True)
    out.to_csv(os.path.join(OUT, "35_bus_reference.csv"), index=False, encoding="utf-8-sig")
    return out


def report(cdf, rdf, bus):
    n_rec = int((rdf["추천"] != "기본 유지").sum())
    n_rob = int((rdf["판정"] == "견고한 추천").sum())
    say("## 한 페이지 요약 (v8 B: S5 추천 점검)")
    say("- **이전 S5 결과에는 메인 규칙이 적용되지 않았다.** v7 S4·S5가 개정(쾌적 등급 + 15분 규칙, φ는 보조)되기 전 판을 읽고 구현해, 'φ 일반화 비용 최소'만 계산했다. '12쌍 모두 평상시 최단 경로'는 그 φ 기준 결과다. 이번에 메인 규칙을 구현했다.")
    say(f"- **메인 규칙 적용 결과(0.8 분위수 등급):** 12쌍 중 추천(기본과 다른 선택지) {n_rec}건, 기본 유지 {len(rdf) - n_rec}건. 견고(유지 비율 ≥ 80%) {n_rob}건, 조건부 {len(rdf) - n_rob}건.")
    for _, r in rdf[rdf["추천"] != "기본 유지"].iterrows():
        say(f"  - {r['시나리오']} {r['행선지']}: {r['문구']} (유지 {r['유지 비율'] * 100:.0f}%, {r['판정']})")
    why = rdf[rdf["추천"] == "기본 유지"]["진단"].str.split("(").str[0].value_counts()
    say("- **기본 유지의 이유:** " + ", ".join(f"{k} {v}건" for k, v in why.items()) + ".")
    agree = int(rdf["φ가 메인과 일치"].sum())
    say(f"- **φ 기준(보조)과 메인 규칙의 일치:** {agree}/{len(rdf)}건. φ 1순위가 평상시 φ 1순위와 같은 쌍 {int(rdf['φ가 평상시와 같음'].sum())}/{len(rdf)}건.")
    say(f"- **한계:** 혼잡도를 아는 링크는 5·9호선뿐이다. 다른 노선 구간은 등급에 들어가지 않고, 혼잡도를 아는 구간이 차내 시간의 {MIN_KNOWN * 100:.0f}% 미만인 선택지(몽촌토성 8호선, 다른 노선으로 곧 갈아타는 경로)는 등급 확정 불가로 후보에서 뺐다. 등급 경계 80·130%, 시간대는 1시간 단위(30분 뒤 = 두 시간대 평균) 가정이다.")
    say("- 판단 필요: 없음.\n")
    say("## 1. 12쌍 추천표 (메인 규칙)")
    say("| 시나리오 | 행선지 | 기본 선택지(등급, 최대 혼잡도 0.8) | 추천 | 추천 등급 | 추가 시간 | 유지 비율 | 판정 | 진단 |")
    say("|---|---|---|---|---|---|---|---|---|")
    for _, r in rdf.iterrows():
        say(f"| {r['시나리오']} | {r['행선지']} | {r['기본 선택지']}({r['기본 등급']}, {r['기본 최대 혼잡도_0.8(%)']:.0f}%) | {r['추천']} | {r['추천 등급']} | +{r['추가 시간(분)']:.0f}분 | "
            f"{r['유지 비율'] * 100:.0f}% | {r['판정']} | {r['진단']} |")
    say("- 기본 선택지 = 승차 가능하고 등급을 아는 선택지 중 소요 시간(도보+대기+차내+환승 도보+지연)이 가장 짧은 것. 유지 비율 = S3 추출 1,000 × 등급 경계 3 × 시간 기준 3에서 같은 결과가 나오는 비율.")
    say("\n## 2. 모든 대안 (쌍별)")
    for scen in cdf["시나리오"].unique():
        for d, y in cdf[cdf["시나리오"] == scen].groupby("행선지", sort=False):
            say(f"\n**{scen} — {d}**\n")
            say("| 대안 | 소요(분) | 차내 | 대기 | 도보 | 환승 | 최대 링크 혼잡도 0.5 / 0.8 | 경로 평균 0.8 | 평상시 최대 | 쾌적 등급 | 승차 가능 | 자료 없는 노선 차내 |")
            say("|---|---|---|---|---|---|---|---|---|---|---|---|")
            for _, r in y.iterrows():
                c5, c8, cm, c0 = r["최대 링크 혼잡도_0.5(%)"], r["최대 링크 혼잡도_0.8(%)"], r["경로 평균 혼잡도_0.8(%)"], r["평상시 최대 링크 혼잡도(%)"]
                f_ = lambda v: "-" if pd.isna(v) else f"{v:.0f}%"
                say(f"| {r['대안']} | {r['소요 시간(분)']:.0f} | {r['차내(분)']:.0f} | {r['대기(분)']:.1f} | {r['도보(분)']:.0f} | {r['환승']} | {f_(c5)} / {f_(c8)} | {f_(cm)} | {f_(c0)} | {r['쾌적 등급']} | "
                    f"{'예' if r['승차 가능'] else '아니오'} | {r['자료 없는 노선 차내(분)']:.0f}분 |")
    say("\n## 3. 진단: 왜 대부분 기본 경로인가")
    x = cdf.copy()
    bset = set(zip(rdf["시나리오"], rdf["행선지"], rdf["기본 선택지"]))
    x["기본"] = [(a, b, c) in bset for a, b, c in zip(x["시나리오"], x["행선지"], x["대안"])]
    say("- 기본 선택지의 등급 분포: " + ", ".join(f"{k} {v}건" for k, v in rdf["기본 등급"].value_counts().items()) + ".")
    for c in [k for k in rdf.columns if k.startswith("시간기준") or k.startswith("경계")]:
        say(f"- {c}: 추천(기본과 다른 선택지) {int((rdf[c] != '기본 유지').sum())}건")
    say("- 해석: 시간 기준·경계를 바꿔도 추천 건수가 어떻게 변하는지로, 원인이 '같은 등급 안의 차이'(경계 민감)인지 '15분 기준'(시간 민감)인지 본다. φ 기준은 연속 비용이라 등급 차이가 없어도 시간이 짧은 쪽을 고르고, 메인 규칙은 등급이 실제로 한 단계 좋아질 때만 기본에서 벗어난다.")
    say("\n## 4. 보조: φ 일반화 비용 (민감도)")
    say("- φ(C) 근거: Wardman & Whelan(2011) 공식 초록의 평균 착석 1.19·입석 2.32(중간 시나리오). 낮음·높음·φ 모양, 대기·도보·환승 가중치는 가정.")
    say("| 시나리오 | 행선지 | φ 1순위 | 유지 비율 | 판정 | 메인과 일치 | 평상시 φ 1순위 | 0.8 분위수 평상시 대비(가중 분) |")
    say("|---|---|---|---|---|---|---|---|")
    for _, r in rdf.iterrows():
        say(f"| {r['시나리오']} | {r['행선지']} | {r['φ 1순위']} | {r['φ 1순위 유지 비율'] * 100:.0f}% | {r['φ 판정']} | {'예' if r['φ가 메인과 일치'] else '아니오'} | {r['평상시 1순위(φ)']} | {r['φ 추천 평상시 대비 0.8 분위수(분)']:+.0f} |")
    say("\n## 5. 버스 (보조)")
    say("- 소요 시간 자료가 없어 비교에서 뺐다. 올림픽공원 부근 정류장 노선의 시간대 평균 승차·재차(2023~2024 월평균, 정류장 합).")
    say("| 시간 | 노선 | 승차(명/시) | 재차(명) |")
    say("|---|---|---|---|")
    for _, r in bus.iterrows():
        say(f"| {r['시간']}시 | {r['route_name']} | {r['승차']:.1f} | {r['재차']:.1f} |")
    say("\n## 6. 지시에 없어 정한 부분")
    say("- 행선지 대표역(가정): 잠실, 강남, 고속터미널, 시청, 공덕, 하남시청. 대표 행사: KSPO DOME 콘서트(평일 예정 종료 22시 → 22시, 토요일 예정 종료 19시 → 20시). 도보는 12번과 같은 근사.")
    say("- 30분 뒤 = 그 시간과 다음 시간 혼잡을 반씩 평균, 60분 뒤 = 다음 시간(1시간 자료의 한계). 소요 시간에 지연을 더했다. 지연은 대기로 보지 않았다.")
    say(f"- 등급은 혼잡도를 아는 링크(5·9호선)의 최댓값으로 매겼다. 평상시 혼잡도가 없는 시간·링크는 '자료 없는 노선'으로 처리했다. 아는 구간이 차내 시간의 {MIN_KNOWN * 100:.0f}% 미만이면 후보에서 뺐다(모르는 구간이 대부분인데 '쾌적'으로 나오는 인공물 방지).")
    say("- 승차 가능성: 기점 올림픽공원 탑승만 수요/남은 수용력(0.8 분위수, 혼잡 한계 150%)으로 판단한다. 1을 넘으면 후보에서 뺀다.")
    say(f"- φ 보조 가중치(가정): 대기 ×{W_WAIT:.0f}, 도보 ×{W_WALK:.0f}, 환승 {P_TRANSFER:.0f}분, 지연 ×{W_DELAY:.0f}.")


def write_report():
    head = (f"# 35번 보고서 — 쾌적 경로 추천 시제품 (v7 S5 개정판, v8 B 점검)\n\n- 실행: `python 정기세션/scripts/pipeline/13_route_recommendation.py` / 걸린 시간 {time.time() - T0:.0f}초\n")
    with open(os.path.join(OUT, "35_report.md"), "w", encoding="utf-8") as f:
        f.write(head + "\n" + "\n".join(lines) + "\n")
    print(f"\n저장: {os.path.join(OUT, '35_report.md')} ({time.time() - T0:.0f}초)")


if __name__ == "__main__":
    main()
    write_report()
