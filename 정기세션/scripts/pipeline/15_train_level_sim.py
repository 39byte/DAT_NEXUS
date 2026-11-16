# -*- coding: utf-8 -*-
"""
15 열차 단위 모의실험 — 퇴장 쏠림과 급행/완행 (v8 C)

시각표(2023-01-19판)의 올림픽공원 출발 열차(9호선 강남 방면 급행·완행, 5호선 방화 방면)를 하나씩 따라가며, 분(分) 단위 도착 인원을 대기열로 태운다.
- 대표 행사: 평일 22시·주말 20시(13번과 같은 입력). 시간 창 = 피크 1시간 시작 30분 전 ~ 끝 60분 뒤.
- 수요: S3(predict_event)의 피크 시간 기점 첫 링크 부하 증가(0.5·0.8 분위수). 5/9 배분은 S3와 같은 OD 기점 노선 비율.
- 도착 모양(가정): U60 고르게 / C30 80%가 30분 안 / C20 80%가 20분 안. 집중 구간 시작 = 예정 종료 + 30분(지연 모델상 피크가 예정 종료 다음 시간대라 퇴장은
  종료 직후부터 몰린다고 봄)을 피크 시간 안으로 자른 값. 집중 구간이 피크 시간을 넘으면 끝에 맞춰 앞당긴다.
- 9호선 탑승 선택: 완행 전용역 행선지는 완행만(L). 급행 정차역 행선지는 비율 p로 급행을 기다리고(X), 나머지는 먼저 오는 열차를 탄다(F). 행선지 분포는 31번 행사일 초과 OD(역별 이탈).
  급행 정차역은 40번과 같이 2026-09-01판 시각표(2023판 평일 급행 행은 통과역까지 시각이 있어 쓸 수 없음).
- 탑승: 열차가 오면 대기 인원이 도착 순서대로 탄다. 출발 차내 인원이 정원 × 한계(150%, 130·170% 민감도)를 넘으면 남은 사람은 같은 규칙으로 다음 열차를 기다린다.
- 평소 부하: 32번 링크별 시간 부하를 그 시간 통과 열차에 나눠 넣는다. 급행/완행 평소 비율 m = 1.0, 1.3. 32번은 20~23시만 있어 밖의 시간은 가장 가까운 시간 값을 쓴다.
- 구간 혼잡: 열차별로 관심 구간 링크를 따라 (평소 + 행사 잔류)를 정원으로 나눈다. 잔류 비율은 이탈 분포(9호선 그룹별, 5호선은 링크 f)로 낸다.
- 검산: U60에서 열차별 결과를 1시간으로 합쳐 S3 시간 단위와 비교.
- 추천(열차 단위, 쾌적 등급 34/80/130%): 기본 = 역 도착 후 처음 탈 수 있는 열차. 대안 = 다음 완행, 다음 급행, 30분 뒤 출발, 다른 노선(5/9), 둔촌오륜 승차(상류, 도보 근사).
  대안 등급이 기본보다 한 단계 이상 좋고 추가 시간(대기 포함) 15분 이내면 추천. 혼잡도를 아는 구간이 차내 시간 50% 미만이면 후보에서 뺀다.
- 견고성: 도착 모양 3 × p 3 × 평소 급행 비율 2 × 정원 한계 3 × 수요 분위수 2 = 108개 조합에서 메인 조합(C30, p 0.85, m 1.0, 150%, 0.8 분위수)과 같은 결과가 나오는 비율.
- **10분 단위 실측이 없어 도착 모양·p·정원 한계는 가정이다. 결과는 가정 조건과 함께만 쓴다.**

v10(공식 혼잡도) 변경 — 스위치 NEXUS_LINE9_SOURCE=official(기본)일 때:
- 평소 부하: 9호선은 공식 혼잡도(common/line9_official, 열차 종류별·그 링크 출발 시각의 30분 칸, 922명 = 100%), 5호선은 서울교통공사 공식 혼잡도
  (common/line5_official, NEXUS_LINE5_AGG). 평소 급행 비율 m 가정은 없어지고, 견고성 차원은 m 대신 공식 값 연도(main = 2023·2024 / 2025 / 2026).
- p: NEXUS_P_EXPRESS(기본 22번 P 채택값). 시나리오는 22_p_result.json의 scenarios(중복 제거). 숫자로 지정하면 그 값을 메인, 0.7·0.85·1.0을 시나리오.
- 도착 모양: 20번 B3 결과(20_arrival_obs.json)가 있으면 OBS(관측 평균 15분 칸 비율) 추가, 메인 모양은 B3 규칙으로 고른 것.
- NEXUS_LINE9_SOURCE=estimate32(그리고 NEXUS_LINE9_CAP=960, NEXUS_LINE5_SOURCE=estimate32, NEXUS_P_EXPRESS=0.85)면 v9 계산을 그대로 재현한다.

실행 (프로젝트 루트):  python 정기세션/scripts/pipeline/15_train_level_sim.py
입력: stage2_models.joblib·27_hour_calibration.csv(11번), 31_station_flows_by_day.csv, 32_normal_link_load.csv, 시각표 2023·2026판
산출: outputs/15_report.md, 15_train_results.csv, 15_wait_distribution.csv, 15_recommendations.csv, 15_check_u60.csv, figures/15_train_congestion.png, figures/15_wait_cdf.png
"""
import itertools
import math
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import paths  # noqa: E402
from common.network import Network, load_timetable  # noqa: E402
from common.pipeline import CAP, DAYCODE, P_EXPRESS, TT23, Params, TotalModel, predict_event  # noqa: E402
from common.line9_official import official, source as line9_source  # noqa: E402
from common.line5_official import CAP5, official5, source as line5_source  # noqa: E402

warnings.filterwarnings("ignore")
T0 = time.time()
OUT = paths.OUT
TT26 = os.path.join(paths.DATA, "external", "timetable", "서울교통공사_서울 도시철도 열차운행시각표_20260901.csv")
ROUTE9, ROUTE5 = "9호선 강남 방면(→언주)", "5호선 방화 방면 본선(→방화)"
SHAPES = {"U60": None, "C30": (30, 0.8), "C20": (20, 0.8)}
LEGACY = line9_source() == "estimate32"             # v9 재현 경로(32번 평소값, m 가정)
OBS = {}                                            # 요일유형 → 15분 칸 4개 비율(20번 B3)
CURVES = {}                                         # 관측 곡선 모양 이름 → {요일유형: 15분 칸 4개 비율}
MAIN_SHAPE = "C30"
_jp = os.path.join(OUT, "20_arrival_obs.json")
if not LEGACY and os.path.exists(_jp):
    import json as _json
    _o = _json.load(open(_jp, encoding="utf-8"))
    OBS = {k: np.array(v, float) for k, v in _o["obs"].items()}
    SHAPES["OBS"] = "obs"
    MAIN_SHAPE = _o["main"]
    if _o.get("confirmed") and os.environ.get("NEXUS_SHAPE_AXIS", "auto") == "auto":
        # v10-5 Q4: 도착 모양을 실측으로 확정 → 축 = 메인 + 관측 이른 쪽·늦은 쪽
        CURVES = {"OBS": OBS, "EARLY": {k: np.array(v, float) for k, v in _o["obs_early"].items()},
                  "LATE": {k: np.array(v, float) for k, v in _o["obs_late"].items()}}
        _keep = {MAIN_SHAPE: SHAPES[MAIN_SHAPE]}
        SHAPES = {**_keep, "EARLY": "obs", "LATE": "obs"}
MAIN_SHAPE = os.environ.get("NEXUS_SHAPE_MAIN", MAIN_SHAPE)     # 민감도: 메인 도착 모양 강제(예: OBS)
# p는 요일유형별(v10-5 Q1). survey: 주말 = 22번 시나리오(0.60·0.65), 평일 = {메인, 0.85}(휴일 추정을 평일에 쓰는 외삽이라 v9 가정값을 함께 봄).
if LEGACY or any(not np.isfinite(v) for v in P_EXPRESS.values()) or os.environ.get("NEXUS_P_EXPRESS", "survey") != "survey":
    P_MAIN_BY = {g: (0.85 if not np.isfinite(v) else v) for g, v in P_EXPRESS.items()}
    PS_BY = {g: sorted(set([0.7, 0.85, 1.0] + [v])) for g, v in P_MAIN_BY.items()}
else:
    import json as _json
    _pr = _json.load(open(os.path.join(OUT, "22_p_result.json"), encoding="utf-8"))
    P_MAIN_BY = dict(P_EXPRESS)
    PS_BY = {"주말": sorted(set(round(float(x), 2) for x in _pr["scenarios"]) | {P_MAIN_BY["주말"]}),
             "평일": sorted({P_MAIN_BY["평일"], 0.85})}
P_MAIN = P_MAIN_BY["주말"]
P_TXT = f"{P_MAIN_BY['평일']:.2f}" if P_MAIN_BY["평일"] == P_MAIN_BY["주말"] else f"평일 {P_MAIN_BY['평일']:.2f}·주말 {P_MAIN_BY['주말']:.2f}"
PS = PS_BY["주말"]
MS = [1.0, 1.3] if LEGACY else ["main", 2025, 2026]  # 셋째 차원: v9 = 평소 급행 비율 m, v10 = 공식 값 연도
M_MAIN = 1.0 if LEGACY else "main"
DIM3 = "평소 급행 비율" if LEGACY else "공식 값 연도"
LIMITS = [1.5, 1.3, 1.7]
QLEVELS = ["0.8", "0.5"]
ROBUST = 0.80
SEATED, B1, B2 = 34.0, 80.0, 130.0
GRADES = ["쾌적", "보통", "혼잡", "매우 혼잡"]
EXTRA_LIMIT = 15.0
TRANSFER_MIN = 3.0
MIN_KNOWN = 0.5
COORDS = {"KSPO DOME": (37.51916, 127.127514), "올림픽공원": (37.516143, 127.130871), "둔촌오륜": (37.5198, 127.1384)}   # 12번과 같은 출처(위키백과)
DESTS = {"잠실(송파구)": "잠실", "강남(강남구)": "강남", "서초(서초구)": "고속터미널", "도심(중구)": "시청", "마포(마포구)": "공덕", "서울 밖(하남)": "하남시청"}
SCEN = [("평일 22시", 22, 22.0, dict(venue="KSPO DOME", event_type="콘서트", daytype="평일", month=10, n_days=3, day_index=1, price_max=154000,
                                    price_min=99000, scheduled_end=22.0, concurrent_count=1, holiday_eve=0, rain_evening=0, temp_evening=15.0)),
        ("주말 20시", 20, 19.0, dict(venue="KSPO DOME", event_type="콘서트", daytype="토", month=10, n_days=2, day_index=1, price_max=154000,
                                    price_min=99000, scheduled_end=19.0, concurrent_count=1, holiday_eve=0, rain_evening=0, temp_evening=15.0))]
lines = []


def say(s=""):
    print(s, flush=True)
    lines.append(s)


def grade(c):
    return 0 if c <= SEATED else (1 if c <= B1 else (2 if c <= B2 else 3))


def walk_min(a, b):
    (la1, lo1), (la2, lo2) = COORDS[a], COORDS[b]
    p1, p2 = math.radians(la1), math.radians(la2)
    d = 2 * 6371 * math.asin(math.sqrt(math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lo2 - lo1) / 2) ** 2))
    return d * 1.3 / 4.0 * 60


def arrival_curve(shape, h0, end_h, g=None):
    """피크 1시간(분 0~59) 도착 비율. 집중 구간 시작 = 예정 종료 + 30분을 피크 시간 안으로 자름. OBS = 관측 15분 칸 비율(칸 안은 고르게)."""
    a = np.ones(60) / 60.0
    if SHAPES[shape] is None:
        return a, None
    if SHAPES[shape] == "obs":
        r = (CURVES.get(shape) or OBS)[g] if shape != "OBS" else OBS[g]
        r = r / r.sum()
        return np.repeat(r / 15.0, 15), int(np.argmax(r)) * 15
    dur, share = SHAPES[shape]
    start = int(np.clip((end_h * 60 + 30) - h0 * 60, 0, 60 - dur))
    a = np.full(60, (1 - share) / (60 - dur))
    a[start:start + dur] = share / dur
    return a, start


def route_exit_groups(g, exp_stops):
    """9호선 강남 방면 역별 이탈 비율(31번 2023~2024 구조 행사일 합, 첫 링크 인원 대비)과 완행 전용/급행 정차 그룹."""
    fl = pd.read_csv(os.path.join(OUT, "31_station_flows_by_day.csv"))
    x = fl[(fl["경로"] == ROUTE9) & (fl["용도"] == "구조") & (fl["요일유형"] == g)]
    a = x.groupby(["순서", "역"], sort=True)[["유입", "개찰구_하차", "환승_이탈"]].sum().reset_index().sort_values("순서")
    first = float(a["유입"].iloc[0])
    a["r"] = (a["개찰구_하차"] + a["환승_이탈"]) / first
    a["r"] = a["r"].clip(lower=0)
    a["r"] = a["r"] / a["r"].sum()
    a["급행역"] = a["역"].isin(exp_stops)
    return a


class Line:
    """기점 열차 목록과 평소 부하·링크 정보."""

    def __init__(self, line, direction, route, g, tt, params, normal, m, h0):
        self.line, self.g, self.route = line, g, route
        self.off9 = official(m) if (not LEGACY and line == "9") else None        # v10: m 자리 = 공식 값 연도
        self.off5 = official5() if (not LEGACY and line == "5" and line5_source() == "official") else None
        x = tt[(tt["주중주말"] == DAYCODE[g]) & (tt["호선"] == line) & (tt["방향"] == direction) & tt["t"].notna()]
        o = x[x["역명"] == "올림픽공원"].copy()
        o["min"] = o["t"] / 60.0
        o.loc[o["min"] < 240, "min"] += 1440
        lo, hi = h0 * 60 - 30, h0 * 60 + 120
        o = o[(o["min"] >= lo) & (o["min"] <= hi)].sort_values("min")
        self.trains = [{"code": r["열차코드"], "t": r["min"], "kind": "급행" if r["급행여부"] == "1" else "완행"} for _, r in o.iterrows()] if line == "9" else \
            [{"code": r["열차코드"], "t": r["min"], "kind": "전체"} for _, r in o.iterrows()]
        self.links = params.links[params.links["경로"] == route].sort_values("순서")
        self.rows = {c: g_.set_index("역명")["t"] for c, g_ in x[x["열차코드"].isin([t_["code"] for t_ in self.trains])].groupby("열차코드")}
        self.normal, self.params, self.m = normal, params, m
        self.cap = CAP[line]

    def normal_load(self, a, b, hour, kind, t_min=None):
        if self.off9 is not None:          # 열차 한 대 평소 인원(명) = 공식 혼잡도 × 922 ÷ 100, 그 링크 출발 시각의 30분 칸
            k = "완행" if kind == "완행" else "급행"
            v = self.off9.load(self.g, a, b, t_min if t_min is not None else hour * 60 + 30, k)
            return np.nan if np.isnan(v) else float(v)
        if self.off5 is not None:
            updn = self.params.dir_of.get(("5", a, b))
            pct = self.off5.pct(self.g, a, b, t_min if t_min is not None else hour * 60 + 30, updn) if updn else np.nan
            return np.nan if np.isnan(pct) else float(pct * CAP5 / 100.0)
        h = int(np.clip(hour, 20, 23))
        r = self.normal.get((self.g, self.line, a, b, h))
        if r is None:
            return np.nan
        L = r[1]
        if kind == "전체":
            return L / max(r[2], 1)
        ne, nl_ = (self.params.n_trains(self.g, self.line, a, b, h, "급행"), self.params.n_trains(self.g, self.line, a, b, h, "완행"))
        x = L / max(ne * self.m + nl_, 1e-9)
        return x * self.m if kind == "급행" else x

    def link_hour(self, train, a):
        return int(self.link_min(train, a) // 60)

    def link_min(self, train, a):
        """열차가 링크 출발역 a를 떠나는 시각(분, 자정 넘김 +1440). 시각이 없으면(급행 통과역) 기점 시각."""
        t = self.rows[train["code"]].get(a, np.nan)
        if pd.isna(t):
            return float(train["t"])
        t = t / 60.0
        return t + 1440 if t < 240 else t


def simulate(line_obj, demand, a_curve, groups, limit, h0):
    """유체 대기열. demand: {pool: 총원}. groups: {pool: 탈 수 있는 열차 종류}. 반환: (열차별 pool 탑승, 대기 기록, 남은 인원)."""
    arr = {p: demand[p] * a_curve for p in demand}
    queue = {p: arr[p].copy() for p in demand}
    start_m = h0 * 60
    res, waits = [], []
    links = line_obj.links
    a0, b0 = links.iloc[0]["출발역"], links.iloc[0]["도착역"]
    for i, tr in enumerate(line_obj.trains):
        hr = line_obj.link_hour(tr, a0)
        nl0 = line_obj.normal_load(a0, b0, hr, tr["kind"], line_obj.link_min(tr, a0))
        room = max(limit * line_obj.cap - (nl0 if pd.notna(nl0) else 0.0), 0.0)
        onboard = {p: 0.0 for p in demand}
        board_detail = {p: {} for p in demand}
        minutes = [m for m in range(60) if start_m + m + 0.5 <= tr["t"]]
        for m in minutes:   # 도착 순서대로
            for p in demand:
                if tr["kind"] not in groups[p] or room <= 0:
                    continue
                take = min(queue[p][m], room)
                if take <= 0:
                    continue
                queue[p][m] -= take
                onboard[p] += take
                board_detail[p][m] = take
                room -= take
                waits.append({"pool": p, "minute": m, "train": i, "n": take, "wait": tr["t"] - (start_m + m + 0.5)})
        res.append({"train": i, "t": tr["t"], "kind": tr["kind"], "code": tr["code"], "onboard": onboard, "detail": board_detail, "left_room": room})
    left = {p: float(queue[p].sum()) for p in demand}
    return res, pd.DataFrame(waits), left


def train_congestion(line_obj, res, surv):
    """열차별·링크별 혼잡도(%). surv: {pool: 링크 순서별 잔류 비율 배열}. 반환 DataFrame."""
    links, out = line_obj.links, []
    for r in res:
        tr = line_obj.trains[r["train"]]
        for _, l_ in links.iterrows():
            k, a, b = int(l_["순서"]), l_["출발역"], l_["도착역"]
            hr = line_obj.link_hour(tr, a)
            n0 = line_obj.normal_load(a, b, hr, tr["kind"], line_obj.link_min(tr, a))
            ev = sum(r["onboard"][p] * surv[p][k - 1] for p in r["onboard"])
            load = (n0 if pd.notna(n0) else 0.0) + ev
            out.append({"train": r["train"], "t": r["t"], "kind": r["kind"], "순서": k, "링크": f"{a}→{b}", "평소": n0, "행사": ev, "혼잡도": load / line_obj.cap * 100})
    return pd.DataFrame(out)


def nets_for(tt, daycode):
    t9 = tt["호선"] == "9"
    return {"full": Network(tt, daycode, origin_no_transfer={"올림픽공원"}), "exp": Network(tt[~t9 | (tt["급행여부"] == "1")], daycode, origin_no_transfer={"올림픽공원"}),
            "loc": Network(tt[~t9 | (tt["급행여부"] == "0")], daycode, origin_no_transfer={"올림픽공원"})}


def route_info(net, src, dest, full):
    """full: 완행 인접 정보가 있는 전체 망(급행만 있는 망은 건너뛰기 링크를 펼칠 수 없음)."""
    dist, pred = net.shortest(src)
    nodes = [n for n in net.by_name.get(dest, []) if np.isfinite(dist[net.idx[n]])]
    best = min(nodes, key=lambda n: dist[net.idx[n]])
    path = net.path(pred, src, best)
    legs, n_tr, total = [], 0, 0.0
    for a, b in zip(path[:-1], path[1:]):
        if a[1] == b[1] and a[0] != b[0]:
            n_tr += 1
            total += TRANSFER_MIN
            continue
        m_ = net.edges[(a, b)]
        total += m_
        sub = full.expand(a, b)
        legs += [(a[0], e[0][1], e[1][1], m_ / len(sub)) for e in sub]
    return {"legs": legs, "transfers": n_tr, "minutes": total}


class Sim:
    """한 시나리오의 전체 조합 계산."""

    def __init__(self, label, h0, end_h, info, tt, tt26, params, model, normal):
        self.label, self.h0, self.end_h = label, h0, end_h
        self.g = "평일" if info["daytype"] == "평일" else "주말"
        self.o = predict_event(info, 1000, model, params)
        exp_stops = set(tt26[(tt26["호선"] == "9") & (tt26["급행여부"] == "1")]["역명"])
        self.ex = route_exit_groups(self.g, exp_stops)
        self.tt, self.params, self.normal = tt, params, normal
        self.nets = nets_for(tt, DAYCODE[self.g])
        full = self.nets["full"]
        r9 = {d: {n: route_info(self.nets[n], ("9", "올림픽공원"), dst, full) for n in ["exp", "loc"]} for d, dst in DESTS.items()}
        self.r9 = r9
        self.r5 = {d: route_info(full, ("5", "올림픽공원"), dst, full) for d, dst in DESTS.items()}
        self.rd = {d: route_info(full, ("9", "둔촌오륜"), dst, full) for d, dst in DESTS.items()}
        self.walk_extra = walk_min("KSPO DOME", "둔촌오륜") - walk_min("KSPO DOME", "올림픽공원")

    def demand(self, ql):
        o, h = self.o, self.h0
        col = f"부하증가_{ql}(명/시)"
        d9 = float(o[(o["링크"] == "올림픽공원→한성백제") & (o["시간"] == h) & (o["열차종류"] == "전체")][col].iloc[0])
        d5 = float(o[(o["링크"] == "올림픽공원→둔촌동") & (o["시간"] == h) & (o["열차종류"] == "전체")][col].iloc[0])
        return d9, d5

    def surv9(self, pool, n_links):
        a = self.ex
        sel = a[~a["급행역"]] if pool == "L" else a[a["급행역"]]
        tot = sel["r"].sum()
        return np.array([sel.loc[sel["순서"] >= k, "r"].sum() / tot if tot > 0 else 0.0 for k in range(1, n_links + 1)])

    def run(self, shape, p, m, limit, ql):
        d9, d5 = self.demand(ql)
        a = self.ex
        fL = float(a.loc[~a["급행역"], "r"].sum())
        fX = 1 - fL
        pools9 = {"L": d9 * fL, "X": d9 * fX * p, "F": d9 * fX * (1 - p)}
        ac, cstart = arrival_curve(shape, self.h0, self.end_h, self.g)
        L9 = Line("9", "DOWN", ROUTE9, self.g, self.tt, self.params, self.normal, m, self.h0)
        L5 = Line("5", "UP", ROUTE5, self.g, self.tt, self.params, self.normal, 1.0, self.h0)
        res9, w9, left9 = simulate(L9, pools9, ac, {"L": {"완행"}, "X": {"급행"}, "F": {"급행", "완행"}}, limit, self.h0)
        res5, w5, left5 = simulate(L5, {"P": d5}, ac, {"P": {"전체"}}, limit, self.h0)
        n9 = len(L9.links)
        s9 = {p_: self.surv9("L" if p_ == "L" else "X", n9) for p_ in pools9}
        f5 = np.array([self.params.point[self.g][("f", ROUTE5, k)] for k in L5.links["순서"]])
        s5 = {"P": f5 / f5[0]}
        c9 = train_congestion(L9, res9, s9)
        c5 = train_congestion(L5, res5, s5)
        return {"L9": L9, "L5": L5, "res9": res9, "res5": res5, "w9": w9, "w5": w5, "c9": c9, "c5": c5, "left9": left9, "left5": left5, "cstart": cstart, "d9": d9, "d5": d5, "pools9": pools9}

    def representative_minute(self, sim, shape):
        if shape == "U60":
            return 30
        if SHAPES[shape] == "obs":
            return sim["cstart"] + 7
        dur = SHAPES[shape][0]
        return sim["cstart"] + dur // 2

    def choice(self, sim, pool, minute, kind_set, line):
        """코호트가 가장 많이 탄 열차. 코호트가 비어 있으면 그 분 이후 남은 자리가 있는 첫 해당 종류 열차."""
        res = sim["res9"] if line == "9" else sim["res5"]
        best, mass = None, 0.0
        for r in res:
            v = r["detail"].get(pool, {}).get(minute, 0.0)
            if v > mass:
                best, mass = r["train"], v
        if best is not None:
            return best
        start = self.h0 * 60 + minute + 0.5
        for r in res:
            if r["t"] >= start and r["kind"] in kind_set and r["left_room"] > 0:
                return r["train"]
        return None

    def option(self, sim, name, line, train, arrive_m, route, extra_before=0.0, delay=0.0, board_offset=0.0):
        if train is None:
            return {"대안": name, "가능": False}
        res = sim["res9"] if line == "9" else sim["res5"]
        c = sim["c9"] if line == "9" else sim["c5"]
        r = res[train]
        depart = r["t"] + board_offset
        wait = depart - (self.h0 * 60 + arrive_m + 0.5)
        used = {f"{a}→{b}" for (ln, a, b, _) in route["legs"] if ln == line}
        x = c[(c["train"] == train) & c["링크"].isin(used)]
        cm = float(x["혼잡도"].max()) if len(x) else np.nan
        cl = x.loc[x["혼잡도"].idxmax(), "링크"] if len(x) and x["혼잡도"].notna().any() else None
        known_min = sum(m_ for (ln, a, b, m_) in route["legs"] if ln == line and f"{a}→{b}" in set(c["링크"]))
        ivt = sum(m_ for (_, _, _, m_) in route["legs"])
        share = known_min / ivt if ivt > 0 else 0.0
        return {"대안": name, "가능": True, "열차종류": r["kind"], "열차시각": r["t"], "대기(분)": max(wait, 0.0), "차내·환승(분)": route["minutes"], "사전(분)": extra_before + delay,
                "총시간(분)": max(wait, 0.0) + route["minutes"] + extra_before + delay, "최대 혼잡도": cm, "최대 링크": cl, "등급번호": grade(cm) if pd.notna(cm) and share >= MIN_KNOWN else -1, "아는 비중": share}

    def recommend(self, sim, shape, dest):
        m = self.representative_minute(sim, shape)
        r9e, r9l, r5, rd = self.r9[dest]["exp"], self.r9[dest]["loc"], self.r5[dest], self.rd[dest]
        base_line = "9" if min(r9e["minutes"], r9l["minutes"]) <= r5["minutes"] else "5"
        opts = []
        if base_line == "9":
            t_f = self.choice(sim, "F", m, {"급행", "완행"}, "9")
            kind = sim["res9"][t_f]["kind"] if t_f is not None else "완행"
            base = self.option(sim, "기본: 처음 탈 수 있는 9호선 열차", "9", t_f, m, r9e if kind == "급행" else r9l)
            late = self.choice(sim, "F", min(m + 30, 59), {"급행", "완행"}, "9")
            kind_l = sim["res9"][late]["kind"] if late is not None else "완행"
            opts.append(self.option(sim, "30분 뒤 출발(9호선)", "9", late, min(m + 30, 59), r9e if kind_l == "급행" else r9l, delay=30.0))
            opts.append(self.option(sim, "5호선", "5", self.choice(sim, "P", m, {"전체"}, "5"), m, r5))
        else:
            t_p = self.choice(sim, "P", m, {"전체"}, "5")
            base = self.option(sim, "기본: 처음 탈 수 있는 5호선 열차", "5", t_p, m, r5)
            opts.append(self.option(sim, "30분 뒤 출발(5호선)", "5", self.choice(sim, "P", min(m + 30, 59), {"전체"}, "5"), min(m + 30, 59), r5, delay=30.0))
            t_f = self.choice(sim, "F", m, {"급행", "완행"}, "9")
            kind = sim["res9"][t_f]["kind"] if t_f is not None else "완행"
            opts.append(self.option(sim, "9호선(처음 탈 수 있는 열차)", "9", t_f, m, r9e if kind == "급행" else r9l))
        opts.append(self.option(sim, "다음 완행", "9", self.choice(sim, "L", m, {"완행"}, "9"), m, r9l))
        opts.append(self.option(sim, "다음 급행", "9", self.choice(sim, "X", m, {"급행"}, "9"), m, r9e))
        # 둔촌오륜 승차(상류): 도보 차이만큼 늦게 도착, 상류에서 먼저 타므로 기점 대기열과 무관. 같은 열차의 기점 이후 혼잡.
        arr_d = self.h0 * 60 + m + 0.5 + self.walk_extra
        cand = [r for r in sim["res9"] if r["t"] - 2.0 >= arr_d]
        if cand:
            r_ = cand[0]
            opts.append(self.option(sim, "둔촌오륜 승차(상류)", "9", r_["train"], m, r9e if r_["kind"] == "급행" else r9l, extra_before=self.walk_extra, board_offset=-2.0))
        if not base.get("가능") or base.get("등급번호", -1) < 0:
            return {"결과": "판단 불가(혼잡 자료 부족)", "기본": base, "추천": None, "대안들": opts, "분": m}
        good = [o for o in opts if o.get("가능") and o.get("등급번호", -1) >= 0 and o["등급번호"] < base["등급번호"] and o["총시간(분)"] - base["총시간(분)"] <= EXTRA_LIMIT]
        if not good:
            return {"결과": "기본 유지", "기본": base, "추천": None, "대안들": opts, "분": m}
        rec = min(good, key=lambda o: (o["등급번호"], o["총시간(분)"]))
        return {"결과": rec["대안"], "기본": base, "추천": rec, "대안들": opts, "분": m}


def check_u60(sim_obj, sim, ql):
    """U60 열차별 결과를 피크 1시간으로 합쳐 S3 시간 단위 증가분과 비교."""
    o, h = sim_obj.o, sim_obj.h0
    hour_lo, hour_hi = h * 60, h * 60 + 60
    rows = []
    for lk, line, c, kinds in [("올림픽공원→한성백제", "9", sim["c9"], ["전체", "급행", "완행"]), ("올림픽공원→둔촌동", "5", sim["c5"], ["전체"])]:
        xa = c[c["링크"] == lk]                          # 시간 창 전체 열차(피크 끝 도착자가 다음 시간 열차로 넘어간 몫 포함)
        for k in kinds:
            y = xa if k == "전체" else xa[xa["kind"] == k]
            nh = int(((y["t"] >= hour_lo) & (y["t"] < hour_hi)).sum())
            sim_v = float(y["행사"].sum() / (nh * CAP[line]) * 100) if nh else np.nan
            s3 = float(o[(o["링크"] == lk) & (o["시간"] == h) & (o["열차종류"] == k)][f"증가_{ql}(%p)"].iloc[0])
            rows.append({"시나리오": sim_obj.label, "링크": lk, "열차종류": k, "분위수": ql, "열차 단위 증가(%p, 전체 탑승 ÷ 그 시간 열차)": sim_v, "S3 증가(%p)": s3, "차이(%p)": sim_v - s3})
    return rows


def plot_trains(pack):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["AppleGothic", "Malgun Gothic", "Noto Sans CJK KR", "sans-serif"]
    plt.rcParams["axes.unicode_minus"] = False
    ink, muted, grid, surf = "#0b0b0b", "#52514e", "#e6e5e0", "#fcfcfb"
    cs = {"급행": "#2a78d6", "완행": "#eb6834", "5호선": "#1baf7a"}
    mk = {"급행": "o", "완행": "s", "5호선": "^"}
    fig, axes = plt.subplots(2, len(SHAPES), figsize=(4.7 * len(SHAPES), 7.2), facecolor=surf, sharey=True)
    for row, (lab, sims) in enumerate(pack.items()):
        for col, shape in enumerate(SHAPES):
            ax = axes[row, col]
            ax.set_facecolor(surf)
            s = sims[shape]
            m9 = s["c9"].groupby(["train", "t", "kind"])["혼잡도"].max().reset_index()
            m5 = s["c5"].groupby(["train", "t"])["혼잡도"].max().reset_index().assign(kind="5호선")
            for k, d in [("급행", m9[m9["kind"] == "급행"]), ("완행", m9[m9["kind"] == "완행"]), ("5호선", m5)]:
                ax.plot(d["t"], d["혼잡도"], color=cs[k], marker=mk[k], markersize=7, linewidth=1.6, markeredgecolor=surf, markeredgewidth=1.5, label=k, zorder=3)
            for y_, n in [(34, "좌석 만석 34"), (80, "80"), (130, "130")]:
                ax.axhline(y_, color=grid, linewidth=1, zorder=1)
                if col == 0:
                    ax.text(ax.get_xlim()[0], y_ + 2, n, fontsize=7.5, color=muted)
            ticks = sorted(set(int(t // 30 * 30) for t in m9["t"]))
            ax.set_xticks(ticks, [f"{t // 60:02d}:{t % 60:02d}" for t in ticks], fontsize=8, color=muted)
            ax.set_title(f"{lab} · {shape}", loc="left", fontsize=11, color=ink)
            ax.grid(axis="y", color=grid, linewidth=0.5, zorder=0)
            for sp in ["top", "right"]:
                ax.spines[sp].set_visible(False)
            for sp in ["left", "bottom"]:
                ax.spines[sp].set_color(grid)
            ax.tick_params(colors=muted, length=0)
            if col == 0:
                ax.set_ylabel("열차별 가장 붐비는 링크 혼잡도(%)", color=muted, fontsize=9)
    h, l_ = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l_, loc="upper right", frameon=False, fontsize=10, ncol=3)
    fig.suptitle(f"열차별 혼잡도 — 수요 0.8 분위수, p = {P_TXT}, {DIM3} {M_MAIN}, 정원 한계 150%, 정원 {CAP['9']}명(9호선)", x=0.01, ha="left", fontsize=13, color=ink)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(os.path.join(paths.FIG, "15_train_congestion.png"), dpi=150, facecolor=surf)
    plt.close(fig)


def plot_wait(pack):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["AppleGothic", "Malgun Gothic", "Noto Sans CJK KR", "sans-serif"]
    plt.rcParams["axes.unicode_minus"] = False
    ink, muted, grid, surf = "#0b0b0b", "#52514e", "#e6e5e0", "#fcfcfb"
    cs = dict(zip(SHAPES, ["#2a78d6", "#eb6834", "#1baf7a", "#8a5cd1"]))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), facecolor=surf, sharey=True)
    for ax, (lab, sims) in zip(axes, pack.items()):
        ax.set_facecolor(surf)
        for shape in SHAPES:
            w = pd.concat([sims[shape]["w9"], sims[shape]["w5"]])
            w = w.sort_values("wait")
            y = w["n"].cumsum() / w["n"].sum() * 100
            ax.plot(w["wait"], y, color=cs[shape], linewidth=2, label=shape, zorder=3)
        ax.set_title(lab, loc="left", fontsize=11, color=ink)
        ax.set_xlabel("대기 시간(분)", color=muted, fontsize=9)
        ax.grid(color=grid, linewidth=0.5, zorder=0)
        for sp in ["top", "right"]:
            ax.spines[sp].set_visible(False)
        for sp in ["left", "bottom"]:
            ax.spines[sp].set_color(grid)
        ax.tick_params(colors=muted, length=0)
    axes[0].set_ylabel("누적 승객 비율(%)", color=muted, fontsize=9)
    h, l_ = axes[0].get_legend_handles_labels()
    fig.legend(h, l_, loc="upper right", frameon=False, fontsize=10, ncol=3)
    fig.suptitle(f"승객 대기 시간 분포 — 수요 0.8 분위수, p = {P_TXT}, 정원 한계 150%", x=0.01, ha="left", fontsize=12, color=ink)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(os.path.join(paths.FIG, "15_wait_cdf.png"), dpi=150, facecolor=surf)
    plt.close(fig)


def main():
    tt = load_timetable(TT23)
    tt26 = load_timetable(TT26, enc="cp949")
    params = Params()
    model = TotalModel("메인")
    nl = pd.read_csv(os.path.join(OUT, "32_normal_link_load.csv"))
    normal = {(r["요일유형"], str(r["호선"]), r["출발역"], r["도착역"], int(r["시간"])): (r["평상시_혼잡도(%)"], r["시간_부하(명)"], r["통과열차"]) for _, r in nl.iterrows()}
    rec_rows, tr_rows, wait_rows, chk, pack = [], [], [], [], {}
    for lab, h0, end_h, info in SCEN:
        gtype = "평일" if info["daytype"] == "평일" else "주말"
        P_MAIN, PS = P_MAIN_BY[gtype], PS_BY[gtype]
        combos = list(itertools.product(SHAPES, PS, MS, LIMITS, QLEVELS))
        MAIN = (MAIN_SHAPE, P_MAIN, M_MAIN, 1.5, "0.8")
        p_alt = [x for x in PS if x != P_MAIN]
        print(f"[{lab}] 예측·망 ... (p {PS})", flush=True)
        S = Sim(lab, h0, end_h, info, tt, tt26, params, model, normal)
        sims = {c: S.run(*c) for c in combos}
        for q in QLEVELS:
            ku = ("U60", P_MAIN, M_MAIN, 1.5, q)
            if "U60" not in SHAPES:          # 도착 모양 축을 줄였을 때도 검산은 U60로
                SHAPES["U60"] = None
                su = S.run(*ku)
                del SHAPES["U60"]
            else:
                su = sims[ku]
            chk += check_u60(S, su, q)
        pack[lab] = {shape: sims[(shape, P_MAIN, M_MAIN, 1.5, "0.8")] for shape in SHAPES}
        for shape in SHAPES:
            s = pack[lab][shape]
            for ln, c in [("9호선", s["c9"]), ("5호선", s["c5"])]:
                m_ = c.groupby(["train", "t", "kind"]).agg(최대혼잡도=("혼잡도", "max"), 첫링크혼잡도=("혼잡도", "first"), 행사인원=("행사", "first")).reset_index()
                mx = c.loc[c.groupby(["train", "t", "kind"])["혼잡도"].idxmax().dropna()][["train", "링크"]].rename(columns={"링크": "최대링크"})
                m_ = m_.merge(mx, on="train", how="left")
                tr_rows.append(m_.assign(시나리오=lab, 노선=ln, 도착모양=shape, 등급=[GRADES[grade(v)] for v in m_["최대혼잡도"]]))
            w = pd.concat([s["w9"].assign(노선="9호선"), s["w5"].assign(노선="5호선")])
            for pl, g_ in list(w.groupby(["노선", "pool"])) + [(("전체", "전체"), w)]:
                g_ = g_.sort_values("wait")
                cum = g_["n"].cumsum() / g_["n"].sum()
                qf = lambda q_: float(g_["wait"][cum >= q_].iloc[0]) if g_["n"].sum() > 0 else np.nan
                wait_rows.append({"시나리오": lab, "도착모양": shape, "노선": pl[0], "선택": pl[1], "승객(명)": g_["n"].sum(), "대기 중앙값(분)": qf(0.5), "대기 90%(분)": qf(0.9), "대기 최대(분)": g_["wait"].max(), "남은 인원(명)": sum(s["left9"].values()) + sum(s["left5"].values())})
        for d in DESTS:
            res = {c: S.recommend(sims[c], c[0], d) for c in combos}
            main_r = res[MAIN]
            keep = np.mean([res[c]["결과"] == main_r["결과"] for c in combos])
            by = {}
            for i, name in enumerate(["도착모양", "p", DIM3, "정원 한계", "수요 분위수"]):
                vals = sorted(set(c[i] for c in combos), key=str)
                by[name] = {v: float(np.mean([res[c]["결과"] == main_r["결과"] for c in combos if c[i] == v])) for v in vals}
            shape_out = {}
            for sh in SHAPES:
                vc = pd.Series([res[c]["결과"] for c in combos if c[0] == sh]).value_counts()
                b_ = res[(sh, P_MAIN, M_MAIN, 1.5, "0.8")]["기본"]
                shape_out[sh] = ", ".join(f"{k} {v}/{len(combos) // len(SHAPES)}" for k, v in vc.items()) + f" [기본 열차: {b_.get('열차종류', '-')}, {b_.get('최대 혼잡도', float('nan')):.0f}%]"
            b, r_ = main_r["기본"], main_r["추천"]
            # p 시나리오별 결과(나머지는 메인). v10-5 Q1: 평일은 p 시나리오 둘에서 같을 때만 '견고'.
            p_res = {pp: res[(MAIN_SHAPE, pp, M_MAIN, 1.5, "0.8")] for pp in PS}
            p_txt = "; ".join(f"p {pp:.2f}: {v['결과']}[기본 {GRADES[v['기본']['등급번호']] if v['기본'].get('등급번호', -1) >= 0 else '확정 불가'}"
                              f"{(', +' + format(v['추천']['총시간(분)'] - v['기본']['총시간(분)'], '.0f') + '분') if v['추천'] else ''}]" for pp, v in p_res.items())
            same_p = all(v["결과"] == main_r["결과"] for v in p_res.values())
            robust = keep >= ROBUST and (same_p or LEGACY or gtype != "평일")
            rec_rows.append({"시나리오": lab, "행선지": d, "대표 도착 분": main_r["분"], "기본": b.get("대안"), "기본 열차종류": b.get("열차종류"), "기본 등급": GRADES[b["등급번호"]] if b.get("등급번호", -1) >= 0 else "확정 불가", "기본 최대 혼잡도": b.get("최대 혼잡도"), "기본 최대 링크": b.get("최대 링크"), "기본 대기(분)": b.get("대기(분)"),
                             "기본 총시간(분)": b.get("총시간(분)"), "추천": main_r["결과"], "추천 등급": GRADES[r_["등급번호"]] if r_ else "-", "추천 최대 혼잡도": r_["최대 혼잡도"] if r_ else np.nan, "추가 시간(분)": (r_["총시간(분)"] - b["총시간(분)"]) if r_ else 0.0,
                             "유지 비율": keep, "판정": "견고한 추천" if robust else "조건부 추천", "p 시나리오별 결과": p_txt, "p 시나리오 일치": same_p, "가정별 유지": str(by), "도착 모양별 결과": " | ".join(f"{k}: {v}" for k, v in shape_out.items()),
                             "문구": (f"{r_['대안']}: '{GRADES[b['등급번호']]}'→'{GRADES[r_['등급번호']]}', +{r_['총시간(분)'] - b['총시간(분)']:.0f}분" if r_ else ""),
                             "대안 상세": "; ".join(f"{o['대안']} {o.get('열차종류', '-')} 대기 {o.get('대기(분)', float('nan')):.0f}분 총 {o.get('총시간(분)', float('nan')):.0f}분 {('최대 ' + format(o['최대 혼잡도'], '.0f') + '%') if pd.notna(o.get('최대 혼잡도', np.nan)) else '혼잡 자료 없음'} ({GRADES[o['등급번호']] if o.get('등급번호', -1) >= 0 else '확정 불가'})" if o.get("가능") else f"{o['대안']} 불가" for o in main_r["대안들"])})
    tr = pd.concat(tr_rows, ignore_index=True)
    tr.to_csv(os.path.join(OUT, "15_train_results.csv"), index=False, encoding="utf-8-sig")
    wd = pd.DataFrame(wait_rows)
    wd.to_csv(os.path.join(OUT, "15_wait_distribution.csv"), index=False, encoding="utf-8-sig")
    rd = pd.DataFrame(rec_rows)
    rd.to_csv(os.path.join(OUT, "15_recommendations.csv"), index=False, encoding="utf-8-sig")
    ck = pd.DataFrame(chk)
    ck.to_csv(os.path.join(OUT, "15_check_u60.csv"), index=False, encoding="utf-8-sig")
    plot_trains(pack)
    plot_wait(pack)
    report(tr, wd, rd, ck)


def report(tr, wd, rd, ck):
    n_rec = int((~rd["추천"].isin(["기본 유지", "판단 불가(혼잡 자료 부족)"])).sum())
    n_na = int((rd["추천"] == "판단 불가(혼잡 자료 부족)").sum())
    say("## 한 페이지 요약")
    n_c = len(SHAPES) * len(PS) * len(MS) * len(LIMITS) * len(QLEVELS)      # p 시나리오 수는 두 요일 모두 2개(평일 0.60·0.85, 주말 0.60·0.65)
    say(f"- **메인 조합({MAIN_SHAPE}, p {P_TXT}, {DIM3} {M_MAIN}, 정원 한계 150%, 수요 0.8 분위수, 9호선 정원 {CAP['9']}명)의 추천: {len(rd)}쌍 중 추천 {n_rec}건, 기본 유지 {len(rd) - n_rec - n_na}건, 판단 불가 {n_na}건.** "
        f"{n_c}개 가정 조합(도착 모양 {len(SHAPES)} × p {len(PS)} × {DIM3} {len(MS)} × 정원 한계 {len(LIMITS)} × 수요 분위수 {len(QLEVELS)})에서 같은 결과 80% 이상(견고) {int((rd['판정'] == '견고한 추천').sum())}건.")
    for _, r in rd[~rd["추천"].isin(["기본 유지", "판단 불가(혼잡 자료 부족)"])].iterrows():
        say(f"  - {r['시나리오']} {r['행선지']}: {r['문구']} (유지 {r['유지 비율'] * 100:.0f}%, {r['판정']})")
    c30 = tr[(tr["도착모양"] == MAIN_SHAPE)]
    pk = c30.groupby(["시나리오", "노선"])["최대혼잡도"].max().unstack()
    say(f"- **퇴장 집중({MAIN_SHAPE})의 최고 혼잡도(열차별 가장 붐비는 링크):** " + "; ".join(f"{s} 9호선 {r['9호선']:.0f}%·5호선 {r['5호선']:.0f}%" for s, r in pk.iterrows()) + ". 같은 조건에서 U60(시간 평균)과의 차이는 2절.")
    wmax = wd[(wd["노선"] == "전체")].set_index(["시나리오", "도착모양"])
    say("- **대기 시간(전체 승객, 중앙값·90%):** " + "; ".join(f"{i[0]} {i[1]} {r['대기 중앙값(분)']:.0f}·{r['대기 90%(분)']:.0f}분" for i, r in wmax.iterrows()) + ".")
    k = ck[ck["분위수"] == "0.8"]
    say(f"- **검산(U60 vs S3):** 첫 링크 증가분 차이 절댓값 최대 {k['차이(%p)'].abs().max():.1f}%p(전체 열차 기준 {k[k['열차종류'] == '전체']['차이(%p)'].abs().max():.1f}%p). 3절.")
    if LEGACY:
        say("- **한계:** 10분 단위 실측이 없어 도착 모양·p·정원 한계는 가정이다. 결과는 가정 조건과 함께만 쓴다.")
    else:
        say(f"- **한계:** 평소 혼잡도는 공식 실측, p = {P_TXT}는 조사일 휴일 2~4일에서 추정, 도착 모양은 STCIS 15분 OD로 검증({MAIN_SHAPE})했지만 분 단위 모양과 정원 한계는 가정이다. 결과는 가정 조건과 함께만 쓴다.")
    if not LEGACY:
        say(f"- **p 시나리오:** 평일 {PS_BY['평일']}, 주말 {PS_BY['주말']}. 평일은 휴일 조사일 추정(22번)을 옮겨 쓴 외삽이라, 평일 결론은 p 두 값에서 같을 때만 '견고'로 표시한다.")
        say("\n**평일 추천의 p별 결과(나머지 가정은 메인)**")
        say("| 시나리오 | 행선지 | p별 결과[기본 등급, 추가 시간] | 일치 | 판정 |")
        say("|---|---|---|---|---|")
        for _, r in rd.iterrows():
            say(f"| {r['시나리오']} | {r['행선지']} | {r['p 시나리오별 결과']} | {'예' if r['p 시나리오 일치'] else '아니오'} | {r['판정']} |")
    say("- 판단 필요: 없음.\n")
    say("## 1. 출발-도착 쌍별 추천표 (열차 단위)")
    say("| 시나리오 | 행선지 | 기본(열차, 등급, 최대 혼잡도, 대기) | 추천 | 추천 등급(최대 혼잡도) | 추가 시간 | 유지 비율 | 판정 |")
    say("|---|---|---|---|---|---|---|---|")
    for _, r in rd.iterrows():
        cb = "-" if pd.isna(r["기본 최대 혼잡도"]) else f"{r['기본 최대 혼잡도']:.0f}%"
        cr = "-" if pd.isna(r["추천 최대 혼잡도"]) else f"{r['추천 최대 혼잡도']:.0f}%"
        wb = "-" if pd.isna(r["기본 대기(분)"]) else f"{r['기본 대기(분)']:.0f}분"
        say(f"| {r['시나리오']} | {r['행선지']} | {r['기본 열차종류']}, {r['기본 등급']}, {cb}, {wb} | {r['추천']} | {r['추천 등급']}({cr}) | +{r['추가 시간(분)']:.0f}분 | {r['유지 비율'] * 100:.0f}% | {r['판정']} |")
    say("- 대표 도착 시점 = 집중 구간 가운데(U60은 피크 시간 가운데). 기본 = 그 시점 도착 승객이 처음 탈 수 있는 열차. 대안별 상세·가정별 유지 비율은 15_recommendations.csv.")
    cond = rd[rd["판정"] != "견고한 추천"]
    if len(cond):
        say(f"- 조건부인 쌍의 도착 모양별 결과({n_c // len(SHAPES)}개 조합 중 건수, [ ]는 메인 가정에서 대표 시점의 기본 열차; p·{DIM3}·정원 한계·수요 분위수별 유지 비율은 15_recommendations.csv). 대표 시점에 처음 오는 열차가 완행이면 기본이 이미 완행이라 '기본 유지'가 되므로, 추천은 도착 시각과 열차 순서에 민감하다:")
        for _, r in cond.iterrows():
            say(f"  - {r['시나리오']} {r['행선지']} — {r['도착 모양별 결과']}")
    say("\n**안내 문구 후보:**")
    for _, r in rd[rd["문구"] != ""].iterrows():
        say(f"- {r['시나리오']} {r['행선지']}: \"퇴장 직후 30분: {r['문구']}\" ({r['판정']}, 가정: {MAIN_SHAPE}·p {P_TXT}·정원 한계 150%·정원 {CAP['9']}명)")
    say("\n## 2. 열차별 혼잡도와 대기")
    say("![열차별 혼잡도](figures/15_train_congestion.png)\n")
    say("![대기 시간 분포](figures/15_wait_cdf.png)\n")
    say("| 시나리오 | 도착 모양 | 노선 | 선택 | 승객 | 대기 중앙값 | 대기 90% | 대기 최대 |")
    say("|---|---|---|---|---|---|---|---|")
    for _, r in wd.iterrows():
        say(f"| {r['시나리오']} | {r['도착모양']} | {r['노선']} | {r['선택']} | {r['승객(명)']:,.0f} | {r['대기 중앙값(분)']:.1f} | {r['대기 90%(분)']:.1f} | {r['대기 최대(분)']:.1f} |")
    say("- 선택: L 완행 전용역 행선지, X 급행을 기다림, F 먼저 오는 열차, P 5호선. 시간 창 끝까지 못 탄 인원은 15_wait_distribution.csv '남은 인원'.")
    say("\n## 3. 검산: U60 열차별 결과 vs S3 시간 단위")
    say("| 시나리오 | 링크 | 열차 종류 | 분위수 | 열차 단위 증가(전체 탑승 ÷ 그 시간 열차) | S3 증가 | 차이 |")
    say("|---|---|---|---|---|---|---|")
    for _, r in ck.iterrows():
        say(f"| {r['시나리오']} | {r['링크']} | {r['열차종류']} | {r['분위수']} | {r['열차 단위 증가(%p, 전체 탑승 ÷ 그 시간 열차)']:.1f} | {r['S3 증가(%p)']:.1f} | {r['차이(%p)']:+.1f} |")
    say("- 비교: 시간 창 전체 열차에 탄 행사 인원 ÷ (그 시간 열차 수 × 정원). 피크 끝쪽 도착자는 다음 시간 열차를 타므로(5호선은 시간당 3대) 분자에 포함했다. '전체'는 같은 수요를 같은 열차 수로 나누므로 맞아야 한다. "
        "급행·완행 차이는 구조적이다: S3(40번)는 급행 정차역 행선지의 (1−p)를 모두 완행에 넣지만, 열차 단위는 먼저 오는 열차를 타므로 일부가 급행으로 간다.")
    say("\n## 4. 평소 부하")
    if LEGACY:
        say("- 32번 링크별 시간 부하, 급행/완행 평소 비율 m = 1.0·1.3 가정(v9 재현 경로).")
    else:
        say("- 9호선: 공식 혼잡도(열차 종류별, 링크 출발 시각의 30분 칸, 922명 = 100%; 조사일 행사 보정 NEXUS_LINE9_EVENT_CORR). m 가정 없음. "
            "견고성 셋째 차원은 공식 값 연도(main = 2023·2024 평균, 2025, 2026). 5호선: 서울교통공사 공식 혼잡도(NEXUS_LINE5_AGG).")
    say("\n## 5. 지시에 없어 정한 부분")
    say("- 대기열은 1분 단위 유체(사람 수 소수 허용)로 계산했다. 승객은 승강장에 그 분의 가운데에 도착한다고 봤다.")
    say("- 수요는 피크 1시간에 도착하는 S3 부하 증가만 넣었다(앞뒤 시간의 행사 인파는 넣지 않음). 평소 승객은 정원 한계 계산에서 출발 링크 평소 부하로 먼저 자리를 차지한다.")
    say("- 평소 부하가 없는 시간(19·24시 등)은 가장 가까운 시간(20·23시) 값을 썼다.")
    say("- '다음 완행/급행'은 그 선택 그룹의 같은 분 코호트가 가장 많이 탄 열차다. 코호트가 없으면 그 분 뒤 자리가 남은 첫 해당 열차. '30분 뒤'는 30분 늦게 도착한 코호트이고 피크 시간 밖으로 넘어가면 시간 창 끝 코호트 + 지연으로 근사했다.")
    say("- 둔촌오륜 승차: 도보 차이는 12번 근사, 열차의 둔촌오륜 도착은 기점 2분 전으로 근사. 상류에서 타므로 기점 대기열과 무관하다고 봤다.")
    say("- 등급은 그 경로에서 혼잡도를 아는 5·9호선 관심 구간 링크의 최댓값이고, 아는 구간이 차내 시간의 50% 미만이면 후보에서 뺀다(13번과 같음).")
    say("- 한성백제 등 다른 대체역은 기점 행사 인파를 이미 태운 열차를 받아 등급 개선이 없어(S4) 넣지 않았다. 몽촌토성은 8호선 혼잡 자료가 없어 등급을 낼 수 없다.")


def write_report():
    head = (f"# 15번 보고서 — 열차 단위 모의실험 ({'v8 C 재현 경로' if LEGACY else 'v10: 공식 혼잡도·922명·p 실측 추정·도착 모양 검증'})\n\n"
            f"- 실행: `python 정기세션/scripts/pipeline/15_train_level_sim.py` / 걸린 시간 {time.time() - T0:.0f}초\n"
            + ("- **도착 모양·급행 선택 p·정원 한계·평소 급행 비율은 가정이다.** 10분 단위 실측이 없다.\n" if LEGACY else
               f"- 평소 혼잡도는 공식 실측, p = {P_TXT}는 조사일 공식 혼잡도 추정(22번), 도착 모양 메인 {MAIN_SHAPE}는 STCIS 15분 OD 검증(20번). 정원 한계는 가정이다.\n"))
    with open(os.path.join(OUT, "15_report.md"), "w", encoding="utf-8") as f:
        f.write(head + "\n" + "\n".join(lines) + "\n")
    print(f"\n저장: {os.path.join(OUT, '15_report.md')} ({time.time() - T0:.0f}초)")


if __name__ == "__main__":
    main()
    write_report()
