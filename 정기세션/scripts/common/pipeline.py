# -*- coding: utf-8 -*-
"""
27번 끝단 간 예측 파이프라인: 행사 정보 → 관심 구간 링크별·시간대별 혼잡도 증가분 분포와 위험 등급.

흐름 (predict_event):
  1. 총량 분위수: 교체 가능한 총량 모델(TotalModel). 메인 = 10번 채택 모델(v7 S1 선택 원칙, 요일유형별 재보정 포함), 대안 = (a) 공연장 × 유형.
     분위수 0.5·0.8·0.9를 잇는 분위수 함수에서 몬테카를로로 뽑는다(아래 sample_totals).
  2. 시간 분포: 23b 지연 모델(10번 재적합)의 피크 시간 확률에서 피크 시간을 뽑고, 학습 기간 피크 기준 상대 위치 비율로 시간대에 나눈다.
  3. 노선 배분: 5+9 총량 × OD 기반 기점 노선 비율(31번 행사일 OD 초과 E_9 : E_5, 개찰구 호선 기준).
  4. 링크 부하: 노선 초과 × 링크 남은 비율 f(31번 역별 OD 배정, 기점 노선 초과 E 대비). 3·4는 같은 행사일 재추출로 함께 뽑는다.
  5. 9호선 급행/완행: 40번 방식(급행 정차역 하차 인원의 급행 선택 p, 요일유형별 NEXUS_P_EXPRESS: 기본 두 요일 모두 22번 P 채택값, 0.85 = v9 가정)의 링크별 급행 몫.
  5b. 시간대 분배 보정(11번 S3): 피복률 점검 규칙에 걸리면 시간대별 배수 c_h(교차 적합)를 시간 분포에 곱한다(27_hour_calibration.csv).
  6. 링크 용량: 링크별·시간대별 실제 통과 열차 수(2023-01-19판 시각표, 32번 train_counts와 같은 셈) × 1편성 정원(9호선 922 공식 정의 | 960 이전 가정 — NEXUS_LINE9_CAP, 5호선 1,280).
  7. 평상시 혼잡도: 9호선은 NEXUS_LINE9_SOURCE(official = 공식 혼잡도 열차 종류별·조사일 행사 보정 NEXUS_LINE9_EVENT_CORR, estimate32 = 32번 추정),
     5호선은 NEXUS_LINE5_SOURCE(official = 서울교통공사 공식 혼잡도, estimate32 = 32번 추정).
     24시에 그 링크를 지나는 열차가 없으면(기점 막차 23:50·23:57) 24시 몫을 23시 열차에 합친다(막차로 몰린다고 보는 보수적 처리).
  출력: 관심 구간 링크 × 시간(18~24시) × 열차 종류의 증가분(%p) 0.5·0.8·0.9 분위수, 위험 등급(0.8 분위수 기준).
관심 구간(38번, v5 0절): 9호선 올림픽공원→당산, 5호선 올림픽공원→청구, 5호선 마천 방면 올림픽공원→방이→오금.
측정오차 λ는 쓰지 않는다: 총량은 관측 초과(패널)를 직접 예측하고, f는 OD에서 바로 구한 비율이라 λ 보정 대상(패널 β 회귀)이 없다.
"""
import os
from collections import defaultdict

import numpy as np
import pandas as pd

from common import paths
from common.network import Network, load_timetable
from common.line9_official import OFFICIAL_CAP, cap9, official, source as line9_source
from common.line5_official import CAP5, official5, source as line5_source
from common.stage2 import EVENING, QS, hour_split, monotone

OUT = paths.OUT
TT23 = os.path.join(paths.DATA, "external", "timetable", "서울교통공사_서울 도시철도 열차운행시각표_20230119.csv")
CAP = {"9": cap9(), "5": 8 * 160}   # 9호선 정원은 스위치 NEXUS_LINE9_CAP(922 공식 정의 | 960 이전 가정), common/line9_official.py
DAYCODE = {"평일": "DAY", "주말": "SAT"}
CORRIDOR_ROUTES = {"9호선 강남 방면(→언주)": "9", "5호선 방화 방면 본선(→방화)": "5", "5호선 마천 방면(→마천)": "5"}


def _p_express():
    """9호선 급행 정차역 행선지의 급행 선택 비율 p, 요일유형별 {'평일': p, '주말': p} (v10-5 Q1).
    NEXUS_P_EXPRESS = survey(기본: 두 요일 모두 22번 P 채택값 p_main — 휴일 조사일 추정이라 평일은 외삽, 시나리오로 0.85를 함께 봄)
                    | 숫자(두 요일 같은 값, 예: 0.85 = v9 가정) | '평일=0.85,주말=0.60' 꼴."""
    v = os.environ.get("NEXUS_P_EXPRESS", "survey").strip()
    if v == "survey":
        jp = os.path.join(OUT, "22_p_result.json")
        if not os.path.exists(jp):
            return {"평일": float("nan"), "주말": float("nan")}   # 22번 전(21·22번이 Params를 만들 때). 급행 몫을 실제로 쓰면 Params.phi에서 오류.
        import json
        pm = float(json.load(open(jp, encoding="utf-8"))["p_main"])
        return {"평일": pm, "주말": pm}
    if "=" in v:
        d = dict(x.split("=") for x in v.split(","))
        return {"평일": float(d["평일"]), "주말": float(d["주말"])}
    return {"평일": float(v), "주말": float(v)}


P_EXPRESS = _p_express()          # {'평일': p, '주말': p}
RISK_BINS = (5.0, 15.0)     # 위험 등급: 0.8 분위수 증가분 < 5%p 낮음, 5~15%p 보통, ≥ 15%p 높음 (사전에 정함)
N_BOOT, SEED = 1000, 42


def wk(daytype):
    return "평일" if daytype == "평일" else "주말"


def risk(v):
    return "낮음" if v < RISK_BINS[0] else ("보통" if v < RISK_BINS[1] else "높음")


# =============================================================
# 총량 모델 (교체 가능)
# =============================================================
class TotalModel:
    """10번이 저장한 총량 모델. which = '메인'(10번 채택 모델, 요일유형별 재보정 이동 포함) 또는 '대안'((a) 공연장 × 유형).
    다른 모델을 쓰려면 quantiles(X) → {0.5, 0.8, 0.9: 배열}과 name, time을 가진 객체를 넘기면 된다."""

    def __init__(self, which="메인", path=None):
        import joblib
        d = joblib.load(path or os.path.join(OUT, "stage2_models.joblib"))
        self.name, self.m, self.shift = d[which]["이름"], d[which]["모델"], d[which]["이동"]
        self.time = d["시간분포"]

    def quantiles(self, X):
        """분위수 + 재보정 이동. 이동이 요일유형별 dict({'평일': {τ: 값}, '주말': ...})이면 행마다 그 요일유형 값을 쓴다."""
        Q = self.m.predict(X)
        if set(self.shift) <= {"평일", "주말"}:
            g = np.where(X["daytype"].to_numpy() == "평일", "평일", "주말")
            sh = {q: np.array([self.shift[k][q] for k in g]) for q in QS}
        else:
            sh = self.shift
        return monotone({q: np.asarray(Q[q], float) + sh[q] for q in QS})


def feature_row(info):
    """행사 정보(dict) → 10번 피처 한 행. 관객 수가 없으면 결측(처음 오는 아티스트)."""
    r = {"concurrent_count": 1, "holiday_eve": 0, "rain_evening": 0, "temp_evening": np.nan, "price_max": np.nan, "price_min": np.nan,
         "scale_day": np.nan, "scheduled_end": np.nan, **info}
    r["is_first_day"] = int(r["day_index"] == 1)
    r["is_last_day"] = int(r["day_index"] == r["n_days"])
    r["is_weekend"] = int(r["daytype"] != "평일")
    r["price_missing"] = int(pd.isna(r["price_max"]))
    r["scale_missing"] = int(pd.isna(r["scale_day"]))
    r["sched_end_missing"] = int(pd.isna(r["scheduled_end"]))
    m = r["month"]
    r["season"] = "겨울" if m in (12, 1, 2) else "봄" if m in (3, 4, 5) else "여름" if m in (6, 7, 8) else "가을"
    return pd.DataFrame([r])


def sample_totals(Q, u):
    """분위수 함수 근사: 0.5~0.9는 세 분위수를 선형으로 잇고, 0.9 위는 0.8→0.9 기울기로 연장(τ ≤ 0.99에서 자름),
    0.5 아래는 0.5→0.8 기울기를 대칭으로 써서 연장하고 0에서 자른다(가정). Q: {τ: (n,)}, u: (n, D) 균등난수 → (n, D)."""
    q5, q8, q9 = (np.asarray(Q[q], float)[:, None] for q in QS)
    u = np.minimum(u, 0.99)
    mid = np.where(u <= 0.8, q5 + (q8 - q5) * (u - 0.5) / 0.3, q8 + (q9 - q8) * (u - 0.8) / 0.1)
    hi = q9 + (q9 - q8) * (u - 0.9) / 0.1
    lo = np.maximum(q5 - (q8 - q5) * (0.5 - u) / 0.3, 0.0)
    return np.where(u < 0.5, lo, np.where(u > 0.9, hi, mid))


def delay_X(x):
    return np.column_stack([x["scheduled_end"], x["weekend"].astype(int), x["is_kspo"]])


def peak_probs(info, time):
    """피크 시간 확률 {시간: p}와 출처. time = {'지연모델', '상대위치비율', '피크경험분포'}."""
    _, src, peak = hour_split(info.get("scheduled_end", np.nan), info["daytype"] != "평일", int(info["venue"] == "KSPO DOME"),
                              info["venue"], info["daytype"], time["지연모델"], delay_X, time["상대위치비율"], time["피크경험분포"])
    return peak, src


def share_matrix(prof):
    """피크 시간 h(행) → 시간대별 비율(열, EVENING). 18~24시 밖 몫은 버리고 다시 1로 맞춘다."""
    S = np.zeros((len(EVENING), len(EVENING)))
    for i, h in enumerate(EVENING):
        for j, hh in enumerate(EVENING):
            S[i, j] = prof.get(hh - h, 0.0)
        S[i] /= S[i].sum()
    return S


# =============================================================
# 망 매개변수 (31·38·40·32번 산출과 시각표)
# =============================================================
def link_train_counts(tt, net, daycode, lines=("5", "9")):
    """32번 train_counts와 같은 셈에 열차 종류(급행여부)를 더했다. 반환: {(호선, 출발역, 도착역, 시간, '1'|'0'): 열차 수}."""
    x = tt[(tt["주중주말"] == daycode) & tt["호선"].isin(lines) & tt["t"].notna()].sort_values(["호선", "열차코드", "방향", "t"])
    cnt = defaultdict(int)
    for (line, code, d), g in x.groupby(["호선", "열차코드", "방향"], sort=False):
        st, t_, ex = g["역명"].to_numpy(), g["t"].to_numpy(), g["급행여부"].to_numpy()
        for i in range(len(st) - 1):
            if st[i] == st[i + 1] or not (0 < t_[i + 1] - t_[i] <= 1200):
                continue
            h = int(t_[i] // 3600)
            h = 24 if h == 0 else h
            for e in net.expand((line, st[i]), (line, st[i + 1])):
                cnt[(line, e[0][1], e[1][1], h, ex[i])] += 1
    return cnt


class Params:
    """관심 구간 링크, 행사일 재추출(노선 비율·링크 f·역 개찰구 하차 비율), 열차 수, 급행 몫, 평상시 혼잡도."""

    def __init__(self, n_boot=N_BOOT, seed=SEED):
        cor = pd.read_csv(os.path.join(OUT, "38_study_corridor.csv"))
        cor = cor[cor["관심구간_포함"] & cor["경로"].isin(CORRIDOR_ROUTES)]
        self.links = (cor.drop_duplicates(["경로", "순서"]).sort_values(["경로", "순서"])
                      [["경로", "순서", "링크", "출발역", "도착역"]].assign(호선=lambda d: d["경로"].map(CORRIDOR_ROUTES)).reset_index(drop=True))
        self.f38 = cor.set_index(["경로", "요일유형", "순서"])["남은비율_f"]
        fl = pd.read_csv(os.path.join(OUT, "31_station_flows_by_day.csv"), parse_dates=["date"])
        fl = fl[fl["용도"] == "구조"]
        exd = pd.read_csv(os.path.join(OUT, "31_event_day_od_excess.csv"), parse_dates=["date"])
        exd = exd[exd["용도"] == "구조"].pivot_table(index=["요일유형", "date"], columns="기점노선", values="OD_초과_E")
        rng = np.random.default_rng(seed)
        self.boot, self.point, self.days = {}, {}, {}
        for g in ["평일", "주말"]:
            days = sorted(fl.loc[fl["요일유형"] == g, "date"].unique())
            self.days[g] = days
            idx = rng.integers(0, len(days), (n_boot, len(days)))
            E = exd.loc[g].reindex(days)
            e9, e5 = E["9호선"].to_numpy(), E["5호선"].to_numpy()
            out = {"share9": e9[idx].sum(1) / (e9 + e5)[idx].sum(1)}
            pt = {"share9": e9.sum() / (e9 + e5).sum()}
            for (r, k, st), x in fl[(fl["요일유형"] == g) & fl["경로"].isin(CORRIDOR_ROUTES)].groupby(["경로", "순서", "역"]):
                x = x.set_index("date").reindex(days)
                inflow, gate, Ed = (x[c].to_numpy(float) for c in ["유입", "개찰구_하차", "기점노선_초과E"])
                out[("f", r, k)] = inflow[idx].sum(1) / Ed[idx].sum(1)
                out[("gate", r, st)] = gate[idx].sum(1) / Ed[idx].sum(1)
                pt[("f", r, k)] = inflow.sum() / Ed.sum()
                pt[("gate", r, st)] = gate.sum() / Ed.sum()
            self.boot[g], self.point[g] = out, pt
        # 열차 수
        tt = load_timetable(TT23)
        self.trains = {}
        for g in ["평일", "주말"]:
            net = Network(tt, DAYCODE[g])
            c = link_train_counts(tt, net, DAYCODE[g])
            for (line, a, b, h, e), v in c.items():
                self.trains[(g, line, a, b, h, "급행" if e == "1" else "완행")] = v
                self.trains[(g, line, a, b, h, "전체")] = self.trains.get((g, line, a, b, h, "전체"), 0) + v
        # 급행 몫 (40번 방식): 급행 몫 = p × ρ, ρ = 남은 인원 중 급행 정차역 행선지 몫(40번 p = 0.85 행에서 역산). p = 0.85면 이전과 같은 값.
        ex = pd.read_csv(os.path.join(OUT, "40_express_local.csv"))
        ex = ex[np.isclose(ex["p"], 0.85)]
        self.p_express = P_EXPRESS
        self._phi = {(r["요일유형"], r["링크"]): P_EXPRESS[r["요일유형"]] * (r["급행_비율"] / 0.85) / r["남은비율_전체"] for _, r in ex.iterrows()}
        # 평상시 혼잡도 (32번, 20~23시)
        nl = pd.read_csv(os.path.join(OUT, "32_normal_link_load.csv"))
        self.normal = {(r["요일유형"], str(r["호선"]), r["출발역"], r["도착역"], int(r["시간"])): r["평상시_혼잡도(%)"] for _, r in nl.iterrows()}
        self.normal_rows = {(r["요일유형"], str(r["호선"]), r["출발역"], r["도착역"], int(r["시간"])): (r["평상시_혼잡도(%)"], r["시간_부하(명)"], r["통과열차"])
                            for _, r in nl.iterrows()}
        self.nl = nl
        # 9호선 평소 혼잡도 출처(v10 A5): official = 9호선 공식 혼잡도(열차 종류별), estimate32 = 32번 간접 추정(이전과 같음)
        self.src9 = line9_source()
        self.off9 = official() if self.src9 == "official" else None
        # 5호선 평소 혼잡도 출처(v10-2 A7): official = 서울교통공사 공식 혼잡도(2023-12~2024 분기 평균), estimate32 = 32번 추정
        self.src5 = line5_source()
        self.off5 = official5() if self.src5 == "official" else None
        self.dir_of = {(str(r["호선"]), r["출발역"], r["도착역"]): ("상선" if r["방향"] == "UP" else "하선") for _, r in nl.drop_duplicates(["호선", "출발역", "도착역"]).iterrows()}
        # 시간대 분배 보정 배수(11번 S3, 피복률 점검 규칙에 걸릴 때만). 총량 모델 이름별, 없으면 보정 없음.
        self.hour_cal = {}
        hc = os.path.join(OUT, "27_hour_calibration.csv")
        if os.path.exists(hc):
            h_ = pd.read_csv(hc)
            self.hour_cal = {m: g.set_index("시간")["배수"].reindex(EVENING).fillna(1.0).to_numpy() for m, g in h_.groupby("총량모델이름")}

    @property
    def phi(self):
        if any(np.isnan(v) for v in self.p_express.values()):
            raise FileNotFoundError("급행 선택 p가 없다: 22번(22_p_from_survey.py)을 먼저 실행하거나 NEXUS_P_EXPRESS=0.85")
        return self._phi

    def n_trains(self, g, line, a, b, h, kind="전체"):
        return self.trains.get((g, line, a, b, h, kind), 0)

    def normal_tuple(self, g, line, a, b, h, kind="전체"):
        """평소 (혼잡도 %(현재 정원 기준), 시간 부하 명/시(모든 열차), 통과 열차 수) 또는 None(자료 없음).
        estimate32이거나 5호선이면 32번 값 그대로(열차 종류 무관). official이면 9호선은 공식 값: 급행·완행은 각자 값, 전체는 열차 수 가중 평균."""
        if line == "5" and self.off5 is not None:
            updn = self.dir_of.get(("5", a, b))
            if updn is None:
                return None
            pct = self.off5.hour_pct(g, a, b, h, updn)
            n_all = self.n_trains(g, line, a, b, h, "전체")
            if np.isnan(pct) or n_all == 0:
                return None
            return (pct * CAP5 / CAP["5"], pct * CAP5 / 100.0 * n_all, n_all)
        if line != "9" or self.off9 is None:
            r = self.normal_rows.get((g, line, a, b, h))
            if r is not None and line == "9" and CAP["9"] != 960:    # 32번 혼잡도는 960명 기준 → 현재 정원 기준으로
                r = (r[0] * 960 / CAP["9"], r[1], r[2])
            return r
        n_all = self.n_trains(g, line, a, b, h, "전체")
        parts = {k: (self.off9.hour_pct(g, a, b, h, k), self.n_trains(g, line, a, b, h, k)) for k in ("급행", "완행")}
        ok = {k: v for k, v in parts.items() if v[1] > 0 and not np.isnan(v[0])}
        if not ok:
            return None
        if kind in ("급행", "완행"):
            if kind not in ok:
                return None
            pct = ok[kind][0]
        else:
            pct = sum(c * n for c, n in ok.values()) / sum(n for _, n in ok.values())
        load_h = sum(c * OFFICIAL_CAP / 100.0 * n for c, n in ok.values())
        return (pct * OFFICIAL_CAP / CAP["9"], load_h, n_all)

    def normal_pct(self, g, line, a, b, h, kind="전체"):
        r = self.normal_tuple(g, line, a, b, h, kind)
        return np.nan if r is None else r[0]


# =============================================================
# 시뮬레이션
# =============================================================
def simulate(Q, peaks, groups, prof, params, n_draws=N_BOOT, seed=SEED, hour_cal=None):
    """행사 n건을 한꺼번에 뽑는다. Q: {τ: (n,)}, peaks: [{시간: p}] (n), groups: ['평일'|'주말'] (n).
    hour_cal: 시간대별 배수(EVENING 순서, 11번 S3 보정). None이면 보정 없음.
    반환: tot (n, D), hour_share (n, D, 7), b (n, D) 재추출 번호."""
    rng = np.random.default_rng(seed)
    n = len(groups)
    tot = sample_totals(Q, rng.random((n, n_draws)))
    S = share_matrix(prof)
    hs = np.zeros((n, n_draws, len(EVENING)))
    for i, pk in enumerate(peaks):
        hrs = sorted(pk)
        p = np.array([pk[h] for h in hrs], float)
        pick = rng.choice([EVENING.index(h) for h in hrs], size=n_draws, p=p / p.sum())
        hs[i] = S[pick]
    if hour_cal is not None:
        hs = hs * np.asarray(hour_cal, float)[None, None, :]   # 시간대 분배 보정(총량 보존 안 함)
    b = rng.integers(0, N_BOOT, (n, n_draws))
    return tot, hs, b


def line_hour_excess(tot, hs, b, groups, params, line):
    """기점 노선별 시간대 초과 승차 뽑기 (n, D, 7)."""
    sh = np.stack([params.boot[g]["share9"][b[i]] for i, g in enumerate(groups)])
    sh = sh if line == "9" else 1 - sh
    return tot[:, :, None] * hs * sh[:, :, None]


def predict_event(info, n_draws=N_BOOT, model=None, params=None, seed=SEED, draws=False):
    """행사 정보 dict(venue, event_type, daytype, month, n_days, day_index, scheduled_end, price_max, price_min,
    concurrent_count, holiday_eve, rain_evening, temp_evening, scale_day 선택) → 링크 × 시간 × 열차 종류 표.
    draws=True면 out.attrs['draws'][(링크, 시간, 열차종류)] = {'증가': 증가분(%p) 추출값, '부하': 부하 증가(명/시) 추출값}(S5 견고성 평가용)."""
    model = model or TotalModel("메인")
    params = params or Params()
    g = wk(info["daytype"])
    Q = model.quantiles(feature_row(info))
    peak, src = peak_probs(info, model.time)
    tot, hs, b = simulate(Q, [peak], [g], model.time["상대위치비율"], params, n_draws, seed, params.hour_cal.get(model.name))
    rows, dd = [], {}
    for line in ["9", "5"]:
        lh = line_hour_excess(tot, hs, b, [g], params, line)[0]          # (D, 7)
        for _, lk in params.links[params.links["호선"] == line].iterrows():
            f = params.boot[g][("f", lk["경로"], lk["순서"])][b[0]]
            load = lh * f[:, None]                                         # (D, 7) 명/시
            kinds = [("전체", 1.0)] + ([("급행", params.phi.get((g, lk["링크"]), np.nan)), ("완행", None)] if line == "9" else [])
            for kind, phi in kinds:
                share = 1 - params.phi.get((g, lk["링크"]), np.nan) if kind == "완행" else phi
                n_by_h = {h: params.n_trains(g, line, lk["출발역"], lk["도착역"], h, kind) for h in EVENING}
                ld = {h: load[:, j] * share for j, h in enumerate(EVENING)}
                merged = n_by_h[24] == 0       # 막차 이후(24시 열차 없음): 24시 몫은 23시 열차(막차 포함)에 합친다
                if merged:
                    ld[23] = ld[23] + ld[24]
                for h in EVENING:
                    n_tr = n_by_h[h]
                    if n_tr == 0:
                        continue
                    dl = ld[h]
                    dc = dl / (n_tr * CAP[line]) * 100
                    if draws:
                        dd[(lk["링크"], h, kind)] = {"증가": dc, "부하": dl}
                    q = np.quantile(dc, QS)
                    c0 = params.normal_pct(g, line, lk["출발역"], lk["도착역"], h, kind)
                    rows.append({"경로": lk["경로"], "순서": lk["순서"], "링크": lk["링크"], "시간": h, "열차종류": kind, "열차수": n_tr,
                                 "부하증가_0.5(명/시)": np.quantile(dl, 0.5), "부하증가_0.8(명/시)": np.quantile(dl, 0.8),
                                 "증가_0.5(%p)": q[0], "증가_0.8(%p)": q[1], "증가_0.9(%p)": q[2], "위험등급": risk(q[1]),
                                 "평상시_혼잡도(%)": c0, "행사일_혼잡도_0.8(%)": c0 + q[1] if pd.notna(c0) else np.nan,
                                 "24시몫_23시합산": bool(merged and h == 23)})
    out = pd.DataFrame(rows)
    out.attrs.update(총량=Q, 시간분포_출처=src, 모델=model.name, 요일유형=g)
    if draws:
        out.attrs["draws"] = dd
    return out
