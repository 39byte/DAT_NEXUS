# -*- coding: utf-8 -*-
"""
2단계 총량 예측 공통 코드 (10_stage2_prediction.py에서 옮김, 계산은 그대로).

- 목표값: olympic_panel, k_excess(통일 기준선 × 대조군 k, mode·widen 인자), window_sum
- 행사일 피처: parse_price, fill_run_days, weather, day_features, event_groups, parse_actor
- 총량 모델: CellModel((a) 공연장 × 유형), GLMModel((b) 포아송), LGBModel((c) LightGBM 분위수). 모두 fit(df) → predict(df) = {분위수: 배열}
- 분할·평가: splits_group, splits_time, run_cv, metric_row, segments, pinball, monotone
- 시간 분포: delay_lr(23b 지연 모델 재적합), hour_profile, hour_split
10번이 학습한 모델은 outputs/stage2_models.joblib로 저장되고, 27번 파이프라인(common/pipeline.py)이 불러 쓴다.
"""
import os
import re

import numpy as np
import pandas as pd

from common import paths
from common.baselines import METHOD_CONTROL, METHOD_NONE, holiday_eves, unified_baseline  # noqa: F401
from common.propagation import DELAY_CLASSES, delay_class, primary_schedule  # noqa: F401

OUT, PROC, EXT = paths.OUT, paths.PROC, os.path.join(paths.DATA, "external")

STATION = "올림픽공원(5+9)"
HOURS = list(range(17, 25))
EVENING = [18, 19, 20, 21, 22, 23, 24]
QS = [0.5, 0.8, 0.9]
SEED = 42
DEV_YEARS = (2023, 2024)
TEST_YEAR = 2025
PSY = pd.to_datetime(["2023-12-22", "2023-12-23", "2023-12-24"])   # 심야 공연: 퇴장이 관측 범위 밖(25b와 같은 처리)
LOCK = os.environ.get("NEXUS_STAGE2_LOCK") == "1"
IMPROVE_RULE = 0.05            # (c)가 (a)보다 0.8 분위수 손실을 5% 이상 줄여야 (c) 채택
COVER_OK = (0.70, 0.90)        # 0.8 분위수 피복률 허용 범위
TYPE_MAP = {"콘서트": "콘서트", "페스티벌": "페스티벌", "팬미팅": "팬미팅·팬콘서트·쇼케이스", "팬콘서트": "팬미팅·팬콘서트·쇼케이스",
            "쇼케이스": "팬미팅·팬콘서트·쇼케이스", "스포츠": "스포츠·e스포츠", "e스포츠": "스포츠·e스포츠"}   # 나머지는 기타
CONCERT_TYPES = {"콘서트", "페스티벌", "팬콘서트", "팬미팅", "오페라", "쇼케이스"}   # 22번(13번) 그대로
OUTDOOR_VENUES = {"88잔디마당", "평화의광장", "올림픽공원 일대"}                  # 22번(13번) 그대로
LGB_BASE = dict(n_estimators=300, learning_rate=0.03, num_leaves=7, min_child_samples=10, subsample=0.8, subsample_freq=1,
                colsample_bytree=0.8, reg_lambda=1.0, random_state=SEED, verbose=-1, n_jobs=1)   # 사전에 정한 값 (튜닝 전). 작은 표본이라 단일 스레드가 빠름
GLM_ALPHA = 0.1                # 사전에 정한 값 (튜닝 전)
LGB_GRID = [dict(num_leaves=nl, min_child_samples=mc, n_estimators=ne) for nl in (4, 7, 15) for mc in (5, 10, 20) for ne in (150, 300, 600)]
GLM_GRID = [0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0]

# =============================================================
# 1. 목표값
# =============================================================
def olympic_panel():
    """panel_all_v2에서 올림픽공원 5+9 합산. 9호선 00~04시 버킷은 같은 날짜 24시로(23b·25b와 같은 정의)."""
    p = pd.read_parquet(os.path.join(PROC, "panel_all_v2.parquet"))
    o5 = p[p["station"] == "올림픽공원(5)"].copy()
    o9 = p[p["station"] == "올림픽공원(9)"].copy()
    o9.loc[o9["hour"].between(0, 4), "hour"] = 24
    o = pd.concat([o5, o9]).groupby(["date", "kind", "hour"], as_index=False)["n"].sum()
    o["date"] = pd.to_datetime(o["date"])
    o["station"] = STATION
    return o[o["hour"].isin(HOURS)]


def k_excess(panel, cal, base_events, ctrl, mode, widen, station=STATION, kind="승차"):
    """통일 기준선 × 대조군 k (common.propagation.unified_k_excess와 같은 식, mode·widen만 인자로). 반환: (초과, 기준선, 방식)."""
    u = unified_baseline(panel, cal, base_events, station, kind, mode=mode, control=ctrl, widen_groups=widen)
    base = u.pivot_table(index="date", columns="hour", values="baseline_n", aggfunc="first")
    act = u.pivot_table(index="date", columns="hour", values="actual_n", aggfunc="first")
    method = u.drop_duplicates("date").set_index("date")["baseline_method"]
    cl = ctrl.stack().reset_index()
    cl.columns = ["date", "hour", "n"]
    cb = unified_baseline(cl.assign(station="대조군", kind="하차"), cal, base_events, "대조군", "하차", mode=mode, control=ctrl,
                          widen_groups=widen)
    k = ctrl / cb.pivot_table(index="date", columns="hour", values="baseline_n", aggfunc="first").reindex(index=ctrl.index, columns=ctrl.columns)
    k.loc[(method.reindex(k.index) == METHOD_CONTROL).to_numpy()] = 1.0
    bk = base * k.reindex(index=base.index, columns=base.columns)
    return act - bk, base, method


def window_sum(ex, d, lo, hi):
    if d not in ex.index:
        return np.nan
    v = ex.loc[d, list(range(int(lo), int(hi) + 1))].to_numpy(float)
    return np.nan if np.isnan(v).any() else v.sum()


# =============================================================
# 2. 피처
# =============================================================
def parse_price(s):
    nums = [int(x.replace(",", "")) for x in re.findall(r"(\d[\d,]*)\s*원", str(s or ""))]
    nums = [n for n in nums if n > 0]
    if nums:
        return max(nums), min(nums)
    if "무료" in str(s or ""):
        return 0, 0
    return np.nan, np.nan


def parse_actor(name):  # 22번(13번) parse_actor_13 그대로 — 아티스트 그룹 민감도 분할에만 쓴다
    n = str(name).strip()
    m = re.match(r"^([A-Za-z0-9가-힣\s&]+?)(?:\s+(?:콘서트|투어|팬미팅|FANMEETING|LIVE|TOUR|월드투어|앙코르|FESTA|페스티벌)|$)", n)
    return m.group(1).strip() if m else n[:10]


def fill_run_days(ev):
    """보정 추가(ADD) 행은 n_days·day_index가 없다 → 같은 행사명·공연장의 연속 날짜로 다시 센다(출처 표시)."""
    ev = ev.copy()
    ev["n_days_source"] = np.where(ev["n_days"].isna(), "연속 날짜로 계산(보정 추가 행)", "행사 DB")
    miss = ev["n_days"].isna()
    for (nm, vn), g in ev[miss].groupby(["event_name", "venue"]):
        same = ev[(ev["event_name"] == nm) & (ev["venue"] == vn)].sort_values("date")
        run = (same["date"].diff().dt.days != 1).cumsum()
        for _, gg in same.groupby(run):
            ev.loc[gg.index, "n_days"] = len(gg)
            ev.loc[gg.index, "day_index"] = np.arange(1, len(gg) + 1)
    return ev


def weather():
    rows = []
    for y in (2023, 2024, 2025):
        f = os.path.join(EXT, f"SURFACE_ASOS_108_HR_{y}_{y}_{y + 1}.csv")
        try:
            d = pd.read_csv(f, encoding="utf-8")
        except UnicodeDecodeError:
            d = pd.read_csv(f, encoding="cp949")
        rows.append(d[["일시", "기온(°C)", "강수량(mm)"]])
    w = pd.concat(rows)
    w["t"] = pd.to_datetime(w["일시"])
    w["date"], w["h"] = w["t"].dt.normalize(), w["t"].dt.hour
    ev = w[w["h"].between(17, 23)]
    rain = ev.groupby("date")["강수량(mm)"].apply(lambda s: float(s.fillna(0).sum()))   # ASOS: 빈칸 = 강수 없음(자료 규약)
    temp = w[w["h"].between(18, 22)].groupby("date")["기온(°C)"].mean()
    return pd.DataFrame({"rain_evening": (rain > 0).astype(int), "temp_evening": temp})


def day_features(ev, timing, cal, kcache):
    t = timing.copy()
    t["date"] = pd.to_datetime(t["date"])
    ev = ev.merge(t[["event_id", "date", "kopis_id"]], on=["event_id", "date"], how="left")
    sched = primary_schedule(ev.drop(columns=["kopis_id"]), timing.assign(date=pd.to_datetime(timing["date"])))
    sched["date"] = pd.to_datetime(sched["date"])
    c = cal.set_index("date")
    heve = holiday_eves(cal)
    rows = []
    for d, g in ev.groupby("date"):
        g = g.sort_values("capacity", ascending=False)
        p = g.iloc[0]
        kid = p["kopis_id"] if pd.notna(p["kopis_id"]) else next((x for x in g["kopis_id"] if pd.notna(x)), np.nan)
        pmax, pmin = parse_price(kcache.get(kid, {}).get("pcseguidance")) if pd.notna(kid) else (np.nan, np.nan)
        sc = g["scale"].sum(min_count=1)
        # v8 A: 공원 시설 행(PAR)의 scale은 전 회차 합계가 날짜마다 들어 있어 회차 수로 나눈다(A0는 현행 그대로 scale_day 사용)
        per_day = np.where(g["event_id"].astype(str).str.startswith("PAR") & g["n_days"].notna(), g["scale"] / g["n_days"], g["scale"])
        known = ~np.isnan(per_day)
        rows.append({
            "date": d, "event_id": p["event_id"], "event_name": p["event_name"], "venue": p["venue"],
            "event_type_raw": p["event_type"], "event_type": TYPE_MAP.get(p["event_type"], "기타"),
            "all_event_ids": "|".join(g["event_id"]), "all_names": "|".join(g["event_name"] + "@" + g["venue"]),
            "n_days": p["n_days"], "day_index": p["day_index"], "n_days_source": p["n_days_source"],
            "is_first_day": int(p["day_index"] == 1), "is_last_day": int(p["day_index"] == p["n_days"]),
            "concurrent_count": len(g), "daytype": c.loc[d, "daytype"], "dow": int(c.loc[d, "dow"]),
            "is_weekend": int(c.loc[d, "daytype"] != "평일"), "holiday_eve": int(bool(heve.get(d, False))), "month": d.month,
            "price_max": pmax, "price_min": pmin, "price_missing": int(np.isnan(pmax)), "kopis_id": kid,
            "scale_day": sc, "scale_missing": int(pd.isna(sc)), "capacity_sum": g["capacity"].sum(min_count=1),
            "scale_known": float(np.nansum(per_day)), "cap_unknown": float(g["capacity"].to_numpy()[~known].sum()),
            "is_concert_like": int(any(x in CONCERT_TYPES for x in g["event_type"].dropna())),
            "has_outdoor_event": int(any(v in OUTDOOR_VENUES for v in g["venue"].fillna(""))),
            "actor": parse_actor(p["event_name"])})
    de = pd.DataFrame(rows).merge(sched[["date", "scheduled_end"]], on="date", how="left")
    de["sched_end_missing"] = de["scheduled_end"].isna().astype(int)
    de["season"] = de["month"].map(lambda m: "겨울" if m in (12, 1, 2) else "봄" if m in (3, 4, 5) else "여름" if m in (6, 7, 8) else "가을")
    return de


def event_groups(de):
    """같은 event_id 또는 같은 (행사명, 공연장)을 공유하는 날을 한 그룹으로 (union-find)."""
    par = list(range(len(de)))

    def f(i):
        while par[i] != i:
            par[i] = par[par[i]]
            i = par[i]
        return i
    seen = {}
    for i, r in enumerate(de.itertuples()):
        for key in r.all_event_ids.split("|") + r.all_names.split("|"):
            if key in seen:
                par[f(i)] = f(seen[key])
            else:
                seen[key] = i
    return np.array([f(i) for i in range(len(de))])


# =============================================================
# 3. 모델
# =============================================================
CAT = ["venue", "event_type", "daytype", "season"]
NUM = ["n_days", "day_index", "is_first_day", "is_last_day", "concurrent_count", "holiday_eve", "month", "rain_evening",
       "temp_evening", "price_max", "price_min", "price_missing", "scale_day", "scale_missing", "scheduled_end", "sched_end_missing"]
NUM_NOSCALE = [c for c in NUM if c not in ("scale_day", "scale_missing")]


def pinball(y, q, tau):
    e = np.asarray(y, float) - np.asarray(q, float)
    return np.mean(np.maximum(tau * e, (tau - 1) * e))


def monotone(Q):
    arr = np.sort(np.column_stack([Q[q] for q in QS]), axis=1)
    return {q: arr[:, i] for i, q in enumerate(QS)}


class CellModel:
    """(a) 공연장 × 유형 셀의 학습 행사일 경험 분위수. 셀 5일 미만 → 공연장 → 전체 순으로 대체."""
    name = "(a) 공연장 × 유형 기준"

    def fit(self, tr):
        self.tabs = [(["venue", "event_type"], tr.groupby(["venue", "event_type"])["y"]), (["venue"], tr.groupby("venue")["y"])]
        self.all = tr["y"]
        return self

    def predict(self, te):
        out = {q: np.full(len(te), np.nan) for q in QS}
        self.level = np.array(["전체"] * len(te), dtype=object)
        for i, r in enumerate(te.itertuples()):
            vals = None
            for keys, grp in self.tabs:
                k = tuple(getattr(r, c) for c in keys)
                k = k if len(k) > 1 else k[0]
                if k in grp.groups and len(grp.get_group(k)) >= 5:
                    vals, self.level[i] = grp.get_group(k), "×".join(keys)
                    break
            vals = self.all if vals is None else vals
            for q in QS:
                out[q][i] = vals.quantile(q)
        return out


def design(df, cats, num_cols, stats=None):
    X = df[num_cols].astype(float).copy()
    if stats is None:
        stats = {"med": X.median(), "mu": None, "sd": None, "cats": cats}
    X = X.fillna(stats["med"])            # 결측은 학습 중앙값 + 결측 플래그(price_missing·scale_missing·sched_end_missing)
    for c in ("price_max", "price_min", "scale_day"):
        if c in X:
            X[c] = np.log1p(X[c].clip(lower=0))
    if stats["mu"] is None:
        stats["mu"], stats["sd"] = X.mean(), X.std().replace(0, 1)
    X = (X - stats["mu"]) / stats["sd"]
    for c, levels in stats["cats"].items():
        for lv in levels[1:]:   # 첫 수준이 기준
            X[f"{c}={lv}"] = (df[c] == lv).astype(float).to_numpy()
    return X, stats


class GLMModel:
    """(b) 포아송 회귀(로그 링크, y<0은 0으로 잘라 학습) + 분위수 = μ × (학습 표본 y/μ 비율의 경험 분위수)."""
    name = "(b) 포아송 회귀"

    def __init__(self, alpha=GLM_ALPHA, num_cols=None):
        self.alpha, self.num_cols = alpha, num_cols or NUM

    def fit(self, tr):
        from sklearn.linear_model import PoissonRegressor
        cats = {c: sorted(tr[c].unique()) for c in CAT}
        X, self.stats = design(tr, cats, self.num_cols)
        self.cols = X.columns
        self.m = PoissonRegressor(alpha=self.alpha, max_iter=3000).fit(X, tr["y"].clip(lower=0))
        mu = self.m.predict(X)
        r = tr["y"].to_numpy() / np.maximum(mu, 1.0)
        self.rq = {q: np.quantile(r, q) for q in QS}
        return self

    def predict(self, te):
        X, _ = design(te, self.stats["cats"], self.num_cols, self.stats)
        mu = self.m.predict(X[self.cols])
        self.mu = mu
        return monotone({q: mu * self.rq[q] for q in QS})


class LGBModel:
    """(c) LightGBM 분위수 회귀 0.5·0.8·0.9 (분위수 교차는 정렬로 막음)."""
    name = "(c) LightGBM 분위수"

    def __init__(self, params=None, num_cols=None, cat_cols=None):
        self.params, self.num_cols, self.cat_cols = {**LGB_BASE, **(params or {})}, num_cols or NUM, cat_cols or CAT

    def X(self, df):
        X = df[self.num_cols].astype(float).copy()
        for c in self.cat_cols:
            X[c] = pd.Categorical(df[c].astype(object), categories=self.cats[c])
        return X

    def fit(self, tr):
        import lightgbm as lgb
        self.cats = {c: sorted(tr[c].unique()) for c in self.cat_cols}
        X = self.X(tr)
        self.m = {q: lgb.LGBMRegressor(objective="quantile", alpha=q, **self.params).fit(X, tr["y"]) for q in QS}
        return self

    def predict(self, te):
        X = self.X(te)
        return monotone({q: self.m[q].predict(X) for q in QS})


Y_FLOOR = 50.0                 # 로그·감마 모형의 목표값 하한(명). 2023~2024 목표값 최솟값(84명)보다 작다(음수·0 방지용)


class GammaModel:
    """(b) 감마 GLM(로그 링크). 분위수는 감마 분포 가정: 형상 = 1/φ, 척도 = μφ, φ = 학습 표본 피어슨 분산계수."""
    name = "(b) 감마 GLM"

    def __init__(self, alpha=GLM_ALPHA, num_cols=None):
        self.alpha, self.num_cols = alpha, num_cols or NUM

    def fit(self, tr):
        from sklearn.linear_model import GammaRegressor
        cats = {c: sorted(tr[c].unique()) for c in CAT}
        X, self.stats = design(tr, cats, self.num_cols)
        self.cols = X.columns
        y = tr["y"].clip(lower=Y_FLOOR).to_numpy()
        self.m = GammaRegressor(alpha=self.alpha, max_iter=3000).fit(X, y)
        mu = self.m.predict(X)
        self.phi = float(np.sum(((y - mu) / mu) ** 2) / max(len(y) - X.shape[1] - 1, 1))
        return self

    def predict(self, te):
        from scipy.stats import gamma
        X, _ = design(te, self.stats["cats"], self.num_cols, self.stats)
        mu = self.m.predict(X[self.cols])
        a = 1.0 / self.phi
        return monotone({q: gamma.ppf(q, a, scale=mu / a) for q in QS})

    def effects(self):
        return pd.DataFrame({"피처": self.cols, "값": self.m.coef_, "배수": np.exp(self.m.coef_),
                             "설명": "표준화 계수(로그 링크). 배수 = 1 표준편차(범주는 기준 수준 대비) 증가 시 평균 배수"})


class QuantLinModel:
    """(d) 선형 분위수 회귀(분위수마다 따로, L1 벌점 alpha). 설계 행렬은 (b)와 같다."""
    name = "(d) 선형 분위수 회귀"

    def __init__(self, alpha=1e-3, num_cols=None):
        self.alpha, self.num_cols = alpha, num_cols or NUM

    def fit(self, tr):
        from sklearn.linear_model import QuantileRegressor
        cats = {c: sorted(tr[c].unique()) for c in CAT}
        X, self.stats = design(tr, cats, self.num_cols)
        self.cols = X.columns
        self.m = {q: QuantileRegressor(quantile=q, alpha=self.alpha, solver="highs").fit(X, tr["y"]) for q in QS}
        return self

    def predict(self, te):
        X, _ = design(te, self.stats["cats"], self.num_cols, self.stats)
        return monotone({q: self.m[q].predict(X[self.cols]) for q in QS})

    def effects(self):
        return pd.DataFrame({"피처": self.cols, "값": self.m[0.8].coef_, "배수": np.nan,
                             "설명": "0.8 분위수 계수(명, 1 표준편차 또는 기준 수준 대비)"})


class HierModel:
    """(e) 공연장 부분 공유 모형: log(y) = Xβ + b_공연장 + ε, b ~ N(0, τ²) (경험적 베이즈 랜덤 절편).
    β는 능형 회귀(alpha), b는 공연장별 잔차 평균을 n/(n + σ²/τ²)로 줄인 값, τ²는 적률법. 둘을 번갈아 20회 맞춘다.
    분위수 = exp(Xβ + b + 학습 잔차의 경험 분위수). 학습에 없던 공연장은 b = 0(전체 평균)."""
    name = "(e) 공연장 부분 공유(계층)"

    def __init__(self, alpha=1.0, num_cols=None, iters=20):
        self.alpha, self.num_cols, self.iters = alpha, num_cols or NUM, iters
        self.cat_fixed = [c for c in CAT if c != "venue"]

    def fit(self, tr):
        from sklearn.linear_model import Ridge
        cats = {c: sorted(tr[c].unique()) for c in self.cat_fixed}
        X, self.stats = design(tr, cats, self.num_cols)
        self.cols = X.columns
        ly = np.log(tr["y"].clip(lower=Y_FLOOR).to_numpy())
        v = tr["venue"].to_numpy()
        b = pd.Series(0.0, index=sorted(set(v)))
        for _ in range(self.iters):
            self.m = Ridge(alpha=self.alpha).fit(X, ly - b.reindex(v).to_numpy())
            r = ly - self.m.predict(X)
            g = pd.DataFrame({"v": v, "r": r}).groupby("v")["r"]
            n, mean = g.size(), g.mean()
            s2 = float(np.var(r - mean.reindex(v).to_numpy(), ddof=1))
            tau2 = max(float(np.var(mean, ddof=1)) - float(np.mean(s2 / n)), 1e-4) if len(n) > 1 else 1e-4
            self.shrink = n / (n + s2 / tau2)
            b = (mean * self.shrink).reindex(b.index).fillna(0.0)
        self.b, self.n_v, self.tau2, self.s2 = b, n, tau2, s2
        res = ly - self.m.predict(X) - b.reindex(v).to_numpy()
        self.rq = {q: np.quantile(res, q) for q in QS}
        return self

    def predict(self, te):
        X, _ = design(te, self.stats["cats"], self.num_cols, self.stats)
        eta = self.m.predict(X[self.cols]) + self.b.reindex(te["venue"].to_numpy()).fillna(0.0).to_numpy()
        return monotone({q: np.exp(eta + self.rq[q]) for q in QS})

    def effects(self):
        fx = pd.DataFrame({"피처": self.cols, "값": self.m.coef_, "배수": np.exp(self.m.coef_),
                           "설명": "고정효과 표준화 계수(로그). 배수 = 1 표준편차(범주는 기준 수준 대비) 증가 시 배수"})
        vv = pd.DataFrame({"피처": [f"공연장={k}" for k in self.b.index], "값": self.b.to_numpy(), "배수": np.exp(self.b.to_numpy()),
                           "설명": [f"공연장 효과(로그, 축소 후). 학습 {int(self.n_v[k])}일, 축소 계수 {self.shrink[k]:.2f}" for k in self.b.index]})
        return pd.concat([fx, vv], ignore_index=True)


CAT_BASE = dict(iterations=500, depth=4, learning_rate=0.05, random_seed=SEED, verbose=0, thread_count=1, allow_writing_files=False)   # 사전에 정한 값


class CatModel:
    """(f) CatBoost 분위수 회귀 0.5·0.8·0.9 (범주형은 CatBoost 기본 인코딩, 결측 수치는 기본 처리)."""
    name = "(f) CatBoost 분위수"

    def __init__(self, params=None, num_cols=None):
        self.params, self.num_cols = {**CAT_BASE, **(params or {})}, num_cols or NUM

    def X(self, df):
        X = df[self.num_cols].astype(float).copy()
        for c in CAT:
            X[c] = df[c].astype(str).to_numpy()
        return X

    def fit(self, tr):
        from catboost import CatBoostRegressor
        X = self.X(tr)
        self.m = {q: CatBoostRegressor(loss_function=f"Quantile:alpha={q}", cat_features=CAT, **self.params).fit(X, tr["y"]) for q in QS}
        return self

    def predict(self, te):
        X = self.X(te)
        return monotone({q: self.m[q].predict(X) for q in QS})

    def effects(self):
        imp = self.m[0.8].get_feature_importance()
        return pd.DataFrame({"피처": self.X(pd.DataFrame(columns=self.num_cols + CAT)).columns, "값": imp, "배수": np.nan,
                             "설명": "0.8 분위수 모형 피처 중요도(CatBoost PredictionValuesChange, 합 100)"})


class EnsembleModel:
    """앙상블: 구성 모델의 분위수를 단순 평균(보정 전). 요일유형별 재보정은 바깥(cross_calibrate·group_shift)에서 한다."""
    members = ()
    name = "앙상블"

    def __init__(self, params=None, num_cols=None):
        self.num_cols = num_cols

    def fit(self, tr):
        self.fitted = [M(num_cols=self.num_cols).fit(tr) for M in self.members]
        return self

    def predict(self, te):
        ps = [m.predict(te) for m in self.fitted]
        return monotone({q: np.mean([p[q] for p in ps], axis=0) for q in QS})


class EnsGL(EnsembleModel):
    members, name = (GammaModel, LGBModel), "(g) 앙상블 GLM+LightGBM"


class EnsGC(EnsembleModel):
    members, name = (GammaModel, CatModel), "(h) 앙상블 GLM+CatBoost"


class EnsGLC(EnsembleModel):
    members, name = (GammaModel, LGBModel, CatModel), "(i) 앙상블 GLM+LightGBM+CatBoost"


class ExpAtt:
    """v8 A1: expected_attendance. 알려진 관객 수는 그대로, 모르는 몫은 수용 인원 × (공연장·유형별 관측 판매율 중앙값).
    판매율은 fit에 들어온 학습 행사일(관객 수를 모두 아는 날)에서만 계산: 공연장×유형 3일 이상 → 공연장 3일 이상 → 전체.
    바꾼 값을 scale_day(= expected_attendance), scale_missing(= attendance_imputed)에 넣어 기존 모델을 그대로 쓴다."""

    def __init__(self, base):
        self.base = base
        self.name = getattr(base, "name", "모델") + " — A1"

    def fit(self, tr):
        k = tr[(tr["cap_unknown"] == 0) & (tr["scale_known"] > 0) & (tr["capacity_sum"] > 0)]
        occ = k.assign(r=k["scale_known"] / k["capacity_sum"])
        self.overall = float(occ["r"].median())
        t1, t2 = occ.groupby(["venue", "event_type"])["r"], occ.groupby("venue")["r"]
        self.r_vt = t1.median()[t1.size() >= 3].to_dict()
        self.r_v = t2.median()[t2.size() >= 3].to_dict()
        ev = pd.read_csv(os.path.join(PROC, "events_all_v2.csv"))
        self.cap = ev.groupby("venue")["capacity"].median().to_dict()
        self.m = self.base().fit(self.tf(tr))
        return self

    def rate(self, v, t):
        return self.r_vt.get((v, t), self.r_v.get(v, self.overall))

    def tf(self, df):
        df = df.copy()
        if "scale_known" in df:
            known, unk = df["scale_known"].fillna(0).to_numpy(float), df["cap_unknown"].fillna(0).to_numpy(float)
        else:   # 서비스·예시 입력: scale_day가 티켓 수(없으면 NaN)
            known = df["scale_day"].fillna(0).to_numpy(float)
            unk = np.where(df["scale_day"].isna(), df["venue"].map(self.cap).fillna(np.nanmedian(list(self.cap.values()))), 0.0)
        r = np.array([self.rate(v, t) for v, t in zip(df["venue"], df["event_type"])])
        df["scale_day"] = known + unk * r
        df["scale_missing"] = (unk > 0).astype(int)
        return df

    def predict(self, te):
        return self.m.predict(self.tf(te))

    @property
    def fitted(self):
        return getattr(self.m, "fitted", [self.m])


def cell_effects(m):
    rows = [{"피처": f"{k[0]}×{k[1]}", "값": g.quantile(0.8), "배수": np.nan, "설명": f"학습 {len(g)}일의 0.8 분위수(명)"}
            for k, g in m.tabs[0][1] if len(g) >= 5]
    return pd.DataFrame(rows)


def lgb_effects(m, df):
    import shap
    sv = shap.TreeExplainer(m.m[0.8]).shap_values(m.X(df))
    return pd.DataFrame({"피처": m.X(df).columns, "값": np.abs(sv).mean(axis=0), "배수": np.nan, "설명": "0.8 분위수 mean |SHAP| (명)"})


def cross_calibrate(y, P, folds, groups):
    """요일유형별 교차 보정(CQR 방식): 접기 k의 이동량은 다른 접기의 접기 밖 잔차 y − q의 τ 분위수(같은 요일유형). 0.8·0.9만 이동."""
    y = np.asarray(y, float)
    out = {q: np.array(P[q], float).copy() for q in QS}
    covered = np.zeros(len(y), bool)
    for _, te in folds:
        covered[te] = True
    for _, te in folds:
        other = covered.copy()
        other[te] = False
        for g in np.unique(groups):
            sel_te = te[groups[te] == g]
            sel_ot = other & (groups == g)
            for q in (0.8, 0.9):
                if sel_ot.sum() >= 10 and len(sel_te):
                    out[q][sel_te] = np.asarray(P[q])[sel_te] + np.quantile(y[sel_ot] - np.asarray(P[q])[sel_ot], q)
    return monotone(out)


def group_shift(y, P, groups):
    """배포용 요일유형별 이동량(전체 접기 밖 잔차의 τ 분위수)."""
    y = np.asarray(y, float)
    return {g: {0.5: 0.0, **{q: float(np.quantile(y[groups == g] - np.asarray(P[q])[groups == g], q)) for q in (0.8, 0.9)}}
            for g in np.unique(groups)}


# =============================================================
# 4. 분할·평가
# =============================================================
def splits_group(groups, k=5, seed=SEED):
    from sklearn.model_selection import GroupKFold
    return list(GroupKFold(n_splits=k, shuffle=True, random_state=seed).split(np.zeros(len(groups)), groups=groups))


def splits_time(dates, groups):
    """시간순 확장 창: 2023년 3분기 ~ 2024년 4분기를 차례로 시험 접기로, 그 이전 날만 학습(시험 접기와 같은 그룹은 학습에서 뺌)."""
    out = []
    q = pd.PeriodIndex(dates, freq="Q")
    for per in pd.period_range("2023Q3", "2024Q4", freq="Q"):
        te = np.where(q == per)[0]
        tr = np.where((dates < per.start_time) & ~np.isin(groups, groups[te]))[0]
        if len(te) and len(tr):
            out.append((tr, te))
    return out


def run_cv(model_fn, df, folds):
    P = {q: np.full(len(df), np.nan) for q in QS}
    for tr, te in folds:
        m = model_fn().fit(df.iloc[tr])
        pr = m.predict(df.iloc[te])
        for q in QS:
            P[q][te] = pr[q]
    return P


def metric_row(y, P, sel):
    y = np.asarray(y, float)[sel]
    Q = {q: np.asarray(P[q], float)[sel] for q in QS}
    ok = ~np.isnan(Q[0.8])
    y, Q = y[ok], {q: v[ok] for q, v in Q.items()}
    return {"평가일수": int(ok.sum()), "0.8 분위수 손실": pinball(y, Q[0.8], 0.8), "0.5 분위수 손실": pinball(y, Q[0.5], 0.5),
            "0.9 분위수 손실": pinball(y, Q[0.9], 0.9), "0.8 분위수 피복률(%)": np.mean(y <= Q[0.8]) * 100,
            "0.9 분위수 피복률(%)": np.mean(y <= Q[0.9]) * 100,
            "과소예측 비율(%, 실제 > 0.8 분위수)": np.mean(y > Q[0.8]) * 100,
            "큰 과소예측 비율(%, 실제 > 0.9 분위수)": np.mean(y > Q[0.9]) * 100,
            "MAE(0.5 분위수)": np.mean(np.abs(y - Q[0.5]))}


def segments(df):
    return {"전체": np.ones(len(df), bool), "평일": (df["is_weekend"] == 0).to_numpy(), "주말·공휴일": (df["is_weekend"] == 1).to_numpy()}


# =============================================================
# 5. 시간 분포
# =============================================================
def delay_lr():
    """03_exit_window(23b) 지연 모델을 같은 입력·같은 식으로 다시 맞춘다(학습 = 2023~2024 신호일, 예정 종료 시각 있는 날)."""
    from sklearn.linear_model import LogisticRegression
    ew = pd.read_csv(os.path.join(OUT, "23b_exit_windows_v2.csv"))
    dd = ew[ew["signal"].astype(bool) & ew["scheduled_end"].notna()].copy()
    dd["weekend"] = dd["weekend"].astype(bool)
    dd["cls"] = dd["delay_bucket"].map(delay_class)
    dd["is_kspo"] = (dd["venue"] == "KSPO DOME").astype(int)
    tr = dd[pd.to_datetime(dd["date"]).dt.year < 2025]
    X = lambda x: np.column_stack([x["scheduled_end"], x["weekend"].astype(int), x["is_kspo"]])
    lr = LogisticRegression(max_iter=2000, C=1.0).fit(X(tr), tr["cls"])
    ref = pd.read_csv(os.path.join(OUT, "23b_delay_model_probs.csv"))
    rr = ref.assign(weekend=ref["weekend"].astype(bool), is_kspo=(ref["venue"] == "KSPO DOME").astype(int))
    diff = np.abs(lr.predict_proba(X(rr)) - rr[[f"P(피크=예정종료버킷{c:+d})" for c in lr.classes_]].to_numpy()).max()
    return lr, X, diff


def hour_profile(ex, ew_dev):
    """학습 기간 신호일의 퇴장 구간 안 시간대 비율(피크 시간 기준 상대 위치별 평균, 양의 초과만)."""
    acc = {}
    for r in ew_dev.itertuples():
        if r.date not in ex.index:
            continue
        hrs = list(range(int(r.exit_start_hour), int(r.exit_end_hour) + 1))
        v = np.clip(ex.loc[r.date, hrs].to_numpy(float), 0, None)
        if np.isnan(v).any() or v.sum() <= 0:
            continue
        for h, x in zip(hrs, v / v.sum()):
            acc.setdefault(h - int(r.exit_peak_hour), []).append(x)
    n = len(ew_dev)
    prof = pd.Series({o: np.sum(v) / n for o, v in acc.items()}).sort_index()
    return prof / prof.sum()


def hour_split(sched_end, weekend, is_kspo, venue, daytype, lr, X, prof, peak_emp):
    if pd.notna(sched_end):
        eb = int(np.floor(sched_end))
        p = lr.predict_proba(X(pd.DataFrame({"scheduled_end": [sched_end], "weekend": [weekend], "is_kspo": [is_kspo]})))[0]
        peak = {}
        for c, pc in zip(lr.classes_, p):
            h = int(np.clip(eb + c, EVENING[0], EVENING[-1]))
            peak[h] = peak.get(h, 0) + pc
        src = "지연 모델(예정 종료 시각)"
    else:
        key = (venue, daytype)
        peak, src = (peak_emp[key], "경험 분포(공연장×요일유형)") if key in peak_emp else (peak_emp[("*", daytype)], "경험 분포(요일유형)")
    share = {h: 0.0 for h in EVENING}
    for h, ph in peak.items():
        for o, s in prof.items():
            if h + o in share:
                share[h + o] += ph * s
    tot = sum(share.values())
    return {h: v / tot for h, v in share.items()}, src, peak
