# -*- coding: utf-8 -*-
"""
23_exit_window_delay.py — Phase B: 데이터 기반 퇴장 시간대와 지연 모델, 20번 재실행 비교

1. 행사일별 실제 퇴장 시간대: 올림픽공원(5+9) 시간대별 초과 승차(통일 기준선, 분석용 ±140일).
   18시~막차(24시 버킷)에서 같은 비교 집단(요일) 비행사일 초과량의 97.5 백분위를 넘는 시간을 피크부터 이어 붙이고,
   저녁 양(+)의 초과 승차의 80% 이상을 덮을 때까지 넓힌다.
2. 지연 분포: 예정 종료(출처 kopis/web)가 있는 행사일에서 exit_peak_hour − 예정 종료.
3. 지연 예측: 예정 종료 시각·속성 → 퇴장 피크 시간대 확률 분포 (경험 분포 / 다항 로지스틱). 2025년 홀드아웃.
4. 20번 재실행: 귀가 구간을 고정 21~24시 → 행사별 퇴장 구간(하류 역 +1시간).
   평일은 20번 조합 ④ 기준선을 그대로 써서 바뀐 요인을 구간 하나로 한정하고, 통일 기준선 버전을 별도 열로 낸다.
   주말은 통일 기준선으로 따로 분석하고, 대조군 k 보완일(과 판정에 따라 창 365일 확대일)은 메인에서 뺀다.
5. ΔB 측정오차: λ = 1 − Var(노이즈)/Var(행사일 ΔB), 노이즈 = 같은 요일 가짜 행사일에 행사일의 퇴장 구간을 그대로 적용한 ΔB.

실행 (프로젝트 루트에서):  python 정기세션/scripts/23_exit_window_delay.py
산출물: outputs/23_report.md, 23_exit_windows.csv, 23_delay_distribution.csv, 23_propagation_comparison.csv,
        23_lambda.csv, figures/23_*.png
"""
import importlib.util
import os
import re
import sys
import time
import warnings

import numpy as np
import pandas as pd

T0 = time.time()
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from common.baselines import METHOD_CONTROL, METHOD_DOW, METHOD_WIDE, holiday_eves, unified_baseline  # noqa: E402
from common.control import control_series  # noqa: E402

_spec = importlib.util.spec_from_file_location("s20", os.path.join(ROOT, "scripts", "20_excess_dissipation_debiased.py"))
s20 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(s20)
s19 = s20.s19

RAW = os.path.join(ROOT, "data")
PROC = os.path.join(RAW, "processed")
EXT = os.path.join(RAW, "external")
OUT = os.path.join(ROOT, "outputs")
FIG = os.path.join(OUT, "figures")
os.makedirs(FIG, exist_ok=True)

SEED, N_BOOT = 42, 1000
EVENING = [18, 19, 20, 21, 22, 23, 24]
HOURS = list(range(17, 25))
PCTL, COVER = 97.5, 0.80
FIXED_B, FIXED_A9, FIXED_A5 = [21, 22, 23], [21, 22, 23], [21, 22, 23, 24]   # 20번 고정 귀가 구간
ROUTES, ORIGIN = s19.ROUTES, s19.ORIGIN
ORIGIN_LINE_OF = {v: k for k, v in ORIGIN.items()}
COMBO4_REPORTED = {"9호선 강남 방면(→언주)": 0.051, "5호선 방화 방면 본선(→방화)": 0.152}   # 20번 보고 (끝 구간 누적 R)
DELAY_CLASSES = [-1, 0, 1, 2, 3]   # 피크 버킷 − 예정 종료 버킷 (−1 이하, 0, 1, 2, 3 이상)
LAMBDA_OK = 0.95


# =============================================================
# 데이터 준비
# =============================================================
def load_all():
    p5, _ = s19.load_line5_all()
    p9 = s19.load_line9_all()
    panel = pd.concat([p5, p9], ignore_index=True)
    names = panel.drop_duplicates("역번호").set_index("역번호")["station"].to_dict()
    comb = (panel[panel["역번호"].isin([ORIGIN["5호선"], ORIGIN["9호선"]])]
            .groupby(["date", "kind", "hour"], as_index=False)["n"].sum())
    comb["역번호"], comb["station"] = "5+9", "올림픽공원(5+9)"
    panel = pd.concat([panel, comb], ignore_index=True)
    cal = pd.read_csv(os.path.join(PROC, "calendar.csv"), parse_dates=["date"])
    ev = pd.read_csv(os.path.join(PROC, "events_all.csv"), parse_dates=["date"])
    evp = pd.read_csv(os.path.join(PROC, "events_park.csv"), parse_dates=["date"])
    event_dates = pd.DatetimeIndex(sorted(set(ev["date"]) | set(evp["date"])))
    timing = pd.read_csv(os.path.join(EXT, "events_timing_filled.csv"))
    timing["date"] = pd.to_datetime(timing["date"])
    return panel, names, cal, ev, event_dates, timing


def wides_of(panel):
    p = panel[panel["hour"].isin(HOURS)]
    return {(c, k): g.pivot_table(index="date", columns="hour", values="n", aggfunc="sum").sort_index()
            for (c, k), g in p.groupby(["역번호", "kind"])}


def combo4_excess(wides, cal, event_dates, ctrl):
    """20번 조합 ④: 요일별(공휴일 전날 참조 제외) ±140일 × 대조군 하차 k(같은 방식). 모든 날에 k 적용."""
    c = cal.set_index("date")
    is_ev = pd.Series(c.index.isin(event_dates), index=c.index)
    ref_b = (~is_ev) & (~holiday_eves(cal).reindex(c.index).fillna(False))
    dow_key = c["dow"]
    cb, _ = s20.baseline_matrix(ctrl, dow_key, ref_b, 140)
    k = ctrl / cb
    ex = {}
    for key, w in wides.items():
        b, _ = s20.baseline_matrix(w, dow_key, ref_b, 140)
        ex[key] = w - b * k.reindex(index=b.index, columns=b.columns)
    return ex


def unified_excess(panel, cal, event_dates, ctrl):
    ex, base, method = {}, {}, None
    for (code, kind), g in panel[panel["hour"].isin(HOURS)].groupby(["역번호", "kind"]):
        u = unified_baseline(g.assign(station=str(code)), cal, event_dates, str(code), kind, mode="symmetric", control=ctrl)
        ex[(code, kind)] = u.pivot_table(index="date", columns="hour", values="excess", aggfunc="first")
        base[(code, kind)] = u.pivot_table(index="date", columns="hour", values="baseline_n", aggfunc="first")
        if method is None:  # 방법은 참조일 구성에만 의존하므로 역과 무관
            method = u.drop_duplicates("date").set_index("date")["baseline_method"]
    return ex, base, method


def unified_k_excess(wides, base_u, method, cal, event_dates, ctrl):
    """통일 기준선 × 대조군 k (서울 전체 변동 보정). k = 대조군 실적 / 대조군의 통일 기준선(같은 규칙).
    이미 k로 만든 보완일(METHOD_CONTROL)에는 다시 곱하지 않는다."""
    cl = ctrl.stack().reset_index()
    cl.columns = ["date", "hour", "n"]
    cl = cl.assign(station="대조군", kind="하차")
    cb = unified_baseline(cl, cal, event_dates, "대조군", "하차", mode="symmetric", control=ctrl)
    k = ctrl / cb.pivot_table(index="date", columns="hour", values="baseline_n", aggfunc="first").reindex(index=ctrl.index, columns=ctrl.columns)
    k.loc[(method.reindex(k.index) == METHOD_CONTROL).to_numpy()] = 1.0
    ex = {}
    for key, w in wides.items():
        b = base_u[key].reindex(index=w.index, columns=w.columns)
        ex[key] = w - b * k.reindex(index=b.index, columns=b.columns)
    return ex


def win_sum(ex, code, kind, hours, d):
    e = ex.get((code, kind))
    if e is None or d not in e.index:
        return np.nan
    hh = [h for h in hours if h in e.columns and not (str(code).startswith("41") and h == 24)]  # 9호선은 24시 버킷 없음
    if not hh:
        return np.nan
    v = e.loc[d, hh].to_numpy(float)
    return np.nan if np.isnan(v).any() else v.sum()


# =============================================================
# 1. 퇴장 시간대
# =============================================================
def exit_windows(ex_u, method, cal, event_dates):
    c = cal.set_index("date")
    key = c["dow"].astype(int).copy()
    key[(c["is_holiday"].astype(bool)) & (key < 5)] = 6
    e = ex_u[("5+9", "승차")][EVENING]
    hol_eve = holiday_eves(cal).reindex(e.index).fillna(False)
    non = e[~e.index.isin(event_dates) & ~hol_eve.to_numpy() & (method.reindex(e.index) == METHOD_DOW).to_numpy()]
    thr = {g: non[key.reindex(non.index).to_numpy() == g].quantile(PCTL / 100) for g in range(7)}
    rows = []
    for d in event_dates:
        if d not in e.index:
            continue
        x = e.loc[d].to_numpy(float)
        g = int(key[d])
        t = thr[g].to_numpy(float)
        rec = {"date": d.date(), "dow": int(c.loc[d, "dow"]), "비교집단": g, "daytype": c.loc[d, "daytype"],
               "weekend": g >= 5, "baseline_method": method.get(d), "저녁_양의초과합": np.nansum(np.clip(x, 0, None))}
        if np.isnan(x).any():
            rec.update(signal=False, reason="기준선 결측")
            rows.append(rec); continue
        above = x > t
        pk = int(np.argmax(x))
        if not above[pk]:
            rec.update(signal=False, reason="피크가 비행사일 97.5백분위 이하", exit_peak_hour=EVENING[pk])
            rows.append(rec); continue
        lo = hi = pk
        while lo - 1 >= 0 and above[lo - 1]:
            lo -= 1
        while hi + 1 < len(x) and above[hi + 1]:
            hi += 1
        pos = np.clip(x, 0, None)
        tot = pos.sum()
        cov = pos[lo:hi + 1].sum() / tot if tot > 0 else np.nan
        extended = 0
        while cov < COVER and (lo > 0 or hi < len(x) - 1):
            left = pos[lo - 1] if lo > 0 else -1
            right = pos[hi + 1] if hi < len(x) - 1 else -1
            if right >= left:
                hi += 1
            else:
                lo -= 1
            extended += 1
            cov = pos[lo:hi + 1].sum() / tot
        rec.update(signal=True, reason="", exit_start_hour=EVENING[lo], exit_end_hour=EVENING[hi], exit_peak_hour=EVENING[pk],
                   coverage=cov, n_hours_above=int(above.sum()), hours_added_for_coverage=extended,
                   exit_peak_excess=x[pk])
        rows.append(rec)
    return pd.DataFrame(rows)


# =============================================================
# 2·3. 지연
# =============================================================
def hhmm_last(s):
    if pd.isna(s) or str(s).strip() == "":
        return np.nan
    m = re.match(r"^(\d{1,2}):(\d{2})$", str(s).split("|")[-1].strip())
    return float(m.group(1)) + float(m.group(2)) / 60 if m else np.nan


def primary_schedule(ev, timing):
    t = ev.merge(timing[["event_id", "date", "start_time", "expected_end", "start_source", "runtime_source"]],
                 on=["event_id", "date"], how="left")
    t["start_h"] = t["start_time"].map(hhmm_last)
    t["end_h"] = t["expected_end"].map(hhmm_last)
    t.loc[t["end_h"] < t["start_h"], "end_h"] += 24
    t["end_ok"] = t["runtime_source"].isin(["kopis", "web"]) & t["start_source"].isin(["kopis", "web", "same_event"])
    rows = []
    for d, g in t.groupby("date"):
        p = g.sort_values("capacity", ascending=False).iloc[0]   # 13번처럼 수용 인원이 가장 큰 행사를 대표로
        rows.append({"date": d.date(), "venue": p["venue"], "event_type": p["event_type"], "event_name": p["event_name"],
                     "capacity": p["capacity"], "scale_total": g["scale_total"].sum(min_count=1), "n_events": len(g),
                     "start_source": p["start_source"], "runtime_source": p["runtime_source"],
                     "scheduled_end": p["end_h"] if p["end_ok"] else np.nan,
                     "schedule_missing": not bool(p["end_ok"]) or pd.isna(p["end_h"])})
    return pd.DataFrame(rows)


def delay_class(v):
    return int(np.clip(v, DELAY_CLASSES[0], DELAY_CLASSES[-1]))


def delay_model(dd, say):
    """경험 분포(조건부, 단계적 대체) / 다항 로지스틱 → 2025년 홀드아웃."""
    from sklearn.linear_model import LogisticRegression
    d = dd[dd["signal"] & dd["scheduled_end"].notna()].copy()
    d["cls"] = d["delay_bucket"].map(delay_class)
    d["end_bucket"] = np.clip(np.floor(d["scheduled_end"]), 20, 23).astype(int)
    d["is_kspo"] = (d["venue"] == "KSPO DOME").astype(int)
    d["year"] = pd.to_datetime(d["date"]).dt.year
    tr, te = d[d["year"] < 2025], d[d["year"] == 2025]
    K = len(DELAY_CLASSES)
    idx = {c: i for i, c in enumerate(DELAY_CLASSES)}

    def emp(sub, alpha=0.5):
        cnt = np.array([(sub["cls"] == c).sum() for c in DELAY_CLASSES], float) + alpha
        return cnt / cnt.sum()
    overall = emp(tr)
    by_we = {w: emp(tr[tr["weekend"] == w]) for w in [False, True]}

    def p_cond(r):
        sub = tr[(tr["weekend"] == r["weekend"]) & (tr["end_bucket"] == r["end_bucket"])]
        return emp(sub) if len(sub) >= 8 else by_we[r["weekend"]]   # 표본 8일 미만이면 주중/주말 분포로 대체
    X = lambda x: np.column_stack([x["scheduled_end"], x["weekend"].astype(int), x["is_kspo"]])
    preds = {"전체 경험 분포": np.tile(overall, (len(te), 1)),
             "조건부 경험 분포(주말 × 예정 종료 시각대)": np.vstack([p_cond(r) for _, r in te.iterrows()]) if len(te) else np.zeros((0, K))}
    present = sorted(tr["cls"].unique())
    if len(present) >= 2 and len(te):
        lr = LogisticRegression(max_iter=2000, C=1.0).fit(X(tr), tr["cls"])
        pp = np.zeros((len(te), K))
        pp[:, [idx[c] for c in lr.classes_]] = lr.predict_proba(X(te))
        preds["다항 로지스틱(예정 종료, 주말, KSPO)"] = pp
    naive = np.zeros((len(te), K)); naive[:, idx[1]] = 1.0
    y = te["cls"].map(idx).to_numpy()
    rows = []
    for name, P in list(preds.items()) + [("단순 규칙: 예정 종료 다음 시간대(+1)", naive)]:
        P = np.clip(P, 1e-6, 1); P = P / P.sum(axis=1, keepdims=True)
        onehot = np.eye(K)[y]
        top = P.argmax(axis=1)
        srt = np.argsort(-P, axis=1)
        cum = np.take_along_axis(P, srt, axis=1).cumsum(axis=1)
        inset = np.array([y[i] in srt[i, :np.searchsorted(cum[i], 0.8) + 1] for i in range(len(y))])
        rows.append({"모델": name, "2025 평가일수": len(y), "로그 손실": -np.mean(np.log(P[np.arange(len(y)), y])),
                     "Brier": np.mean(((P - onehot) ** 2).sum(axis=1)), "최빈 클래스 정확도(%)": np.mean(top == y) * 100,
                     "80% 예측집합 적중(%)": inset.mean() * 100, "80% 예측집합 평균 크기": np.mean([np.searchsorted(c, 0.8) + 1 for c in cum])})
    res = pd.DataFrame(rows)
    # 예시 분포 (학습 전체 기준 조건부 경험 분포)
    ex_rows = []
    for we in [False, True]:
        for eb in [21, 22, 23]:
            sub = tr[(tr["weekend"] == we) & (tr["end_bucket"] == eb)]
            p = emp(sub) if len(sub) >= 8 else by_we[we]
            ex_rows.append({"주말": we, "예정 종료 시각대": f"{eb}시대", "학습 표본": len(sub),
                            **{f"피크 = 종료{'+' if c > 0 else ''}{c}{'이하' if c == -1 else ('이상' if c == 3 else '')}": p[i]
                               for i, c in enumerate(DELAY_CLASSES)}})
    return res, pd.DataFrame(ex_rows), len(tr), len(te)


# =============================================================
# 4. 전파 (구간 β, 누적 R) — 고정 구간 / 행사별 퇴장 구간
# =============================================================
def route_matrix(ex, rname, segs, days, windows, mode):
    """mode: 'fixed' 또는 'exit'. 반환 x(ΔB), Y(구간 ΔA), 날짜."""
    line, codes = ROUTES[rname]
    o = ORIGIN[line]
    xs, Ys, ds = [], [], []
    for d in days:
        if mode == "fixed":
            hb, ha = FIXED_B, (FIXED_A9 if line == "9호선" else FIXED_A5)
        else:
            w = windows.get(d)
            if w is None:
                continue
            hb = list(range(w[0], w[1] + 1))
            ha = list(range(w[0], min(w[1] + 1, 24) + 1))
        b = win_sum(ex, o, "승차", hb, d)
        y = [np.nansum([win_sum(ex, c, "하차", ha, d) for c in seg]) if not any(np.isnan(win_sum(ex, c, "하차", ha, d)) for c in seg)
             else np.nan for seg in segs[rname]]
        if np.isnan(b) or np.isnan(y).any():
            continue
        xs.append(b); Ys.append(y); ds.append(d)
    return np.array(xs), np.array(Ys), ds


def placebo_diff(ex, rname, segs, real_days, Y_real, pool, windows, mode, dow_of, rng):
    """요일 맞춤 플라시보: 실제 행사일 요일 비중으로 가중한 (실제 평균 − 플라시보 평균), 행사일·플라시보일 부트스트랩."""
    line, _ = ROUTES[rname]
    ha_fixed = FIXED_A9 if line == "9호선" else FIXED_A5
    win_by_dow = {}
    for d in real_days:
        if windows.get(d) is not None:
            win_by_dow.setdefault(dow_of[d], []).append(windows[d])
    rd = np.array([dow_of[d] for d in real_days])
    S = Y_real.shape[1]
    diff, boots = np.zeros(S), np.zeros((N_BOOT, S))
    wsum = 0
    for g in np.unique(rd):
        r_ = Y_real[rd == g]
        pdays = [p for p in pool if dow_of[p] == g]
        if not pdays:
            continue
        vals = []
        for p in pdays:
            if mode == "fixed":
                ha = ha_fixed
            else:
                w = win_by_dow[g][rng.integers(len(win_by_dow[g]))]
                ha = list(range(w[0], min(w[1] + 1, 24) + 1))
            y = [np.nansum([win_sum(ex, c, "하차", ha, p) for c in seg]) for seg in segs[rname]]
            if not any(np.isnan(win_sum(ex, c, "하차", ha, p)) for seg in segs[rname] for c in seg):
                vals.append(y)
        if not vals:
            continue
        p_ = np.array(vals)
        w_ = len(r_) / len(rd)
        wsum += w_
        diff += w_ * (r_.mean(axis=0) - p_.mean(axis=0))
        ir = rng.integers(0, len(r_), (N_BOOT, len(r_)))
        ip = rng.integers(0, len(p_), (N_BOOT, len(p_)))
        boots += w_ * (r_[ir].mean(axis=1) - p_[ip].mean(axis=1))
    return diff / wsum, boots / wsum


def propagate(ex, segs, names, days, windows, mode, pool, dow_of, label):
    rng = np.random.default_rng(SEED)
    rows = []
    for rname in ROUTES:
        x, Y, ds = route_matrix(ex, rname, segs, days, windows, mode)
        n = len(x)
        if n < 10:
            continue
        coef = np.array([s20.huber(x, Y[:, i])[1] for i in range(Y.shape[1])])
        idx = rng.integers(0, n, (N_BOOT, n))
        bb = np.array([[s20.huber(x[ii], Y[ii, i])[1] for i in range(Y.shape[1])] for ii in idx])
        cum, cb = np.cumsum(coef), np.cumsum(bb, axis=1)
        dpt, dbt = placebo_diff(ex, rname, segs, ds, Y, pool, windows, mode, dow_of, rng) if pool is not None else (None, None)
        for i, seg in enumerate(segs[rname]):
            r = {"분석": label, "경로": rname, "구간번호": i + 1, "구간": s20.seg_label(names, seg), "행사일수": n,
                 "β": coef[i], "β_CI95_하": np.percentile(bb[:, i], 2.5), "β_CI95_상": np.percentile(bb[:, i], 97.5),
                 "β_p": s20.boot_p(bb[:, i]), "누적R": cum[i], "누적R_CI95_하": np.percentile(cb[:, i], 2.5),
                 "누적R_CI95_상": np.percentile(cb[:, i], 97.5), "ΔB_중앙값": np.median(x)}
            if dbt is not None:
                r.update({"플라시보차": dpt[i], "플라시보차_CI95_하": np.percentile(dbt[:, i], 2.5),
                          "플라시보차_CI95_상": np.percentile(dbt[:, i], 97.5), "플라시보차_p": s20.boot_p(dbt[:, i])})
            rows.append(r)
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["β_p_Holm"] = s20.holm(df["β_p"].to_numpy())
    a_ = (df["β_CI95_하"] > 0) | (df["β_CI95_상"] < 0)
    if "플라시보차_p" in df:
        df["플라시보차_p_Holm"] = s20.holm(df["플라시보차_p"].fillna(1).to_numpy())
        b_ = (df["플라시보차_CI95_하"] > 0) | (df["플라시보차_CI95_상"] < 0)
        ah, bh = df["β_p_Holm"] < 0.05, df["플라시보차_p_Holm"] < 0.05
        df["신호판정_Holm"] = np.where(ah & bh, "신호 있음", np.where(ah | bh, "약한 신호", "신호 없음"))
        df["신호판정"] = np.where(a_ & b_, "신호 있음", np.where(a_ | b_, "약한 신호", "신호 없음"))
    else:
        df["신호판정_Holm"] = np.where(df["β_p_Holm"] < 0.05, "β만 유의", "신호 없음")
        df["신호판정"] = np.where(a_, "β만 유의", "신호 없음")
    return df


# =============================================================
# 5. λ (ΔB 측정오차)
# =============================================================
def lambda_ratio(ex, days, windows, pool, dow_of, mode, line):
    rng = np.random.default_rng(SEED)
    o = ORIGIN[line]
    ev_vals, noise_sets = [], []
    for d in days:
        if mode == "fixed":
            hb = FIXED_B
        else:
            w = windows.get(d)
            if w is None:
                continue
            hb = list(range(w[0], w[1] + 1))
        b = win_sum(ex, o, "승차", hb, d)
        nz = [win_sum(ex, o, "승차", hb, p) for p in pool if dow_of[p] == dow_of[d]]
        nz = [v for v in nz if not np.isnan(v)]
        if np.isnan(b) or len(nz) < 3:
            continue
        ev_vals.append(b); noise_sets.append(np.array(nz))
    ev_vals = np.array(ev_vals)
    if len(ev_vals) < 10:
        return {"행사일수": len(ev_vals)}

    def lam(ii):
        v_ev = np.var(ev_vals[ii], ddof=1)
        v_nz = np.mean([np.var(noise_sets[i], ddof=1) for i in ii])   # 행사일마다 같은 요일·같은 구간의 노이즈 분산
        return 1 - v_nz / v_ev
    pt = lam(np.arange(len(ev_vals)))
    bs = [lam(rng.integers(0, len(ev_vals), len(ev_vals))) for _ in range(N_BOOT)]
    return {"행사일수": len(ev_vals), "λ": pt, "λ_CI95_하": np.percentile(bs, 2.5), "λ_CI95_상": np.percentile(bs, 97.5),
            "행사일 ΔB 표준편차": np.std(ev_vals, ddof=1),
            "노이즈 표준편차(평균)": np.sqrt(np.mean([np.var(s, ddof=1) for s in noise_sets]))}


# =============================================================
# main
# =============================================================
def main():
    lines = []
    say = lambda s="": (print(s), lines.append(s))
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    panel, names, cal, ev, event_dates, timing = load_all()
    segs = s20.segment_codes(names)
    ctrl, _, _ = control_series(RAW, kind="하차")
    ctrl = ctrl[[h for h in HOURS if h in ctrl.columns]]
    c = cal.set_index("date")
    key = c["dow"].astype(int).copy()
    key[(c["is_holiday"].astype(bool)) & (key < 5)] = 6
    dow_of = key.to_dict()
    hol_eve = holiday_eves(cal).reindex(c.index).fillna(False)

    print("[기준선] 통일(분석용 ±140일) / 20번 조합 ④ 계산 중...")
    ex_u, base_u, method = unified_excess(panel, cal, event_dates, ctrl)
    wides = wides_of(panel)
    ex_4 = combo4_excess(wides, cal, event_dates, ctrl)
    ex_uk = unified_k_excess(wides, base_u, method, cal, event_dates, ctrl)

    # ---------- 1. 퇴장 시간대
    ew = exit_windows(ex_u, method, cal, event_dates)
    sched = primary_schedule(ev, timing)
    ew = ew.merge(sched, on="date", how="left")
    ew["delay_bucket"] = ew["exit_peak_hour"] - np.floor(ew["scheduled_end"])
    ew["delay_hours_cont"] = (ew["exit_peak_hour"] + 0.5) - ew["scheduled_end"]
    ew.loc[~ew["signal"].astype(bool), ["delay_bucket", "delay_hours_cont"]] = np.nan
    ew.to_csv(os.path.join(OUT, "23_exit_windows.csv"), index=False, encoding="utf-8-sig")
    say("## 1. 행사일별 퇴장 시간대 (올림픽공원 5+9 초과 승차, 통일 기준선 분석용)")
    say(f"- 규칙: 18~24시 중 같은 비교 집단 비행사일 초과량 {PCTL} 백분위를 넘는 시간을 피크부터 이어 붙이고, "
        f"저녁 양(+)의 초과 승차의 {COVER:.0%} 이상을 덮을 때까지 인접 시간(더 큰 쪽)을 붙인다.")
    say("| 구분 | 행사일 | 퇴장 구간 확인 | 피크가 97.5백분위 이하 | 기준선 결측 | 피크 시간대 분포 | 구간 길이 중앙값 | 덮은 비율 중앙값 |")
    say("|---|---|---|---|---|---|---|---|")
    for lab, sel in [("평일", ~ew["weekend"]), ("주말·공휴일", ew["weekend"])]:
        g = ew[sel]
        s = g[g["signal"].astype(bool)]
        pk = s["exit_peak_hour"].value_counts().sort_index()
        say(f"| {lab} | {len(g)} | {len(s)} | {int((g['reason'] == '피크가 비행사일 97.5백분위 이하').sum())} | "
            f"{int((g['reason'] == '기준선 결측').sum())} | " + ", ".join(f"{int(h)}시 {v}" for h, v in pk.items())
            + f" | {(s['exit_end_hour'] - s['exit_start_hour'] + 1).median():.0f}시간 | {s['coverage'].median():.0%} |")
    ext = ew[ew["signal"].astype(bool)]
    say(f"- 80%를 채우려고 임계값 아래 시간을 붙인 날: {int((ext['hours_added_for_coverage'] > 0).sum())}/{len(ext)}일")

    # ---------- 2. 창 365일 확대 오차 → 전파 분석 제외 판정
    st = "올림픽공원(5+9)"
    g59 = panel[panel["역번호"] == "5+9"].assign(station=st)
    base_u = unified_baseline(g59, cal, event_dates, st, "승차", mode="symmetric", control=ctrl)
    fw = unified_baseline(g59, cal, event_dates, st, "승차", mode="symmetric", control=ctrl, force_wide=True)
    fk = unified_baseline(g59, cal, event_dates, st, "승차", mode="symmetric", control=ctrl, force_control=True)
    we_days = [d for d in event_dates if d in c.index and dow_of[d] >= 5]
    ref = base_u[base_u["date"].isin(we_days) & (base_u["baseline_method"] == METHOD_DOW) & base_u["hour"].isin(range(18, 24))]
    ref_s = ref.groupby("date")["baseline_n"].sum(min_count=6)
    say("\n## 2. 창 365일 확대 기준선의 오차 (요일별 기준선이 있는 주말 행사일에 강제 적용, 분석용)")
    say("| 방식 | 비교 일수 | 저녁(18~23시) 합계 절대 차이 중앙값 | 상대 | 봄 | 여름 | 가을 | 겨울 |")
    say("|---|---|---|---|---|---|---|---|")
    season = lambda d: {12: "겨울", 1: "겨울", 2: "겨울", 3: "봄", 4: "봄", 5: "봄", 6: "여름", 7: "여름", 8: "여름"}.get(d.month, "가을")
    err = {}
    for lab, f in [("창 365일 확대", fw), ("대조군 k 보완", fk)]:
        s_ = f[f["date"].isin(ref_s.index) & f["hour"].isin(range(18, 24))].groupby("date")["baseline_n"].sum(min_count=6)
        j = pd.concat([ref_s.rename("ref"), s_.rename("x")], axis=1).dropna()
        ad, rel = (j["x"] - j["ref"]).abs(), ((j["x"] - j["ref"]) / j["ref"]).abs() * 100
        err[lab] = rel.median()
        bys = rel.groupby(j.index.map(season)).median()
        say(f"| {lab} | {len(j)} | {ad.median():,.0f}명 | {rel.median():.1f}% | "
            + " | ".join(f"{bys.get(s, np.nan):.1f}%" for s in ["봄", "여름", "가을", "겨울"]) + " |")
    exclude_wide = err["창 365일 확대"] >= 0.5 * err["대조군 k 보완"]
    say(f"- 판정 규칙(결과 보기 전 고정): 창 확대 오차가 k 보완 오차의 절반 이상이면 같은 수준으로 보고 전파 분석 메인에서 제외. "
        f"→ {err['창 365일 확대']:.1f}% vs {err['대조군 k 보완']:.1f}% × 0.5 = {0.5 * err['대조군 k 보완']:.1f}% → "
        f"**{'제외' if exclude_wide else '포함'}**")
    excl_methods = {METHOD_CONTROL} | ({METHOD_WIDE} if exclude_wide else set())

    # ---------- 3. 지연 분포
    dd = ew[ew["signal"].astype(bool) & ew["scheduled_end"].notna()].copy()
    dd["scale_tercile"] = pd.qcut(dd["scale_total"], 3, labels=["소", "중", "대"]) if dd["scale_total"].notna().sum() >= 9 else np.nan
    rows = []
    for col, lab in [(None, "전체"), ("weekend", "주말 여부"), ("venue", "공연장"), ("event_type", "행사 유형"),
                     ("daytype", "요일유형"), ("scale_tercile", "관객 규모(3분위, 결측 제외)")]:
        groups = [("전체", dd)] if col is None else list(dd.groupby(col, observed=True))
        for gv, g in groups:
            if len(g) < 3:
                continue
            rows.append({"분류": lab, "값": str(gv), "행사일수": len(g),
                         "지연_버킷_중앙값": g["delay_bucket"].median(),
                         **{f"버킷 {'≤' if c_ == -1 else ('≥' if c_ == 3 else '')}{c_:+d}(%)":
                            (g["delay_bucket"].map(delay_class) == c_).mean() * 100 for c_ in DELAY_CLASSES},
                         "연속지연_중앙값(시간)": g["delay_hours_cont"].median(),
                         "연속지연_IQR": f"{g['delay_hours_cont'].quantile(.25):+.2f}~{g['delay_hours_cont'].quantile(.75):+.2f}"})
    dist = pd.DataFrame(rows)
    dist.to_csv(os.path.join(OUT, "23_delay_distribution.csv"), index=False, encoding="utf-8-sig")
    say("\n## 3. 예정 종료 → 퇴장 피크 지연 (예정 종료 출처 kopis/web, 퇴장 구간이 확인된 날)")
    say(f"- 대상 {len(dd)}일 / 퇴장 구간 확인 {len(ext)}일 (나머지는 예정 종료 결측: 런타임 missing 등)")
    say("- 지연 버킷 = 퇴장 피크 시간대 − 예정 종료가 속한 시간대 (예: 21:40 종료, 피크 22시 → +1). "
        "연속 지연 = (피크 시간대 중앙 +0.5시간) − 예정 종료. 1시간 집계 자료라 ±30분 정도의 해상도 한계가 있다.")
    say("| 분류 | 값 | 행사일 | 버킷 중앙값 | ≤−1 | 0 | +1 | +2 | ≥+3 | 연속 지연 중앙값 [IQR] |")
    say("|---|---|---|---|---|---|---|---|---|---|")
    for _, r in dist.iterrows():
        b = [r[k] for k in dist.columns if k.startswith("버킷 ")]
        say(f"| {r['분류']} | {r['값']} | {r['행사일수']} | {r['지연_버킷_중앙값']:+.0f} | " + " | ".join(f"{v:.0f}%" for v in b)
            + f" | {r['연속지연_중앙값(시간)']:+.2f} [{r['연속지연_IQR']}] |")

    # ---------- 3-b. 지연 예측 모델
    res, examples, ntr, nte = delay_model(dd.assign(weekend=dd["weekend"].astype(bool)), say)
    say(f"\n## 4. 지연 예측 모델 (학습 2023~2024 {ntr}일 → 2025년 홀드아웃 {nte}일)")
    say("| 모델 | 로그 손실 | Brier | 최빈 클래스 정확도 | 80% 예측집합 적중 | 집합 크기 |")
    say("|---|---|---|---|---|---|")
    for _, r in res.iterrows():
        say(f"| {r['모델']} | {r['로그 손실']:.3f} | {r['Brier']:.3f} | {r['최빈 클래스 정확도(%)']:.0f}% | "
            f"{r['80% 예측집합 적중(%)']:.0f}% | {r['80% 예측집합 평균 크기']:.1f} |")
    say("- 예시: 학습 기간 조건부 경험 분포 (피크 시간대 = 예정 종료 시간대 + 지연)")
    say("| 주말 | 예정 종료 | 학습 표본 | " + " | ".join(examples.columns[3:]) + " |")
    say("|---|---|---|" + "---|" * (len(examples.columns) - 3))
    for _, r in examples.iterrows():
        say(f"| {'주말' if r['주말'] else '평일'} | {r['예정 종료 시각대']} | {r['학습 표본']} | "
            + " | ".join(f"{r[k] * 100:.0f}%" for k in examples.columns[3:]) + " |")

    # ---------- 4. 20번 재실행 비교
    windows = {pd.Timestamp(r["date"]): (int(r["exit_start_hour"]), int(r["exit_end_hour"]))
               for _, r in ew[ew["signal"].astype(bool)].iterrows()}
    ev_in = [d for d in event_dates if d in c.index]
    wd_days = [d for d in ev_in if dow_of[d] < 5 and not hol_eve[d]]                     # 20번 조합 ④와 같은 평일 행사일
    we_all = [d for d in ev_in if dow_of[d] >= 5]
    meth = method.reindex(ev_in)
    we_main = [d for d in we_all if meth[d] not in excl_methods]
    sched_missing = set(pd.to_datetime(sched.loc[sched["schedule_missing"], "date"]))
    pool_wd = [d for d in c.index if dow_of[d] < 5 and d not in set(event_dates) and not hol_eve[d] and d in ex_4[(ORIGIN["9호선"], "승차")].index]
    pool_we = [d for d in c.index if dow_of[d] >= 5 and d not in set(event_dates) and method.get(d) not in excl_methods
               and d in ex_u[(ORIGIN["9호선"], "승차")].index]
    with_w = [d for d in wd_days if d in windows]
    analyses = [
        ("평일 ④ 고정 21~24시 (20번 재현)", ex_4, wd_days, "fixed", pool_wd),
        ("평일 ④ 고정 21~24시 (퇴장 구간 있는 날만)", ex_4, with_w, "fixed", pool_wd),
        ("평일 ④ 행사별 퇴장 구간", ex_4, wd_days, "exit", pool_wd),
        ("평일 통일 기준선 행사별 퇴장 구간", ex_u, wd_days, "exit", pool_wd),
        ("평일 ④ 퇴장 구간, 일정 missing 제외", ex_4, [d for d in wd_days if d not in sched_missing], "exit", pool_wd),
        ("주말 통일×k 고정 21~24시 (메인 표본)", ex_uk, we_main, "fixed", pool_we),
        ("주말 통일×k 행사별 퇴장 구간 (메인 표본)", ex_uk, we_main, "exit", pool_we),
        ("주말 통일×k 퇴장 구간, 보완 기준선 날 포함 (민감도)", ex_uk, we_all, "exit", pool_we),
        ("주말 통일×k 퇴장 구간, 일정 missing 제외", ex_uk, [d for d in we_main if d not in sched_missing], "exit", pool_we),
        ("주말 통일(k 없음) 행사별 퇴장 구간 (참고)", ex_u, we_main, "exit", pool_we),
        ("평일 통일×k 행사별 퇴장 구간 (참고)", ex_uk, wd_days, "exit", pool_wd),
    ]
    print("[전파] 구간 β·누적 R 부트스트랩 중...")
    prop = pd.concat([propagate(ex, segs, names, days, windows, mode, pool, dow_of, lab)
                      for lab, ex, days, mode, pool in analyses], ignore_index=True)

    # ---------- 5. λ
    lam_rows = []
    for lab, ex, days, mode, pool in [("평일 ④ 고정 21~23시", ex_4, wd_days, "fixed", pool_wd),
                                      ("평일 ④ 행사별 퇴장 구간", ex_4, wd_days, "exit", pool_wd),
                                      ("주말 통일×k 행사별 퇴장 구간 (메인 표본)", ex_uk, we_main, "exit", pool_we)]:
        for line in ["9호선", "5호선"]:
            lam_rows.append({"분석": lab, "노선": line, **lambda_ratio(ex, days, windows, pool, dow_of, mode, line)})
    lam = pd.DataFrame(lam_rows)
    lam.to_csv(os.path.join(OUT, "23_lambda.csv"), index=False, encoding="utf-8-sig")
    lam_map = {(r["분석"].split(" (")[0].replace("고정 21~23시", "고정 21~24시"), r["노선"]): r.get("λ") for _, r in lam.iterrows()}

    def lam_for(label, rname):
        line = ROUTES[rname][0]
        for (a, l), v in lam_map.items():
            if l == line and label.startswith(a.split(",")[0]):
                return v
        return np.nan
    prop["λ"] = [lam_for(a, r) for a, r in zip(prop["분석"], prop["경로"])]
    prop["누적R/λ"] = np.where(prop["λ"] < LAMBDA_OK, prop["누적R"] / prop["λ"], np.nan)
    prop.to_csv(os.path.join(OUT, "23_propagation_comparison.csv"), index=False, encoding="utf-8-sig")

    say("\n## 5. 20번 재실행 비교 — 경로 끝 구간 누적 R [95% CI] (Huber, 부트스트랩 1,000회)")
    r4 = prop[prop["분석"] == "평일 ④ 고정 21~24시 (20번 재현)"].groupby("경로").last()
    say("- 20번 재현 확인 (평일 ④ 고정 구간, 점추정): " + ", ".join(
        f"{k.split(' ')[0]} {k.split(' ')[1]} {r4.loc[k, '누적R']:.3f} (20번 {v})" for k, v in COMBO4_REPORTED.items() if k in r4.index))
    cols = [a[0] for a in analyses]
    say("| 경로 | " + " | ".join(cols) + " |")
    say("|---|" + "---|" * len(cols))
    for rname in ROUTES:
        cells = []
        for a in cols:
            g = prop[(prop["분석"] == a) & (prop["경로"] == rname)]
            cells.append("-" if g.empty else f"{g['누적R'].iloc[-1]:.3f} [{g['누적R_CI95_하'].iloc[-1]:.3f}, {g['누적R_CI95_상'].iloc[-1]:.3f}] (n={int(g['행사일수'].iloc[0])})")
        say(f"| {rname} | " + " | ".join(cells) + " |")
    say("- 물리적 정합성: 경로 끝 누적 R이 1을 넘거나 CI 하단이 1보다 큰 경우는 편향 신호다. → " + (", ".join(
        f"{a} / {r}: {g['누적R'].iloc[-1]:.2f}" for (a, r), g in prop.groupby(["분석", "경로"], sort=False) if g["누적R"].iloc[-1] > 1) or "없음"))
    say("- 표본 선택 효과: 퇴장 구간이 확인된 날만 남기면(고정 구간 그대로) 값이 바뀌는 만큼은 구간이 아니라 표본 차이다. "
        "'④ 고정(퇴장 구간 있는 날만)'과 '④ 행사별 퇴장 구간'의 차이가 순수한 구간 변경 효과다.")
    say("\n### 신호 구간 (Holm 보정, '신호 있음' = 회귀 β와 요일 맞춤 플라시보 차가 모두 유의)")
    say("| 경로 | " + " | ".join(cols) + " |")
    say("|---|" + "---|" * len(cols))
    for rname in ROUTES:
        cells = []
        for a in cols:
            g = prop[(prop["분석"] == a) & (prop["경로"] == rname)]
            s = g[g["신호판정_Holm"] == "신호 있음"]
            cells.append("-" if g.empty else (f"{len(s)}/{len(g)}, 마지막 {s['구간'].iloc[-1]}" if len(s) else f"0/{len(g)}"))
        say(f"| {rname} | " + " | ".join(cells) + " |")
    say("\n### 기점 ΔB 중앙값 (고정 vs 퇴장 구간)")
    for a in cols:
        g = prop[prop["분석"] == a].drop_duplicates("경로")
        say(f"- {a}: " + ", ".join(f"{r['경로'].split(' ')[0]} {r['경로'].split(' ')[1]} {r['ΔB_중앙값']:,.0f}명" for _, r in g.iterrows()
                                  if "반대" not in r["경로"] and "하남" not in r["경로"] and "마천" not in r["경로"]))

    say("\n## 6. ΔB 측정오차 λ = 1 − Var(노이즈)/Var(행사일 ΔB)")
    say("| 분석 | 노선 | 행사일 | λ [95% CI] | 행사일 ΔB 표준편차 | 노이즈 표준편차 | 판정 |")
    say("|---|---|---|---|---|---|---|")
    for _, r in lam.iterrows():
        if pd.isna(r.get("λ")):
            say(f"| {r['분석']} | {r['노선']} | {r['행사일수']} | 표본 부족 | | | |"); continue
        verdict = "과소추정 5% 이내 (보정 불필요)" if r["λ"] >= LAMBDA_OK else f"β/λ 보정값 병기 (×{1 / r['λ']:.3f})"
        say(f"| {r['분석']} | {r['노선']} | {int(r['행사일수'])} | {r['λ']:.3f} [{r['λ_CI95_하']:.3f}, {r['λ_CI95_상']:.3f}] | "
            f"{r['행사일 ΔB 표준편차']:,.0f} | {r['노이즈 표준편차(평균)']:,.0f} | {verdict} |")
    if prop["누적R/λ"].notna().any():
        say("- λ < 0.95인 분석의 끝 구간 누적 R/λ: " + "; ".join(
            f"{a} {r.split(' ')[0]} {r.split(' ')[1]} {g['누적R/λ'].iloc[-1]:.3f}"
            for (a, r), g in prop[prop["누적R/λ"].notna()].groupby(["분석", "경로"], sort=False)))

    figs = plot_all(ew, dd, prop, cols)
    write_report(say, lines, ew, ext, dd, res, prop, lam, exclude_wide, err, cols, figs, len(we_all) - len(we_main))


# =============================================================
# 보고서·차트
# =============================================================
def write_report(say, lines, ew, ext, dd, res, prop, lam, exclude_wide, err, cols, figs, n_we_excl):
    endR = lambda a, r: prop[(prop["분석"] == a) & (prop["경로"] == r)]
    g_all = endR(cols[0], "9호선 강남 방면(→언주)")
    g_fix = endR(cols[1], "9호선 강남 방면(→언주)")
    g_exit = endR(cols[2], "9호선 강남 방면(→언주)")
    b_fix = endR(cols[1], "5호선 방화 방면 본선(→방화)")
    b_exit = endR(cols[2], "5호선 방화 방면 본선(→방화)")
    wk_ex = endR("주말 통일×k 행사별 퇴장 구간 (메인 표본)", "9호선 강남 방면(→언주)")
    wk_b = endR("주말 통일×k 행사별 퇴장 구간 (메인 표본)", "5호선 방화 방면 본선(→방화)")
    wk_raw = endR("주말 통일(k 없음) 행사별 퇴장 구간 (참고)", "5호선 방화 방면 본선(→방화)")
    wk = ew[~ew["weekend"]]
    say("\n## 7. 결론")
    say(f"- **확정:** 평일 행사일 {len(wk)}일 중 {int(wk['signal'].sum())}일에서 비행사일 97.5 백분위를 넘는 퇴장 구간이 데이터로 확인된다. "
        f"퇴장 피크는 예정 종료 시간대 기준 중앙값 {dd['delay_bucket'].median():+.0f}시간대 뒤다.")
    if len(g_fix) and len(g_exit):
        say(f"- **확정:** 귀가 구간을 행사별 퇴장 구간으로 바꿔도 어느 경로도 관측 범위 안에서 반감하지 않는다. 평일 20번 조합 ④ 기준선에서 "
            f"같은 {int(g_exit['행사일수'].iloc[0])}일끼리 비교하면 9호선 강남 방면 언주까지 누적 R은 {g_fix['누적R'].iloc[-1]:.3f} → "
            f"{g_exit['누적R'].iloc[-1]:.3f} [{g_exit['누적R_CI95_하'].iloc[-1]:.3f}, {g_exit['누적R_CI95_상'].iloc[-1]:.3f}]로 구간 변경 효과는 작다. "
            f"20번 전체 표본({g_all['누적R'].iloc[-1]:.3f}) 대비 차이는 대부분 '퇴장 구간이 뚜렷한 날만 남는' 표본 선택 효과다.")
        say(f"- **조건부:** 5호선 방화 방면(평일 ④)은 같은 날 기준 {b_fix['누적R'].iloc[-1]:.3f} → {b_exit['누적R'].iloc[-1]:.3f} "
            f"[{b_exit['누적R_CI95_하'].iloc[-1]:.3f}, {b_exit['누적R_CI95_상'].iloc[-1]:.3f}]로 신뢰구간이 0을 포함한다. "
            f"주말(통일×k) 9호선 강남 방면은 {wk_ex['누적R'].iloc[-1]:.3f} [{wk_ex['누적R_CI95_하'].iloc[-1]:.3f}, {wk_ex['누적R_CI95_상'].iloc[-1]:.3f}], "
            f"5호선 방화 방면은 {wk_b['누적R'].iloc[-1]:.3f}이다(k 없는 통일 기준선은 {wk_raw['누적R'].iloc[-1]:.2f}로 1을 넘어 서울 전체 변동 미보정 편향).")
    say("- **확정 불가:** 1시간 집계라 퇴장 지연을 30분 단위 이하로 말할 수 없고, 개찰구 하차 기준이라 환승 이탈만큼 누적 R은 하한이다.")
    say("\n## 8. 남은 한계")
    say("- 퇴장 구간은 기점 5+9 합산 승차에서 정한다. 같은 날 여러 행사가 있으면 하나의 구간으로 합쳐진다(대표 행사 = 수용 인원 최대).")
    say("- 9호선 자료에는 24시 버킷이 없어(00시대는 다음 날 새벽으로 집계) 자정 넘는 귀가는 9호선에서 빠진다.")
    say("- 지연 예측 모델은 표본이 작다(2025 평가일수 표 참고). 확률 분포는 참고용이다.")
    say(f"- 주말 메인 분석에서 기준선 보완일 {n_we_excl}일을 뺐다(대조군 k{'·창 365일 확대' if exclude_wide else ''}). 주말 플라시보는 "
        "행사 없는 주말이 적어 평일보다 불안정하다.")
    say("- 서울 전체 변동은 기준선의 k 보정(④)으로만 다룬다. 별도 회귀항(δ)은 넣지 않았다(지시).")
    say("\n## 9. 지시와 다르게 / 지시에 없어 정한 부분")
    say("- 퇴장 구간 추정은 통일 기준선(분석용)으로 한 번만 하고, ④ 비교와 통일 기준선 비교 모두 같은 퇴장 구간을 쓴다(바뀐 요인을 구간 하나로 유지).")
    say("- 97.5 백분위 기준 분포는 같은 비교 집단(요일, 평일 공휴일은 일요일 집단)의 비행사일 중 요일별 기준선으로 계산된 날만 썼다.")
    say("- '저녁 초과 승차의 80%'는 18~24시 양(+)의 초과 승차 합 대비 비율로 정의했다. 80%를 채울 때는 임계값 아래 시간도 더 큰 쪽부터 붙였다.")
    say("- 하류 역 구간은 퇴장 구간 끝 +1시간까지(24시 버킷 상한). 퇴장 구간이 확인되지 않은 날은 행사별 구간 분석에서 빠진다(표 n 참고).")
    say("- 행사별 퇴장 구간 분석의 요일 맞춤 플라시보는, 가짜 행사일마다 같은 요일 실제 행사일의 퇴장 구간 하나를 무작위로 골라 적용했다.")
    say("- λ의 노이즈 분산은 각 행사일의 구간을 같은 요일 가짜 행사일 전체에 적용한 분산의 평균이다.")
    say(f"- 창 365일 확대 제외 판정 기준(k 보완 오차의 절반 이상)은 지시에 수치가 없어 결과를 보기 전에 정했다.")
    say("- 지연 예측의 조건부 경험 분포는 (주말 여부 × 예정 종료 시각대) 표본이 8일 미만이면 주말 여부 분포로 대체했다.")
    say("\n그림: " + ", ".join(figs))
    head = (f"# 23번 보고서 — Phase B: 데이터 기반 퇴장 시간대와 지연 모델\n\n- 실행: `python 정기세션/scripts/23_exit_window_delay.py`\n"
            f"- 걸린 시간: {time.time() - T0:.0f}초\n")
    with open(os.path.join(OUT, "23_report.md"), "w", encoding="utf-8") as f:
        f.write(head + "\n" + "\n".join(lines) + "\n")
    print(f"\n저장: outputs/23_report.md 외 ({time.time() - T0:.0f}초)")


def _mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Malgun Gothic", "Noto Sans CJK KR", "AppleGothic", "sans-serif"]
    plt.rcParams["axes.unicode_minus"] = False
    return plt


INK, MUTED, GRID, SURF = "#0b0b0b", "#52514e", "#e6e5e0", "#fcfcfb"
BLUE, ORANGE = "#2a78d6", "#eb6834"


def _style(ax, title):
    ax.set_facecolor(SURF)
    ax.set_title(title, loc="left", fontsize=10.5, color=INK)
    ax.grid(axis="y", color=GRID, linewidth=0.6, zorder=0)
    for s in ["top", "right", "left"]:
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=8.5, length=0)


def plot_all(ew, dd, prop, cols):
    plt = _mpl()
    out = []
    # 1) 퇴장 피크·구간
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.6), facecolor=SURF)
    for ax, (lab, sel), col in zip(axes, [("평일", ~ew["weekend"]), ("주말·공휴일", ew["weekend"])], [BLUE, ORANGE]):
        s = ew[sel & ew["signal"].astype(bool)].sort_values(["exit_peak_hour", "exit_start_hour"]).reset_index(drop=True)
        for i, r in s.iterrows():
            ax.plot([r["exit_start_hour"] - 0.4, r["exit_end_hour"] + 0.4], [i, i], color=col, linewidth=1.6, alpha=0.55)
            ax.plot([r["exit_peak_hour"]], [i], "o", color=INK, markersize=2.2)
        ax.set_xticks(EVENING, [f"{h}시" for h in EVENING])
        ax.set_ylabel("행사일 (피크 시간 순)", color=MUTED, fontsize=9)
        _style(ax, f"{lab}: 데이터로 찾은 퇴장 구간(선)과 피크(점), n={len(s)}")
        ax.grid(axis="x", color=GRID, linewidth=0.6)
    fig.tight_layout()
    p = os.path.join(FIG, "23_exit_windows.png"); fig.savefig(p, dpi=150, facecolor=SURF); plt.close(fig); out.append(os.path.relpath(p, ROOT))
    # 2) 지연 분포
    fig, ax = plt.subplots(figsize=(9, 4.4), facecolor=SURF)
    bins = np.arange(-2.5, 4.6, 0.5)
    for lab, sel, col in [("평일", ~dd["weekend"].astype(bool), BLUE), ("주말·공휴일", dd["weekend"].astype(bool), ORANGE)]:
        v = dd.loc[sel, "delay_hours_cont"].dropna()
        ax.hist(v, bins=bins, color=col, alpha=0.6, label=f"{lab} (n={len(v)}, 중앙값 {v.median():+.2f}시간)", zorder=2, edgecolor=SURF)
    ax.axvline(0, color=MUTED, linestyle=":", linewidth=1)
    ax.set_xlabel("퇴장 피크(시간대 중앙) - 예정 종료 (시간)  ※ 1시간 집계라 ±0.5시간 해상도", color=MUTED, fontsize=9)
    ax.set_ylabel("행사일 수", color=MUTED, fontsize=9)
    _style(ax, "예정 종료 → 실제 퇴장 피크 지연 분포 (예정 종료 출처 kopis/web)")
    ax.legend(frameon=False, fontsize=9, labelcolor=INK)
    fig.tight_layout()
    p = os.path.join(FIG, "23_delay_distribution.png"); fig.savefig(p, dpi=150, facecolor=SURF); plt.close(fig); out.append(os.path.relpath(p, ROOT))
    # 3) 누적 R 비교 (평일 ④ 고정 vs 퇴장 구간 vs 통일)
    show = [cols[1], cols[2], cols[3]]
    colors = [MUTED, BLUE, "#1baf7a"]
    rnames = list(ROUTES)
    fig, axes = plt.subplots(2, 3, figsize=(17, 9), facecolor=SURF)
    for ax, rname in zip(axes.ravel(), rnames):
        for j, (a, col) in enumerate(zip(show, colors)):
            g = prop[(prop["분석"] == a) & (prop["경로"] == rname)]
            if g.empty:
                continue
            x = np.arange(len(g) + 1) + (j - 1) * 0.08
            ax.fill_between(x, np.r_[0, g["누적R_CI95_하"]], np.r_[0, g["누적R_CI95_상"]], color=col, alpha=0.15, linewidth=0)
            ax.plot(x, np.r_[0, g["누적R"]], color=col, marker="o", markersize=4, linewidth=2, label=a)
        g = prop[(prop["분석"] == show[0]) & (prop["경로"] == rname)]
        ax.set_xticks(range(len(g) + 1), ["기점"] + list(g["구간"]), rotation=35, ha="right", fontsize=7.5)
        ax.axhline(0.5, color=MUTED, linestyle=":", linewidth=0.8)
        ax.axhline(0, color=GRID, linewidth=0.8)
        _style(ax, rname)
    axes.ravel()[0].legend(frameon=False, fontsize=7.5, loc="upper left", labelcolor=INK)
    axes.ravel()[-1].axis("off")
    fig.suptitle("평일 누적 R — 같은 행사일에서 고정 21~24시 vs 행사별 퇴장 구간 (기준선 ④ / 통일, k 없음)", x=0.01, ha="left", fontsize=13, color=INK)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    p = os.path.join(FIG, "23_cumulative_R_exit_vs_fixed.png"); fig.savefig(p, dpi=150, facecolor=SURF); plt.close(fig); out.append(os.path.relpath(p, ROOT))
    return out


if __name__ == "__main__":
    main()
