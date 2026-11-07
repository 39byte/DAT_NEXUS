# -*- coding: utf-8 -*-
"""
혼잡 전파 분석 공통 함수 (33번 리팩터링: 19·20·23·23b번에서 옮김. 계산은 원래 함수 그대로).

- 원자료 패널: load_line9_all, load_line5_all (19번), build_panel (23b번: 9호선 자정 이후 → 24시 버킷)
  sub9 원자료는 천 단위 쉼표와 날짜 오기를 고쳐 읽는다(37번, common.raw_panel.fix_sub9_dates).
- 통계: baseline_matrix, huber, boot_p, holm (20번)
- 기준선·퇴장 구간·전파·λ: load_all … lambda_ratio (23번), win_sum_all·EXCL_METHODS·MAIN_DEF (23b번)
주의: win_sum은 모듈 전역이다. 25b·23b처럼 prop.win_sum = prop.win_sum_all 로 바꾸면 같은 프로세스 안의 이후 호출에도 적용된다.
"""
import glob
import os
import re

import numpy as np
import pandas as pd

from common.baselines import METHOD_CONTROL, METHOD_DOW, METHOD_WIDE, holiday_eves, unified_baseline  # noqa: F401
from common.raw_panel import fix_sub9_dates, slot_hour
from common.routes import ORIGIN, ROUTES, SEGMENTS, seg_label, segment_codes  # noqa: F401

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RAW = os.path.join(ROOT, "data")
RAW_DIR = RAW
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
ORIGIN_LINE_OF = {v: k for k, v in ORIGIN.items()}
COMBO4_REPORTED = {"9호선 강남 방면(→언주)": 0.051, "5호선 방화 방면 본선(→방화)": 0.152}   # 20번 보고 (끝 구간 누적 R)
DELAY_CLASSES = [-1, 0, 1, 2, 3]   # 피크 버킷 − 예정 종료 버킷 (−1 이하, 0, 1, 2, 3 이상)
LAMBDA_OK = 0.95

# ---------- 19번: 원자료 패널
NINE_STD = {"올림픽공원": "올림픽공원(9)", "한성백제": "한성백제(9)", "둔촌오륜": "둔촌오륜(9)",
            "중앙보훈병원": "중앙보훈병원(9)", "송파나루": "송파나루(9)", "석촌": "석촌(9)"}
EIGHT_STD = {"올림픽공원(한국체대)": "올림픽공원(5)", "둔촌동": "둔촌동(5)", "방이": "방이(5)", "오금": "오금(5)",
             "거여": "거여(5)", "개롱": "개롱(5)", "마천": "마천(5)", "강동": "강동(5)"}


def load_line9_all():
    out = []
    for p in sorted(glob.glob(os.path.join(RAW_DIR, "sub9_*.csv"))):
        df, _ = fix_sub9_dates(pd.read_csv(p, encoding="cp949", thousands=","))
        df = df.rename(columns={"날짜": "date", "역사명": "station_raw", "구분": "kind"})
        df = df[df["date"].notna()]
        df["date"] = pd.to_datetime(df["date"])
        df["kind"] = df["kind"].map({"순승차": "승차", "순하차": "하차"})
        slots = [c for c in df.columns if re.match(r"^\d{2}시-\d{2}시$", c.replace(" ", ""))]
        m = df.melt(id_vars=["date", "역번호", "station_raw", "kind"], value_vars=slots, var_name="slot", value_name="n")
        m["hour"] = m["slot"].str.replace(" ", "").str[:2].astype(int)
        m["n"] = pd.to_numeric(m["n"], errors="coerce").fillna(0)
        out.append(m.groupby(["date", "역번호", "station_raw", "kind", "hour"], as_index=False)["n"].sum())
    p = pd.concat(out, ignore_index=True)
    p["line"] = "9호선"
    p["station"] = p["station_raw"].map(NINE_STD).fillna(p["station_raw"] + "(9)")
    return p


def load_line5_all():
    """08번 load_line18 로직 + 5호선 행만 유지 (메모리 절약, 오금 3호선 혼입 방지). 다른 노선 역명은 환승역 확인용으로 수집."""
    out, other_names = [], set()
    for p in sorted(glob.glob(os.path.join(RAW_DIR, "sub_*.csv"))):
        df = pd.read_csv(p, encoding="cp949")
        df = df.rename(columns={"수송일자": "date", "날짜": "date", "승하차구분": "kind", "구분": "kind",
                                "역명": "station_raw"})
        df = df[df["date"].notna()]
        df = df[df["date"].astype(str).str.match(r"^\d{4}-\d{2}-\d{2}$")]
        other_names |= set(zip(df["호선"], df["station_raw"].astype(str).str.split("(").str[0]))
        df = df[df["호선"] == "5호선"].copy()
        df["date"] = pd.to_datetime(df["date"])
        slots = [c for c in df.columns if slot_hour(c) is not None
                 and c not in ("연번", "date", "호선", "station_raw", "역번호", "kind")]
        m = df.melt(id_vars=["date", "역번호", "station_raw", "kind"], value_vars=slots, var_name="slot", value_name="n")
        m["hour"] = m["slot"].map(slot_hour)
        m["n"] = pd.to_numeric(m["n"], errors="coerce").fillna(0)
        out.append(m.groupby(["date", "역번호", "station_raw", "kind", "hour"], as_index=False)["n"].sum())
        del df
    p = pd.concat(out, ignore_index=True)
    p["역번호"] = p["역번호"].astype(int)
    p["line"] = "5호선"
    p["station"] = p["station_raw"].map(EIGHT_STD).fillna(p["station_raw"].str.split("(").str[0] + "(5)")
    return p, other_names


# ---------- 20번: 통계
MIN_REF = 6


def baseline_matrix(wide, group_key, ref_ok, W):
    """wide: date × hour. group_key: 날짜별 비교 집단(daytype 또는 dow). ref_ok: 참조로 쓸 수 있는 날(비행사일 등)."""
    dates, vals = wide.index, wide.to_numpy(float)
    key = group_key.reindex(dates).to_numpy()
    ok = ref_ok.reindex(dates).fillna(False).to_numpy(bool)
    dn = (dates - dates[0]).days.to_numpy()
    med = np.full_like(vals, np.nan)
    nref = np.zeros(len(dates), int)
    for i in range(len(dates)):
        s = ok & (key == key[i]) & (np.abs(dn - dn[i]) <= W)
        s[i] = False
        if s.sum() < MIN_REF:
            continue
        med[i] = np.nanmedian(vals[s], axis=0)
        nref[i] = s.sum()
    return pd.DataFrame(med, index=dates, columns=wide.columns), pd.Series(nref, index=dates)


def ols(x, y):
    X = np.column_stack([np.ones_like(x), x])
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    return coef  # (α, β)


def huber(x, y, c=1.345, iters=50):
    a, b = ols(x, y)
    for _ in range(iters):
        r = y - a - b * x
        s = np.median(np.abs(r - np.median(r))) / 0.6745
        if s <= 0:
            break
        w = np.minimum(1.0, c / np.maximum(np.abs(r / s), 1e-12))
        W = np.sqrt(w)
        X = np.column_stack([W, W * x])
        (a2, b2), *_ = np.linalg.lstsq(X, W * y, rcond=None)
        if abs(a2 - a) < 1e-8 and abs(b2 - b) < 1e-10:
            a, b = a2, b2
            break
        a, b = a2, b2
    return np.array([a, b])


def boot_p(samples, null=0.0):
    samples = np.asarray(samples)
    return min(1.0, 2 * min((samples <= null).mean(), (samples >= null).mean()))


def holm(pvals):
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        adj[i] = running
    return adj


# ---------- 23번: 기준선·퇴장 구간·지연·전파·λ


def load_all():
    p5, _ = load_line5_all()
    p9 = load_line9_all()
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
    cb, _ = baseline_matrix(ctrl, dow_key, ref_b, 140)
    k = ctrl / cb
    ex = {}
    for key, w in wides.items():
        b, _ = baseline_matrix(w, dow_key, ref_b, 140)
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
        coef = np.array([huber(x, Y[:, i])[1] for i in range(Y.shape[1])])
        idx = rng.integers(0, n, (N_BOOT, n))
        bb = np.array([[huber(x[ii], Y[ii, i])[1] for i in range(Y.shape[1])] for ii in idx])
        cum, cb = np.cumsum(coef), np.cumsum(bb, axis=1)
        dpt, dbt = placebo_diff(ex, rname, segs, ds, Y, pool, windows, mode, dow_of, rng) if pool is not None else (None, None)
        for i, seg in enumerate(segs[rname]):
            r = {"분석": label, "경로": rname, "구간번호": i + 1, "구간": seg_label(names, seg), "행사일수": n,
                 "β": coef[i], "β_CI95_하": np.percentile(bb[:, i], 2.5), "β_CI95_상": np.percentile(bb[:, i], 97.5),
                 "β_p": boot_p(bb[:, i]), "누적R": cum[i], "누적R_CI95_하": np.percentile(cb[:, i], 2.5),
                 "누적R_CI95_상": np.percentile(cb[:, i], 97.5), "ΔB_중앙값": np.median(x)}
            if dbt is not None:
                r.update({"플라시보차": dpt[i], "플라시보차_CI95_하": np.percentile(dbt[:, i], 2.5),
                          "플라시보차_CI95_상": np.percentile(dbt[:, i], 97.5), "플라시보차_p": boot_p(dbt[:, i])})
            rows.append(r)
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["β_p_Holm"] = holm(df["β_p"].to_numpy())
    a_ = (df["β_CI95_하"] > 0) | (df["β_CI95_상"] < 0)
    if "플라시보차_p" in df:
        df["플라시보차_p_Holm"] = holm(df["플라시보차_p"].fillna(1).to_numpy())
        b_ = (df["플라시보차_CI95_하"] > 0) | (df["플라시보차_CI95_상"] < 0)
        ah, bh = df["β_p_Holm"] < 0.05, df["플라시보차_p_Holm"] < 0.05
        df["신호판정_Holm"] = np.where(ah & bh, "신호 있음", np.where(ah | bh, "약한 신호", "신호 없음"))
        df["신호판정"] = np.where(a_ & b_, "신호 있음", np.where(a_ | b_, "약한 신호", "신호 없음"))
    else:
        df["신호판정_Holm"] = np.where(df["β_p_Holm"] < 0.05, "β만 유의", "신호 없음")
        df["신호판정"] = np.where(a_, "β만 유의", "신호 없음")
    return df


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


# ---------- 23b번

EXCL_METHODS = {METHOD_CONTROL, METHOD_WIDE}   # 전파 분석 메인에서 제외 (23번 판정 유지)

BIG_VENUES = {"KSPO DOME", "88잔디마당"}

MAIN_DEF = ("메인 기준선 = 같은 요일(평일 공휴일은 일요일 집단) 비행사일·공휴일 전날 제외·±140일 중앙값 "
            "(주말은 부족 시 ±365일, 그래도 부족하면 주말 통합 참조) × 대조군(1·2·3·4·6·7호선 비환승역) 하차 보정계수 k")


def win_sum_all(ex, code, kind, hours, d):
    """23번 win_sum과 같되 9호선 24시 버킷을 막지 않는다 (라벨 수정 후 9호선에도 24시가 있음)."""
    e = ex.get((code, kind))
    if e is None or d not in e.index:
        return np.nan
    hh = [h for h in hours if h in e.columns]
    if not hh:
        return np.nan
    v = e.loc[d, hh].to_numpy(float)
    return np.nan if np.isnan(v).any() else v.sum()


def build_panel(relabel_9_midnight):
    p5, _ = load_line5_all()
    p9 = load_line9_all()
    if relabel_9_midnight:   # 9호선 00~04시 → 같은 날짜 24시 버킷 (5호선 '24시이후'와 같은 정의)
        late = p9["hour"].between(0, 4)
        p9 = pd.concat([p9[~late], p9[late].assign(hour=24)])
        p9 = p9.groupby(["date", "역번호", "station_raw", "kind", "hour", "line", "station"], as_index=False)["n"].sum()
    panel = pd.concat([p5, p9], ignore_index=True)
    names = panel.drop_duplicates("역번호").set_index("역번호")["station"].to_dict()
    comb = (panel[panel["역번호"].isin([ORIGIN["5호선"], ORIGIN["9호선"]])]
            .groupby(["date", "kind", "hour"], as_index=False)["n"].sum())
    comb["역번호"], comb["station"] = "5+9", "올림픽공원(5+9)"
    return pd.concat([panel, comb], ignore_index=True), names
