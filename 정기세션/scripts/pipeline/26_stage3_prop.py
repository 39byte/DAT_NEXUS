# -*- coding: utf-8 -*-
"""
26 3-1 전파 개선 1차: 평가 틀 + 퇴장 시간대 개찰구 하차 몫 보정(T1-①) + 시간 정렬(T5)

2단계 인원 예측이 정확하다고 가정하고(그날 관측 초과 승차를 입력), 역별 개찰구 하차 예측의 오차를 잰다.
- 관측: 역 s, 시간 h의 하차 초과 = 실제 하차 − 통일 기준선(같은 요일 비행사일 ±140일 중앙값, 대칭 창) × 대조군 k (21번 survey_excess와 같은 정의)
- 예측(현재 방식): 올림픽공원(5+9) 관측 초과 승차 × 노선 몫(share9, 31번) × 역 개찰구 하차 비율(Params.point gate, 9일 OD) — 승차 시각 = 하차 시각
- S2: 하차 몫 보정 H0~H3 (개발 2023~2024 행사일 하루 빼기), S3: 시간 정렬 T0/T1, 2025-01~09 검증은 마지막에 한 번.
입력: data/sub_*.csv, sub9_*.csv(2025-09-30까지만 사용), panel_all_v2.parquet, 31_station_flows_by_day.csv, 39_exit_ratio_comparison.csv, 시각표 20230119판
산출: outputs/26_*  (중간 결과 outputs/26_cache/*.parquet)
실행: python 정기세션/scripts/pipeline/26_stage3_prop.py [--rebuild]
"""
import glob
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
from common.baselines import METHOD_CONTROL, holiday_eves, unified_baseline  # noqa: E402
from common.control import control_series  # noqa: E402
from common.network import load_timetable, norm_name  # noqa: E402
from common.pipeline import DAYCODE, P_EXPRESS, TT23, Params  # noqa: E402
from common.raw_panel import load_line18, load_line9  # noqa: E402

warnings.filterwarnings("ignore", category=RuntimeWarning)
OUT, PROC, FIG = paths.OUT, paths.PROC, paths.FIG
CACHE = os.path.join(OUT, "26_cache")
START, DEV_END, END = pd.Timestamp("2023-01-01"), pd.Timestamp("2024-12-31"), pd.Timestamp("2025-09-30")
SEED, NB = 42, 1000
WIN = {"평일": [21, 22, 23], "주말": [19, 20, 21, 22]}            # 퇴장 시간대(승차 기준, 24번과 같음)
EVAL = {"평일": [21, 22, 23, 24], "주말": [19, 20, 21, 22, 23, 24]}  # 하차 평가: 시작 ~ 다음 날 01:00(24 = 24시 이후 버킷)
HOURS = list(range(17, 25))
K_POOL = 5
ORDER = ["H0", "H2", "H1", "H3"]          # 단순한 순서
LOG = []


def say(s=""):
    print(s, flush=True)
    LOG.append(s)


def g_of(daytype):
    return "평일" if daytype == "평일" else "주말"


# ---------------------------------------------------------------- S0/S1-1 패널
def corridor(params):
    """관심 구간 역: (호선, 경로, 순서, 역). Params.links의 도착역 = 그 경로에서 내리는 역."""
    rows = []
    for _, r in params.links.iterrows():
        rows.append({"호선": r["호선"], "경로": r["경로"], "순서": int(r["순서"]), "역": r["도착역"]})
    return pd.DataFrame(rows).drop_duplicates(["호선", "역"]).reset_index(drop=True)


def name_map(cor):
    """역 이름 대응표: 표준 역명 → 원자료 파일·호선·원자료 역명."""
    raw5 = set()
    for p in sorted(glob.glob(os.path.join(paths.DATA, "sub_*.csv"))):
        d = pd.read_csv(p, encoding="cp949", usecols=["호선", "역명"])
        raw5 |= set(d.loc[d["호선"] == "5호선", "역명"].dropna())
    raw9 = set()
    for p in sorted(glob.glob(os.path.join(paths.DATA, "sub9_*.csv"))):
        raw9 |= set(pd.read_csv(p, encoding="cp949", usecols=["역사명"])["역사명"].dropna())
    rows = []
    for _, r in cor.iterrows():
        if r["호선"] == "5":
            m = sorted(x for x in raw5 if norm_name(x) == r["역"])
            rows.append({**r, "원자료": "sub_*.csv (5호선 행)", "원자료_역명": m[0] if m else "", "관측": bool(m)})
        else:
            m = sorted(x for x in raw9 if norm_name(x) == r["역"])
            rows.append({**r, "원자료": "sub9_*.csv", "원자료_역명": m[0] if m else "", "관측": bool(m),
                         })
    t = pd.DataFrame(rows)
    t["키"] = t["역"] + "(" + t["호선"] + ")"
    return t


def build_panel(nm):
    """관심 구간 역 승차·하차, 2023-01-01~2025-09-30. 9호선 '00시-01시'는 전날 24(24시 이후)로 옮긴다."""
    ok = nm[nm["관측"]]
    w5 = {r["키"]: ("5호선", r["원자료_역명"]) for _, r in ok[ok["호선"] == "5"].iterrows()}
    w9 = {r["키"]: r["원자료_역명"] for _, r in ok[ok["호선"] == "9"].iterrows()}
    p5 = load_line18(paths.DATA, w5)
    p9 = load_line9(paths.DATA, w9)
    p5 = p5[(p5["date"] >= START) & (p5["date"] <= END)]
    p9 = p9[(p9["date"] >= START) & (p9["date"] <= END)]
    z = p9[p9["hour"] == 0].copy()
    z["date"] = z["date"] - pd.Timedelta(days=1)
    z["hour"] = 24
    p9 = pd.concat([p9[p9["hour"] != 0], z[z["date"] >= START]], ignore_index=True)
    pan = pd.concat([p5, p9], ignore_index=True)
    return pan[pan["hour"].isin(HOURS)].reset_index(drop=True)


def excess_all(pan, cal, base_events):
    """역 × 승하차 × 날짜 × 시간 초과 = 실제 − 기준선 × k (21번 survey_excess와 같은 정의, 하차 대조군 k)."""
    ctrl, _, _ = control_series(paths.DATA, kind="하차")
    ctrl = ctrl[(ctrl.index >= START) & (ctrl.index <= END)]
    ctrl = ctrl[[h for h in HOURS if h in ctrl.columns]]
    cl = ctrl.stack().reset_index()
    cl.columns = ["date", "hour", "n"]
    cb = unified_baseline(cl.assign(station="대조군", kind="하차"), cal, base_events, "대조군", "하차", mode="symmetric", control=ctrl)
    k = ctrl / cb.pivot_table(index="date", columns="hour", values="baseline_n", aggfunc="first").reindex(index=ctrl.index, columns=ctrl.columns)
    ks = k.stack()
    ks.index.names = ["date", "hour"]
    ks = ks.rename("k").reset_index()
    out = []
    for (st, kind), _ in pan.groupby(["station", "kind"]):
        u = unified_baseline(pan, cal, base_events, st, kind, mode="symmetric", control=ctrl)
        u = u.merge(ks, on=["date", "hour"], how="left")
        u.loc[u["baseline_method"] == METHOD_CONTROL, "k"] = 1.0
        u["exc"] = u["actual_n"] - u["baseline_n"] * u["k"]
        out.append(u.assign(station=st, kind=kind)[["station", "kind", "date", "hour", "actual_n", "baseline_n", "k", "baseline_method", "exc"]])
    return pd.concat(out, ignore_index=True)


def origin_excess(cal, base_events):
    panel = pd.read_parquet(os.path.join(PROC, "panel_all_v2.parquet"))
    panel = panel[(panel["date"] >= START) & (panel["date"] <= END) & (panel["station"] == "올림픽공원(5+9)") & panel["hour"].isin(HOURS)]
    return excess_all(panel, cal, base_events)


# ---------------------------------------------------------------- 시간 정렬 τ
def tau_table(stations):
    """올림픽공원 출발(퇴장 시간대) 열차의 역 s 도착까지 소요(분) 중앙값, 요일유형 × 호선 × 역 × 급행여부."""
    tt = load_timetable(TT23)
    tt["ta"] = tt["arr"].fillna(tt["t"])
    rec = []
    for g, dc in DAYCODE.items():
        x = tt[(tt["주중주말"] == dc) & tt["호선"].isin(["5", "9"]) & tt["t"].notna()]
        for (line, code, d), grp in x.groupby(["호선", "열차코드", "방향"], sort=False):
            o = grp[grp["역명"] == "올림픽공원"]
            if o.empty:
                continue
            t0 = float(o["t"].iloc[0])
            h0 = int(t0 // 3600)
            h0 = 24 if h0 == 0 else h0
            if h0 not in WIN[g]:
                continue
            ex = o["급행여부"].iloc[0]
            dt = (grp["ta"].to_numpy(float) - t0) % 86400
            for st, v in zip(grp["역명"], dt):
                if 0 < v <= 5400 and (line, st) in stations:
                    rec.append({"요일유형": g, "호선": line, "역": st, "급행여부": ex, "열차코드": code, "분": v / 60})
    r = pd.DataFrame(rec).drop_duplicates(["요일유형", "호선", "역", "급행여부", "열차코드"])
    return r.groupby(["요일유형", "호선", "역", "급행여부"])["분"].agg(["median", "count"]).reset_index()


def shift_weights(tau, g, line, st):
    """τ 혼합(급행 정차역: 급행 p, 완행 1−p) → {지연 시간(정수 h): 몫}. 시간 안 균등 분포 가정."""
    t = tau[(tau["요일유형"] == g) & (tau["호선"] == line) & (tau["역"] == st)].set_index("급행여부")["median"]
    if t.empty:
        return {0: 1.0}
    mix = [(1.0, t.get("0", t.iloc[0]))]
    if line == "9" and "1" in t.index and "0" in t.index:
        p = P_EXPRESS[g]
        mix = [(p, t["1"]), (1 - p, t["0"])]
    w = {}
    for a, m in mix:
        n, r = int(m // 60), (m / 60) % 1
        w[n] = w.get(n, 0) + a * (1 - r)
        w[n + 1] = w.get(n + 1, 0) + a * r
    return w


# ---------------------------------------------------------------- 지표
def day_aggr(df):
    """df: date, g, key, hour, obs, pred (평가 가능 역·평가 시간만). 날짜별 합계 묶음."""
    s = df.groupby(["date", "g", "key"]).agg(so=("obs", "sum"), sp=("pred", "sum")).reset_index()
    s["aw"] = (s["sp"] - s["so"]).abs()
    df = df.assign(ah=(df["pred"] - df["obs"]).abs())
    pk = df.loc[df.groupby(["date", "key"])["obs"].idxmax(), ["date", "key", "hour"]].rename(columns={"hour": "ho"})
    pp = df.loc[df.groupby(["date", "key"])["pred"].idxmax(), ["date", "key", "hour"]].rename(columns={"hour": "hp"})
    pk = pk.merge(pp, on=["date", "key"])
    pk["m"] = (pk["ho"] == pk["hp"]).astype(float)
    a = s.groupby(["date", "g"]).agg(so=("so", "sum"), sp=("sp", "sum"), aw=("aw", "sum"), n=("key", "size")).reset_index()
    a = a.merge(df.groupby("date").agg(ah=("ah", "sum"), oh=("obs", "sum")).reset_index(), on="date")
    return a.merge(pk.groupby("date").agg(pm=("m", "sum")).reset_index(), on="date")


def metr(a):
    so = a["so"].sum()
    return {"합 비율": a["sp"].sum() / so, "WAPE": a["aw"].sum() / so, "시간별 WAPE": a["ah"].sum() / a["oh"].sum(),
            "피크 일치율": a["pm"].sum() / a["n"].sum()}


class Res(dict):
    def __missing__(self, k):
        return (np.nan, np.nan, np.nan)


def metrics(df, seed=SEED):
    """전체·평일·주말 지표와 날짜 부트스트랩 95% 구간."""
    a = day_aggr(df)
    rng = np.random.default_rng(seed)
    res = Res()
    for grp, x in [("전체", a), ("평일", a[a["g"] == "평일"]), ("주말", a[a["g"] == "주말"])]:
        if x.empty:
            continue
        pt = metr(x)
        bs = [metr(x.iloc[rng.integers(0, len(x), len(x))]) for _ in range(NB)]
        for m, v in pt.items():
            b = np.array([q[m] for q in bs])
            res[(grp, m)] = (v, np.nanpercentile(b, 2.5), np.nanpercentile(b, 97.5))
        res[(grp, "행사일 수")] = (len(x), np.nan, np.nan)
    return res


def fmt(res, grp, m, pct=False):
    v, lo, hi = res.get((grp, m), (np.nan, np.nan, np.nan))
    if pd.isna(v):
        return "평가 불가"
    if m == "행사일 수":
        return f"{int(v)}"
    f = (lambda z: f"{z * 100:.1f}%") if pct else (lambda z: f"{z:.3f}")
    return f"{f(v)} [{f(lo)}~{f(hi)}]"


# ---------------------------------------------------------------- 예측
def predict(ev, E, share, gate, keys, tau=None, rho=None):
    """ev: 평가 대상 행사일 표(date, g). E: {(date, hour): 초과 승차}. 반환 date, g, key, hour, pred."""
    rows = []
    for _, d in ev.iterrows():
        g, day = d["g"], d["date"]
        for key, line, rname, st in keys:
            r = gate.get((g, rname, st))
            if r is None:
                continue
            sh = share[g] if line == "9" else 1 - share[g]
            rh = 1.0 if rho is None else rho.get((g, key), 1.0)
            base = {h: E.get((day, h), np.nan) * sh * r * rh for h in WIN[g]}
            out = {h: 0.0 for h in EVAL[g]}
            if tau is None:
                for h, v in base.items():
                    out[h] += v
            else:
                w = tau[(g, line, st)]
                for h, v in base.items():
                    for lag, a in w.items():
                        if h + lag in out:
                            out[h + lag] += v * a
            for h, v in out.items():
                rows.append((day, g, key, h, v))
    return pd.DataFrame(rows, columns=["date", "g", "key", "hour", "pred"])


def join(pred, obs, evaluable):
    d = pred.merge(obs, on=["date", "key", "hour"], how="left")
    d = d[[(g, k) in evaluable for g, k in zip(d["g"], d["key"])]]
    return d.dropna(subset=["obs", "pred"])


def window_sums(d):
    return d.groupby(["date", "g", "key"]).agg(so=("obs", "sum"), sp=("pred", "sum")).reset_index()


def est_rho(ws, hname, evaluable):
    """ws: 개발일 창 합(H0 예측). 반환 {(g, key): ρ}."""
    rho = {}
    if hname == "H0":
        return rho
    for g, x in ws.groupby("g"):
        common = max(x["so"].sum() / x["sp"].sum(), 0.0)
        for key, y in x.groupby("key"):
            rs = max(y["so"].sum() / y["sp"].sum(), 0.0) if y["sp"].sum() > 0 else common
            n = y["date"].nunique()
            rho[(g, key)] = {"H1": rs, "H2": common, "H3": (n * rs + K_POOL * common) / (n + K_POOL)}[hname]
    return rho


def loo(ev_dev, E, share, gate, keys, obs, evaluable, hname, tau=None):
    """개발 행사일 하루 빼기: ρ는 빠진 날을 뺀 같은 요일유형 개발일에서 추정."""
    base = join(predict(ev_dev, E, share, gate, keys, tau=tau), obs, evaluable)
    if hname == "H0":
        return base, {}
    ws = window_sums(base)
    parts = []
    for day, x in base.groupby("date"):
        rho = est_rho(ws[ws["date"] != day], hname, evaluable)
        x = x.copy()
        x["pred"] = x["pred"] * [rho.get((g, k), 1.0) for g, k in zip(x["g"], x["key"])]
        parts.append(x)
    return pd.concat(parts, ignore_index=True), est_rho(ws, hname, evaluable)


# ---------------------------------------------------------------- P2
def p2():
    fl = pd.read_csv(os.path.join(OUT, "31_station_flows_by_day.csv"), parse_dates=["date"])
    c39 = pd.read_csv(os.path.join(OUT, "39_exit_ratio_comparison.csv"))
    fl["x"] = fl["개찰구_하차"] + fl["환승_이탈"]
    keys = c39[["경로", "요일유형", "역"]].drop_duplicates()
    s = fl.merge(keys, on=["경로", "요일유형", "역"])
    st = s[s["용도"] == "구조"]
    rng = np.random.default_rng(SEED)
    out, rows = {}, []
    for g, x in st.groupby("요일유형"):
        days = sorted(x["date"].unique())
        W = x.groupby(["경로", "역"]).apply(lambda y: max(y["x"].sum() / y["기점노선_초과E"].sum(), 0.0))
        per = []
        for d in days:
            rest, one = x[x["date"] != d], x[x["date"] == d]
            r_rest = rest.groupby(["경로", "역"]).apply(lambda y: y["x"].sum() / y["기점노선_초과E"].sum())
            r_one = one.set_index(["경로", "역"]).apply(lambda y: y["x"] / y["기점노선_초과E"], axis=1)
            e = (r_rest - r_one.reindex(r_rest.index)).abs()
            per.append((d, float((e * W.reindex(e.index)).sum() / W.reindex(e.index).sum())))
            for (rr, ss), v in e.items():
                rows.append({"요일유형": g, "빠진 날": d, "경로": rr, "역": ss, "절대오차": v, "가중치": W[(rr, ss)]})
        v = np.array([p for _, p in per])
        bs = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(NB)]
        out[g] = (v.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5), len(v))
    allv = np.array([r for r in pd.DataFrame(rows).groupby(["요일유형", "빠진 날"]).apply(lambda y: (y["절대오차"] * y["가중치"]).sum() / y["가중치"].sum())])
    bs = [allv[rng.integers(0, len(allv), len(allv))].mean() for _ in range(NB)]
    out["전체"] = (allv.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5), len(allv))
    # 2025 확인: 9일 부트스트랩 95% 구간 안 비율. (가) 39번 값 재현(6일, 기존 산출의 확인_2025_비율) (나) 2025-09까지 4일만
    ci, rep, cur = [], 0, 0
    ck = s[(s["용도"] == "확인") & (s["date"] <= END)]
    for (rr, g, ss), y in st.groupby(["경로", "요일유형", "역"]):
        days = sorted(y["date"].unique())
        yy = y.set_index("date")
        b = []
        for _ in range(NB):
            pick = rng.choice(days, len(days))
            b.append(yy.loc[pick, "x"].sum() / yy.loc[pick, "기점노선_초과E"].sum())
        lo, hi = np.percentile(b, [2.5, 97.5])
        r6 = c39.loc[(c39["경로"] == rr) & (c39["요일유형"] == g) & (c39["역"] == ss), "확인_2025_비율"].iloc[0]
        z = ck[(ck["경로"] == rr) & (ck["요일유형"] == g) & (ck["역"] == ss)]
        r4 = z["x"].sum() / z["기점노선_초과E"].sum() if len(z) else np.nan
        ci.append({"경로": rr, "요일유형": g, "역": ss, "CI_하": lo, "CI_상": hi, "2025_6일(39번)": r6, "2025_09까지": r4,
                   "6일_안": lo <= r6 <= hi, "09까지_안": lo <= r4 <= hi, "39번_판정": bool(c39.loc[(c39["경로"] == rr) & (c39["요일유형"] == g) & (c39["역"] == ss), "확인_행사일CI_안"].iloc[0])})
    ci = pd.DataFrame(ci)
    ck_days = sorted(ck["date"].dt.strftime("%Y-%m-%d").unique())
    return out, pd.DataFrame(rows), ci, ck_days


# ---------------------------------------------------------------- 그림
def plot(dfs, labels, top, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = ["AppleGothic"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, ax = plt.subplots(2, 4, figsize=(15, 6.5), sharex=False)
    for i, g in enumerate(["평일", "주말"]):
        for j in range(len(top[g][:4]), 4):
            ax[i, j].axis("off")
            if j == 0:
                ax[i, j].text(0.5, 0.5, f"{g}: 평가 가능 역 없음", ha="center", va="center", fontsize=12, transform=ax[i, j].transAxes)
        for j, key in enumerate(top[g][:4]):
            a = ax[i, j]
            o = dfs[0][(dfs[0]["g"] == g) & (dfs[0]["key"] == key)].groupby("hour")["obs"].mean()
            a.plot(o.index, o.values, "k-o", lw=2, label="관측 하차 초과")
            for df, lb, st in zip(dfs, labels, ["--", "-"]):
                p = df[(df["g"] == g) & (df["key"] == key)].groupby("hour")["pred"].mean()
                a.plot(p.index, p.values, st, marker="s", label=lb)
            a.axhline(0, color="#999", lw=0.6)
            a.set_title(f"{g} {key}", fontsize=10)
            a.set_xticks(EVAL[g])
            a.set_xticklabels([f"{h}시" for h in EVAL[g]], fontsize=8)
            if j == 0:
                a.set_ylabel("명/시 (행사일 평균)")
    ax[0, 0].legend(fontsize=8)
    fig.suptitle("역별 개찰구 하차 초과: 관측 vs 예측 (개발 2023~2024 행사일 평균, 하루 빼기 예측)", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------- main
def main():
    t0 = time.time()
    os.makedirs(CACHE, exist_ok=True)
    os.makedirs(FIG, exist_ok=True)
    rebuild = "--rebuild" in sys.argv
    params = Params(n_boot=10)
    cal = pd.read_csv(os.path.join(PROC, "calendar.csv"), parse_dates=["date"])
    cal = cal[(cal["date"] >= START) & (cal["date"] <= END)].reset_index(drop=True)
    evt = pd.read_csv(os.path.join(PROC, "events_all_v2.csv"), parse_dates=["date"])
    exd = pd.read_csv(os.path.join(PROC, "excluded_dates.csv"), parse_dates=["date"])
    base_events = pd.DatetimeIndex(sorted(set(evt["date"]) | set(exd["date"])))

    cor = corridor(params)
    nm_p = os.path.join(CACHE, "names.parquet")
    if rebuild or not os.path.exists(nm_p):
        name_map(cor).to_parquet(nm_p)
    nm = pd.read_parquet(nm_p)
    nm.drop(columns=["관측"]).assign(관측=nm["관측"].map({True: "있음", False: "원자료 없음"})).to_csv(
        os.path.join(OUT, "26_station_map.csv"), index=False, encoding="utf-8-sig")

    ex_p = os.path.join(CACHE, "excess.parquet")
    if rebuild or not os.path.exists(ex_p):
        pan = build_panel(nm)
        pan.to_parquet(os.path.join(CACHE, "panel.parquet"))
        x = pd.concat([excess_all(pan, cal, base_events), origin_excess(cal, base_events)], ignore_index=True)
        x.to_parquet(ex_p)
    X = pd.read_parquet(ex_p)
    say(f"패널·초과 준비 {time.time() - t0:.0f}초")

    # 기점 입력
    o = X[(X["station"] == "올림픽공원(5+9)") & (X["kind"] == "승차")]
    E = {(d, h): v for d, h, v in zip(o["date"], o["hour"], o["exc"])}
    share = {g: params.point[g]["share9"] for g in ["평일", "주말"]}
    gate = {}
    for g in ["평일", "주말"]:
        for kk, v in params.point[g].items():
            if isinstance(kk, tuple) and kk[0] == "gate":
                gate[(g, kk[1], kk[2])] = v
    obs_st = nm[nm["관측"]]
    keys = [(r["키"], r["호선"], r["경로"], r["역"]) for _, r in obs_st.iterrows()]
    al = X[(X["kind"] == "하차") & X["station"].isin(obs_st["키"])].rename(columns={"station": "key", "exc": "obs"})[["key", "date", "hour", "obs"]]

    # 행사일
    c = cal.set_index("date")
    eve = holiday_eves(cal)
    hol = c["is_holiday"].astype(bool) | (c["dow"] >= 5)
    e = evt[(evt["date"] >= START) & (evt["date"] <= END)]
    n0 = e["date"].nunique()
    drop_c = set(e.loc[e["confidence"] == "C", "date"]) - set(e.loc[e["confidence"] != "C", "date"])
    drop_x = set(e["date"]) & set(exd["date"])
    drop_late = set(e.loc[e["전파분석_제외"].astype(bool), "date"])
    days = sorted(set(e["date"]) - drop_c - drop_x - drop_late)
    ev = pd.DataFrame({"date": days})
    ev["g"] = [g_of(c.loc[d, "daytype"]) for d in ev["date"]]
    ok_in = [all(pd.notna(E.get((d, h), np.nan)) for h in WIN[g]) for d, g in zip(ev["date"], ev["g"])]
    drop_in = int((~np.array(ok_in)).sum())
    ev = ev[ok_in].reset_index(drop=True)
    ev["공휴일 전날"] = [bool(eve.get(d, False)) for d in ev["date"]]
    ev["연휴 중앙일"] = [bool(c.loc[d, "is_holiday"]) and bool(hol.get(d - pd.Timedelta(days=1), False)) and bool(hol.get(d + pd.Timedelta(days=1), False)) for d in ev["date"]]
    ev["기간"] = np.where(ev["date"] <= DEV_END, "개발", "검증")
    ev.to_csv(os.path.join(OUT, "26_event_days.csv"), index=False, encoding="utf-8-sig")
    ev_dev, ev_val = ev[ev["기간"] == "개발"].reset_index(drop=True), ev[ev["기간"] == "검증"].reset_index(drop=True)
    say(f"행사일 {n0} → 신뢰도 C만 {len(drop_c)}·제외 목록 {len(drop_x)}·심야 {len(drop_late)}·입력 결측 {drop_in} 제외 → 개발 {len(ev_dev)}(평일 {sum(ev_dev.g == '평일')}) / 검증 {len(ev_val)}(평일 {sum(ev_val.g == '평일')})")

    # 평가 가능 역 (개발 기간 고정)
    rng = np.random.default_rng(SEED)
    non = cal[(cal["date"] <= DEV_END) & ~cal["date"].isin(base_events)].copy()
    non = non[~non["date"].map(lambda d: bool(eve.get(d, False)))]
    non["g"] = non["daytype"].map(g_of)
    plc = {g: list(rng.choice(non.loc[non["g"] == g, "date"].to_numpy(), 20, replace=False)) for g in ["평일", "주말"]}
    rows = []
    for key in obs_st["키"]:
        a = al[al["key"] == key]
        for g in ["평일", "주말"]:
            aa = a[a["hour"].isin(EVAL[g])]
            sp = aa[aa["date"].isin(plc[g])].groupby("date")["obs"].sum(min_count=len(EVAL[g]))
            se = aa[aa["date"].isin(ev_dev.loc[ev_dev["g"] == g, "date"])].groupby("date")["obs"].sum(min_count=len(EVAL[g]))
            mad = float(np.nanmedian(np.abs(sp - np.nanmedian(sp))))
            med = float(np.nanmedian(se))
            sa = aa[aa["date"].isin(non.loc[non["g"] == g, "date"])].groupby("date")["obs"].sum(min_count=len(EVAL[g]))
            mad_all = float(np.nanmedian(np.abs(sa - np.nanmedian(sa))))
            rows.append({"역": key, "요일유형": g, "행사일 창 합 초과 중앙값": med, "플라시보 MAD": mad, "비": med / mad if mad > 0 else np.nan,
                         "평가 가능": bool(mad > 0 and med >= 2 * mad), "행사일 수": int(se.notna().sum()),
                         "참고: 비행사일 전체 MAD": mad_all, "참고: 전체 MAD 기준 평가 가능": bool(mad_all > 0 and med >= 2 * mad_all), "참고: 비행사일 수": int(sa.notna().sum())})
    ev_t = pd.DataFrame(rows)
    ev_t.to_csv(os.path.join(OUT, "26_evaluable.csv"), index=False, encoding="utf-8-sig")
    evaluable = {(r["요일유형"], r["역"]) for _, r in ev_t.iterrows() if r["평가 가능"]}
    say(f"평가 가능 (역, 요일) {len(evaluable)} / {len(ev_t)}")

    # 9호선 24시(다음 날 00시) 점검: 행사일 vs 비행사일 평균 하차
    chk = al[(al["hour"] == 24) & al["key"].str.endswith("(9)")]
    chk_ev = chk[chk["date"].isin(ev_dev["date"])]["obs"].mean()
    chk_non = chk[chk["date"].isin(plc["평일"] + plc["주말"])]["obs"].mean()

    # S1 기준선 점수 (H0·T0)
    taus = tau_table({(r["호선"], r["역"]) for _, r in obs_st.iterrows()})
    taus.to_csv(os.path.join(OUT, "26_tau.csv"), index=False, encoding="utf-8-sig")
    tau = {(g, line, st): shift_weights(taus, g, line, st) for g in ["평일", "주말"] for _, line, _, st in keys}

    base_dev = join(predict(ev_dev, E, share, gate, keys), al, evaluable)
    m_base = metrics(base_dev)
    P2, p2rows, p2ci, ck_days = p2()
    p2rows.to_csv(os.path.join(OUT, "26_p2_loo.csv"), index=False, encoding="utf-8-sig")
    p2ci.to_csv(os.path.join(OUT, "26_p2_2025.csv"), index=False, encoding="utf-8-sig")

    # S2 후보 (T0, 하루 빼기)
    S2, loo_df, rho_full = {}, {}, {}
    for h in ["H0", "H1", "H2", "H3"]:
        d, rf = loo(ev_dev, E, share, gate, keys, al, evaluable, h)
        loo_df[h], rho_full[h], S2[h] = d, rf, metrics(d)
    w0 = S2["H0"][("전체", "WAPE")][0]
    b0 = abs(S2["H0"][("전체", "합 비율")][0] - 1)
    passed = {}
    for h in ["H1", "H2", "H3"]:
        m = S2[h]
        c1 = m[("전체", "WAPE")][0] <= 0.95 * w0
        c2 = abs(m[("전체", "합 비율")][0] - 1) < b0
        c3 = all(m[(g, "WAPE")][0] <= 1.05 * S2["H0"][(g, "WAPE")][0] for g in ["평일", "주말"] if (g, "WAPE") in S2["H0"])
        passed[h] = (c1, c2, c3)
    ok = [h for h in ["H1", "H2", "H3"] if all(passed[h])]
    if ok:
        best = min(ok, key=lambda h: S2[h][("전체", "WAPE")][0])
        near = [h for h in ok if S2[h][("전체", "WAPE")][0] <= S2[best][("전체", "WAPE")][0] * 1.02]
        H = min(near, key=ORDER.index)
    else:
        H = "H0"
    say(f"S2 채택 {H}: " + ", ".join(f"{h} WAPE {S2[h][('전체', 'WAPE')][0]:.3f} 비 {S2[h][('전체', '합 비율')][0]:.3f}" for h in S2))

    # S3 조합 (H0/H선택 × T0/T1)
    combos = {}
    for h in sorted({"H0", H}, key=ORDER.index):
        for tn in ["T0", "T1"]:
            d, rf = loo(ev_dev, E, share, gate, keys, al, evaluable, h, tau=tau if tn == "T1" else None)
            combos[(h, tn)] = (metrics(d), d, rf)
    m0, m1 = combos[(H, "T0")][0], combos[(H, "T1")][0]
    t_ok = (m1[("전체", "시간별 WAPE")][0] <= 0.95 * m0[("전체", "시간별 WAPE")][0],
            m1[("전체", "WAPE")][0] <= m0[("전체", "WAPE")][0],
            abs(m1[("전체", "합 비율")][0] - 1) <= abs(m0[("전체", "합 비율")][0] - 1))
    T = "T1" if all(t_ok) else "T0"
    say(f"S3 채택 {T}: 시간별 WAPE {m0[('전체', '시간별 WAPE')][0]:.3f} → {m1[('전체', '시간별 WAPE')][0]:.3f}")

    # 보존: 줄어든 개찰구 하차는 열차에 남음(링크 하중 이월량, 혼잡도 계산 안 함)
    rho_sel = combos[(H, T)][2]
    carry = []
    if rho_sel:
        bd = predict(ev_dev, E, share, gate, keys, tau=tau if T == "T1" else None)
        bd = bd[bd["hour"].isin(sum(EVAL.values(), []))]
        for (g, key), x in bd.groupby(["g", "key"]):
            r = rho_sel.get((g, key))
            if r is None:
                continue
            sm = x.groupby("date")["pred"].sum().mean()
            carry.append({"요일유형": g, "역": key, "ρ": r, "현재 하차 예측(명/행사일)": sm, "열차에 남는 인원(명/행사일)": sm * (1 - r)})
    carry = pd.DataFrame(carry)
    carry.to_csv(os.path.join(OUT, "26_rho_carry.csv"), index=False, encoding="utf-8-sig")

    # 2025 검증 (한 번): 기준선 H0T0 vs 최종 H·T, ρ는 개발 전체에서
    def val(h, tn):
        tt_ = tau if tn == "T1" else None
        dv = join(predict(ev_val, E, share, gate, keys, tau=tt_), al, evaluable)
        if h != "H0":
            ws = window_sums(join(predict(ev_dev, E, share, gate, keys, tau=tt_), al, evaluable))
            rho = est_rho(ws, h, evaluable)
            dv["pred"] = dv["pred"] * [rho.get((g, k), 1.0) for g, k in zip(dv["g"], dv["key"])]
        return metrics(dv), dv
    v_base, _ = val("H0", "T0")
    v_fin, _ = val(H, T) if (H, T) != ("H0", "T0") else (v_base, None)

    # 저장
    rows = []
    for name, m in [("기준선 개발(H0·T0)", m_base)] + [(f"S2 {h} (T0, LOO)", S2[h]) for h in S2] + \
            [(f"S3 {h}·{tn} (LOO)", combos[(h, tn)][0]) for h, tn in combos] + [("2025 검증 H0·T0", v_base), (f"2025 검증 {H}·{T}", v_fin)]:
        for (grp, mm), (v, lo, hi) in m.items():
            rows.append({"모형": name, "집단": grp, "지표": mm, "값": v, "CI_하": lo, "CI_상": hi})
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "26_metrics.csv"), index=False, encoding="utf-8-sig")
    st_rows = []
    fin_d = combos[(H, T)][1]
    for (g, key), x in base_dev.groupby(["g", "key"]):
        y = fin_d[(fin_d["g"] == g) & (fin_d["key"] == key)]
        so = x.groupby("date")["obs"].sum()
        st_rows.append({"요일유형": g, "역": key, "행사일 수": len(so), "관측 창 합(평균)": so.mean(), "현재 예측 창 합(평균)": x.groupby("date")["pred"].sum().mean(),
                        "최종 예측 창 합(평균)": y.groupby("date")["pred"].sum().mean(), "현재 비율": x["pred"].sum() / x["obs"].sum(),
                        "최종 비율": y["pred"].sum() / y["obs"].sum()})
    st_t = pd.DataFrame(st_rows).sort_values(["요일유형", "관측 창 합(평균)"], ascending=[True, False])
    st_t.to_csv(os.path.join(OUT, "26_station_dev.csv"), index=False, encoding="utf-8-sig")
    top = {g: st_t[st_t["요일유형"] == g]["역"].tolist() for g in ["평일", "주말"]}
    plot([base_dev, fin_d], ["현재 방식(H0·T0)", f"최종({H}·{T}, 하루 빼기)"], top, os.path.join(FIG, "26_profiles.png"))

    report(locals())
    say(f"끝 {time.time() - t0:.0f}초")


def report(L):
    m_base, S2, combos, H, T = L["m_base"], L["S2"], L["combos"], L["H"], L["T"]
    P2, p2ci, ck_days = L["P2"], L["p2ci"], L["ck_days"]
    ev_dev, ev_val, ev_t, nm, taus = L["ev_dev"], L["ev_val"], L["ev_t"], L["nm"], L["taus"]
    v_base, v_fin, passed, t_ok = L["v_base"], L["v_fin"], L["passed"], L["t_ok"]
    W = []
    w = W.append
    ev_ok = ev_t[ev_t["평가 가능"]]
    noise = ev_t[~ev_t["평가 가능"]]
    no_raw = nm[~nm["관측"]]["역"].tolist()

    def row(name, m, grp):
        return (f"| {name} | {grp} | {fmt(m, grp, '행사일 수')} | {fmt(m, grp, '합 비율')} | {fmt(m, grp, 'WAPE', True)} | "
                f"{fmt(m, grp, '시간별 WAPE', True)} | {fmt(m, grp, '피크 일치율', True)} |")
    hdr = "| 모형 | 집단 | 행사일 | (a) 합 비율 예측÷관측 | (b) WAPE | (c) 시간별 WAPE | 피크 시간 일치 |\n|---|---|---|---|---|---|---|"

    bw, bb = m_base[("전체", "WAPE")][0], m_base[("전체", "합 비율")][0]
    w("# 26번 보고서 — 3-1 전파 개선 1차: 평가 틀 + 퇴장 시간대 하차 몫 보정(T1-①) + 시간 정렬(T5)")
    w("")
    w("- 실행: `python 정기세션/scripts/pipeline/26_stage3_prop.py` (중간 결과 `outputs/26_cache/`, 다시 만들려면 `--rebuild`)")
    w("- 산출: 26_metrics.csv, 26_station_dev.csv, 26_evaluable.csv, 26_event_days.csv, 26_station_map.csv, 26_tau.csv, 26_rho_carry.csv, 26_p2_loo.csv, 26_p2_2025.csv, figures/26_profiles.png")
    w("")
    w("**재사용한 것(위치):**")
    w("- 통일 기준선 `common/baselines.py: unified_baseline`(대칭 ±140일, 주말 부족 시 365일·대조군), 대조군 `common/control.py: control_series`, k 계산은 `21_line9_official_congestion.py: survey_excess`와 같은 식을 역·승하차 전체로 넓혀 다시 씀.")
    w("- 원자료 정제 `common/raw_panel.py: load_line18 / load_line9 / fix_sub9_dates`(천 단위 쉼표, 날짜 오기, '06시이전'→5·'24시이후'→24). 기점 입력 `processed/panel_all_v2.parquet`의 올림픽공원(5+9).")
    w("- 노선 몫·역 개찰구 하차 비율 `common/pipeline.py: Params.point[g]['share9'], ('gate', 경로, 역)`(31번 9일 OD, 38·39번 채택 = 행사일 추정). 관심 구간 역 = `Params.links`(38_study_corridor.csv의 관심구간_포함).")
    w("- 행사일 `processed/events_all_v2.csv`·`excluded_dates.csv`, 예정 종료 시각 `data/external/events_timing_filled.csv`(이번 지표에는 쓰지 않음). P2 원자료 `31_station_flows_by_day.csv`, `39_exit_ratio_comparison.csv`.")
    w("")
    w("## 한 페이지 요약")
    w(f"- **기준선(현재 방식, 개발 2023~2024):** 평가 가능 역(평일 3개)의 평일 행사일 {fmt(m_base, '평일', '행사일 수')}일에서 퇴장 시간대 합 하차 초과 합 비율(예측÷관측) **{bb:.2f}**, WAPE **{bw * 100:.0f}%**, "
      f"시간별 WAPE {m_base[('전체', '시간별 WAPE')][0] * 100:.0f}%, 피크 시간 일치 {m_base[('전체', '피크 일치율')][0] * 100:.0f}%. 주말은 평가 가능 역이 없어 점수가 없다. "
      f"WAPE가 100%를 넘는 것은 역-날 하나의 관측 하차 초과(수십 명)가 잡음과 같은 크기라서다.")
    w(f"- **P2(이탈 비율 하루 빼기, 참고):** 가중 평균 절대오차 전체 {P2['전체'][0]:.3f} [{P2['전체'][1]:.3f}~{P2['전체'][2]:.3f}] (평일 {P2['평일'][0]:.3f}, 주말 {P2['주말'][0]:.3f}). "
      f"2025 확인일이 9일 구간 안에 든 비율: 39번 6일 값 재현 {p2ci['6일_안'].mean() * 100:.0f}% (기존 71%, 판정 일치 {(p2ci['6일_안'] == p2ci['39번_판정']).mean() * 100:.0f}%), 2025-09까지 {len(ck_days)}일만 {p2ci['09까지_안'].mean() * 100:.0f}%.")
    w(f"- **S2 하차 몫 보정:** 채택 **{H}**. " + ", ".join(f"{h} LOO-WAPE {S2[h][('전체', 'WAPE')][0] * 100:.0f}%·비 {S2[h][('전체', '합 비율')][0]:.2f}" for h in ["H0", "H1", "H2", "H3"]) + ".")
    m0, m1 = combos[(H, "T0")][0], combos[(H, "T1")][0]
    w(f"- **S3 시간 정렬:** 채택 **{T}**. {H}에서 시간별 WAPE {m0[('전체', '시간별 WAPE')][0] * 100:.0f}% → T1 {m1[('전체', '시간별 WAPE')][0] * 100:.0f}%, "
      f"피크 일치 {m0[('전체', '피크 일치율')][0] * 100:.0f}% → {m1[('전체', '피크 일치율')][0] * 100:.0f}%.")
    w(f"- **2025-01~09 검증(한 번, 평가 가능 역의 평일 행사일 {fmt(v_base, '평일', '행사일 수')}일):** 기준선 H0·T0 비 {v_base[('전체', '합 비율')][0]:.2f}·WAPE {v_base[('전체', 'WAPE')][0] * 100:.0f}%·시간별 WAPE {v_base[('전체', '시간별 WAPE')][0] * 100:.0f}% → "
      f"최종 {H}·{T} 비 {v_fin[('전체', '합 비율')][0]:.2f}·WAPE {v_fin[('전체', 'WAPE')][0] * 100:.0f}%·시간별 WAPE {v_fin[('전체', '시간별 WAPE')][0] * 100:.0f}%. 결과로 선택을 바꾸지 않았다.")
    w(f"- **평가 가능 (역, 요일유형)은 {len(ev_ok)} / {len(ev_t)}뿐이다**(" + ", ".join(f"{r['역']} {r['요일유형']}" for _, r in ev_ok.iterrows()) + "). "
      f"주말은 0이어서 주말 P1·S2·S3은 평가 불가다. 하류 역 하차 초과(행사일 창 합 중앙값 수십 명)가 비행사일 잡음과 같은 크기다. "
      f"참고(규칙 아님): 플라시보를 개발 기간 비행사일 전체로 바꾸면 {int(ev_t['참고: 전체 MAD 기준 평가 가능'].sum())}개.")
    w(f"- 9호선 신논현~당산 {len(no_raw)}개 역은 원자료(sub9는 언주~중앙보훈병원만)에 없어 평가하지 못했다.")
    w("- 메인 설정·기존 스크립트·기존 산출은 바꾸지 않았다(새 파일은 26번 스크립트와 outputs/26_*뿐).")
    w("")
    w("## 표 1. 현재 방식 기준선 점수 (이후 개선의 비교 기준)")
    w("**P1 (개발 2023~2024, 평가 가능 역, 날짜 부트스트랩 95% 구간 1,000회)**")
    w("")
    w(hdr)
    for grp in ["전체", "평일", "주말"]:
        w(row("현재(H0·T0)", m_base, grp))
    w("")
    w("**P2 (참고): 역별 이탈 비율(개찰구 + 환승, 기점 노선 초과 대비) 하루 빼기**")
    w("")
    w("| 집단 | 빠진 날 수 | 가중 평균 절대오차 [95%] |\n|---|---|---|")
    for g in ["전체", "평일", "주말"]:
        w(f"| {g} | {P2[g][3]} | {P2[g][0]:.4f} [{P2[g][1]:.4f}~{P2[g][2]:.4f}] |")
    w("")
    w(f"- 2025 확인: 9일 재추출 95% 구간 안 — 39번 6일 값 {int(p2ci['6일_안'].sum())}/{len(p2ci)} ({p2ci['6일_안'].mean() * 100:.0f}%), 2025-09까지({', '.join(ck_days)}) {int(p2ci['09까지_안'].sum())}/{len(p2ci)} ({p2ci['09까지_안'].mean() * 100:.0f}%). "
      f"재추출을 새로 해서 39번 판정과 역별로 {(p2ci['6일_안'] == p2ci['39번_판정']).mean() * 100:.0f}% 같다.")
    w("")
    w("## 표 2. S2 하차 몫 보정 후보 (개발, 하루 빼기, T0)")
    w("")
    w(hdr)
    for h in ["H0", "H1", "H2", "H3"]:
        for grp in ["전체", "평일", "주말"]:
            w(row(h, S2[h], grp))
    w("")
    w("| 후보 | ① LOO-WAPE 5% 이상 감소 | ② 합 비율이 1에 더 가까움 | ③ 평일·주말 어느 쪽도 5% 넘게 나빠지지 않음 |\n|---|---|---|---|")
    for h in ["H1", "H2", "H3"]:
        w(f"| {h} | " + " | ".join("예" if x else "아니오" for x in passed[h]) + " |")
    w("")
    rc = L["carry"]
    w(f"- **채택: {H}.** 규칙: 세 조건을 모두 통과한 후보 중 LOO-WAPE 최소, 차이 2% 이내면 단순한 순서(H0 < H2 < H1 < H3).")
    if len(rc):
        w(f"- 개발 전체로 추정한 ρ(채택 후보, 평일): " + ", ".join(f"{r['역']} {r['ρ']:.2f}" for _, r in rc.iterrows()) + ". 주말은 평가 가능 역이 없어 ρ가 없다(보정 안 함). "
          f"줄어든 하차는 열차에 남는다(평가 가능 역 합 행사일당 평균 {rc['열차에 남는 인원(명/행사일)'].sum():.0f}명, 음수는 하차가 늘어난 몫). 혼잡도는 계산하지 않았다(`26_rho_carry.csv`).")
        w("- ρ는 사실상 석촌(9)이 정한다(현재 예측 101명 대 관측 27명). 석촌은 8호선 환승역이라 하루 OD 개찰구 하차 몫이 퇴장 시간대에 크게 과대한 사례(g3·DECISIONS 20행의 일 단위 대 퇴장 구간 차이)와 같은 방향이다.")
    w("")
    w("## 표 3. S3 조합 (개발, 하루 빼기)")
    w("")
    w(hdr)
    for (h, tn), (m, _, _) in combos.items():
        for grp in ["전체", "평일", "주말"]:
            w(row(f"{h}·{tn}", m, grp))
    w("")
    w(f"- 판정({H} 기준): 시간별 WAPE 5% 이상 감소 {'예' if t_ok[0] else '아니오'}, 창 합 WAPE 안 나빠짐 {'예' if t_ok[1] else '아니오'}, 합 비율 안 나빠짐 {'예' if t_ok[2] else '아니오'} → **{T}**.")
    tv = taus.pivot_table(index=["호선", "역"], columns=["요일유형", "급행여부"], values="median")
    w(f"- τ(올림픽공원 → 역, 퇴장 시간대 시각표 중앙값, 분): " + ", ".join(f"{st} {v:.0f}" for (ln, st), v in tv[("주말", "0")].dropna().items()) + " (주말 완행; 전체 `26_tau.csv`).")
    w("")
    w("## 표 4. 2025-01~09 검증 (한 번)")
    w("")
    w(hdr)
    for grp in ["전체", "평일", "주말"]:
        w(row("기준선 H0·T0", v_base, grp))
    for grp in ["전체", "평일", "주말"]:
        w(row(f"최종 {H}·{T}", v_fin, grp))
    w("")
    w("## 그림")
    w("![역별 관측 vs 예측 하차 프로필](figures/26_profiles.png)")
    w("")
    w("- 위: 평일, 아래: 주말. 개발 기간 관측 창 합 상위 4개 평가 가능 역(행사일 평균). 평일은 평가 가능 역이 3개뿐이고 주말은 없다.")
    w("")
    w("## 역별 (개발)")
    w("")
    st_t = L["st_t"]
    w("| 요일 | 역 | 평가 | 행사일 | 관측 창 합 | 현재 예측 | 최종 예측 | 현재 비 | 최종 비 |\n|---|---|---|---|---|---|---|---|---|")
    ev_set = L["evaluable"]
    for _, r in st_t.iterrows():
        w(f"| {r['요일유형']} | {r['역']} | 가능 | {r['행사일 수']} | {r['관측 창 합(평균)']:.0f} | {r['현재 예측 창 합(평균)']:.0f} | {r['최종 예측 창 합(평균)']:.0f} | {r['현재 비율']:.2f} | {r['최종 비율']:.2f} |")
    w("")
    w("**잡음으로 뺀 (역, 요일)** (행사일 창 합 중앙값 < 플라시보 MAD × 2): " + ", ".join(f"{r['역']} {r['요일유형']}({r['행사일 창 합 초과 중앙값']:.0f}/{r['플라시보 MAD']:.0f})" for _, r in noise.iterrows()))
    w("")
    w("## 평가 대상과 처리")
    e = L
    w(f"- 행사일(events_all_v2, 2023-01-01~2025-09-30) {e['n0']}일 → 신뢰도 C만 있는 날 {len(e['drop_c'])}, 제외 목록 {len(e['drop_x'])}, 심야 공연(전파분석_제외) {len(e['drop_late'])}, 기점 입력 결측 {e['drop_in']}일 제외.")
    w(f"- 개발 {len(ev_dev)}일(평일 {int((ev_dev['g'] == '평일').sum())}, 주말 {int((ev_dev['g'] == '주말').sum())}), 검증 {len(ev_val)}일(평일 {int((ev_val['g'] == '평일').sum())}, 주말 {int((ev_val['g'] == '주말').sum())}). "
      f"공휴일 전날 표시 {int(L['ev']['공휴일 전날'].sum())}일, 연휴 중앙일 표시 {int(L['ev']['연휴 중앙일'].sum())}일(빼지 않음, `26_event_days.csv`).")
    w("- 같은 날 종합운동장·잠실권 대형 행사: 행사 표(events_all_v2)에는 올림픽공원 공연장만 있어 **판별할 수 없었다(0일 제외)**. 종합운동장(9) 등 하차에 섞일 수 있다.")
    w(f"- 역 이름 대응: `26_station_map.csv`. 5호선은 원자료 역명의 괄호 부기를 떼어 맞춤(예: 천호(풍납토성) → 천호, 군자(능동) → 군자, 왕십리(성동구청) → 왕십리, 광나루(장신대) → 광나루, 아차산(어린이대공원후문) → 아차산). "
      f"환승역은 그 노선 행만 씀(5호선 역은 sub_ 5호선 행, 9호선 역은 sub9 행). 원자료 없음: {', '.join(no_raw)}.")
    w(f"- 9호선 '00시-01시'는 전날 '24'(24시 이후)로 옮겼다. 점검: 9호선 역 24 칸 하차 초과 평균 행사일 {L['chk_ev']:.1f} 대 플라시보 {L['chk_non']:.1f}명.")
    w("")
    w("## 가정")
    w("- 입력 = 퇴장 시간대(평일 21~23시, 주말 19~22시) 올림픽공원(5+9) 관측 초과 승차 × 노선 몫(share9, 31번 9일 OD 합산) × 역 개찰구 하차 비율(기점 노선 초과 대비, 방향 몫 포함). 퇴장 시간대 밖 승차(예: 24시 이후)는 입력에 넣지 않았다.")
    w("- 관측 하차 초과와 기점 승차 초과 모두 대칭 창 통일 기준선 × 하차 대조군 k(21번 survey_excess와 같은 정의). 기준선은 2025-09-30까지의 자료만으로 다시 만들었다(그래서 24번 값과 끝자리가 다를 수 있다).")
    w("- 플라시보 = 개발 기간 비행사일(공휴일 전날 제외) 요일유형별 무작위 20일(시드 42). 평가 가능 여부는 (역, 요일유형)마다 정했다.")
    w("- WAPE의 분모는 Σ관측(지시서 정의). 관측 창 합이 음수인 역-날도 그대로 넣었다.")
    w("- H1의 ρ_s는 그 역 개발일 창 합 Σ관측 ÷ Σ예측(0 아래는 0), H3의 n_s = 그 역 관측이 있는 개발 행사일 수, K = 5. ρ는 평가 가능 역에만 적용한다.")
    w("- 보존 처리: 줄어든 개찰구 하차는 열차에 남아 관심 구간 끝 너머로 간다고 두었다(하류 역 하차 예측은 각 역 비율 × ρ 그대로). 이월량만 `26_rho_carry.csv`에 적었다.")
    w("- τ: 2023판 시각표에서 올림픽공원을 퇴장 시간대에 출발한 열차의 그 역 도착까지 중앙값. 9호선 급행 정차역은 급행 p(메인 0.60)·완행 1−p로 섞었다. 관측 역은 모두 5·9호선 같은 노선 역이라 환승 경로 소요는 쓰지 않았다.")
    w("- P2 하루 빼기는 요일유형 안에서(평일 3일, 주말 6일) 했다. 채택 비율이 요일유형별이라서다. 가중치 = 그 역 9일 합산 비율(음수는 0).")
    w("- P2 2025 확인의 6일 값은 기존 39번 산출(2025-10-31·11-30 포함)을 읽어 숫자 재현만 했다. 판단에는 2025-09까지 4일 값을 쓴다.")
    w("")
    w("## 한계")
    w("- 하차 관측에는 다른 기점(올림픽공원 밖에서 탄 사람)과 행사 외 요인이 섞인다. 특히 환승역(석촌·종합운동장·천호·군자·왕십리)과 잠실권 행사.")
    w("- 보정계수는 개찰구 하차 몫만 맞춘다. 환승 이탈은 하루 OD 비율 가정 그대로다(시간대 검증 불가).")
    w("- 시간 정렬은 시간 안 균등 분포 가정이다(15분 도착 모양은 반영하지 않음).")
    w(f"- 평가 가능 역 목록: " + ", ".join(f"{r['역']} {r['요일유형']}" for _, r in ev_ok.iterrows()) + ". 제외 역은 위 '잡음' 목록과 원자료 없는 9호선 1단계 역.")
    w(f"- 평일 행사일 수가 적다(개발 {int((ev_dev['g'] == '평일').sum())}일, 검증 {int((ev_val['g'] == '평일').sum())}일). P2 평일은 OD 3일뿐이다.")
    w("- 메인 설정이나 기존 스크립트는 바꾸지 않았다.")
    w("")
    w("## 파이프라인 반영 제안 (제안만)")
    if H != "H0":
        w(f"- `common/pipeline.py: Params`의 ('gate', 경로, 역) 비율에 요일유형별 ρ({H}, 개발 전체 추정)를 곱하고, 줄어든 몫은 링크 남은 비율 f에 더한다(유입 보존). 스위치로 켜고 끄게 하고 기본값은 사람이 정한다.")
    else:
        w("- 하차 몫 보정은 규칙을 통과한 후보가 없어 제안하지 않는다.")
    if T == "T1":
        w("- 시간 정렬은 11번 시간 단위 링크 증가분을 τ만큼 다음 시간으로 나누는 단계로 넣을 수 있다(링크별 τ = 출발역까지 소요).")
    else:
        w("- 시간 정렬(T1)은 규칙을 통과하지 못해 제안하지 않는다.")
    open(os.path.join(OUT, "26_report.md"), "w", encoding="utf-8").write("\n".join(W) + "\n")


if __name__ == "__main__":
    main()
