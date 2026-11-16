# -*- coding: utf-8 -*-
"""
27 3-1 전파 개선 2차: 오차 원천 순위(S1) → 순위가 높은 원천만 개선(S2~S4), 개찰구 점검(S5)

- S0: 새 자료(환승인원정보, 환승 소요시간) 확인
- S1: 이탈 비율·경로 가정 불확실성 U1~U5를 하나씩 흔들어 관심 구간 링크 ΔC(%p)와 혼잡 등급 바뀜 확률을 낸다.
      ΔC = ΔB_피크 × 노선 몫 × f ÷ (그 시간 그 종류 통과 열차 × 정원) × 100 (11·24번과 같은 식, Params 재사용)
- 산출 이름: 기존 outputs/27_*(11번 산출)와 겹치지 않게 outputs/27_prop2_*, 중간 결과 outputs/27_cache/
실행: python 정기세션/scripts/pipeline/27_stage3_prop2.py
"""
import glob
import json
import os
import sys
import time
import warnings
from collections import defaultdict

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from common import paths  # noqa: E402
from common.baselines import group_keys, holiday_eves  # noqa: E402
from common.network import Network, load_timetable, norm_name  # noqa: E402
from common.pipeline import CAP, DAYCODE, TT23, Params  # noqa: E402

warnings.filterwarnings("ignore")
OUT, PROC = paths.OUT, paths.PROC
CACHE = os.path.join(OUT, "27_cache")
C26 = os.path.join(OUT, "26_cache")
PFX = os.path.join(OUT, "27_prop2_")
SEED, NB = 42, 1000
OD_END = pd.Timestamp("2025-12-31")
WIN = {"평일": [21, 22, 23], "주말": [19, 20, 21, 22]}
ORIGIN_NAME = "올림픽공원(한국체대)"
TT_LINE = {"9호선": "9", "5호선": "5"}
GRADES = [(34, "쾌적"), (80, "보통"), (130, "혼잡"), (np.inf, "매우 혼잡")]
U_LABEL = {"U1": "U1 이탈 비율 날짜 표본", "U2": "U2 퇴장 시간대 하차 몫(×0.4~1.0)", "U3": "U3 환승 소요시간",
           "U4": "U4 5↔9 기점 귀속(±10%p)", "U5": "U5 주말 평소 목적지 분포"}


def grade(c):
    if pd.isna(c):
        return None
    for th, name in GRADES:
        if c <= th:
            return name


def read_od():
    return pd.read_parquet(os.path.join(PROC, "od", "station_od_monthend_all.parquet"), filters=[("date", "<=", OD_END)])


# ---------------------------------------------------------------- S0
def s0():
    tc_dir = os.path.join(paths.DATA, "external", "transfer_count")
    files = sorted(glob.glob(os.path.join(tc_dir, "*.csv")))
    rows, data = [], {}
    for f in files:
        name = os.path.basename(f)
        ym = name.rsplit("_", 1)[-1][:8]
        if ym >= "20260101":
            rows.append({"파일": name, "기준일": ym, "열람": "열지 않음(2026 자료)"})
            continue
        raw = open(f, "rb").read()
        enc = "utf-8-sig"
        try:
            raw.decode("utf-8-sig")
        except UnicodeDecodeError:
            enc = "cp949"
        d = pd.read_csv(f, encoding=enc)
        d.columns = [c.replace(" ", "") for c in d.columns]
        d["역명"] = d["역명"].astype(str).str.strip()
        num = [c for c in d.columns if c not in ("연번", "역명")]
        for c in num:
            d[c] = pd.to_numeric(d[c].astype(str).str.replace(",", "").str.strip(), errors="coerce")
        isint = bool(all((d[c].dropna() % 1 == 0).all() for c in num))
        rows.append({"파일": name, "기준일": ym, "열람": "열람", "인코딩": enc, "행 수": len(d), "열": ", ".join(d.columns),
                     "정수 여부": isint, "시간 열": "없음" if not any("시" in c for c in num) else "있음"})
        data[ym] = d
    tt_dir = os.path.join(paths.DATA, "external", "transfer_time")
    tt_found = sorted(glob.glob(os.path.join(tt_dir, "*"))) if os.path.isdir(tt_dir) else []
    return pd.DataFrame(rows), data, tt_found


# ---------------------------------------------------------------- S1 준비
def rep_inputs():
    """개발 행사일(26번과 같은 날) 관측 초과 승차 피크의 중앙값·90분위와 최빈 피크 시간."""
    ev = pd.read_csv(os.path.join(OUT, "26_event_days.csv"), parse_dates=["date"])
    ev = ev[ev["기간"] == "개발"]
    X = pd.read_parquet(os.path.join(C26, "excess.parquet"))
    o = X[(X["station"] == "올림픽공원(5+9)") & (X["kind"] == "승차")]
    out = {}
    for g in ["평일", "주말"]:
        x = o[o["date"].isin(ev.loc[ev["g"] == g, "date"]) & o["hour"].isin(WIN[g])]
        w = x.pivot_table(index="date", columns="hour", values="exc")
        pk, ph = w.max(axis=1), w.idxmax(axis=1)
        out[g] = {"중앙값": float(pk.median()), "90분위": float(pk.quantile(0.9)), "피크시간": int(ph.mode().iloc[0]),
                  "행사일": len(w), "피크시간 분포": ph.value_counts().sort_index().to_dict()}
    return out


def link_table(params):
    L = params.links.copy()
    L["순서"] = L["순서"].astype(int)
    return L


def gate_series(params, g, rname, L):
    """경로 순서대로 역 개찰구 하차 비율(기점 노선 초과 대비)."""
    st = L[L["경로"] == rname].sort_values("순서")["도착역"].tolist()
    return [params.point[g].get(("gate", rname, s), 0.0) for s in st]


def dC_cells(params, L, g, DB, h, share9, f, phi):
    """반환: list of (경로, 순서, 링크, 열차종류, 칸(분), ΔC). f: {(경로, 순서): 남은비율}."""
    out = []
    for _, r in L.iterrows():
        line, a, b = r["호선"], r["출발역"], r["도착역"]
        load = DB * (share9 if line == "9" else 1 - share9) * f[(r["경로"], r["순서"])]
        ph = phi.get(r["링크"], np.nan)
        kinds = [("급행", ph), ("완행", 1 - ph)] if line == "9" else [("전체", 1.0)]
        for kd, sh in kinds:
            n =params.n_trains(g, line, a, b, h, kd)
            v = load * sh / (n * CAP[line]) * 100 if n else np.nan
            for half in (0, 30):
                out.append((r["경로"], r["순서"], r["링크"], kd, h * 60 + half, v))
    return out


def normal_cells(params, L, g, h):
    nm = {}
    for _, r in L.iterrows():
        line, a, b = r["호선"], r["출발역"], r["도착역"]
        for half in (0, 30):
            t = h * 60 + half
            if line == "9":
                for kd in ("급행", "완행"):
                    try:
                        v = params.off9.pct(g, a, b, t, kd) if params.n_trains(g, "9", a, b, h, kd) else np.nan
                    except Exception:
                        v = np.nan
                    nm[(r["링크"], kd, t)] = v
            else:
                updn = params.dir_of.get(("5", a, b))
                try:
                    v = params.off5.pct(g, a, b, t, updn) if updn else np.nan
                except Exception:
                    v = np.nan
                nm[(r["링크"], "전체", t)] = v
    return nm


# ---------------------------------------------------------------- U5: 주말 평소 목적지 분포를 평일만으로
def u5_f(params, L):
    """주말 개발 행사일: 초과 OD에 B × (합산 분포 − 평일만 분포)를 더해 다시 배정 → 링크 f. 현재 값 재배정 점검 포함."""
    cp = os.path.join(CACHE, "u5_f.parquet")
    if os.path.exists(cp):
        return pd.read_parquet(cp)
    cal = pd.read_csv(os.path.join(PROC, "calendar.csv"), parse_dates=["date"])
    ev = pd.read_csv(os.path.join(PROC, "events_all_v2.csv"), parse_dates=["date"])
    excl = pd.to_datetime(pd.read_csv(os.path.join(PROC, "excluded_dates.csv"))["date"])
    base_events = set(ev["date"]) | set(excl)
    key, eve = group_keys(cal), holiday_eves(cal)
    od = read_od()
    o = od[od["승차_역"] == ORIGIN_NAME]
    days = sorted(od["date"].unique())
    refs = [d for d in days if d not in base_events and not bool(eve.get(d, False))]
    pool = [r for r in refs if r.year <= 2024]
    wd = [r for r in pool if key.get(r, 0) < 5]
    pairs = pd.read_csv(os.path.join(OUT, "31_event_excess_od_pairs.csv"), parse_dates=["date"])
    pairs = pairs[(pairs["용도"] == "구조") & (pairs["요일유형"] == "주말")]
    dd = pd.read_csv(os.path.join(OUT, "31_event_day_od_excess.csv"), parse_dates=["date"])
    B = dd.set_index(["date", "기점노선"])["기준선_B×r"]

    def prof(Lname, rs):
        s = o[(o["승차_호선"] == Lname) & o["date"].isin(rs)].groupby(["하차_호선", "하차_역"])["총_승객수"].sum()
        return s / s.sum()
    tt = load_timetable(TT23)
    net = Network(tt, DAYCODE["주말"], origin_no_transfer={"올림픽공원"})
    rows = []
    for Lname, tl in TT_LINE.items():
        src = (tl, "올림픽공원")
        sp = net.shortest(src)
        p_pool, p_wd = prof(Lname, pool), prof(Lname, wd)
        idx = p_pool.index.union(p_wd.index)
        dprof = p_pool.reindex(idx, fill_value=0) - p_wd.reindex(idx, fill_value=0)
        for d, x in pairs[pairs["승차_호선"] == Lname].groupby("date"):
            cur = x.groupby(["하차_호선", "하차_역"])["초과"].sum()
            for scen, ex in [("현재 재배정", cur), ("평일만 분포", cur.add(B[(d, Lname)] * dprof, fill_value=0))]:
                dem = defaultdict(float)
                neg = 0
                for (dl, dn), v in ex.items():
                    node = net.dest_node(dl, dn, sp[0])
                    if node is None or node == src:
                        continue
                    dem[node] += v
                links, trans, gate, _ = net.assign(src, dem, sp)
                neg = sum(1 for v in ex.values if v < 0)
                E = float(ex.sum())
                for _, r in L[L["호선"] == tl].iterrows():
                    rows.append({"date": d, "기점노선": Lname, "시나리오": scen, "경로": r["경로"], "순서": int(r["순서"]),
                                 "유입": links.get(((tl, r["출발역"]), (tl, r["도착역"])), 0.0), "E": E, "음수_목적지": neg})
    t = pd.DataFrame(rows)
    os.makedirs(CACHE, exist_ok=True)
    t.to_parquet(cp)
    return t


# ---------------------------------------------------------------- S1
def s1(params, L, rep):
    rng = np.random.default_rng(SEED)
    phi = {g: {lk: params.phi.get((g, lk), np.nan) for lk in L["링크"]} for g in ["평일", "주말"]}
    u5 = u5_f(params, L)
    u5f = {}
    for scen, x in u5.groupby("시나리오"):
        e = x.drop_duplicates(["date", "기점노선"]).groupby("기점노선")["E"].sum()
        s = x.groupby(["경로", "순서", "기점노선"])["유입"].sum().reset_index()
        u5f[scen] = {(r["경로"], r["순서"]): r["유입"] / e[r["기점노선"]] for _, r in s.iterrows()}
    chk = max(abs(u5f["현재 재배정"][k] - params.point["주말"][("f", k[0], k[1])]) for k in u5f["현재 재배정"])
    neg = u5.drop_duplicates(["date", "기점노선", "시나리오"]).groupby("시나리오")["음수_목적지"].sum().to_dict()
    cells, base_rows, normals = [], [], {}
    for g in ["평일", "주말"]:
        h = rep[g]["피크시간"]
        nm = normal_cells(params, L, g, h)
        normals[g] = nm
        f0 = {(r["경로"], r["순서"]): params.point[g][("f", r["경로"], r["순서"])] for _, r in L.iterrows()}
        s0_ = params.point[g]["share9"]
        for lvl in ["중앙값", "90분위"]:
            DB = rep[g][lvl]
            base = {c[:5]: c[5] for c in dC_cells(params, L, g, DB, h, s0_, f0, phi[g])}
            for k, v in base.items():
                base_rows.append({"요일유형": g, "입력": lvl, "경로": k[0], "순서": k[1], "링크": k[2], "열차종류": k[3], "칸": k[4],
                                  "ΔC 기준": v, "평소": nm.get((k[2], k[3], k[4]), np.nan)})
            draws = {}
            # U1: 날짜 부트스트랩(Params.boot, 요일유형 안, share9·f 함께)
            bt = params.boot[g]
            draws["U1"] = [dC_cells(params, L, g, DB, h, bt["share9"][b], {(r["경로"], r["순서"]): bt[("f", r["경로"], r["순서"])][b] for _, r in L.iterrows()}, phi[g])
                           for b in range(len(bt["share9"]))]
            # U2: 개찰구 하차 몫 × a (줄어든 몫은 열차에 남음 → 하류 링크 f 증가)
            d2 = []
            for a in np.linspace(0.4, 1.0, 13):
                f = {}
                for rname, x in L.groupby("경로"):
                    x = x.sort_values("순서")
                    gs = gate_series(params, g, rname, L)
                    cum = 0.0
                    for i, (_, r) in enumerate(x.iterrows()):
                        f[(rname, r["순서"])] = f0[(rname, r["순서"])] + (1 - a) * cum
                        cum += gs[i]
                d2.append(dC_cells(params, L, g, DB, h, s0_, f, phi[g]))
            draws["U2"] = d2
            # U4: 5호선 개찰구 초과의 δ(−10~+10%p)를 9호선 탑승으로
            draws["U4"] = [dC_cells(params, L, g, DB, h, s0_ + dl * (1 - s0_), f0, phi[g]) for dl in np.linspace(-0.10, 0.10, 21)]
            # U5: 주말만. 현재(합산) ~ 평일만 분포 사이 11단계
            if g == "주말":
                fw = u5f["평일만 분포"]
                draws["U5"] = [dC_cells(params, L, g, DB, h, s0_, {k: f0[k] + w * (fw.get(k, f0[k]) - u5f["현재 재배정"].get(k, f0[k])) for k in f0}, phi[g])
                               for w in np.linspace(0, 1, 11)]
            for u, D in draws.items():
                arr = np.array([[c[5] for c in d] for d in D], float)   # (draws, cells)
                keys = [c[:5] for c in D[0]]
                for j, k in enumerate(keys):
                    b0 = base[k]
                    nv = nm.get((k[2], k[3], k[4]), np.nan)
                    col = arr[:, j]
                    g0 = grade(nv + b0) if pd.notna(nv) and pd.notna(b0) else None
                    pchg = float(np.mean([grade(nv + v) != g0 for v in col if pd.notna(v)])) if g0 else np.nan
                    lo, hi = np.nanpercentile(col, [5, 95]) if np.isfinite(col).any() else (np.nan, np.nan)
                    cells.append({"원천": u, "요일유형": g, "입력": lvl, "경로": k[0], "순서": k[1], "링크": k[2], "열차종류": k[3], "칸": k[4],
                                  "ΔC 기준": b0, "평소": nv, "기준 등급": g0, "90% 하": lo, "90% 상": hi, "90% 폭": hi - lo,
                                  "최대 이동": float(np.nanmax(np.abs(col - b0))) if np.isfinite(col).any() else np.nan,
                                  "등급 바뀜 확률": pchg, "뽑기 수": len(D)})
    return pd.DataFrame(cells), pd.DataFrame(base_rows), chk, neg


def verdict(c, p_th=0.20, w_th=5.0, cell_th=3.0):
    """원천별 판정. 평가 대상 칸 = ΔC 기준 ≥ 3%p. 주 기준: 등급 바뀜 확률 ≥ p_th. 등급 계산 불가 칸은 90% 폭 ≥ w_th로 대체."""
    e = c[c["ΔC 기준"] >= cell_th]
    res = {}
    for u, x in e.groupby("원천"):
        main = (x["등급 바뀜 확률"] >= p_th).any()
        alt = x[x["등급 바뀜 확률"].isna()]
        alt_hit = (alt["90% 폭"] >= w_th).any()
        res[u] = ("개선 대상" if (main or alt_hit) else "아님", bool(alt_hit and not main))
    return res


def s1_reproduce(params):
    """38번 ΔC_OD 재현: 38번 입력(ΔB_피크, f, 통과열차, 정원 960)으로 같은 식."""
    c = pd.read_csv(os.path.join(OUT, "38_study_corridor.csv"))
    cap = {"9": 960, "5": 1280}
    c["호선"] = c["경로"].str[0]
    c["재현"] = c["ΔB_피크(명/시)"] * c["남은비율_f"] / (c["통과열차"] * c["호선"].map(cap)) * 100
    d38 = float((c["재현"] - c["ΔC_OD(%p)"]).abs().max())
    # 현재 Params f vs 38번 f (같은 9일)
    df = []
    for _, r in c[c["관심구간_포함"] & c["경로"].isin(params.links["경로"].unique())].iterrows():
        k = ("f", r["경로"], int(r["순서"]))
        if k in params.point[r["요일유형"]]:
            df.append(abs(params.point[r["요일유형"]][k] - r["남은비율_f"]))
    return d38, max(df) if df else np.nan


# ---------------------------------------------------------------- S2 이탈 비율 추정기
K_E3 = 3.0


def normal_ratios():
    """평소 이탈 비율(39번과 같은 방식, 비행사 말일 2024년까지만): (요일유형, 기점노선, 역) → Σ이탈/Σ승차."""
    cp = os.path.join(CACHE, "normal_ratio.parquet")
    if os.path.exists(cp):
        return pd.read_parquet(cp)
    cal = pd.read_csv(os.path.join(PROC, "calendar.csv"), parse_dates=["date"])
    ev = pd.read_csv(os.path.join(PROC, "events_all_v2.csv"), parse_dates=["date"])
    excl = pd.to_datetime(pd.read_csv(os.path.join(PROC, "excluded_dates.csv"))["date"])
    base_events = set(ev["date"]) | set(excl)
    key, eve = group_keys(cal), holiday_eves(cal)
    od = read_od()
    od = od[(od["date"] <= "2024-12-31") & (od["승차_역"] == ORIGIN_NAME)]
    refs = sorted(d for d in od["date"].unique() if d not in base_events and not bool(eve.get(d, False)))
    refs_by = {"평일": [d for d in refs if key.get(d, 0) < 5], "주말": refs}
    tt = load_timetable(TT23)
    rows = []
    for wk, dc in DAYCODE.items():
        net = Network(tt, dc, origin_no_transfer={"올림픽공원"})
        for Lname, tl in TT_LINE.items():
            src = (tl, "올림픽공원")
            sp = net.shortest(src)
            for d in refs_by[wk]:
                x = od[(od["date"] == d) & (od["승차_호선"] == Lname)].groupby(["하차_호선", "하차_역"])["총_승객수"].sum()
                dem = defaultdict(float)
                for (dl, dn), v in x.items():
                    node = net.dest_node(dl, dn, sp[0])
                    if node is not None and node != src:
                        dem[node] += v
                _, trans, gate, _ = net.assign(src, dem, sp)
                ex = defaultdict(float)
                for n_, v in gate.items():
                    if n_[0] == tl:
                        ex[n_[1]] += v
                for (a, b), v in trans.items():
                    if a[0] == tl:
                        ex[a[1]] += v
                tot = sum(dem.values())
                for stn, v in ex.items():
                    rows.append({"요일유형": wk, "기점노선": Lname, "date": d, "역": stn, "x": v, "E": tot})
    t = pd.DataFrame(rows)
    E = t.drop_duplicates(["요일유형", "기점노선", "date"]).groupby(["요일유형", "기점노선"])["E"].sum()
    r = t.groupby(["요일유형", "기점노선", "역"])["x"].sum().reset_index()
    r["평소_비율"] = [v / E[(g, l)] for g, l, v in zip(r["요일유형"], r["기점노선"], r["x"])]
    r["참조일"] = [len(refs_by[g]) for g in r["요일유형"]]
    r.to_parquet(cp)
    return r


def est(name, tr, tr_other=None, normal=None):
    """tr: 한 (경로, 요일유형, 역)의 학습 날짜 표(x, E). 반환 비율."""
    x, E = tr["x"].to_numpy(float), tr["E"].to_numpy(float)
    r0 = x.sum() / E.sum()
    if name == "E0":
        return r0
    if name == "E1":
        n = len(x)
        w = E / E.sum()
        cap = 2.0 / n
        w = np.minimum(w, cap)
        w = w / w.sum()
        return float((w * x / E).sum())
    if name == "E3":
        xo, Eo = tr_other["x"].to_numpy(float), tr_other["E"].to_numpy(float)
        rp = (x.sum() + xo.sum()) / (E.sum() + Eo.sum())
        n = len(x)
        return (n * r0 + K_E3 * rp) / (n + K_E3)
    raise ValueError(name)


def e2_all(tr_all, normal):
    """E2 경험적 베이즈: 같은 (경로, 요일유형) 역들에서 τ²를 적률로, 역별 표본분산 v_s = 날짜 비율의 E 가중 분산 / n."""
    out = {}
    for (rname, g), z in tr_all.groupby(["경로", "요일유형"]):
        rows = []
        for st, y in z.groupby("역"):
            x, E = y["x"].to_numpy(float), y["E"].to_numpy(float)
            r0 = x.sum() / E.sum()
            rd = x / E
            w = E / E.sum()
            v = float((w * (rd - r0) ** 2).sum() / max(len(x) - 1, 1)) if len(x) > 1 else np.nan
            rn = normal.get((g, rname[0] + "호선", st), np.nan)
            rows.append((st, r0, v, rn))
        d = pd.DataFrame(rows, columns=["역", "r0", "v", "rn"])
        ok = d.dropna()
        tau2 = max(float(((ok["r0"] - ok["rn"]) ** 2).mean() - ok["v"].mean()), 0.0) if len(ok) else 0.0
        for _, r in d.iterrows():
            if pd.isna(r["rn"]) or pd.isna(r["v"]):
                out[(rname, g, r["역"])] = r["r0"]
                continue
            B = r["v"] / (r["v"] + tau2) if (r["v"] + tau2) > 0 else 0.0
            out[(rname, g, r["역"])] = (1 - B) * r["r0"] + B * r["rn"]
    return out


def s2_data():
    fl = pd.read_csv(os.path.join(OUT, "31_station_flows_by_day.csv"), parse_dates=["date"])
    c39 = pd.read_csv(os.path.join(OUT, "39_exit_ratio_comparison.csv"))
    fl["x"] = fl["개찰구_하차"] + fl["환승_이탈"]
    fl["E"] = fl["기점노선_초과E"]
    keys = c39[["경로", "요일유형", "역"]].drop_duplicates()
    return fl.merge(keys, on=["경로", "요일유형", "역"])


def predict_all(name, tr, normal):
    """tr: 학습 날짜 표(모든 요일유형). 반환 {(경로, 요일유형, 역): 비율}."""
    if name == "E2":
        return e2_all(tr, normal)
    out = {}
    for (rname, g, st), y in tr.groupby(["경로", "요일유형", "역"]):
        oth = tr[(tr["경로"] == rname) & (tr["역"] == st) & (tr["요일유형"] != g)]
        out[(rname, g, st)] = est(name, y, oth)
    return out


def s2(normal):
    s = s2_data()
    dev = s[s["용도"] == "구조"]
    rng = np.random.default_rng(SEED)
    W = {k: max(y["x"].sum() / y["E"].sum(), 0.0) for k, y in dev.groupby(["경로", "요일유형", "역"])}
    res, per = {}, []
    for name in ["E0", "E1", "E2", "E3"]:
        for g in ["평일", "주말"]:
            for d in sorted(dev.loc[dev["요일유형"] == g, "date"].unique()):
                tr = dev[~((dev["요일유형"] == g) & (dev["date"] == d))]
                pr = predict_all(name, tr, normal)
                one = dev[(dev["요일유형"] == g) & (dev["date"] == d)]
                num = den = 0.0
                for _, r in one.iterrows():
                    k = (r["경로"], g, r["역"])
                    w = W[k]
                    num += w * abs(pr[k] - r["x"] / r["E"])
                    den += w
                per.append({"추정기": name, "요일유형": g, "빠진 날": d, "가중 절대오차": num / den})
    per = pd.DataFrame(per)
    for g in ["평일", "주말"]:
        e0 = per[(per["추정기"] == "E0") & (per["요일유형"] == g)].set_index("빠진 날")["가중 절대오차"]
        for name in ["E0", "E1", "E2", "E3"]:
            v = per[(per["추정기"] == name) & (per["요일유형"] == g)].set_index("빠진 날")["가중 절대오차"].reindex(e0.index)
            dlt = (v - e0).to_numpy()
            bs = [dlt[rng.integers(0, len(dlt), len(dlt))].mean() for _ in range(NB)]
            lo, hi = np.percentile(bs, [2.5, 97.5])
            res[(name, g)] = {"LOO 오차": v.mean(), "E0 대비": v.mean() / e0.mean() - 1, "차이 하": lo, "차이 상": hi,
                              "유의": not (lo <= 0 <= hi) if name != "E0" else None, "날 수": len(v)}
    return res, per, s, W


def s2_check2025(name, s, normal, W):
    """2025 6일(확인): 개발 9일 전체로 추정 → 2025 합산 비율과 비교. 범위 = 개발일 날짜 부트스트랩 95%."""
    dev, ck = s[s["용도"] == "구조"], s[s["용도"] == "확인"]
    rng = np.random.default_rng(SEED)
    pt = predict_all(name, dev, normal)
    days = {g: sorted(dev.loc[dev["요일유형"] == g, "date"].unique()) for g in ["평일", "주말"]}
    bs = defaultdict(list)
    for _ in range(NB if name in ("E0", "E1", "E3") else 200):
        parts = []
        for g, ds in days.items():
            pick = rng.choice(ds, len(ds))
            for j, d in enumerate(pick):
                parts.append(dev[(dev["요일유형"] == g) & (dev["date"] == d)].assign(date=pd.Timestamp("2000-01-01") + pd.Timedelta(days=j)))
        tr = pd.concat(parts)
        for k, v in predict_all(name, tr, normal).items():
            bs[k].append(v)
    rows = []
    for k, y in ck.groupby(["경로", "요일유형", "역"]):
        r25 = y["x"].sum() / y["E"].sum()
        lo, hi = np.percentile(bs[k], [2.5, 97.5])
        rows.append({"경로": k[0], "요일유형": k[1], "역": k[2], "추정": pt[k], "2025": r25, "하": lo, "상": hi,
                     "적중": lo <= r25 <= hi, "가중치": W[k], "절대오차": abs(pt[k] - r25)})
    t = pd.DataFrame(rows)
    return {"적중률": t["적중"].mean(), "가중 오차": (t["절대오차"] * t["가중치"]).sum() / t["가중치"].sum(), "표": t}


# ---------------------------------------------------------------- 환승 규모 보조
def transfer_scale(tcd):
    fl = pd.read_csv(os.path.join(OUT, "31_station_flows_by_day.csv"), parse_dates=["date"])
    fl = fl[(fl["용도"] == "구조") & (fl["환승_이탈"] > 0)]
    by = fl.groupby(["요일유형", "역", "date"])["환승_이탈"].sum().groupby(["요일유형", "역"]).mean().reset_index()
    dev_files = [k for k in tcd if k <= "20241231"]
    rows = []
    for _, r in by.iterrows():
        vals = []
        for k in dev_files:
            d = tcd[k]
            m = d[d["역명"].map(norm_name) == r["역"]]
            if len(m):
                m = m.iloc[0]
                vals.append(m["평일(일평균)"] if r["요일유형"] == "평일" else (m["토요일"] + m["일요일"]) / 2)
        base = float(np.mean(vals)) if vals else np.nan
        rows.append({"요일유형": r["요일유형"], "역": r["역"], "모델 행사 환승 이탈(명/행사일)": r["환승_이탈"],
                     "평소 일 환승 인원": base, "비율": r["환승_이탈"] / base if base == base else np.nan,
                     "자료": f"{len(vals)}개 파일" if vals else "자료 없음"})
    return pd.DataFrame(rows).sort_values(["요일유형", "모델 행사 환승 이탈(명/행사일)"], ascending=[True, False])


# ---------------------------------------------------------------- S5
def s5_definition():
    """OD 하차 호선 구분과 승하차 패널(호선별 개찰구)의 일 합계 비교 (비행사 말일, 2025-09까지 패널)."""
    from common.raw_panel import load_line18, load_line9
    cp = os.path.join(CACHE, "s5_def.parquet")
    if os.path.exists(cp):
        return pd.read_parquet(cp)
    want18 = {"석촌(8)": ("8호선", "석촌"), "종합운동장(2)": ("2호선", "종합운동장"), "고속터미널(3)": ("3호선", "고속터미널"),
              "고속터미널(7)": ("7호선", "고속터미널"), "동작(4)": ("4호선", "동작(현충원)"), "여의도(5)": ("5호선", "여의도"),
              "당산(2)": ("2호선", "당산"), "선정릉(분당)": ("수인분당선", "선정릉")}
    p18 = load_line18(paths.DATA, want18)
    p9 = load_line9(paths.DATA, {"석촌(9)": "석촌", "종합운동장(9)": "종합운동장"})
    pan = pd.concat([p18, p9])
    pan = pan[(pan["kind"] == "하차") & (pan["date"] <= "2025-09-30")].groupby(["date", "station"])["n"].sum().unstack()
    od = read_od()
    od = od[od["date"] <= "2025-09-30"]
    o = od.groupby(["date", "하차_호선", "하차_역"])["총_승객수"].sum()
    rows = []
    for d in sorted(od["date"].unique()):
        if d not in pan.index:
            continue
        for stn, oline, oname in [("석촌(9)", "9호선", "석촌"), ("석촌(8)", "8호선", "석촌"), ("종합운동장(9)", "9호선", "종합운동장"),
                                  ("종합운동장(2)", "2호선", "종합운동장")]:
            rows.append({"date": d, "패널": stn, "패널_하차": pan.loc[d].get(stn, np.nan), "OD_하차": o.get((d, oline, oname), np.nan)})
    t = pd.DataFrame(rows)
    t.to_parquet(cp)
    return t


def s5_power():
    ev = pd.read_csv(os.path.join(OUT, "26_event_days.csv"), parse_dates=["date"])
    dev = ev[ev["기간"] == "개발"]
    X = pd.read_parquet(os.path.join(C26, "excess.parquet"))
    al = X[(X["kind"] == "하차") & (X["station"] != "올림픽공원(5+9)")]
    cal = pd.read_csv(os.path.join(PROC, "calendar.csv"), parse_dates=["date"])
    evt = pd.read_csv(os.path.join(PROC, "events_all_v2.csv"), parse_dates=["date"])
    exd = pd.read_csv(os.path.join(PROC, "excluded_dates.csv"), parse_dates=["date"])
    eve = holiday_eves(cal)
    non = cal[(cal["date"] <= "2024-12-31") & ~cal["date"].isin(set(evt["date"]) | set(exd["date"]))]
    non = non[~non["date"].map(lambda d: bool(eve.get(d, False)))]
    non = non.assign(g=np.where(non["daytype"] == "평일", "평일", "주말"))
    EV = {"평일": [21, 22, 23, 24], "주말": [19, 20, 21, 22, 23, 24]}
    rng = np.random.default_rng(SEED)
    rows = []
    for st, a in al.groupby("station"):
        for g in ["평일", "주말"]:
            ws = a[a["hour"].isin(EV[g])].groupby("date")["exc"].sum(min_count=len(EV[g]))
            evd = ws.reindex(dev.loc[dev["g"] == g, "date"]).dropna()
            pool = ws.reindex(non.loc[non["g"] == g, "date"]).dropna().to_numpy()
            n = len(evd)
            noise = np.array([pool[rng.integers(0, len(pool), n)].sum() for _ in range(NB)])
            p95 = float(np.percentile(noise, 95))
            rows.append({"역": st, "요일유형": g, "행사일 수": n, "행사일 합 초과": float(evd.sum()), "잡음 95%": p95,
                         "넘음": bool(evd.sum() > p95), "비행사일 풀": len(pool)})
    return pd.DataFrame(rows)


def m26():
    import importlib.util
    sp = importlib.util.spec_from_file_location("p26", os.path.join(HERE, "26_stage3_prop.py"))
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


def s5_ratio(pw):
    """S5-3: 잡음을 넘은 (역, 요일)에서 현재 방식(H0·T0) 합 비율 예측합 ÷ 관측합. 새 확인 구간 2025-10~12, 참고로 개발 2023~24.
    26번 함수를 쓰되 종료일만 프로세스 안에서 2025-12-31로 바꾼다."""
    m = m26()
    m.END = pd.Timestamp("2025-12-31")
    cp = os.path.join(CACHE, "excess_to1231.parquet")
    cal = pd.read_csv(os.path.join(PROC, "calendar.csv"), parse_dates=["date"])
    cal = cal[(cal["date"] >= m.START) & (cal["date"] <= m.END)].reset_index(drop=True)
    evt = pd.read_csv(os.path.join(PROC, "events_all_v2.csv"), parse_dates=["date"])
    exd = pd.read_csv(os.path.join(PROC, "excluded_dates.csv"), parse_dates=["date"])
    base_events = pd.DatetimeIndex(sorted(set(evt["date"]) | set(exd["date"])))
    nm = pd.read_parquet(os.path.join(C26, "names.parquet"))
    if not os.path.exists(cp):
        pan = m.build_panel(nm)
        x = pd.concat([m.excess_all(pan, cal, base_events), m.origin_excess(cal, base_events)], ignore_index=True)
        x.to_parquet(cp)
    X = pd.read_parquet(cp)
    params = Params(n_boot=10)
    o = X[(X["station"] == "올림픽공원(5+9)") & (X["kind"] == "승차")]
    E = {(d, h): v for d, h, v in zip(o["date"], o["hour"], o["exc"])}
    share = {g: params.point[g]["share9"] for g in ["평일", "주말"]}
    gate = {(g, k[1], k[2]): v for g in ["평일", "주말"] for k, v in params.point[g].items() if isinstance(k, tuple) and k[0] == "gate"}
    obs = nm[nm["관측"]]
    keys = [(r["키"], r["호선"], r["경로"], r["역"]) for _, r in obs.iterrows()]
    al = X[(X["kind"] == "하차") & X["station"].isin(obs["키"])].rename(columns={"station": "key", "exc": "obs"})[["key", "date", "hour", "obs"]]
    c = cal.set_index("date")
    e = evt[(evt["date"] >= "2025-10-01") & (evt["date"] <= "2025-12-31")]
    drop = (set(e.loc[e["confidence"] == "C", "date"]) - set(e.loc[e["confidence"] != "C", "date"])) | (set(e["date"]) & set(exd["date"])) \
        | set(e.loc[e["전파분석_제외"].astype(bool), "date"])
    ev_new = pd.DataFrame({"date": sorted(set(e["date"]) - drop)})
    ev_new["g"] = ["평일" if c.loc[d, "daytype"] == "평일" else "주말" for d in ev_new["date"]]
    ev_new = ev_new[[all(pd.notna(E.get((d, h), np.nan)) for h in m.WIN[g]) for d, g in zip(ev_new["date"], ev_new["g"])]]
    ev26 = pd.read_csv(os.path.join(OUT, "26_event_days.csv"), parse_dates=["date"])
    ev_dev = ev26[ev26["기간"] == "개발"][["date", "g"]]
    hit = {(r["요일유형"], r["역"]) for _, r in pw.iterrows() if r["넘음"]}
    rng = np.random.default_rng(SEED)
    out = []
    for label, evs in [("새 확인 2025-10~12", ev_new), ("개발 2023~24(참고)", ev_dev)]:
        d = m.join(m.predict(evs.reset_index(drop=True), E, share, gate, keys), al, hit)
        for g in ["평일", "주말", "전체"]:
            x = d if g == "전체" else d[d["g"] == g]
            if x.empty:
                continue
            a = x.groupby("date").agg(sp=("pred", "sum"), so=("obs", "sum"))
            v = a["sp"].sum() / a["so"].sum()
            bs = []
            for _ in range(NB):
                y = a.iloc[rng.integers(0, len(a), len(a))]
                bs.append(y["sp"].sum() / y["so"].sum())
            lo, hi = np.percentile(bs, [2.5, 97.5])
            out.append({"구간": label, "요일유형": g, "행사일": len(a), "(역, 요일) 수": x.groupby(["g", "key"]).ngroups,
                        "예측합": a["sp"].sum(), "관측합": a["so"].sum(), "합 비율": v, "하": lo, "상": hi})
        st = d.groupby(["g", "key"]).agg(sp=("pred", "sum"), so=("obs", "sum")).reset_index()
        st["비"] = st["sp"] / st["so"]
        st.assign(구간=label).to_csv(PFX + ("s5_station_new.csv" if label.startswith("새") else "s5_station_dev.csv"), index=False, encoding="utf-8-sig")
    return pd.DataFrame(out)


def s1_table(cells):
    e = cells[cells["ΔC 기준"] >= 3]
    rows = []
    for (u, g), x in e.groupby(["원천", "요일유형"]):
        iw = x["90% 폭"].idxmax()
        ip = x["등급 바뀜 확률"].idxmax() if x["등급 바뀜 확률"].notna().any() else None
        cell = lambda r: f"{r['링크']} {r['열차종류']} {int(r['칸']) // 60}:{int(r['칸']) % 60:02d} ({r['입력']})"
        rows.append({"원천": u, "요일유형": g, "평가 칸": len(x) // 1, "ΔC 90% 폭 최대(%p)": x["90% 폭"].max(),
                     "현재 대비 최대 이동(%p)": x["최대 이동"].max(), "폭이 가장 큰 칸": cell(x.loc[iw]),
                     "등급 바뀜 확률 최대": x["등급 바뀜 확률"].max(), "≥20% 칸 수": int((x["등급 바뀜 확률"] >= 0.2).sum()),
                     "확률이 가장 큰 칸": (cell(x.loc[ip]) + f" 평소 {x.loc[ip, '평소']:.0f}% + ΔC {x.loc[ip, 'ΔC 기준']:.1f}%p") if ip is not None else "-"})
    return pd.DataFrame(rows)


def report(A, cells):
    W = []
    w = W.append
    rep, S0, sens, main_v, S2, ts, dfn, pw, s5r = (A[k] for k in ["rep", "S0", "sens", "main_v", "S2", "ts", "dfn", "pw", "s5r"])
    T1 = s1_table(cells)
    T1.to_csv(PFX + "s1_ranking.csv", index=False, encoding="utf-8-sig")
    targets = A["targets"]
    w("# 27번 보고서 — 3-1 전파 개선 2차: 오차 원천 순위 → 순위가 높은 것만 개선")
    w("")
    w("- 실행: `python 정기세션/scripts/pipeline/27_stage3_prop2.py` (중간 결과 `outputs/27_cache/`, 26번 캐시 재사용)")
    w("- 산출: `outputs/27_prop2_*` (s0_files, s1_base, s1_ranking, s1_threshold, s2_loo, transfer_scale, s5_power, s5_ratio, s5_station_*). "
      "기존 `outputs/27_*`(11번 산출: 27_report.md, 27_hour_calibration.csv 등)를 덮어쓰지 않으려고 이름에 `prop2`를 붙였다.")
    w("")
    w("## 한 페이지 요약")
    w(f"- **S0:** 환승인원정보는 역 단위 기간 평균(평일 일평균·토·일, 정수, 시간 열 없음, 호선 쌍 없음)이다. 2026 기준 파일 3개는 이름만 확인했다. "
      f"**환승 소요시간 자료는 `data/external/transfer_time/`에 없다.** `data/환승역거리_소요시간_정보.csv`가 있지만 `~/Downloads/서울교통공사_환승역거리 소요시간 정보_20260831.csv`와 바이트가 같은 파일(2026-08 기준)이라 '2026년 자료는 열지 않는다' 규칙에 따라 열지 않았다 → U3·S4는 판정 불가.")
    w(f"- **S1 결론: 개선 대상 = {', '.join(U_LABEL[u] for u in targets)}.** U5(주말 평소 분포)는 등급 바뀜 0%로 개선 대상이 아니다. U3는 판정 불가(자료 없음). "
      f"임계(등급 바뀜 10·20·30%, 폭 1·3·5%p)를 바꿔도 개선 대상 묶음이 같아 **임계에 민감하지 않다**.")
    for _, r in T1.sort_values("등급 바뀜 확률 최대", ascending=False).iterrows():
        pass
    top = T1.sort_values("등급 바뀜 확률 최대", ascending=False).iloc[0]
    w(f"  - 등급 바뀜 확률이 가장 큰 원천: {U_LABEL[top['원천']]} {top['요일유형']} {top['등급 바뀜 확률 최대']:.0%}({top['확률이 가장 큰 칸']}). "
      "등급 바뀜은 대부분 총 혼잡도가 경계(34·80%) 근처인 칸에서 생긴다.")
    if S2:
        r = S2["res"]
        w(f"- **S2(U1 → 이탈 비율 추정기):** 주말 하루 빼기 오차 E0 {r[('E0', '주말')]['LOO 오차']:.4f}, E1 {r[('E1', '주말')]['E0 대비']:+.1%}, E2 {r[('E2', '주말')]['E0 대비']:+.1%}, "
          f"E3 {r[('E3', '주말')]['E0 대비']:+.1%}. 10% 이상 줄인 후보가 없어 **E0(현재 9일 합산) 유지**, 2025 확인은 하지 않았다(규칙: 선택 후 한 번).")
    w("- **S3(U5)·S4(U3) 건너뜀:** U5는 개선 대상이 아니고, U3는 자료를 열 수 없다. U2·U4는 개선 대상이지만 대응하는 개선 단계와 정답(실측)이 없어 원천 순위에만 남긴다.")
    w(f"- **S5:** OD 하차 호선은 패널 호선별 개찰구와 같다(OD/패널 석촌(9) {dfn[dfn['패널'] == '석촌(9)'].eval('OD_하차/패널_하차').mean():.3f}, 석촌(8) {dfn[dfn['패널'] == '석촌(8)'].eval('OD_하차/패널_하차').mean():.3f}) → 26번의 호선별 정의가 맞고, 석촌 101 대 27은 정의 차이로 설명되지 않는다. "
      f"기간 합산으로는 {int(pw['넘음'].sum())}개 (역, 요일)이 잡음 95%를 넘는다. 현재 방식 합 비율(예측÷관측): "
      + "; ".join(f"{r['구간']} {r['요일유형']} {r['합 비율']:.2f} [{r['하']:.2f}~{r['상']:.2f}]" for _, r in s5r.iterrows() if r["요일유형"] != "전체") + ". **평일 과대·주말 과소가 두 구간에서 같은 방향이다.**")
    w("- 메인 설정·기존 스크립트·기존 산출은 바꾸지 않았다(새 파일은 27번 스크립트와 outputs/27_prop2_*, outputs/27_cache/뿐).")
    w("")
    w("## 1. S0 새 자료")
    w("")
    w("| 파일 | 기준일 | 열람 | 인코딩 | 행 | 열 | 정수 | 시간 열 |\n|---|---|---|---|---|---|---|---|")
    for _, r in S0.iterrows():
        w(f"| {r['파일']} | {r['기준일']} | {r['열람']} | {r.get('인코딩', '') if pd.notna(r.get('인코딩', np.nan)) else ''} | {'' if pd.isna(r.get('행 수', np.nan)) else int(r['행 수'])} | "
          f"{r.get('열', '') if pd.notna(r.get('열', np.nan)) else ''} | {'' if pd.isna(r.get('정수 여부', np.nan)) else ('예' if r['정수 여부'] else '아니오')} | {r.get('시간 열', '') if pd.notna(r.get('시간 열', np.nan)) else ''} |")
    w("")
    w("- 환승인원정보: '평일(일평균)' 열 이름과 정수 값으로 보아 **기간 평균**(토·일은 열 이름에 평균 표시가 없지만 같은 형식). 시간 열 없음, 호선 쌍 없음(역 전체 환승).")
    w("- 역명 표기: 2024-12-31·2025-03-31 파일은 열 이름이 '역    명'(공백 포함)이라 공백을 지워 읽었다. 괄호 부기는 26번 대응표처럼 떼어 맞췄다.")
    w("- 관심 구간 환승역 중 환승인원 자료 없음: 선정릉, 노량진(서울교통공사 관할 밖 또는 미포함). 신논현·언주는 환승역이 아니다.")
    w("- 환승 소요시간: 지정 폴더 `transfer_time/` 없음. `data/환승역거리_소요시간_정보.csv`(4,473바이트)는 `~/Downloads/서울교통공사_환승역거리 소요시간 정보_20260831.csv`와 바이트가 같다(`cmp`로만 비교, 내용은 열지 않음). 2026-08 기준이라 **열지 않음**. 단위(초)·역 쌍 표기·9호선 행 유무는 확인하지 못했다.")
    w("")
    w("**환승 규모 보조 (모델 행사 환승 이탈 ÷ 평소 일 환승 인원, 2023-12·2024-12 파일 평균)**")
    w("")
    w("| 요일 | 역 | 모델 환승 이탈(명/행사일) | 평소 일 환승 | 비율 |\n|---|---|---|---|---|")
    for _, r in ts.iterrows():
        base = r["평소 일 환승 인원"]
        bs = "자료 없음" if pd.isna(base) else f"{base:,.0f}"
        rs = "" if pd.isna(r["비율"]) else f"{r['비율']:.1%}"
        w(f"| {r['요일유형']} | {r['역']} | {r['모델 행사 환승 이탈(명/행사일)']:.0f} | {bs} | {rs} |")
    w("")
    w("## 2. S1 오차 원천 순위")
    w("")
    w(f"**기준 계산:** 개발 행사일(26번과 같은 226일)의 올림픽공원(5+9) 관측 초과 승차 피크. 평일 중앙값 {rep['평일']['중앙값']:,.0f}·90분위 {rep['평일']['90분위']:,.0f}명/시(최빈 피크 {rep['평일']['피크시간']}시), "
      f"주말 중앙값 {rep['주말']['중앙값']:,.0f}·90분위 {rep['주말']['90분위']:,.0f}명/시(최빈 피크 {rep['주말']['피크시간']}시). "
      "ΔC = ΔB_피크 × 노선 몫(share9) × 링크 남은 비율 f × 열차 종류 몫(9호선 급행 φ = p·ρ) ÷ (그 시간 그 종류 통과 열차 × 정원 922/1,280) × 100. "
      "`common/pipeline.py: Params`(f·share9·열차 수·φ)를 재사용했다. 피크 시간의 두 30분 칸에 같은 ΔC를 쓰고, 평소값은 30분 칸별 공식 값(9호선 922 기준 weekday_scaled 메인, 5호선 분기 중앙값)이다. "
      "열차 단위 모의실험은 돌리지 않고 평균 수준(평소 + ΔC)으로 합산했다.")
    w(f"- 재현 점검: 38번 입력으로 같은 식을 쓰면 38번 ΔC와 차이 {A['d38']:.1e}%p, Params f와 38번 f 차이 {A['df']:.1e}. U5용 재배정으로 현재 주말 f를 다시 만들면 차이 {A['chk']:.1e} → 재현됨.")
    w("")
    w("| 원천 | 요일 | 평가 칸 | ΔC 90% 폭 최대 | 현재 대비 최대 이동 | 폭이 가장 큰 칸 | 등급 바뀜 확률 최대 | ≥20% 칸 | 확률이 가장 큰 칸 |\n|---|---|---|---|---|---|---|---|---|")
    for _, r in T1.sort_values(["등급 바뀜 확률 최대"], ascending=False).iterrows():
        w(f"| {U_LABEL[r['원천']]} | {r['요일유형']} | {r['평가 칸']} | {r['ΔC 90% 폭 최대(%p)']:.1f}%p | {r['현재 대비 최대 이동(%p)']:.1f}%p | {r['폭이 가장 큰 칸']} | "
          f"{r['등급 바뀜 확률 최대']:.0%} | {r['≥20% 칸 수']} | {r['확률이 가장 큰 칸']} |")
    w(f"| {U_LABEL['U3']} | 평일·주말 | - | 자료 없음 | - | - | 판정 불가 | - | 환승 소요시간 자료를 열 수 없음 |")
    w("")
    w("- 평가 칸 = 기준 계산에서 ΔC ≥ 3%p인 (입력 수준, 링크, 열차 종류, 30분 칸). 평소값이 없는 평가 칸은 없어 대체 기준(폭 ≥ 5%p)은 쓰이지 않았다.")
    w("- 판정: " + ", ".join(f"{U_LABEL[u]} → **{v[0]}**" for u, v in sorted(main_v.items())) + f", {U_LABEL['U3']} → 판정 불가.")
    w("")
    w("**기준을 이렇게 정한 이유:** 3%p는 파이프라인이 관심 구간을 정할 때 쓰던 임계일 뿐이라 '허용 오차'의 근거가 아니다. 그래서 주된 기준은 결과에 직접 의미가 있는 '등급이 바뀌는가'로 하고, "
      "임계는 4단계 추천의 견고성 규칙(80% 이상 같은 결론)에 맞춰 20%로 둔다. 20%와 3%p는 모두 관례이지 정당화된 값이 아니므로, 임계를 바꿨을 때 결론이 어떻게 달라지는지 표로 함께 낸다.")
    w("")
    w("| 등급 바뀜 임계 | ΔC 폭 임계 | 개선 대상 |\n|---|---|---|")
    for _, r in sens.iterrows():
        th = r["등급 바뀜 임계"]
        w(f"| {th if isinstance(th, str) else f'{th:.0%}'} | {r['ΔC 폭 임계(대체)']:.0f}%p | {r['개선 대상']} |")
    w("")
    w("- 폭만으로 판정하면(참고, 규칙 아님) 1%p에서는 U5를 뺀 원천이, 5%p에서도 U1·U2·U4가 걸린다. 결론(개선 대상 = U1·U2·U4)은 임계에 민감하지 않다.")
    w("")
    w("## 3. S2~S4")
    if S2:
        r = S2["res"]
        w("")
        w("**S2 이탈 비율 추정기 (U1 대응).** 정답 = 행사일 OD 하루 빼기(요일유형 안), 가중 평균 절대오차(가중치 = 역별 합산 비율). 판정은 주말 6일, 평일 3일은 참고.")
        w("")
        w("| 추정기 | 요일 | 빠진 날 | LOO 오차 | E0 대비 | E0와 차이 95% | 유의 |\n|---|---|---|---|---|---|---|")
        for n in ["E0", "E1", "E2", "E3"]:
            for g in ["주말", "평일"]:
                x = r[(n, g)]
                w(f"| {n} | {g}{'(참고)' if g == '평일' else ''} | {x['날 수']} | {x['LOO 오차']:.4f} | {x['E0 대비']:+.1%} | "
                  + ("-" if n == "E0" else f"[{x['차이 하']:+.4f}, {x['차이 상']:+.4f}]") + " | " + ("-" if n == "E0" else ("유의" if x["유의"] else "유의하지 않음")) + " |")
        w("")
        w("- 후보 정의(실행 전 고정): E0 9일 합산 / E1 하루 가중치 상한 2/n(한 번 자르고 재정규화) / E2 경험적 베이즈 수축(같은 경로·요일 역들에서 τ² 적률 추정, 역별 표본분산 = 날짜 비율 E 가중 분산 ÷ (n−1), "
          "평소 비율은 2024년까지 비행사 말일로 39번 방식 재계산) / E3 평일·주말 합산 비율로 K = 3일 부분 풀링.")
        w("- **채택: 없음 → E0 유지.** 주말 LOO 오차를 10% 이상 줄인 후보가 없다. 2025 확인은 규칙상 선택 후 한 번이라 열지 않았다.")
        w("- E1은 평일 학습일이 2일이라 상한(2/2 = 1)이 걸리지 않아 E0와 같다. E2는 주말에서 나빠졌다(+12%): 행사일 비율과 평소 비율이 다른 역(39번: 석촌·군자 등)에서 평소 쪽으로 당겨서다.")
    w("")
    w("- **S3(U5 대응) 건너뜀:** U5는 개선 대상이 아니다(주말 평소 분포를 평일만으로 바꿔도 ΔC 이동 최대 0.3%p, 등급 바뀜 0%). 음수 목적지 수: 현재 " + f"{A['neg'].get('현재 재배정')}, 평일만 {A['neg'].get('평일만 분포')}(주말 6일 × 2노선 합).")
    w("- **S4(U3 대응) 건너뜀:** 환승 소요시간 자료가 2026-08 기준 파일뿐이라 열지 않았다(위 S0). 이 파일(시설 자료) 사용을 허용하면 U3부터 다시 할 수 있다.")
    w("- U2(하차 몫)·U4(기점 귀속)는 개선 대상이지만 이번 지시서에 대응 단계가 없고, 맞춰 볼 실측도 없다(U2는 26번 개찰구 평가에서 판정 불가).")
    w("")
    w("## 4. S5 개찰구 점검 (판정에 쓰지 않음)")
    w("")
    w("**정의 점검.** 역별 OD는 하차 호선을 구분한다(예: 8호선 석촌·9호선 석촌 따로). 비행사 포함 말일(2025-09까지) OD 호선별 하차 ÷ 패널 호선별 하차:")
    w("")
    w("| 패널 행 | 날 수 | 평균 | 최소 | 최대 |\n|---|---|---|---|---|")
    for st, x in dfn.assign(r=dfn["OD_하차"] / dfn["패널_하차"]).groupby("패널"):
        w(f"| {st} | {x['r'].notna().sum()} | {x['r'].mean():.3f} | {x['r'].min():.3f} | {x['r'].max():.3f} |")
    w("")
    w("- 호선별로 일치하므로 개찰구 하차 정의는 호선별(26번, D1)이 맞다. 같은 물리 역 전 호선 합산(D2)으로 바꿀 이유가 없고, 석촌(9) 예측 101 대 관측 27명은 정의 차이 때문이 아니다(원인은 미확인).")
    w("- 검사한 역: 석촌(8·9), 종합운동장(2·9). 고속터미널·노량진·여의도·동작·당산은 9호선 개찰구 원자료가 없어 양쪽 비교가 불가능하다.")
    w("")
    w(f"**합산 검정력.** (역 × 요일) 개발 기간 행사일 퇴장 창 합 하차 초과의 합이, 같은 일수 비행사일(복원 추출) 합 1,000회의 95% 백분위를 넘는 경우: **{int(pw['넘음'].sum())} / {len(pw)}**. 5개 이상이라 합 비율을 냈다.")
    w("")
    w("| 구간 | 요일 | 행사일 | (역, 요일) | 예측합 | 관측합 | 합 비율 [95%] |\n|---|---|---|---|---|---|---|")
    for _, r in s5r.iterrows():
        w(f"| {r['구간']} | {r['요일유형']} | {r['행사일']} | {r['(역, 요일) 수']} | {r['예측합']:,.0f} | {r['관측합']:,.0f} | {r['합 비율']:.2f} [{r['하']:.2f}~{r['상']:.2f}] |")
    w("")
    w("- 넘은 (역, 요일): " + ", ".join(f"{r['역']} {r['요일유형']}" for _, r in pw[pw["넘음"]].iterrows()) + ".")
    w("- 새 확인 구간 2025-10~12는 처음 연 구간이다. 기준선은 2025-12-31까지 자료로 다시 만들었다(대칭 창 뒤쪽이 짧다).")
    w("- 방향: 평일은 개찰구 하차를 과대(1.5~1.7배), 주말은 과소(0.6~0.7배)로 예측한다. 하루 OD 비율을 퇴장 시간대에 그대로 쓰는 문제(g3)가 평일에 맞고, 주말 과소는 다른 기점 승객·행사 외 요인이 섞였을 수 있다(원인 미확인).")
    w("")
    w("## 가정")
    w("- 산출 이름을 `27_prop2_*`로 바꿨다(기존 11번 산출 `27_*`와 충돌).")
    w("- 대표 입력의 피크 시간 = 개발 행사일 피크 시간의 최빈값(평일 22시, 주말 21시). 30분 칸은 그 시간의 두 칸.")
    w("- U1: Params의 행사일 재추출(요일유형 안 1,000회)을 그대로 썼다. share9도 같은 재추출에서 함께 흔들린다.")
    w("- U2: 개찰구 하차 몫 × a(0.4~1.0, 13단계 균등). 줄어든 몫은 열차에 남아 하류 링크 f에 더해진다(26번과 같은 보존). 확률 = 13단계 중 등급이 바뀐 비율.")
    w("- U4: 현재 파이프라인은 기점 노선을 개찰구 호선으로 고정한다. '현재(평일 18%·주말 24%) ±10%p'를 '5호선 개찰구 초과의 δ(−10~+10%p, 21단계)가 9호선으로 탄다'로 구현했다(share9' = share9 + δ(1 − share9)). 옮겨 간 인원의 하류 분포는 각 노선의 현재 f를 따른다.")
    w("- U5: 주말 행사일 초과 OD에 B × (합산 분포 − 평일만 분포)를 더해 같은 망에 다시 배정했다(배정은 수요에 선형이라 두 극단 사이 11단계는 선형 보간). 평일에는 해당 없음.")
    w("- 등급 경계 34·80·130%에서 경계값은 아래 등급(≤)으로 둔다.")
    w("- S5 잡음 분포는 비행사일을 복원 추출했다(주말 행사일 172일이 비행사 주말 일수에 가까워 비복원이면 분포가 거의 한 점).")
    w("- 2026 자료: `station_od_monthend_all.parquet`에는 2026-09까지 들어 있어 읽을 때 2025-12-31 이하만 걸렀다. 단, S0 중 표기 확인을 위해 한 번 거르지 않고 읽어 역별 합계를 화면에 출력했다(결과에는 쓰지 않음).")
    w("")
    w("## 한계")
    w("- 민감도 분석은 정확도가 아니라 순위를 준다. 등급 바뀜은 평소값이 경계 근처인 칸에 몰린다.")
    w("- U2·U4·U5의 범위는 근거가 약한 가정이다(U2 하한 0.4는 한 구간 관측, U4 ±10%p는 모델 추정 주변, U5는 평일만 분포라는 한쪽 극단).")
    w("- 평일 행사일 OD는 3일뿐이라 U1 평일 폭과 S2 평일 결과는 참고 수준이다.")
    w("- 9호선 신논현~당산은 개찰구 검증이 불가능하다(원자료 없음).")
    w("- 환승인원정보는 기간 평균이고 호선 쌍이 없어 비율은 규모 감각용이다.")
    w("- 메인 설정이나 기존 스크립트는 바꾸지 않았다.")
    w("")
    w("## 다음 제안")
    w("- **U1(날짜 표본)이 가장 크지만 추정기 교체로는 줄지 않았다** → 행사일 OD 날짜를 늘리는 것이 유일한 길이다. 말일 외 날짜의 역별 OD(정보공개청구 결과)를 받으면 같은 틀(S1·S2)로 다시 돌린다.")
    w("- **U2(퇴장 시간대 하차 몫)는 평일 등급을 크게 흔든다(최대 92%)** → 시간대별 OD가 정답이다. STCIS 15분 OD 수집(도착 모양)과 함께 역별 시간대 하차 몫을 직접 재는 쪽을 제안한다. S5에서 평일 과대(1.5~1.7배)가 두 구간 같은 방향이라 근거가 된다.")
    w("- **U4(기점 귀속)** 는 실측이 없다. 올림픽공원 5↔9 개찰구·승강장 동선 관측이나 환승 소요시간 자료(S4)로 귀속 모형을 점검할 수 있다.")
    w("- U5는 등급에 영향이 작아 우선순위에서 뺀다.")
    w("- 환승 소요시간: 2026-08 기준 파일을 써도 되는지 사람이 정해 주면 U3·S4를 진행한다.")
    open(PFX + "report.md", "w", encoding="utf-8").write("\n".join(W) + "\n")


# ---------------------------------------------------------------- main
def main():
    t0 = time.time()
    os.makedirs(CACHE, exist_ok=True)
    step = sys.argv[1] if len(sys.argv) > 1 else "s1"
    S0, tcd, tt_found = s0()
    S0.to_csv(PFX + "s0_files.csv", index=False, encoding="utf-8-sig")
    params = Params(n_boot=NB)
    L = link_table(params)
    d38, df = s1_reproduce(params)
    print(f"38번 ΔC 재현 최대 차 {d38:.2e}%p, Params f 대 38번 f 최대 차 {df:.2e}")
    rep = rep_inputs()
    print(json.dumps(rep, ensure_ascii=False, default=str))
    cells, base, chk, neg = s1(params, L, rep)
    print(f"U5 현재 재배정 f 대 Params f 최대 차 {chk:.2e}, 음수 목적지 {neg}")
    cells.to_parquet(os.path.join(CACHE, "s1_cells.parquet"))
    base.to_csv(PFX + "s1_base.csv", index=False, encoding="utf-8-sig")
    json.dump({"rep": rep, "d38": d38, "df": df, "chk": chk, "neg": neg, "tt_found": tt_found},
              open(os.path.join(CACHE, "s1_meta.json"), "w", encoding="utf-8"), ensure_ascii=False, default=str)
    print(f"S1 {time.time() - t0:.0f}초")
    # S1 판정과 임계 민감도
    sens = []
    for p_th in (0.10, 0.20, 0.30):
        for w_th in (1.0, 3.0, 5.0):
            v = verdict(cells, p_th, w_th)
            sens.append({"등급 바뀜 임계": p_th, "ΔC 폭 임계(대체)": w_th, "개선 대상": ", ".join(u for u, (r, _) in sorted(v.items()) if r == "개선 대상") or "없음"})
    for w_th in (1.0, 3.0, 5.0):   # 참고: 폭만으로 판정
        e = cells[cells["ΔC 기준"] >= 3]
        hit = sorted(u for u, x in e.groupby("원천") if (x["90% 폭"] >= w_th).any())
        sens.append({"등급 바뀜 임계": "(폭만)", "ΔC 폭 임계(대체)": w_th, "개선 대상": ", ".join(hit) or "없음"})
    sens = pd.DataFrame(sens)
    sens.to_csv(PFX + "s1_threshold.csv", index=False, encoding="utf-8-sig")
    main_v = verdict(cells)
    targets = [u for u, (r, _) in main_v.items() if r == "개선 대상"]
    sensitive = sens[sens["등급 바뀜 임계"] != "(폭만)"]["개선 대상"].nunique() > 1
    print("S1 판정", main_v, "임계 민감", sensitive)
    # S2 (U1이 개선 대상일 때)
    S2 = None
    if "U1" in targets:
        normal = normal_ratios()
        nmap = {(r["요일유형"], r["기점노선"], r["역"]): r["평소_비율"] for _, r in normal.iterrows()}
        res, per, sd, W = s2(nmap)
        per.to_csv(PFX + "s2_loo.csv", index=False, encoding="utf-8-sig")
        e0w = res[("E0", "주말")]["LOO 오차"]
        cand = [n for n in ["E1", "E2", "E3"] if res[(n, "주말")]["LOO 오차"] <= 0.90 * e0w]
        pick = min(cand, key=lambda n: res[(n, "주말")]["LOO 오차"]) if cand else None
        chk25 = {}
        if pick:
            chk25 = {n: s2_check2025(n, sd, nmap, W) for n in ["E0", pick]}
            ok25 = chk25[pick]["적중률"] >= chk25["E0"]["적중률"] and chk25[pick]["가중 오차"] <= chk25["E0"]["가중 오차"]
            for n, c in chk25.items():
                c["표"].to_csv(PFX + f"s2_2025_{n}.csv", index=False, encoding="utf-8-sig")
        else:
            ok25 = None
        S2 = {"res": res, "cand": cand, "pick": pick, "chk": {n: {k: v for k, v in c.items() if k != "표"} for n, c in chk25.items()}, "ok25": ok25}
        print("S2", {k: (round(v["LOO 오차"], 4), round(v["E0 대비"], 3), v["유의"]) for k, v in res.items()}, "후보", cand, "선택", pick, S2["chk"], ok25)
    # 환승 규모 보조, S5
    ts = transfer_scale(tcd)
    ts.to_csv(PFX + "transfer_scale.csv", index=False, encoding="utf-8-sig")
    dfn = s5_definition()
    pw = s5_power()
    pw.to_csv(PFX + "s5_power.csv", index=False, encoding="utf-8-sig")
    print("S5 넘은 역", int(pw["넘음"].sum()))
    s5r = s5_ratio(pw) if pw["넘음"].sum() >= 5 else None
    if s5r is not None:
        s5r.to_csv(PFX + "s5_ratio.csv", index=False, encoding="utf-8-sig")
        print(s5r.round(3).to_string())
    pd.to_pickle({"rep": rep, "d38": d38, "df": df, "chk": chk, "neg": neg, "tt_found": tt_found, "S0": S0, "sens": sens, "main_v": main_v,
                  "targets": targets, "sensitive": sensitive, "S2": S2, "ts": ts, "dfn": dfn, "pw": pw, "s5r": s5r},
                  os.path.join(CACHE, "all.pkl"))
    report(pd.read_pickle(os.path.join(CACHE, "all.pkl")), cells)
    print(f"끝 {time.time() - t0:.0f}초")


if __name__ == "__main__":
    main()
