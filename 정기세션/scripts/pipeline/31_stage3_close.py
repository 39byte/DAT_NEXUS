# -*- coding: utf-8 -*-
"""
31 3-1 전파 마무리: 단계 0(현재 상태) · A(U3 환승 시간 폭) · B(U2 개찰구 하차 몫 재판정) · C(최종 정리)

- 26~30번 코드·산출은 읽기만(importlib). 산출 outputs/31_close_* (기존 06번 산출 31_*와 겹치지 않게), 중간 결과 outputs/31_close_cache/.
- 환승 도보 시간 출처: 30_transfer_pairs.csv(= data/ 아래 도시철도_환승정보*.csv에서 구함). 거리 CSV는 열지 않는다.
- 판정 규칙(지시서 고정): 행사일 단위 쌍체 부트스트랩 95% 구간(1,000회). 0 제외 → 더 나은 쪽, 포함 → 차이 없음.
실행: python 정기세션/scripts/pipeline/31_stage3_close.py [0|A|B|C]
"""
import importlib.util
import json
import os
import sys
import warnings
from collections import defaultdict

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from common import paths  # noqa: E402
from common.network import Network, load_timetable  # noqa: E402
from common.pipeline import DAYCODE, TT23, Params  # noqa: E402

warnings.filterwarnings("ignore")
OUT, PROC = paths.OUT, paths.PROC
CACHE = os.path.join(OUT, "31_close_cache")
PFX = os.path.join(OUT, "31_close_")
SEED, NB = 42, 1000
TT_LINE = {"9호선": "9", "5호선": "5"}


def load(name, fn):
    sp = importlib.util.spec_from_file_location(name, os.path.join(HERE, fn))
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


def save(key, obj):
    os.makedirs(CACHE, exist_ok=True)
    pd.to_pickle(obj, os.path.join(CACHE, f"{key}.pkl"))


def get(key):
    p = os.path.join(CACHE, f"{key}.pkl")
    return pd.read_pickle(p) if os.path.exists(p) else None


# ---------------------------------------------------------------- 단계 0
def step0():
    evt = pd.read_csv(os.path.join(PROC, "events_all_v2.csv"), parse_dates=["date"])
    exd = pd.read_csv(os.path.join(PROC, "excluded_dates.csv"), parse_dates=["date"])
    cal = pd.read_csv(os.path.join(PROC, "calendar.csv"), parse_dates=["date"]).set_index("date")
    e = evt[(evt["date"] >= "2025-10-01") & (evt["date"] <= "2025-12-31")]
    raw = {}
    for f in ["sub_25.csv", "sub9_25.csv"]:
        d = pd.read_csv(os.path.join(paths.DATA, f), encoding="cp949", usecols=[1])
        s = d.iloc[:, 0].astype(str)
        s = pd.to_datetime(s[s.str.match(r"^\d{4}-\d{2}-\d{2}$")])
        raw[f] = set(s[(s >= "2025-10-01") & (s <= "2025-12-31")])
    days = sorted(set(e["date"]))
    rows = []
    for d in days:
        rows.append({"date": d, "요일유형": "평일" if cal.loc[d, "daytype"] == "평일" else "주말",
                     "sub_25 있음": d in raw["sub_25.csv"], "sub9_25 있음": d in raw["sub9_25.csv"],
                     "제외 목록": d in set(exd["date"]), "심야(전파분석_제외)": bool(e.loc[e["date"] == d, "전파분석_제외"].astype(bool).all()),
                     "신뢰도 C만": bool((e.loc[e["date"] == d, "confidence"] == "C").all())})
    t = pd.DataFrame(rows)
    # 27번 S5에서 실제 평가에 들어간 날(입력 결측 제외 후)
    r27 = pd.read_csv(os.path.join(OUT, "27_prop2_s5_ratio.csv"))
    res = {"표": t, "원자료 날짜 수": {k: len(v) for k, v in raw.items()}, "27번 평가 행사일": r27[r27["구간"].str.startswith("새")][["요일유형", "행사일"]].to_dict("records")}
    save("step0", res)
    return res


# ---------------------------------------------------------------- 단계 A
def build_costs():
    P = pd.read_csv(os.path.join(OUT, "30_transfer_pairs.csv"), dtype={"출발": str, "도착": str})
    Ta = {(r["출발"], r["역"], r["도착"]): r["평균_All포함"] / 60 for _, r in P.iterrows()}
    Tb = dict(Ta)
    filled = []
    for (a, s, b), v in Ta.items():
        if (b, s, a) not in Tb:
            Tb[(b, s, a)] = v
            filled.append((b, s, a))
    return Ta, Tb, filled


def net_with(tt, daycode, cost):
    net = Network(tt, daycode, origin_no_transfer={"올림픽공원"})
    used = set()
    for (a, b) in list(net.edges):
        if a[0] != b[0] and a[1] == b[1] and cost is not None and (a[0], a[1], b[0]) in cost:
            net.edges[(a, b)] = cost[(a[0], a[1], b[0])]
            used.add((a[0], a[1], b[0]))
    r = [net.idx[a] for a, b in net.edges]
    c = [net.idx[b] for a, b in net.edges]
    net.mat = csr_matrix((list(net.edges.values()), (r, c)), shape=(len(net.nodes), len(net.nodes)))
    links_tr = {(a[0], a[1], b[0]) for (a, b) in net.edges if a[0] != b[0] and a[1] == b[1]}
    return net, used, links_tr


def assign_all(net, pairs, L):
    """구조 9일 초과 OD 배정 → 링크 유입, 역 환승 이탈, 개찰구, 경로 전임자, 보존 점검."""
    flows, trans_rows, gate_rows, cons = [], [], [], []
    preds = {}
    cor = {tl: L[L["호선"] == tl] for tl in ("5", "9")}
    for Lname, tl in TT_LINE.items():
        src = (tl, "올림픽공원")
        sp = net.shortest(src)
        preds[Lname] = sp
        for (d, g), x in pairs[pairs["승차_호선"] == Lname].groupby(["date", "요일유형"]):
            ex = x.groupby(["하차_호선", "하차_역"])["초과"].sum()
            dem = defaultdict(float)
            for (dl, dn), v in ex.items():
                node = net.dest_node(dl, dn, sp[0])
                if node is None or node == src:
                    continue
                dem[node] += v
            links, trans, gate, unr = net.assign(src, dem, sp)
            E = float(ex.sum())
            cons.append({"date": d, "기점노선": Lname, "수요합": sum(dem.values()), "개찰구합+도달불가": sum(gate.values()) + unr})
            for _, r in cor[tl].iterrows():
                flows.append({"date": d, "요일유형": g, "기점노선": Lname, "경로": r["경로"], "순서": int(r["순서"]),
                              "유입": links.get(((tl, r["출발역"]), (tl, r["도착역"])), 0.0), "E": E})
                stn = r["도착역"]
                trans_rows.append({"date": d, "요일유형": g, "기점노선": Lname, "경로": r["경로"], "역": stn, "E": E,
                                   "환승이탈": sum(v for (a, b), v in trans.items() if a == (tl, stn))})
                gate_rows.append({"date": d, "요일유형": g, "기점노선": Lname, "역": stn, "개찰구": gate.get((tl, stn), 0.0)})
    return pd.DataFrame(flows), pd.DataFrame(trans_rows), pd.DataFrame(gate_rows), pd.DataFrame(cons), preds


def pooled(t, col, keys):
    E = t.drop_duplicates(["date", "기점노선"]).groupby(["요일유형", "기점노선"])["E"].sum()
    s = t.groupby(["요일유형", "기점노선"] + keys)[col].sum().reset_index()
    s["비율"] = [v / E[(g, l)] for g, l, v in zip(s["요일유형"], s["기점노선"], s[col])]
    return s


def path_change(nets, base, pairs):
    rows = []
    for g in DAYCODE:
        for Lname, tl in TT_LINE.items():
            src = (tl, "올림픽공원")
            n0, n1 = base[g], nets[g]
            s0, s1 = n0.shortest(src), n1.shortest(src)
            x = pairs[(pairs["승차_호선"] == Lname) & (pairs["요일유형"] == g)].groupby(["하차_호선", "하차_역"])["초과"].sum()
            dem = defaultdict(float)
            for (dl, dn), v in x.items():
                node = n0.dest_node(dl, dn, s0[0])
                if node is not None and node != src:
                    dem[node] += abs(v)
            n = w = nc = wc = 0.0
            for node, v in dem.items():
                ch = n0.path(s0[1], src, node) != n1.path(s1[1], src, node)
                n, w, nc, wc = n + 1, w + v, nc + ch, wc + v * ch
            rows.append({"요일유형": g, "기점노선": Lname, "목적지": int(n), "경로 바뀜": int(nc), "비율(개수)": nc / n, "비율(초과 절댓값 가중)": wc / w})
    return pd.DataFrame(rows)


def stepA():
    M27, M28 = load("p27", "27_stage3_prop2.py"), load("p28", "28_stage3_prop2b.py")
    params = Params(n_boot=10)
    L = M27.link_table(params)
    rep = json.load(open(os.path.join(OUT, "27_cache", "s1_meta.json"), encoding="utf-8"))["rep"]
    T28 = pd.read_csv(os.path.join(OUT, "28_tau_slot.csv"))
    T28["호선"] = T28["호선"].astype(str)
    Ta, Tb, filled = build_costs()
    tt = load_timetable(TT23)
    pairs = pd.read_csv(os.path.join(OUT, "31_event_excess_od_pairs.csv"), parse_dates=["date"])
    pairs = pairs[pairs["용도"] == "구조"]
    res, nets = {}, {}
    for name, cost in [("B", None), ("A", Ta), ("A'", Tb)]:
        F, TR, GT, CO = [], [], [], []
        nets[name], used_all, links_all = {}, set(), set()
        for g, dc in DAYCODE.items():
            net, used, ltr = net_with(tt, dc, cost)
            nets[name][g] = net
            used_all |= used
            links_all |= ltr
            f, tr, gt, co, _ = assign_all(net, pairs[pairs["요일유형"] == g], L)
            F.append(f), TR.append(tr), GT.append(gt), CO.append(co)
        res[name] = {"f": pd.concat(F), "tr": pd.concat(TR), "gt": pd.concat(GT), "co": pd.concat(CO), "used": used_all, "links": links_all}
    # ΔC
    phi = {g: {lk: params.phi.get((g, lk), np.nan) for lk in L["링크"]} for g in ["평일", "주말"]}
    fp = {n: {(r["요일유형"], r["경로"], r["순서"]): r["비율"] for _, r in pooled(res[n]["f"], "유입", ["경로", "순서"]).iterrows()} for n in res}
    cells = []
    for g in ["평일", "주말"]:
        h = rep[g]["피크시간"]
        s0 = params.point[g]["share9"]
        for lvl in ["중앙값", "90분위"]:
            out = {}
            for n in res:
                f = {(r["경로"], r["순서"]): fp[n][(g, r["경로"], r["순서"])] for _, r in L.iterrows()}
                out[n] = M27.dC_cells(params, L, g, rep[g][lvl], h, s0, f, phi[g])
            for cb, ca, cb2 in zip(out["B"], out["A"], out["A'"]):
                cells.append({"요일유형": g, "입력": lvl, "경로": cb[0], "순서": cb[1], "링크": cb[2], "열차종류": cb[3], "칸": cb[4],
                              "ΔC 기준": cb[5], "ΔC A": ca[5], "ΔC A'": cb2[5]})
    C = pd.DataFrame(cells)
    C = M28.attach_tau(C, T28, params, L)
    C["A−B"], C["A'−B"] = C["ΔC A"] - C["ΔC 기준"], C["ΔC A'"] - C["ΔC 기준"]
    C["평가 대상"] = C["τ50"].notna() & (C["ΔC 기준"] > C["τ50"])
    # 환승 이탈 비율 변화
    trp = {n: pooled(res[n]["tr"], "환승이탈", ["경로", "역"]) for n in res}
    X = trp["B"][["요일유형", "기점노선", "경로", "역", "비율"]].rename(columns={"비율": "B"})
    for n in ["A", "A'"]:
        X = X.merge(trp[n][["요일유형", "기점노선", "경로", "역", "비율"]].rename(columns={"비율": n}))
    X["A−B"], X["A'−B"] = X["A"] - X["B"], X["A'"] - X["B"]
    PC = {n: path_change(nets[n], nets["B"], pairs) for n in ["A", "A'"]}
    missing = sorted(res["B"]["links"] - set(Tb))
    # 자기점검
    repro_f = max(abs(fp["B"][(g, r["경로"], r["순서"])] - params.point[g][("f", r["경로"], r["순서"])]) for g in ["평일", "주말"] for _, r in L.iterrows())
    b28 = pd.read_csv(os.path.join(OUT, "28_B_cells.csv"))
    b28 = b28[b28["원천"] == "U1"].set_index(["요일유형", "입력", "링크", "열차종류", "칸"])["ΔC 기준"]
    repro_dc = float(np.nanmax([abs(r["ΔC 기준"] - b28.get((r["요일유형"], r["입력"], r["링크"], r["열차종류"], r["칸"]), np.nan)) for _, r in C.iterrows()]))
    cons = max(float((res[n]["co"]["수요합"] - res[n]["co"]["개찰구합+도달불가"]).abs().max()) for n in res)
    gate_diff = max(float((res[n]["gt"]["개찰구"].to_numpy() - res["B"]["gt"]["개찰구"].to_numpy()).__abs__().max()) for n in res)
    neg = res["B"]["gt"][res["B"]["gt"]["개찰구"] < 0]
    A = {"C": C, "X": X, "PC": PC, "filled": filled, "missing": missing, "used": {n: len(res[n]["used"]) for n in res},
         "check": {"repro_f": repro_f, "repro_dc": repro_dc, "cons": cons, "gate_diff": gate_diff, "neg": len(neg), "neg_rows": neg}}
    save("stepA", A)
    C.to_csv(PFX + "A_cells.csv", index=False, encoding="utf-8-sig")
    X.to_csv(PFX + "A_transfer_exit.csv", index=False, encoding="utf-8-sig")
    pd.concat([v.assign(방식=k) for k, v in PC.items()]).to_csv(PFX + "A_path_change.csv", index=False, encoding="utf-8-sig")
    return A


def summA(A):
    C = A["C"]
    rows = []
    for n in ["A", "A'"]:
        for (g, ln), x in C.assign(호선=C["경로"].str[0]).groupby(["요일유형", "호선"]):
            e = x[x["평가 대상"]]
            v = e[f"{n}−B"].abs()
            rows.append({"방식": n, "요일유형": g, "호선": ln, "전체 칸": len(x), "평가 대상": len(e), "변화≥τ50": int((v >= e["τ50"]).sum()),
                         "변화≥τ75": int((v >= e["τ75"]).sum()), "변화 최댓값(%p)": float(v.max()) if len(v) else np.nan,
                         "모든 칸 변화 최댓값(%p)": float(x[f"{n}−B"].abs().max())})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 단계 B
def b_inputs(M26, params, excess_path, ev):
    X = pd.read_parquet(excess_path)
    o = X[(X["station"] == "올림픽공원(5+9)") & (X["kind"] == "승차")]
    E = {(d, h): v for d, h, v in zip(o["date"], o["hour"], o["exc"])}
    nm = pd.read_parquet(os.path.join(OUT, "26_cache", "names.parquet"))
    obs = nm[nm["관측"]]
    keys = [(r["키"], r["호선"], r["경로"], r["역"]) for _, r in obs.iterrows()]
    al = X[(X["kind"] == "하차") & X["station"].isin(obs["키"])].rename(columns={"station": "key", "exc": "obs"})[["key", "date", "hour", "obs"]]
    share = {g: params.point[g]["share9"] for g in ["평일", "주말"]}
    gate = {(g, k[1], k[2]): v for g in ["평일", "주말"] for k, v in params.point[g].items() if isinstance(k, tuple) and k[0] == "gate"}
    return E, keys, al, share, gate


def day_aggr(df):
    """행사일별 합: 창 합 관측·예측·|차|, 시간별 |차|·관측. (26번 day_aggr와 같은 정의, 피크 제외)"""
    s = df.groupby(["date", "g", "key"]).agg(so=("obs", "sum"), sp=("pred", "sum")).reset_index()
    s["aw"] = (s["sp"] - s["so"]).abs()
    a = s.groupby(["date", "g"]).agg(so=("so", "sum"), sp=("sp", "sum"), aw=("aw", "sum")).reset_index()
    h = df.assign(ah=(df["pred"] - df["obs"]).abs()).groupby("date").agg(ah=("ah", "sum"), oh=("obs", "sum")).reset_index()
    return a.merge(h, on="date").set_index("date").sort_index()


def metr(a):
    return {"합 비율": a["sp"].sum() / a["so"].sum(), "WAPE": a["aw"].sum() / a["so"].sum(), "시간별 WAPE": a["ah"].sum() / a["oh"].sum()}


def paired(ax, ay, seed=SEED):
    """X − Y 차이(작을수록 X가 나음): |합 비율−1|, WAPE, 시간별 WAPE. 행사일 쌍체 부트스트랩 95%."""
    idx = ax.index.intersection(ay.index)
    ax, ay = ax.loc[idx], ay.loc[idx]
    rng = np.random.default_rng(seed)
    f = lambda a: (abs(metr(a)["합 비율"] - 1), metr(a)["WAPE"], metr(a)["시간별 WAPE"])
    px, py = f(ax), f(ay)
    bs = []
    n = len(idx)
    for _ in range(NB):
        k = rng.integers(0, n, n)
        bx, by = f(ax.iloc[k]), f(ay.iloc[k])
        bs.append([bx[j] - by[j] for j in range(3)])
    bs = np.array(bs)
    out = {}
    for j, m in enumerate(["|합 비율−1|", "WAPE", "시간별 WAPE"]):
        lo, hi = np.percentile(bs[:, j], [2.5, 97.5])
        d = px[j] - py[j]
        out[m] = {"차이": d, "하": lo, "상": hi, "판정": "X가 낫다" if hi < 0 else ("Y가 낫다" if lo > 0 else "차이 없음")}
    return out, n


def rho_fold(so, sp, train_idx, hname, rng):
    """so, sp: (날, 역) 창 합 행렬. 학습 날만으로 ρ 추정. H3 가중은 행사일 부트스트랩 표본 분산과 역 간 분산."""
    S, P_ = so[train_idx], sp[train_idx]
    rs = S.sum(0) / P_.sum(0)
    rc = S.sum() / P_.sum()
    if hname == "H1":
        return rs, None
    if hname == "H2":
        return np.full(so.shape[1], rc), None
    n = len(train_idx)
    cnt = np.zeros((NB, n))
    pick = rng.integers(0, n, (NB, n))
    for b in range(NB):
        cnt[b] = np.bincount(pick[b], minlength=n)
    rb = (cnt @ S) / (cnt @ P_)
    vs = np.nanvar(rb, axis=0, ddof=1)
    between = np.nanvar(rs, ddof=1) - np.nanmean(vs)
    if not between > 0:
        return np.full(so.shape[1], rc), {"between": between, "w": None}
    w = between / (between + vs)
    return w * rs + (1 - w) * rc, {"between": between, "w": w}


def run_H(M26, ev, E, keys, al, share, gate, hit, tau=None, hname="H0", loo=True, rho_from=None, seed=SEED):
    """반환: (예측·관측 df, ρ 정보, 누수 위반 수, 보존 차이). loo=True면 행사일 하루 빼기."""
    base = M26.join(M26.predict(ev, E, share, gate, keys, tau=tau), al, hit)
    if hname == "H0":
        return base, {}, 0, 0.0
    rng = np.random.default_rng(seed)
    parts, info, leak, cons = [], {}, 0, 0.0
    for g, x in base.groupby("g"):
        ws = x.groupby(["date", "key"]).agg(so=("obs", "sum"), sp=("pred", "sum")).reset_index()
        so = ws.pivot(index="date", columns="key", values="so").fillna(0)
        sp = ws.pivot(index="date", columns="key", values="sp").reindex_like(so).fillna(0)
        dates = list(so.index)
        if loo:
            for i, d in enumerate(dates):
                tr = np.array([j for j in range(len(dates)) if j != i])
                leak += int(i in tr)
                r, inf = rho_fold(so.to_numpy(), sp.to_numpy(), tr, hname, rng)
                y = x[x["date"] == d].copy()
                rm = dict(zip(so.columns, r))
                y["pred0"] = y["pred"]
                y["pred"] = y["pred"] * y["key"].map(rm)
                parts.append(y)
            r, inf = rho_fold(so.to_numpy(), sp.to_numpy(), np.arange(len(dates)), hname, rng)
        else:
            so2, sp2 = rho_from[g]
            r, inf = rho_fold(so2, sp2, np.arange(so2.shape[0]), hname, rng)
            rm = dict(zip(rho_from[g + "_cols"], r))
            y = x.copy()
            y["pred0"] = y["pred"]
            y["pred"] = y["pred"] * y["key"].map(rm).fillna(1.0)
            parts.append(y)
        info[g] = {"ρ": dict(zip(so.columns if loo else rho_from[g + "_cols"], r)), "H3": inf}
    out = pd.concat(parts, ignore_index=True)
    carry = (out["pred0"] - out["pred"]).sum()
    cons = float(out["pred"].sum() + carry - out["pred0"].sum())
    return out, info, leak, cons


def stepB():
    M26 = load("p26", "26_stage3_prop.py")
    params = Params(n_boot=10)
    ev26 = pd.read_csv(os.path.join(OUT, "26_event_days.csv"), parse_dates=["date"])
    dev = ev26[ev26["기간"] == "개발"][["date", "g"]].reset_index(drop=True)
    v1 = ev26[ev26["기간"] == "검증"][["date", "g"]].reset_index(drop=True)
    E, keys, al, share, gate = b_inputs(M26, params, os.path.join(OUT, "26_cache", "excess.parquet"), dev)
    # 재현: 26번 기준선(평가 가능 3셀)
    ev3 = pd.read_csv(os.path.join(OUT, "26_evaluable.csv"))
    hit3 = {(r["요일유형"], r["역"]) for _, r in ev3.iterrows() if r["평가 가능"]}
    a3 = day_aggr(M26.join(M26.predict(dev, E, share, gate, keys), al, hit3))
    m26 = pd.read_csv(os.path.join(OUT, "26_metrics.csv"))
    m26 = m26[(m26["모형"] == "기준선 개발(H0·T0)") & (m26["집단"] == "전체")].set_index("지표")["값"]
    rp = metr(a3)
    repro = max(abs(rp["합 비율"] - m26["합 비율"]), abs(rp["WAPE"] - m26["WAPE"]), abs(rp["시간별 WAPE"] - m26["시간별 WAPE"]))
    # 평가 셀 25개
    pw = pd.read_csv(os.path.join(OUT, "27_prop2_s5_power.csv"))
    hit = {(r["요일유형"], r["역"]) for _, r in pw.iterrows() if r["넘음"]}
    taus = pd.read_csv(os.path.join(OUT, "26_tau.csv"), dtype={"호선": str, "급행여부": str})
    tau = {(g, line, st): M26.shift_weights(taus, g, line, st) for g in ["평일", "주말"] for _, line, _, st in keys}
    # 원인 분해 (개발, 현행)
    d0 = M26.join(M26.predict(dev, E, share, gate, keys), al, hit)
    inp = {g: sum(E.get((d, h), 0.0) for d in dev.loc[dev["g"] == g, "date"] for h in M26.WIN[g]) for g in ["평일", "주말"]}
    dec = []
    lk = {k: (ln, r, st) for k, ln, r, st in keys}
    for (g, key), x in d0.groupby(["g", "key"]):
        ln, r, st = lk[key]
        dec.append({"요일유형": g, "역": key, "(가) 하루 OD 개찰구 비율(기점 노선 대비)": gate.get((g, r, st)),
                    "노선 몫": share[g] if ln == "9" else 1 - share[g],
                    "(다) 현행 예측 비율(÷5+9 초과 승차)": x["pred"].sum() / inp[g], "(나) 퇴장 시간대 관측 비율(÷5+9 초과 승차)": x["obs"].sum() / inp[g],
                    "예측합": x["pred"].sum(), "관측합": x["obs"].sum()})
    DEC = pd.DataFrame(dec)
    # 후보 평가 (개발, LOO)
    runs, aggs, info, checks = {}, {}, {}, {}
    for tn, tt_ in [("T0", None), ("T1", tau)]:
        for h in ["H0", "H1", "H2", "H3"]:
            if tn == "T1" and h != "H0":
                continue
            d, inf, leak, cons = run_H(M26, dev, E, keys, al, share, gate, hit, tau=tt_, hname=h)
            runs[(h, tn)] = d
            aggs[(h, tn)] = day_aggr(d)
            info[(h, tn)] = inf
            checks[(h, tn)] = {"누수": leak, "보존": cons}
    # 지표와 판정
    tab, jud = [], []
    for k, a in aggs.items():
        for g in ["평일", "주말"]:
            x = a[a["g"] == g]
            m = metr(x)
            tab.append({"후보": f"{k[0]}·{k[1]}", "요일유형": g, "행사일": len(x), **m})
    for k in [("H1", "T0"), ("H2", "T0"), ("H3", "T0"), ("H0", "T1")]:
        for g in ["평일", "주말"]:
            ax, ay = aggs[k][aggs[k]["g"] == g], aggs[("H0", "T0")][aggs[("H0", "T0")]["g"] == g]
            res, n = paired(ax, ay)
            for m, v in res.items():
                jud.append({"X": f"{k[0]}·{k[1]}", "Y": "H0·T0", "요일유형": g, "행사일": n, "지표": m, **v})
    TAB, JUD = pd.DataFrame(tab), pd.DataFrame(jud)
    neg = d0.groupby(["g", "key", "date"])["pred"].sum()
    negd = neg[neg < 0].reset_index()
    negd["입력 창 합"] = [sum(E.get((d, h), 0.0) for h in M26.WIN[g]) for g, d in zip(negd["g"], negd["date"])]
    negd["개찰구 비율"] = [gate.get((g, lk[k][1], lk[k][2])) for g, k in zip(negd["g"], negd["key"])]
    B = {"repro": repro, "repro_vals": rp, "m26": m26.to_dict(), "DEC": DEC, "TAB": TAB, "JUD": JUD, "checks": checks,
         "info": {k: {g: {"H3": v[g]["H3"]} for g in v} for k, v in info.items()}, "rho": {k: {g: v[g]["ρ"] for g in v} for k, v in info.items()},
         "neg": negd, "n": {"개발": dev.groupby("g").size().to_dict(), "2025-01~09": v1.groupby("g").size().to_dict()}}
    save("stepB_dev", B)
    TAB.to_csv(PFX + "B_metrics_dev.csv", index=False, encoding="utf-8-sig")
    JUD.to_csv(PFX + "B_judgement_dev.csv", index=False, encoding="utf-8-sig")
    DEC.to_csv(PFX + "B_decomposition.csv", index=False, encoding="utf-8-sig")
    negd.to_csv(PFX + "B_negative_pred.csv", index=False, encoding="utf-8-sig")
    return B


def stepB_val():
    """세 지표 모두 H0보다 낫다고 나온 후보만 새 검증 2025-10~12에서 한 번(ρ는 개발 전체). 2025-01~09는 참고."""
    B = get("stepB_dev")
    J = B["JUD"]
    cand = []
    for (x, g), y in J.groupby(["X", "요일유형"]):
        if (y["판정"] == "X가 낫다").all():
            cand.append((x, g))
    M26 = load("p26", "26_stage3_prop.py")
    params = Params(n_boot=10)
    ev26 = pd.read_csv(os.path.join(OUT, "26_event_days.csv"), parse_dates=["date"])
    dev = ev26[ev26["기간"] == "개발"][["date", "g"]].reset_index(drop=True)
    v1 = ev26[ev26["기간"] == "검증"][["date", "g"]].reset_index(drop=True)
    pw = pd.read_csv(os.path.join(OUT, "27_prop2_s5_power.csv"))
    hit = {(r["요일유형"], r["역"]) for _, r in pw.iterrows() if r["넘음"]}
    Ed, keys, ald, share, gate = b_inputs(M26, params, os.path.join(OUT, "26_cache", "excess.parquet"), dev)
    En, _, aln, _, _ = b_inputs(M26, params, os.path.join(OUT, "27_cache", "excess_to1231.parquet"), dev)
    # 2025-10~12 행사일(27번 S5와 같은 걸러내기)
    evt = pd.read_csv(os.path.join(PROC, "events_all_v2.csv"), parse_dates=["date"])
    exd = pd.read_csv(os.path.join(PROC, "excluded_dates.csv"), parse_dates=["date"])
    cal = pd.read_csv(os.path.join(PROC, "calendar.csv"), parse_dates=["date"]).set_index("date")
    e = evt[(evt["date"] >= "2025-10-01") & (evt["date"] <= "2025-12-31")]
    drop = (set(e.loc[e["confidence"] == "C", "date"]) - set(e.loc[e["confidence"] != "C", "date"])) | (set(e["date"]) & set(exd["date"])) | set(e.loc[e["전파분석_제외"].astype(bool), "date"])
    new = pd.DataFrame({"date": sorted(set(e["date"]) - drop)})
    new["g"] = ["평일" if cal.loc[d, "daytype"] == "평일" else "주말" for d in new["date"]]
    new = new[[all(pd.notna(En.get((d, h), np.nan)) for h in M26.WIN[g]) for d, g in zip(new["date"], new["g"])]].reset_index(drop=True)
    base_dev = M26.join(M26.predict(dev, Ed, share, gate, keys), ald, hit)
    rf = {}
    for g, x in base_dev.groupby("g"):
        ws = x.groupby(["date", "key"]).agg(so=("obs", "sum"), sp=("pred", "sum")).reset_index()
        so = ws.pivot(index="date", columns="key", values="so").fillna(0)
        sp = ws.pivot(index="date", columns="key", values="sp").reindex_like(so).fillna(0)
        rf[g], rf[g + "_cols"] = (so.to_numpy(), sp.to_numpy()), list(so.columns)
    rows = []
    for x, g in cand:
        h = x.split("·")[0]
        for lab, evs, E_, al_ in [("새 검증 2025-10~12", new, En, aln), ("참고 2025-01~09", v1, Ed, ald)]:
            evg = evs[evs["g"] == g].reset_index(drop=True)
            if evg.empty:
                rows.append({"후보": x, "요일유형": g, "구간": lab, "행사일": 0})
                continue
            dX, _, _, _ = run_H(M26, evg, E_, keys, al_, share, gate, hit, hname=h, loo=False, rho_from=rf)
            dY = M26.join(M26.predict(evg, E_, share, gate, keys), al_, hit)
            ax, ay = day_aggr(dX), day_aggr(dY)
            res, n = paired(ax, ay)
            for m, v in res.items():
                rows.append({"후보": x, "요일유형": g, "구간": lab, "행사일": n, "지표": m, "X 값": metr(ax)[{"|합 비율−1|": "합 비율", "WAPE": "WAPE", "시간별 WAPE": "시간별 WAPE"}[m]],
                             "H0 값": metr(ay)[{"|합 비율−1|": "합 비율", "WAPE": "WAPE", "시간별 WAPE": "시간별 WAPE"}[m]], **v})
    V = pd.DataFrame(rows)
    save("stepB_val", {"cand": cand, "V": V, "n_new": new.groupby("g").size().to_dict()})
    V.to_csv(PFX + "B_validation.csv", index=False, encoding="utf-8-sig")
    return cand, V, new


# ---------------------------------------------------------------- 단계 C
def rho_ci():
    """U2 ρ 구간: 개발 전체 행사일 부트스트랩 95%(역별 ρ_s, 공통 ρ), 요일유형별, 평가 25셀."""
    M26 = load("p26", "26_stage3_prop.py")
    params = Params(n_boot=10)
    ev26 = pd.read_csv(os.path.join(OUT, "26_event_days.csv"), parse_dates=["date"])
    dev = ev26[ev26["기간"] == "개발"][["date", "g"]].reset_index(drop=True)
    pw = pd.read_csv(os.path.join(OUT, "27_prop2_s5_power.csv"))
    hit = {(r["요일유형"], r["역"]) for _, r in pw.iterrows() if r["넘음"]}
    E, keys, al, share, gate = b_inputs(M26, params, os.path.join(OUT, "26_cache", "excess.parquet"), dev)
    d = M26.join(M26.predict(dev, E, share, gate, keys), al, hit)
    rng = np.random.default_rng(SEED)
    rows = []
    for g, x in d.groupby("g"):
        ws = x.groupby(["date", "key"]).agg(so=("obs", "sum"), sp=("pred", "sum")).reset_index()
        so = ws.pivot(index="date", columns="key", values="so").fillna(0)
        sp = ws.pivot(index="date", columns="key", values="sp").reindex_like(so).fillna(0)
        S, P_ = so.to_numpy(), sp.to_numpy()
        n = len(S)
        cnt = np.array([np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(NB)])
        rb = (cnt @ S) / (cnt @ P_)
        cb = (cnt @ S).sum(1) / (cnt @ P_).sum(1)
        rows.append({"요일유형": g, "역": "공통(H2)", "ρ": S.sum() / P_.sum(), "하": np.percentile(cb, 2.5), "상": np.percentile(cb, 97.5)})
        for j, k in enumerate(so.columns):
            rows.append({"요일유형": g, "역": k, "ρ": S[:, j].sum() / P_[:, j].sum(), "하": np.nanpercentile(rb[:, j], 2.5), "상": np.nanpercentile(rb[:, j], 97.5)})
    R = pd.DataFrame(rows)
    save("rho_ci", R)
    R.to_csv(PFX + "C_rho_ci.csv", index=False, encoding="utf-8-sig")
    return R


def u1_stats():
    c = pd.read_csv(os.path.join(OUT, "29_step1_cells_U1U5.csv"))
    c = c[(c["원천"] == "U1") & c["평가 대상"]]
    c["호선"] = c["경로"].str[0]
    return c.groupby(["호선", "요일유형"])["반폭"].agg(칸="size", 중앙값="median", 분위90=lambda x: x.quantile(0.9), 최댓값="max").reset_index()


def report():
    S0, A, B, BV, R = get("step0"), get("stepA"), get("stepB_dev"), get("stepB_val"), get("rho_ci")
    U1 = u1_stats()
    SA = summA(A)
    W = []
    w = W.append
    ok = lambda b: "합격" if b else "불합격"
    w("# 31_close 보고서 — 3-1 전파 마무리: U3 폭 + U2 재판정 + 최종 정리")
    w("")
    w("- 실행: `python 정기세션/scripts/pipeline/31_stage3_close.py 0|A|B|Bv|C0|R` (26~30번 코드·산출 읽기만, 중간 결과 `outputs/31_close_cache/`)")
    w("- **산출 이름:** 지시서는 `outputs/31_*`·`31_report.md`이지만 같은 이름의 기존 산출(06번: `31_report.md`, `31_event_excess_od_pairs.csv` 등)이 있어 덮어쓰지 않으려고 `outputs/31_close_*`로 썼다. [확인됨]")
    w("")
    w("## 한 페이지 요약")
    w("- **U3(환승 시간):** 환승 정보 도보 시간으로 바꿔도(A, A') 평가 칸의 ΔC 변화는 최대 2.1%p(A)·2.9%p(A')이고, 슬롯 τ75 이상인 칸은 0개다. 정확도 판정이 아니라 폭이다. [확인됨(계산)]")
    w("- **U2(개찰구 하차 몫):** 개발 기간(하루 빼기)에서 평일 H1·H2·H3은 세 지표 모두 H0보다 낫고, 주말 H1·H3은 WAPE·시간별 WAPE만 낫고 합 비율은 차이 없음, 주말 H2는 나쁘다. 새 검증(2025-10~12, 평일 11일)에서 평일 H1·H2·H3은 WAPE·시간별 WAPE는 낫지만 합 비율은 차이 없음(구간 상한 0.004~0.035). [확인됨(계산)]")
    w("- **판정 규칙이 정하지 못한 곳:** 지표마다 판정이 갈릴 때와, 여러 후보가 모두 나을 때 하나를 고르는 규칙이 지시서에 없다. 기준을 만들지 않고 기본값(현행 H0 유지)을 적용했다 → **U2 보정은 채택하지 않음, 사람 결정 필요.** [확인됨]")
    w("- **시간 정렬 T1:** 시간별 WAPE만 평일·주말 모두 낫고, 창 합 지표는 구조상 같다(같은 이유로 결론 규칙 없음 → T0 유지). [확인됨(계산)]")
    w(f"- **도달한 정확도 한계:** 가장 큰 폭은 U1(날짜 표본) 5호선 평일 반폭 최댓값 **{U1[(U1['호선'] == '5') & (U1['요일유형'] == '평일')]['최댓값'].iloc[0]:.1f}%p**(둔촌동→강동, 90분위 입력)다. [확인됨(29번 산출)]")
    w("- 자기점검: 단계 0·A·B 모두 합격. 메인 설정·기존 스크립트·기존 산출은 바꾸지 않았다. [확인됨]")
    w("")
    # 단계 0
    t0 = S0["표"]
    w("## 단계 0. 현재 상태")
    w("- (가) 26번: 사전 규칙(LOO-WAPE 5% 이상 감소·합 비율이 1에 더 가까움·요일별 5% 넘게 나빠지지 않음, 2% 이내면 단순한 후보)으로 **H1 선택, T0 유지**(T1 시간별 WAPE 감소 2.4% < 5%). 2025-01~09 한 번 평가에서 H1이 WAPE 103% → 116%로 나빠졌고 파이프라인에는 넣지 않았다(DECISIONS 27행). [확인됨]")
    w("- (나) 그 기준(5%, 2%, H3의 K = 5)은 이 지시서의 판정 규칙(쌍체 부트스트랩 95% 구간)과 다르다 → 단계 B 수행. [확인됨]")
    w(f"- (다) 26번 평가 행사일: 개발 평일 54·주말 172, 2025-01~09 평일 28·주말 76(26번 평가는 평가 가능 3셀이 모두 평일이라 평일만 점수). 2025-10~12는 26번에서 쓰지 않았고 27번 S5에서 평일 11·주말 28. [확인됨]")
    w("- (라) 평가 가능: 26번 기준(하루 단위) 3셀(답십리(5)·석촌(9)·봉은사(9) 평일), 27번 S5 기준(기간 합산) 25셀(아래 B 표의 역). 평가 불가: 9호선 신논현~당산 13개 역(원자료 없음)과 나머지 (역, 요일유형). [확인됨]")
    w(f"- 2025-10~12 올림픽공원 행사일(행사 표): 평일 {int((t0['요일유형'] == '평일').sum())}·주말 {int((t0['요일유형'] == '주말').sum())}일, 모두 `sub_25`·`sub9_25`에 있음(이 기간 원자료 날짜 각 {S0['원자료 날짜 수']['sub_25.csv']}일), 제외 목록·심야·신뢰도 C만 해당 0일. [확인됨]")
    w("")
    w("| 점검 | 방법 | 결과 |\n|---|---|---|")
    w("| 재현 | 해당 없음(읽기만) | 합격 |\n| 보존 | 해당 없음 | 합격 |\n| 입력 누수 | 해당 없음 | 합격 |")
    w("| 기간 | 2025 원자료 날짜 열만 읽음, 2026 자료 안 엶 | 합격 |\n| 부호·범위 | 해당 없음 | 합격 |")
    w("")
    # 단계 A
    ck = A["check"]
    w("## 단계 A. U3 환승 시간 폭 (정확도 판정 아님)")
    w(f"- 도보 시간 표: `30_transfer_pairs.csv`(환승 정보 기반, 쌍 140개, 행 평균 'All 포함'). T-a = 있는 쌍만, T-b = 없는 방향을 반대 방향 값으로 채움 {len(A['filled'])}쌍([미확인] 대칭 가정). 망에 반영된 환승 링크: A {A['used']['A']}·A' {A['used']['A\'']}개. 두 표 모두 없는 망 환승 링크 {len(A['missing'])}개는 3분(목록 `31_close_A_missing.csv`). [확인됨]")
    w("")
    w("| 방식 | 요일 | 기점 | 경로 바뀐 목적지(개수) | (초과 절댓값 가중) |\n|---|---|---|---|---|")
    for n, pc in A["PC"].items():
        for _, r in pc.iterrows():
            w(f"| {n} | {r['요일유형']} | {r['기점노선']} | {r['비율(개수)']:.1%} | {r['비율(초과 절댓값 가중)']:.1%} |")
    w("")
    X = A["X"].assign(a=lambda d: d[["A−B", "A'−B"]].abs().max(axis=1)).nlargest(6, "a")
    w("**(나) 환승 이탈 비율 변화(기점 노선 초과 대비, 상위 6)**")
    w("")
    w("| 요일 | 경로 | 역 | B | A | A' |\n|---|---|---|---|---|---|")
    for _, r in X.iterrows():
        w(f"| {r['요일유형']} | {r['경로'].split('(')[0].strip()} | {r['역']} | {r['B']:.3f} | {r['A']:.3f} | {r['A\'']:.3f} |")
    w("")
    w("**(다)·(라) 관심 구간 ΔC 변화 (평가 대상 = 기준 ΔC > 28번 슬롯 τ50)**")
    w("")
    w("| 방식 | 요일 | 호선 | 평가 칸 | 변화≥τ50 | 변화≥τ75 | 변화 최댓값(%p) |\n|---|---|---|---|---|---|---|")
    for _, r in SA.iterrows():
        w(f"| {r['방식']} | {r['요일유형']} | {r['호선']} | {r['평가 대상']} | {r['변화≥τ50']} | {r['변화≥τ75']} | {r['변화 최댓값(%p)']:.2f} |")
    w("")
    w("- 한계: 대기 시간을 시각표로 계산하지 않았다(시각 없는 그래프). 환승 정보 값에 대기가 포함됐는지 [미확인] — 포함됐다면 도보 시간이 아니다. 환승 정보에 없는 쌍은 현행 3분. 이 폭은 정확도 판정이 아니다. [확인됨]")
    w("")
    w("| 점검 | 방법 | 결과 |\n|---|---|---|")
    w(f"| 재현 | B(3분)로 다시 배정한 f와 Params f 차 {ck['repro_f']:.1e}, 기준 ΔC와 28번 ΔC 차 {ck['repro_dc']:.1e} | {ok(ck['repro_f'] < 1e-9 and ck['repro_dc'] < 1e-9)} |")
    w(f"| 보존 | 배정 수요 합 − (개찰구 합 + 도달 불가) 최대 {ck['cons']:.1e}명 | {ok(ck['cons'] < 1e-6)} |")
    w("| 입력 누수 | 추정 없음(배정만) | 합격 |")
    w("| 기간 | 2023 시각표, 2023~2024 행사일 OD, 환승 정보(2026-09-01 시설 자료, 허용). 2026 승하차·혼잡도 안 엶 | 합격 |")
    w(f"| 부호·범위 | 개찰구 하차가 음수인 (관심 구간 역, 날짜, 기점) {ck['neg']}개(수정 안 함). 방식 간 개찰구 차 {ck['gate_diff']:.1e} | 합격(표시) |")
    w("")
    # 단계 B
    D = B["DEC"]
    w("## 단계 B. U2 개찰구 하차 몫 재판정")
    w(f"- 재현: 26번 틀(평가 가능 3셀, 개발)로 합 비율 {B['repro_vals']['합 비율']:.4f}, WAPE {B['repro_vals']['WAPE']:.4f}, 시간별 WAPE {B['repro_vals']['시간별 WAPE']:.4f} — `26_metrics.csv` 기준선과 차이 {B['repro']:.1e}. 평가는 27번 S5의 25셀로 했다. [확인됨]")
    w("")
    w("**1. 원인 분해(개발, 해석 없음).** (가) 하루 OD 개찰구 비율(기점 노선 초과 대비), (다) 현행 예측 비율 = (가) × 노선 몫(÷ 올림픽공원 5+9 초과 승차), (나) 퇴장 시간대 관측 비율(관측 하차 초과 ÷ 5+9 초과 승차). 기여 상위 역:")
    w("")
    w("| 요일 | 역 | (가) | 노선 몫 | (다) 현행 | (나) 관측 | 어긋남 |\n|---|---|---|---|---|---|---|")
    for g, names in [("평일", ["석촌(9)", "송파나루(9)", "한성백제(9)"]), ("주말", ["선정릉(9)", "봉은사(9)"])]:
        for nm in names:
            r = D[(D["요일유형"] == g) & (D["역"] == nm)].iloc[0]
            a, c_ = r["(다) 현행 예측 비율(÷5+9 초과 승차)"], r["(나) 퇴장 시간대 관측 비율(÷5+9 초과 승차)"]
            w(f"| {g} | {nm} | {r['(가) 하루 OD 개찰구 비율(기점 노선 대비)']:.4f} | {r['노선 몫']:.3f} | {a:.4f} | {c_:.4f} | (다)÷(나) {a / c_:.2f}{' (부호 다름)' if a * c_ < 0 else ''} |")
    w("")
    w("- 전체 25셀 표: `31_close_B_decomposition.csv`. [확인됨(계산)]")
    w("")
    w("**2·4. 후보와 개발 기간 지표(하루 빼기).** H1 역별 ρ_s, H2 공통 ρ, H3 부분 풀링(가중 w_s = 역 간 분산 ÷ (역 간 분산 + 행사일 부트스트랩 표본 분산), 고정 K 없음), T1 = 26번 시각표 중앙값 소요시간 이동(26번 구현 재사용). ρ는 0으로 자르지 않았다. [확인됨]")
    w("")
    w("| 후보 | 요일 | 행사일 | 합 비율 | WAPE | 시간별 WAPE |\n|---|---|---|---|---|---|")
    for _, r in B["TAB"].iterrows():
        w(f"| {r['후보']} | {r['요일유형']} | {r['행사일']} | {r['합 비율']:.3f} | {r['WAPE']:.3f} | {r['시간별 WAPE']:.3f} |")
    w("")
    w("**판정(X − H0·T0, 행사일 쌍체 부트스트랩 95%, 작을수록 X가 나음)**")
    w("")
    w("| X | 요일 | 합 비율의 1과의 거리 차 [95%] | WAPE 차 [95%] | 시간별 WAPE 차 [95%] |\n|---|---|---|---|---|")
    J = B["JUD"]
    for (x, g), y in J.groupby(["X", "요일유형"], sort=False):
        cells = []
        for m in ["|합 비율−1|", "WAPE", "시간별 WAPE"]:
            r = y[y["지표"] == m].iloc[0]
            cells.append(f"{r['차이']:+.3f} [{r['하']:+.3f}, {r['상']:+.3f}] **{r['판정'].replace('X', x).replace('Y', 'H0')}**")
        w(f"| {x} | {g} | " + " | ".join(cells) + " |")
    w("")
    w("- 합 비율 지표는 |합 비율 − 1|의 차이다. 절댓값이라 부트스트랩 분포가 비대칭이어서 주말 행처럼 점추정이 95% 구간 밖에 놓일 수 있다. 판정은 구간만으로 했다. [확인됨(계산)]")
    h3 = B["info"][("H3", "T0")]
    w("- H3 역 간 분산: " + ", ".join(f"{g} {v['H3']['between']:.3f}" for g, v in h3.items()) + "(둘 다 0보다 커서 H3 ≠ H2). 주말 역 간 분산이 큰 것은 예측합이 음수·0 근처인 역(언주·봉은사 등)의 ρ_s가 커서다(아래 ρ 구간). [확인됨(계산)]")
    w("")
    V = BV["V"]
    w(f"**5. 새 검증 2025-10~12 (한 번).** 개발에서 세 지표 모두 H0보다 나은 후보(평일 H1·H2·H3)만 평가했다. ρ는 개발 전체로 추정. 행사일: 평일 {BV['n_new'].get('평일', 0)}·주말 {BV['n_new'].get('주말', 0)}. 2025-01~09는 참고. [확인됨]")
    w("")
    w("| 후보 | 구간 | 행사일 | 합 비율(X / H0) | 1과의 거리 판정 | WAPE(X / H0) | WAPE 판정 | 시간별 WAPE(X / H0) | 시간별 판정 |\n|---|---|---|---|---|---|---|---|---|")
    for (x, lab), y in V.groupby(["후보", "구간"], sort=False):
        r1, r2, r3 = (y[y["지표"] == m].iloc[0] for m in ["|합 비율−1|", "WAPE", "시간별 WAPE"])
        f = lambda r: f"{r['판정'].replace('X', x).replace('Y', 'H0')} [{r['하']:+.3f}, {r['상']:+.3f}]"
        w(f"| {x} 평일 | {lab} | {int(r1['행사일'])} | {r1['X 값']:.2f} / {r1['H0 값']:.2f} | {f(r1)} | {r2['X 값']:.2f} / {r2['H0 값']:.2f} | {f(r2)} | {r3['X 값']:.2f} / {r3['H0 값']:.2f} | {f(r3)} |")
    w("")
    w("- **결론: 채택하지 않음(현행 H0·T0 유지).** 새 검증에서 WAPE·시간별 WAPE는 낫지만 합 비율은 차이 없음이라 지표 간 판정이 갈리고, 평일 후보도 셋이다. 이 둘을 정하는 규칙이 지시서에 없어 기본값(현행 유지)을 적용했다. 사람 결정이 필요하다. 개발과 새 검증 판정이 서로 반대인 곳은 없다. [확인됨]")
    w("")
    neg = B["neg"]
    w(f"**6. 음수 예측 (역, 날짜):** 개발 {len(neg)}개(주말 {int((neg['g'] == '주말').sum())}·평일 {int((neg['g'] == '평일').sum())}). 원인 후보: 하루 OD 개찰구 비율이 음수 {int((neg['개찰구 비율'] < 0).sum())}개(주말 봉은사·삼성중앙·선정릉), 입력(퇴장 시간대 초과 승차 합)이 음수 {int((neg['입력 창 합'] < 0).sum())}개. 수정하지 않았다(`31_close_B_negative_pred.csv`). [확인됨(계산)]")
    w("")
    chk = B["checks"]
    w("| 점검 | 방법 | 결과 |\n|---|---|---|")
    w(f"| 재현 | 26번 기준선(개발 H0·T0) 차 {B['repro']:.1e} | {ok(B['repro'] < 1e-9)} |")
    w(f"| 보존 | Σ보정 예측 + Σ이월(열차에 남는 인원) − Σ현행 예측, 후보별 최대 {max(abs(v['보존']) for v in chk.values()):.1e} | {ok(max(abs(v['보존']) for v in chk.values()) < 1e-6)} |")
    w(f"| 입력 누수 | 하루 빼기에서 빠진 날이 ρ 추정에 들어간 횟수 {sum(v['누수'] for v in chk.values())} (새 검증 ρ는 개발 날만) | {ok(sum(v['누수'] for v in chk.values()) == 0)} |")
    w("| 기간 | 개발·2025-01~09는 26번 캐시, 2025-10~12는 27번 캐시(원자료 2025-12-31까지), 2026 자료 안 엶 | 합격 |")
    w(f"| 부호·범위 | 음수 예측 (역, 날짜) {len(neg)}개 표시 | 합격(표시) |")
    w("")
    # 단계 C
    w("## 단계 C. 최종 정리 (3-1 닫기)")
    w("")
    w("**1. 항목별 종결표**")
    w("")
    u5 = "29번 U5 반폭 ≤ 0.15%p, 5·9호선 모두 '아님'"
    w("| 항목 | 상태 | 근거 | 3-2로 넘기는 폭 |\n|---|---|---|---|")
    g5 = U1[(U1["호선"] == "5") & (U1["요일유형"] == "평일")].iloc[0]
    w(f"| U1 이탈 비율 날짜 표본 | 자료 한계로 닫음 | 27번 S2: 추정기 대안(E1~E3) 주말 LOO 10% 이상 개선 없음, 29번: 주원인 방향 비율·평일 2024-05-31 | 반폭 최대 {g5['최댓값']:.1f}%p(5호선 평일, 아래 표) |")
    w("| U2 개찰구 하차 몫 | 채택 안 함(사람 결정 필요) | 이 보고서 단계 B: 새 검증 WAPE·시간별은 낫고 합 비율은 차이 없음, 후보 3개 | 현행 예측÷관측 평일 1.54(개발)·1.72(2025-10~12), 주말 0.62·0.73배; ρ 구간 아래 |")
    w(f"| U3 환승 시간 | 자료 한계로 닫음 | 30번: 개찰구 관측으로 검증 불가, 이 보고서 단계 A 폭 | ΔC 변화 최대 {SA[SA['방식'] == 'A']['변화 최댓값(%p)'].max():.1f}%p(A)·{SA[SA['방식'] == 'A\'']['변화 최댓값(%p)'].max():.1f}%p(A') |")
    w("| U4 5↔9 기점 귀속 | 자료 한계로 닫음 | 27·28번: 실측 없음, 기울기만 | 귀속 +5%p당 ΔC −2.39~+1.11%p(28번) |")
    w(f"| U5 주말 평소 목적지 분포 | 채택 안 함(영향 작음) | {u5} | 반폭 ≤ 0.15%p |")
    w("")
    w("**2. 3-2로 넘기는 불확실성 폭 (합치지 않음)**")
    w("")
    w("| 항목 | 호선·요일 | 중앙값 | 90분위 | 최댓값 | 단위·출처 |\n|---|---|---|---|---|---|")
    for _, r in U1.iterrows():
        w(f"| U1 | {r['호선']}호선 {r['요일유형']} | {r['중앙값']:.2f} | {r['분위90']:.2f} | {r['최댓값']:.2f} | ΔC 90% 반폭 %p, 29번 평가 칸 |")
    for _, r in SA.iterrows():
        w(f"| U3 ({r['방식']}) | {r['호선']}호선 {r['요일유형']} | - | - | {r['변화 최댓값(%p)']:.2f} | ΔC 변화 %p, 단계 A (라) |")
    rc = R[R["역"] == "공통(H2)"]
    for _, r in rc.iterrows():
        w(f"| U2 | 공통 ρ {r['요일유형']} | {r['ρ']:.2f} | - | [{r['하']:.2f}, {r['상']:.2f}] | 보정계수(채택 안 함), 개발 행사일 부트스트랩 95% |")
    w("| U4 | 5·9호선 | - | - | −2.39 ~ +1.11 | 귀속 +5%p당 ΔC %p, 28번 |")
    w("")
    w("- 역별 ρ_s와 95% 구간: `31_close_C_rho_ci.csv`(예: 평일 석촌 " + f"{R[(R['요일유형'] == '평일') & (R['역'] == '석촌(9)')]['ρ'].iloc[0]:.2f} [{R[(R['요일유형'] == '평일') & (R['역'] == '석촌(9)')]['하'].iloc[0]:.2f}, {R[(R['요일유형'] == '평일') & (R['역'] == '석촌(9)')]['상'].iloc[0]:.2f}], 주말 언주 {R[(R['요일유형'] == '주말') & (R['역'] == '언주(9)')]['ρ'].iloc[0]:.1f}). [확인됨(계산)]")
    w("")
    w("**3. 자료 한계로 닫는 이유**")
    w("")
    w("| 항목 | 필요한 자료 | 확인된 입수 가능성 |\n|---|---|---|")
    w("| U1 | 행사일 역별 OD 날짜 추가 | 지금 가진 역별 OD는 말일 45일(행사일 9일) [확인됨]. 다른 날짜 입수 [미확인] |")
    w("| U2 | 퇴장 시간대 역별 하차 몫(시간대별 역 OD) | 승하차 패널은 시간대별이나 기점 구분이 없음 [확인됨]. STCIS 15분 OD는 동 단위 [확인됨]. 시간대별 역 OD [미확인] |")
    w("| U3 | 환승역 호선 쌍별·시간대별 환승 인원 | 환승인원정보는 역 단위 기간 평균, 호선 쌍·시간 없음 [확인됨]. 그 밖 [미확인] |")
    w("| U4 | 올림픽공원 개찰구 → 탑승 노선 관측 | [미확인] |")
    w("| U5 | 주말 비행사 말일 OD | 말일 OD 중 비행사 주말 1일 [확인됨] |")
    w("")
    w(f"**4. 도달한 정확도 한계:** 가장 큰 폭은 U1(날짜 표본)이며, 5호선 평일 ΔC 90% 반폭 최댓값 {g5['최댓값']:.1f}%p(중앙값 {g5['중앙값']:.2f}%p)다. [확인됨(29번)]")
    w("")
    w("**5. 사용한 기준의 출처**")
    w("")
    w("| 기준 | 출처 |\n|---|---|")
    w("| 슬롯 τ50·τ75 | 데이터에서 구함(28번) |")
    w("| 판정(쌍체 부트스트랩 95%, 0 포함 여부) | 통계 규칙(지시서 판정 규칙) |")
    w("| 현행 유지 기본값, 새 검증 필수 | 지시서 판정 규칙 |")
    w("| H3 가중 w_s | 데이터에서 구함(역 간 분산·부트스트랩 표본 분산, 지시서 식) |")
    w("| T1 이동 시간 | 데이터에서 구함(26번 시각표 중앙값) |")
    w("| U1 반폭(5·95 백분위), ρ 구간(2.5·97.5) | 통계 규칙 |")
    w("| 환승 도보 시간(쌍 평균, All 포함) | 데이터에서 구함(30번 표) |")
    w("- 지시서 규칙 밖의 새 숫자 기준은 쓰지 않았다 → 합격. 단, 지표 간 판정 불일치·후보 복수일 때의 결론 규칙이 없어 기본값을 적용했다(새 기준 아님). [확인됨]")
    w("")
    w("**6. 이번에 한 일 / 하지 않은 일**")
    w("- 한 일: 단계 0 확인, U3 폭(A·A'·B), U2 재판정(개발 LOO, 새 검증 한 번), 종결표·폭 표·자료 한계 표. [확인됨]")
    w("- 하지 않은 일: 시각표 대기 계산, 지표 결합 규칙 만들기, 후보 중 하나 고르기, 원인 해석, 파이프라인 반영. [확인됨]")
    w("- 메인 설정·기존 스크립트·산출은 바꾸지 않았다. [확인됨]")
    w("")
    w("## 제안")
    w("- U2는 '여러 지표가 갈릴 때 무엇으로 정할지(예: WAPE 하나)'와 '후보가 여럿일 때 고르는 방법'을 사람이 정하면, 저장된 표로 바로 다시 판정할 수 있다(파이프라인에 넣을 때는 Params의 개찰구 비율에 요일별 ρ를 곱하고 줄어든 몫을 링크 f에 더하는 스위치를 두는 방식을 제안).")
    pd.DataFrame(A["missing"], columns=["출발", "역", "도착"]).to_csv(PFX + "A_missing.csv", index=False, encoding="utf-8-sig")
    open(PFX + "report.md", "w", encoding="utf-8").write("\n".join(W) + "\n")


if __name__ == "__main__":
    st = sys.argv[1] if len(sys.argv) > 1 else "0"
    if st == "0":
        r = step0()
        print(r["표"].groupby("요일유형").agg(행사일=("date", "size"), sub_25=("sub_25 있음", "sum"), sub9_25=("sub9_25 있음", "sum"),
                                            제외=("제외 목록", "sum"), 심야=("심야(전파분석_제외)", "sum"), C만=("신뢰도 C만", "sum")).to_string())
        print(r["원자료 날짜 수"], r["27번 평가 행사일"])
    elif st == "A":
        A = stepA()
        print(A["check"] | {"neg_rows": None}, A["used"], "채운 쌍", len(A["filled"]), "남은 쌍", len(A["missing"]))
        print(summA(A).round(2).to_string())
        print(pd.concat([v.assign(방식=k) for k, v in A["PC"].items()]).round(3).to_string())
    elif st == "B":
        B = stepB()
        print("재현", B["repro"], B["repro_vals"], "점검", B["checks"])
        print(B["TAB"].round(3).to_string())
        print(B["JUD"].round(4).to_string())
        print({k: v for k, v in B["info"].items()})
        print("음수 예측", len(B["neg"]))
    elif st == "R":
        report()
    elif st == "C0":
        print(rho_ci().round(3).to_string())
        print(u1_stats().round(2).to_string())
    elif st == "Bv":
        cand, V, new = stepB_val()
        print("후보", cand, new.groupby("g").size().to_dict())
        print(V.round(3).to_string())
