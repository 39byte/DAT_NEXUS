# -*- coding: utf-8 -*-
"""
28 v2 마무리: 잡음 기준 τ(단계 A), τ 기준 재판정(B), 환승 소요시간 U3(C), 하차 방향 분해(D)

- 27번 코드는 importlib로 불러 함수만 쓴다. 27번 캐시(outputs/27_cache/) 재사용. 산출 outputs/28_*.
- 환승 소요시간 CSV(data/환승역거리_소요시간_정보.csv, 2026-08-31 기준 시설 자료)는 지시서에서 허용됨.
실행: python 정기세션/scripts/pipeline/28_stage3_prop2b.py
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
from common.line9_official import read_all as read9  # noqa: E402
from common.network import OD_LINE_TO_TT, TRANSFER_MIN, Network, load_timetable, norm_name  # noqa: E402
from common.pipeline import DAYCODE, TT23, Params  # noqa: E402

warnings.filterwarnings("ignore")
OUT = paths.OUT
C27 = os.path.join(OUT, "27_cache")
CACHE = os.path.join(OUT, "28_cache")
PFX = os.path.join(OUT, "28_")
EXCL = {"평일": (20 * 60, 24 * 60), "주말": (18 * 60, 23 * 60)}   # 퇴장 시간대 + 앞 1시간 [시작, 끝)
TT_LINE = {"9호선": "9", "5호선": "5"}


def m27():
    sp = importlib.util.spec_from_file_location("p27", os.path.join(HERE, "27_stage3_prop2.py"))
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


# ---------------------------------------------------------------- A. τ
def detrended(df, keys, period_col, pairs):
    """같은 칸의 연속 기간 차이 − 그 기간 쌍의 전체 칸 중앙 차이, 절댓값."""
    w = df.pivot_table(index=keys, columns=period_col, values="v", aggfunc="first")
    out = []
    for a, b in pairs:
        if a not in w.columns or b not in w.columns:
            continue
        d = (w[b] - w[a]).dropna()
        d = d - d.median()
        out.append(d.abs().rename("abs").reset_index().assign(기간쌍=f"{a}→{b}"))
    return pd.concat(out, ignore_index=True)


def step_a():
    # 9호선 평일
    L9 = read9()
    L9 = L9[L9["요일"] == "평일"].copy()
    L9["v"] = L9["혼잡도(%)"].where(L9["혼잡도(%)"] != 0)
    t = L9["구간시작(분)"]
    L9 = L9[~((t >= EXCL["평일"][0]) & (t < EXCL["평일"][1]))]
    a9 = detrended(L9, ["방향", "열차종류", "역", "구간시작(분)"], "연도", [(2023, 2024), (2024, 2025)])
    a9 = a9.assign(호선="9", 요일유형="평일")
    # 5호선 2024 분기
    L5 = pd.read_csv(os.path.join(OUT, "21_line5_official_long.csv"))
    L5 = L5[L5["파일"].astype(str).isin(["20240331", "20240630", "20240930", "20241231"])].copy()
    L5["v"] = L5["혼잡도(%)"].where(L5["혼잡도(%)"] != 0)
    sp = pd.read_csv(os.path.join(OUT, "21_line5_quarter_spread.csv"))
    bad = sp[(sp["최댓값÷중앙값"] > 1.5) & sp["요일"].isin(["토", "일"])]
    badk = set(zip(bad["역번호"], bad["상하구분"], bad["요일"], bad["구간시작(분)"]))
    L5 = L5[[k not in badk for k in zip(L5["역번호"], L5["상하구분"], L5["요일구분"], L5["구간시작(분)"])]]
    L5["g"] = np.where(L5["요일구분"] == "평일", "평일", "주말")
    t = L5["구간시작(분)"]
    ex = np.where(L5["g"] == "평일", (t >= EXCL["평일"][0]) & (t < EXCL["평일"][1]), (t >= EXCL["주말"][0]) & (t < EXCL["주말"][1]))
    L5 = L5[~ex]
    q = ["20240331", "20240630", "20240930", "20241231"]
    L5["파일"] = L5["파일"].astype(str)
    a5 = detrended(L5, ["역번호", "상하구분", "요일구분", "구간시작(분)"], "파일", list(zip(q[:-1], q[1:])))
    a5["요일유형"] = np.where(a5["요일구분"] == "평일", "평일", "주말")
    a5 = a5.assign(호선="5")
    A = pd.concat([a9[["호선", "요일유형", "구간시작(분)", "기간쌍", "abs"]], a5[["호선", "요일유형", "구간시작(분)", "기간쌍", "abs"]]], ignore_index=True)
    summ = A.groupby(["호선", "요일유형"])["abs"].agg(칸="size", τ50="median", τ75=lambda x: x.quantile(0.75)).reset_index()
    slot = A.groupby(["호선", "요일유형", "구간시작(분)"])["abs"].agg(칸="size", τ50="median", τ75=lambda x: x.quantile(0.75)).reset_index()
    return A, summ, slot, len(badk)


# ---------------------------------------------------------------- 기울기 (U2, U4)
def slopes(M, params, L, rep):
    phi = {g: {lk: params.phi.get((g, lk), np.nan) for lk in L["링크"]} for g in ["평일", "주말"]}
    rows = []
    for g in ["평일", "주말"]:
        h = rep[g]["피크시간"]
        f0 = {(r["경로"], r["순서"]): params.point[g][("f", r["경로"], r["순서"])] for _, r in L.iterrows()}
        s0 = params.point[g]["share9"]
        # U2 a = 0.9 (하차 몫 −10%), 줄어든 몫은 열차에 남음(27번과 같음)
        f2 = {}
        for rname, x in L.groupby("경로"):
            gs = M.gate_series(params, g, rname, L)
            cum = 0.0
            for i, (_, r) in enumerate(x.sort_values("순서").iterrows()):
                f2[(rname, r["순서"])] = f0[(rname, r["순서"])] + 0.1 * cum
                cum += gs[i]
        for lvl in ["중앙값", "90분위"]:
            DB = rep[g][lvl]
            b = M.dC_cells(params, L, g, DB, h, s0, f0, phi[g])
            u2 = M.dC_cells(params, L, g, DB, h, s0, f2, phi[g])
            u4 = M.dC_cells(params, L, g, DB, h, s0 + 0.05 * (1 - s0), f0, phi[g])
            for c0, c2, c4 in zip(b, u2, u4):
                if c0[4] % 60:      # 같은 시간 두 칸은 같은 값 → 정시 칸만
                    continue
                rows.append({"요일유형": g, "입력": lvl, "경로": c0[0], "링크": c0[2], "열차종류": c0[3], "ΔC 기준": c0[5],
                             "U2 기울기(하차 몫 −10%당 %p)": c2[5] - c0[5], "U4 기울기(귀속 +5%p당 %p)": c4[5] - c0[5]})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- C. U3
def read_tt_csv():
    t = pd.read_csv(os.path.join(paths.DATA, "환승역거리_소요시간_정보.csv"), encoding="cp949")
    mm = t["환승소요시간"].astype(str).str.split(":", expand=True).astype(int)
    t["초"] = mm[0] * 60 + mm[1]
    t["출발"] = t["호선"].astype(str)
    t["도착"] = [OD_LINE_TO_TT.get(x, x) if not str(x).endswith("호선") else str(x).replace("호선", "") for x in t["환승노선"]]
    t["도착"] = t["도착"].replace({"공항철도": "공항철도", "경의중앙선": "경의선"})
    t["역"] = t["환승역명"].map(norm_name)
    return t


def net_with_times(tt, daycode, csv):
    net = Network(tt, daycode, origin_no_transfer={"올림픽공원"})
    pair = {(r["출발"], r["역"], r["도착"]): r["초"] / 60 for _, r in csv.iterrows()}
    used, changed = set(), 0
    for (a, b) in list(net.edges):
        if a[0] != b[0] and a[1] == b[1]:
            k = (a[0], a[1], b[0])
            if k in pair:
                net.edges[(a, b)] = pair[k]
                used.add(k)
                changed += 1
    r = [net.idx[a] for a, b in net.edges]
    c = [net.idx[b] for a, b in net.edges]
    net.mat = csr_matrix((list(net.edges.values()), (r, c)), shape=(len(net.nodes), len(net.nodes)))
    unmatched = sorted(set(pair) - used)
    return net, unmatched, changed


def assign_days(net, pairs, L):
    """구조 9일 행사 초과 OD를 배정 → (경로, 순서) 유입, 역 이탈(개찰구+환승), 경로(전임자) 정보."""
    rows, st, paths_ = [], [], {}
    for Lname, tl in TT_LINE.items():
        src = (tl, "올림픽공원")
        sp = net.shortest(src)
        paths_[Lname] = sp[1]
        for (d, g), x in pairs[pairs["승차_호선"] == Lname].groupby(["date", "요일유형"]):
            ex = x.groupby(["하차_호선", "하차_역"])["초과"].sum()
            dem = defaultdict(float)
            for (dl, dn), v in ex.items():
                node = net.dest_node(dl, dn, sp[0])
                if node is None or node == src:
                    continue
                dem[node] += v
            links, trans, gate, _ = net.assign(src, dem, sp)
            E = float(ex.sum())
            for _, r in L[L["호선"] == tl].iterrows():
                rows.append({"date": d, "요일유형": g, "기점노선": Lname, "경로": r["경로"], "순서": int(r["순서"]),
                             "유입": links.get(((tl, r["출발역"]), (tl, r["도착역"])), 0.0), "E": E})
                stn = r["도착역"]
                tr = sum(v for (a, b), v in trans.items() if a == (tl, stn))
                st.append({"date": d, "요일유형": g, "기점노선": Lname, "경로": r["경로"], "역": stn, "이탈": gate.get((tl, stn), 0.0) + tr, "E": E})
    return pd.DataFrame(rows), pd.DataFrame(st)


def path_change(net0, net1, pairs):
    """목적지(행사 초과 수요가 있는 노드)별 최단 경로가 바뀌었는지. 반환: 수(개수 비율), |수요| 가중 비율."""
    out = []
    for g, dc in DAYCODE.items():
        for Lname, tl in TT_LINE.items():
            src = (tl, "올림픽공원")
            s0, s1 = net0[g].shortest(src), net1[g].shortest(src)
            x = pairs[(pairs["승차_호선"] == Lname) & (pairs["요일유형"] == g)].groupby(["하차_호선", "하차_역"])["초과"].sum()
            dem = defaultdict(float)
            for (dl, dn), v in x.items():
                node = net0[g].dest_node(dl, dn, s0[0])
                if node is not None and node != src:
                    dem[node] += abs(v)
            n = w = nc = wc = 0.0
            for node, v in dem.items():
                p0, p1 = net0[g].path(s0[1], src, node), net1[g].path(s1[1], src, node)
                ch = p0 != p1
                n += 1
                w += v
                nc += ch
                wc += v * ch
            out.append({"요일유형": g, "기점노선": Lname, "목적지 수": int(n), "경로 바뀜 목적지": int(nc), "비율(개수)": nc / n if n else np.nan,
                        "비율(|초과| 가중)": wc / w if w else np.nan})
    return pd.DataFrame(out)


def pooled_f(t):
    E = t.drop_duplicates(["date", "기점노선"]).groupby(["요일유형", "기점노선"])["E"].sum()
    s = t.groupby(["요일유형", "경로", "순서", "기점노선"])["유입"].sum().reset_index()
    return {(r["요일유형"], r["경로"], r["순서"]): r["유입"] / E[(r["요일유형"], r["기점노선"])] for _, r in s.iterrows()}


def pooled_exit(t):
    E = t.drop_duplicates(["date", "기점노선"]).groupby(["요일유형", "기점노선"])["E"].sum()
    s = t.groupby(["요일유형", "경로", "역", "기점노선"])["이탈"].sum().reset_index()
    s["비율"] = [v / E[(g, l)] for g, l, v in zip(s["요일유형"], s["기점노선"], s["이탈"])]
    return s


def step_c(M, params, L, rep):
    cp = os.path.join(CACHE, "u3.pkl")
    if os.path.exists(cp):
        return pd.read_pickle(cp)
    csv = read_tt_csv()
    tt = load_timetable(TT23)
    pairs = pd.read_csv(os.path.join(OUT, "31_event_excess_od_pairs.csv"), parse_dates=["date"])
    pairs = pairs[pairs["용도"] == "구조"]
    net0 = {g: Network(tt, dc, origin_no_transfer={"올림픽공원"}) for g, dc in DAYCODE.items()}
    net1, unm, chg = {}, {}, {}
    for g, dc in DAYCODE.items():
        net1[g], unm[g], chg[g] = net_with_times(tt, dc, csv)
    f_rows0, s_rows0, f_rows1, s_rows1 = [], [], [], []
    for g in DAYCODE:
        p = pairs[pairs["요일유형"] == g]
        a, b = assign_days(net0[g], p, L)
        f_rows0.append(a), s_rows0.append(b)
        a, b = assign_days(net1[g], p, L)
        f_rows1.append(a), s_rows1.append(b)
    F0, F1 = pooled_f(pd.concat(f_rows0)), pooled_f(pd.concat(f_rows1))
    repro = max(abs(F0[k] - params.point[k[0]][("f", k[1], k[2])]) for k in F0)
    X0, X1 = pooled_exit(pd.concat(s_rows0)), pooled_exit(pd.concat(s_rows1))
    X = X0.merge(X1, on=["요일유형", "경로", "역", "기점노선"], suffixes=("_3분", "_쌍별"))
    X["변화"] = X["비율_쌍별"] - X["비율_3분"]
    pc = path_change(net0, net1, pairs)
    phi = {g: {lk: params.phi.get((g, lk), np.nan) for lk in L["링크"]} for g in ["평일", "주말"]}
    cells = []
    for g in ["평일", "주말"]:
        h = rep[g]["피크시간"]
        s0 = params.point[g]["share9"]
        f0 = {(r["경로"], r["순서"]): F0[(g, r["경로"], r["순서"])] for _, r in L.iterrows()}
        f1 = {(r["경로"], r["순서"]): F1[(g, r["경로"], r["순서"])] for _, r in L.iterrows()}
        for lvl in ["중앙값", "90분위"]:
            b0 = M.dC_cells(params, L, g, rep[g][lvl], h, s0, f0, phi[g])
            b1 = M.dC_cells(params, L, g, rep[g][lvl], h, s0, f1, phi[g])
            for c0, c1 in zip(b0, b1):
                cells.append({"요일유형": g, "입력": lvl, "경로": c0[0], "링크": c0[2], "열차종류": c0[3], "칸": c0[4], "ΔC 3분": c0[5], "ΔC 쌍별": c1[5], "변화": c1[5] - c0[5]})
    nine = csv[(csv["도착"] == "9")][["호선", "환승역명", "환승노선", "환승소요시간"]]
    res = {"csv": csv, "unm": unm, "chg": chg, "repro": repro, "X": X, "pc": pc, "cells": pd.DataFrame(cells), "nine": nine}
    os.makedirs(CACHE, exist_ok=True)
    pd.to_pickle(res, cp)
    return res


# ---------------------------------------------------------------- D
def step_d():
    rows = []
    for f, lab in [("27_prop2_s5_station_dev.csv", "개발 2023~24"), ("27_prop2_s5_station_new.csv", "2025-10~12")]:
        t = pd.read_csv(os.path.join(OUT, f))
        t["구간"] = lab
        rows.append(t)
    t = pd.concat(rows)
    t["차(예측−관측)"] = t["sp"] - t["so"]
    return t.rename(columns={"g": "요일유형", "key": "역", "sp": "예측합", "so": "관측합", "비": "예측÷관측"})


def main():
    os.makedirs(CACHE, exist_ok=True)
    M = m27()
    A, summ, slot, nbad = step_a()
    summ.to_csv(PFX + "tau.csv", index=False, encoding="utf-8-sig")
    slot.to_csv(PFX + "tau_by_slot.csv", index=False, encoding="utf-8-sig")
    print(summ.round(2).to_string())
    params = Params(n_boot=10)
    L = M.link_table(params)
    rep = json.load(open(os.path.join(C27, "s1_meta.json"), encoding="utf-8"))["rep"]
    sl = slopes(M, params, L, rep)
    sl.to_csv(PFX + "slopes.csv", index=False, encoding="utf-8-sig")
    C = step_c(M, params, L, rep)
    C["X"].to_csv(PFX + "u3_exit_change.csv", index=False, encoding="utf-8-sig")
    C["pc"].to_csv(PFX + "u3_path_change.csv", index=False, encoding="utf-8-sig")
    C["cells"].to_csv(PFX + "u3_cells.csv", index=False, encoding="utf-8-sig")
    print("U3 재현", C["repro"], "바뀐 환승 링크", C["chg"], "매칭 안 된 쌍 수", {g: len(v) for g, v in C["unm"].items()})
    print(C["pc"].round(3).to_string())
    print("ΔC 변화 최대", C["cells"]["변화"].abs().max(), "이탈 변화 최대", C["X"]["변화"].abs().max())
    D = step_d()
    D.to_csv(PFX + "direction.csv", index=False, encoding="utf-8-sig")
    pd.to_pickle({"A": A, "summ": summ, "slot": slot, "nbad": nbad, "sl": sl, "C": C, "D": D, "rep": rep}, os.path.join(CACHE, "all.pkl"))


if __name__ == "__main__" and len(sys.argv) == 1:
    main()


# ---------------------------------------------------------------- A2. 슬롯별 τ (사람 지시: 시간대 구분 대신 같은 30분 슬롯 τ)
EXIT = {"평일": (21 * 60, 24 * 60), "주말": (19 * 60, 23 * 60)}
ENTRY9 = {2023: [(16 * 60, 18 * 60), (14 * 60, 16 * 60)], 2024: [(16 * 60, 18 * 60)], 2025: [(15 * 60, 17 * 60)]}   # 휴일 조사일 행사 예정 시작 −2시간 ~ 시작
MIN_CELLS = 30
SURVEY9 = {2023: ["2023-11-25", "2023-11-26"], 2024: ["2024-11-23", "2024-11-24"], 2025: ["2025-11-22", "2025-11-23"]}


def corridor_stations(params):
    out = defaultdict(set)
    for _, r in params.links.iterrows():
        out[r["호선"]].add(norm_name(r["출발역"]))
    return out


def in_any(t, wins):
    return any(a <= t < b for a, b in wins)


def slot_tau(params):
    cor = corridor_stations(params)
    recs = []
    # 9호선 평일·휴일, 2023~2025만 읽음
    L9 = read9(years=[2023, 2024, 2025])
    L9["v"] = L9["혼잡도(%)"].where(L9["혼잡도(%)"] != 0)
    L9["역n"] = L9["역"].map(norm_name)
    for sheet, g in [("평일", "평일"), ("휴일", "주말")]:
        x = L9[L9["요일"] == sheet]
        w = x.pivot_table(index=["방향", "열차종류", "역n", "구간시작(분)"], columns="연도", values="v", aggfunc="first")
        for a, b in [(2023, 2024), (2024, 2025)]:
            d = (w[b] - w[a]).dropna().reset_index()
            d.columns = ["방향", "열차종류", "역", "슬롯", "d"]
            ev = [(EXIT[g],)] if True else None
            wins = [EXIT[g]] + ((ENTRY9[a] + ENTRY9[b]) if g == "주말" else [])
            affected = d["슬롯"].map(lambda t: in_any(t, wins))
            incor = d["역"].isin(cor["9"])
            d = d[~(affected & incor)].copy()
            d["abs"] = (d["d"] - d["d"].median()).abs()
            d["구분"] = np.where(d["슬롯"].map(lambda t: in_any(t, [EXIT[g]])), "나", "가")
            recs.append(d.assign(호선="9", 요일유형=g, 기간쌍=f"{a}→{b}")[["호선", "요일유형", "방향", "열차종류", "역", "슬롯", "구분", "기간쌍", "abs"]])
    # 5호선 2024 분기
    L5 = pd.read_csv(os.path.join(OUT, "21_line5_official_long.csv"))
    q = ["20240331", "20240630", "20240930", "20241231"]
    L5["파일"] = L5["파일"].astype(str)
    L5 = L5[L5["파일"].isin(q)].copy()
    L5["v"] = L5["혼잡도(%)"].where(L5["혼잡도(%)"] != 0)
    sp = pd.read_csv(os.path.join(OUT, "21_line5_quarter_spread.csv"))
    bad = sp[(sp["최댓값÷중앙값"] > 1.5) & sp["요일"].isin(["토", "일"])]
    badk = set(zip(bad["역번호"], bad["상하구분"], bad["요일"], bad["구간시작(분)"]))
    L5 = L5[[k not in badk for k in zip(L5["역번호"], L5["상하구분"], L5["요일구분"], L5["구간시작(분)"])]]
    L5["역n"] = L5["역"].map(norm_name)
    w = L5.pivot_table(index=["요일구분", "상하구분", "역n", "구간시작(분)"], columns="파일", values="v", aggfunc="first")
    for a, b in zip(q[:-1], q[1:]):
        d = (w[b] - w[a]).dropna().reset_index()
        d.columns = ["요일구분", "방향", "역", "슬롯", "d"]
        d["요일유형"] = np.where(d["요일구분"] == "평일", "평일", "주말")
        parts = []
        for g, y in d.groupby("요일유형"):
            affected = y["슬롯"].map(lambda t: in_any(t, [EXIT[g]]))
            y = y[~(affected & y["역"].isin(cor["5"]))].copy()
            y["abs"] = (y["d"] - y["d"].median()).abs()
            y["구분"] = np.where(y["슬롯"].map(lambda t: in_any(t, [EXIT[g]])), "나", "가")
            parts.append(y)
        d = pd.concat(parts)
        recs.append(d.assign(호선="5", 열차종류="전체", 기간쌍=f"{a}→{b}")[["호선", "요일유형", "방향", "열차종류", "역", "슬롯", "구분", "기간쌍", "abs"]])
    R = pd.concat(recs, ignore_index=True)
    # (가) 슬롯: 방향·종류 합침, (나) 슬롯: 같은 방향·같은 종류
    ga = R[R["구분"] == "가"].groupby(["호선", "요일유형", "슬롯"])["abs"].agg(칸="size", τ50="median", τ75=lambda x: x.quantile(0.75)).reset_index()
    ga["방향"], ga["열차종류"] = "전체", "전체"
    na = R[R["구분"] == "나"].groupby(["호선", "요일유형", "방향", "열차종류", "슬롯"])["abs"].agg(칸="size", τ50="median", τ75=lambda x: x.quantile(0.75)).reset_index()
    T = pd.concat([ga.assign(구분="가"), na.assign(구분="나")], ignore_index=True)
    T["판정 가능"] = T["칸"] >= MIN_CELLS
    return R, T


def cell_dir(params, line, a, b):
    if line == "9":
        return params.off9.direction(a, b) if hasattr(params.off9, "direction") else "하선"
    return params.dir_of.get(("5", a, b))


def attach_tau(cells, T, params, L):
    lk = {r["링크"]: (r["호선"], r["출발역"], r["도착역"]) for _, r in L.iterrows()}
    kmap = {"급행": "급행", "완행": "일반", "전체": "전체"}
    tn = T[T["구분"] == "나"].set_index(["호선", "요일유형", "방향", "열차종류", "슬롯"])
    out = []
    for _, r in cells.iterrows():
        line, a, b = lk[r["링크"]]
        dr = cell_dir(params, line, a, b)
        k = (line, r["요일유형"], dr, kmap[r["열차종류"]], int(r["칸"]))
        if k in tn.index:
            t = tn.loc[k]
            out.append((dr, t["칸"], t["τ50"], t["τ75"], bool(t["판정 가능"])))
        else:
            out.append((dr, 0, np.nan, np.nan, False))
    c = cells.copy()
    c[["방향", "τ칸", "τ50", "τ75", "τ가능"]] = pd.DataFrame(out, index=c.index)
    return c


def judge_B(cells27, T, params, L):
    c = cells27[cells27["원천"].isin(["U1", "U5"])].copy()
    c["반폭"] = (c["90% 상"] - c["90% 하"]) / 2
    c = attach_tau(c, T, params, L)
    rows = []
    for (u, g), x in c.groupby(["원천", "요일유형"]):
        ok = x[x["τ가능"]]
        ev = ok[ok["ΔC 기준"] > ok["τ50"]]
        n50, n75 = int((ev["반폭"] >= ev["τ50"]).sum()), int((ev["반폭"] >= ev["τ75"]).sum())
        verdict = "강한 개선 대상" if n75 else ("개선 대상" if n50 else ("아님" if len(ev) else "판정 불가"))
        top = ev.assign(r=ev["반폭"] / ev["τ50"]).sort_values("r", ascending=False).head(1)
        rows.append({"원천": u, "요일유형": g, "전체 칸": len(x), "τ 판정 불가 칸": int((~x["τ가능"]).sum()), "평가 대상 칸": len(ev),
                     "반폭≥τ50": n50, "반폭≥τ75": n75, "판정": verdict,
                     "최대 반폭/τ50 칸": (f"{top.iloc[0]['링크']} {top.iloc[0]['열차종류']} {int(top.iloc[0]['칸']) // 60}:{int(top.iloc[0]['칸']) % 60:02d} ({top.iloc[0]['입력']}) "
                                       f"반폭 {top.iloc[0]['반폭']:.2f} / τ50 {top.iloc[0]['τ50']:.2f}·τ75 {top.iloc[0]['τ75']:.2f}") if len(top) else "-"})
    return pd.DataFrame(rows), c


def judge_C(u3cells, T, params, L):
    c = attach_tau(u3cells, T, params, L)
    c["a"] = c["변화"].abs()
    rows = []
    for (g, ln), x in c.assign(호선=c["경로"].str[0]).groupby(["요일유형", "호선"]):
        ok = x[x["τ가능"]]
        ev = ok[ok["ΔC 3분"] > ok["τ50"]]
        top = ev.assign(r=ev["a"] / ev["τ50"]).sort_values("r", ascending=False).head(1)
        rows.append({"요일유형": g, "호선": ln, "전체 칸": len(x), "τ 판정 불가 칸": int((~x["τ가능"]).sum()), "평가 대상 칸": len(ev),
                     "|변화|≥τ50": int((ev["a"] >= ev["τ50"]).sum()), "|변화|≥τ75": int((ev["a"] >= ev["τ75"]).sum()),
                     "|변화| 최대 칸": (f"{top.iloc[0]['링크']} {top.iloc[0]['열차종류']} ({top.iloc[0]['입력']}) {top.iloc[0]['변화']:+.2f} / τ50 {top.iloc[0]['τ50']:.2f}·τ75 {top.iloc[0]['τ75']:.2f}") if len(top) else "-"})
    return pd.DataFrame(rows), c


def run_slot():
    params = Params(n_boot=10)
    M = m27()
    L = M.link_table(params)
    R, T = slot_tau(params)
    T.to_csv(PFX + "tau_slot.csv", index=False, encoding="utf-8-sig")
    cells27 = pd.read_parquet(os.path.join(C27, "s1_cells.parquet"))
    B, Bc = judge_B(cells27, T, params, L)
    Bc.to_csv(PFX + "B_cells.csv", index=False, encoding="utf-8-sig")
    C = pd.read_pickle(os.path.join(CACHE, "u3.pkl"))
    CJ, Cc = judge_C(C["cells"], T, params, L)
    Cc.to_csv(PFX + "C_cells.csv", index=False, encoding="utf-8-sig")
    pd.to_pickle({"T": T, "B": B, "CJ": CJ, "Bc": Bc, "Cc": Cc}, os.path.join(CACHE, "slot.pkl"))
    print(B.to_string())
    print(CJ.to_string())


# ---------------------------------------------------------------- 보고서
def report():
    Z = pd.read_pickle(os.path.join(CACHE, "all.pkl"))
    summ, slot, sl, C, D, rep = Z["summ"], Z["slot"], Z["sl"], Z["C"], Z["D"], Z["rep"]
    cells27 = pd.read_parquet(os.path.join(C27, "s1_cells.parquet"))
    cells27["반폭"] = (cells27["90% 상"] - cells27["90% 하"]) / 2
    W = []
    w = W.append
    g9 = summ[(summ["호선"] == "9")].iloc[0]
    w("# 28번 보고서 — v2 마무리: τ 기준 재판정, 환승 소요시간(U3), 하차 방향 분해")
    w("")
    w("- 실행: `python 정기세션/scripts/pipeline/28_stage3_prop2b.py` (27번 함수·캐시 재사용, 중간 결과 `outputs/28_cache/`)")
    w("- 산출: 28_tau.csv, 28_tau_by_slot.csv, 28_slopes.csv, 28_u3_cells.csv, 28_u3_exit_change.csv, 28_u3_path_change.csv, 28_direction.csv")
    w("")
    w("## 한 페이지 요약")
    SL = pd.read_pickle(os.path.join(CACHE, "slot.pkl"))
    T, B, CJ = SL["T"], SL["B"], SL["CJ"]
    w("- **τ는 같은 30분 슬롯의 값을 쓴다(사람 지시).** (가) 퇴장 시간대 밖 슬롯 = 그 슬롯의 모든 칸, (나) 퇴장 시간대 안 슬롯 = 관심 구간 밖 링크의 같은 방향·같은 열차 종류 칸. 칸 30개 미만 슬롯은 판정 불가. 9호선 주말은 휴일 시트(2023·2024·2025, 단일 조사일 기준)로 구했다. [확인됨]")
    for _, r in B.iterrows():
        w(f"- **{r['원천']} {r['요일유형']}: {r['판정']}** — 평가 대상 칸 {r['평가 대상 칸']}(ΔC > 슬롯 τ50), 반폭 ≥ τ50 {r['반폭≥τ50']}칸·≥ τ75 {r['반폭≥τ75']}칸, τ 판정 불가 {r['τ 판정 불가 칸']}칸. [확인됨(계산)]")
    w("- **9호선 칸은 모두 판정 불가다.** 퇴장 시간대 슬롯의 관심 구간 밖 9호선 칸이 일반 26~28칸(14개 역 × 기간 쌍 2), 급행 10칸으로 30칸에 못 미친다. 그래서 U1·U5 판정은 5호선 링크로만 났다. [확인됨(계산)]")
    pc = C["pc"]
    w(f"- **U3(환승 소요시간):** 경로가 바뀐 목적지 비율(초과 절댓값 가중) 9호선 기점 {pc[pc['기점노선'] == '9호선']['비율(|초과| 가중)'].min():.0%}~{pc[pc['기점노선'] == '9호선']['비율(|초과| 가중)'].max():.0%}, "
      f"5호선 기점 {pc[pc['기점노선'] == '5호선']['비율(|초과| 가중)'].min():.0%}~{pc[pc['기점노선'] == '5호선']['비율(|초과| 가중)'].max():.0%}. "
      f"역 이탈 비율 변화 최대 {C['X']['변화'].abs().max():.3f}(주말 왕십리 0.128 → 0.272), 관심 구간 ΔC 변화 최대 {C['cells']['변화'].abs().max():.1f}%p(평일 90분위 5호선 왕십리 이후 링크). "
      + "슬롯 τ 대비: " + "; ".join(f"{r['요일유형']} {r['호선']}호선 평가 칸 {r['평가 대상 칸']} 중 |변화| ≥ τ50 {r['|변화|≥τ50']}·≥ τ75 {r['|변화|≥τ75']}" + (" (전부 판정 불가)" if r['평가 대상 칸'] == 0 else "") for _, r in CJ.iterrows())
      + ". 반영 여부는 판정하지 않았다. [확인됨(계산)]")
    w("- **하차 방향 분해:** 평일 과대·주말 과소에 가장 크게 기여한 역은 아래 표 4. 원인 해석은 쓰지 않았다. [확인됨(계산)]")
    w("- 메인 설정·기존 스크립트·기존 산출은 바꾸지 않았다. [확인됨]")
    w("")
    w("## 1. 잡음 기준 τ (단계 A)")
    w("")
    w("| 호선 | 요일유형 | 칸(차이 수) | τ50 (%p) | τ75 (%p) | 자료 |\n|---|---|---|---|---|---|")
    for _, r in summ.iterrows():
        src = "9호선 공식 평일 2023→2024, 2024→2025" if r["호선"] == "9" else ("5호선 2024 분기 Q1→Q2→Q3→Q4" + (", 오염 칸 제외" if r["요일유형"] == "주말" else ""))
        w(f"| {r['호선']} | {r['요일유형']} | {int(r['칸']):,} | {r['τ50']:.2f} | {r['τ75']:.2f} | {src} |")
    w("| 9 | 주말 | - | 없음 | 없음 | 지시서가 9호선 평일 시트만 지정 |")
    w("")
    w("- 방법: 같은 (구간·방향·열차 종류·30분 칸) 연속 기간 차이 − 그 기간 쌍의 전체 칸 중앙 차이, 절댓값. 퇴장 시간대와 앞 1시간(평일 20:00~23:59, 휴일 18:00~22:59) 제외. 0은 결측(21번 A0 규칙). [확인됨]")
    w(f"- 5호선 주말 오염 칸: 21번 A7' 표시 규칙(분기 최댓값÷중앙값 > 1.5, 토·일) {Z['nbad']}칸 제외. [확인됨]")
    w("- 시간대별(낮/저녁 피크) τ: **정의 없음 → 계산하지 않음.** 30분 칸별 τ50·τ75·칸 수는 `28_tau_by_slot.csv`에 있어 범위가 정해지면 바로 낼 수 있다. [확인됨]")
    w("- 한계: 조사일·분기 간 차이에는 실제 수요 변화와 조사 방법 차이가 섞이고, 9호선은 해마다 조사 기간 1개(평일 5일 평균)라 기간 쌍이 2개뿐이다. 5호선 분기 파일은 조사일이 공개되지 않았다. [확인됨]")
    w("")
    w("**슬롯별 τ (사람 지시로 시간대 구분 대신 사용).** 평가 칸이 있는 퇴장 시간대 슬롯((나), 관심 구간 밖 같은 방향·종류):")
    w("")
    w("| 호선 | 요일 | 방향 | 종류 | 슬롯 | 칸 | τ50 | τ75 | 판정 가능 |\n|---|---|---|---|---|---|---|---|---|")
    ev_slots = {("평일", 1320), ("평일", 1350), ("주말", 1260), ("주말", 1290)}
    tn = T[(T["구분"] == "나") & np.array([(g, sl_) in ev_slots for g, sl_ in zip(T["요일유형"], T["슬롯"])])]
    tn = tn[((tn["호선"].astype(str) == "9") & (tn["방향"] == "하선")) | ((tn["호선"].astype(str) == "5"))]
    for _, r in tn.sort_values(["호선", "요일유형", "방향", "열차종류", "슬롯"]).iterrows():
        w(f"| {r['호선']} | {r['요일유형']}{' (휴일 시트, 단일 조사일 기준)' if str(r['호선']) == '9' and r['요일유형'] == '주말' else ''} | {r['방향']} | {r['열차종류']} | {int(r['슬롯']) // 60}:{int(r['슬롯']) % 60:02d} | {int(r['칸'])} | {r['τ50']:.2f} | {r['τ75']:.2f} | {'예' if r['판정 가능'] else '아니오(30칸 미만)'} |")
    w("")
    w("- 전체 슬롯 표(가·나 모두): `28_tau_slot.csv`. 9호선 휴일 시트: 조사일은 해마다 토·일 2일(2023-11-25·26, 2024-11-23·24, 2025-11-22·23)로 세 해 요일 구성이 같다. [확인됨]")
    w("- 9호선 휴일 시트는 입장 시간대(예정 시작 −2시간~시작: 2023 16~18시·14~16시, 2024 16~18시, 2025 15~17시, events_timing_filled.csv)와 퇴장 시간대 슬롯에서 관심 구간 역 칸을 뺐다. 9호선 휴일 시트의 기간 차이는 단일 조사일(주말 2일 평균) 기준이라 평일(5일 평균)보다 흔들림이 클 수 있다. [확인됨]")
    w("- 위 '1. 잡음 기준 τ' 표는 이전 실행(시간대 미구분)의 값으로 참고용이다. 판정에는 슬롯별 τ만 썼다. [확인됨]")
    w("")
    w("## 2. U1·U5 재판정과 U2·U4 기울기 (단계 B)")
    w("")
    w("평가 대상 칸 = ΔC 기준 > 그 칸 슬롯 τ50. 판정: 90% 구간 반폭 ≥ τ50 → 개선 대상, ≥ τ75 → 강한 개선 대상(지시서).")
    w("")
    w("| 원천 | 요일 | 전체 칸 | τ 판정 불가 | 평가 대상 | 반폭≥τ50 | 반폭≥τ75 | 판정 | 반폭/τ50이 가장 큰 칸 |\n|---|---|---|---|---|---|---|---|---|")
    for _, r in B.iterrows():
        w(f"| {r['원천']} | {r['요일유형']} | {r['전체 칸']} | {r['τ 판정 불가 칸']} | {r['평가 대상 칸']} | {r['반폭≥τ50']} | {r['반폭≥τ75']} | **{r['판정']}** | {r['최대 반폭/τ50 칸']} |")
    w("")
    w("- 판정 불가 칸은 모두 9호선 칸이다(슬롯 τ 칸 수 30 미만). 칸별 값: `28_B_cells.csv`. [확인됨(계산)]")
    w("")
    w("**U2·U4 기울기 (판정 없음, 피크 시간 링크별 ΔC 변화)**")
    w("")
    w("| 요일 | 입력 | U2: 하차 몫 −10%당 ΔC 변화 최대(%p) | 그 링크 | U4: 귀속 +5%p당 ΔC 변화 최소~최대(%p) |\n|---|---|---|---|---|")
    for (g, lvl), x in sl.groupby(["요일유형", "입력"]):
        r = x.loc[x["U2 기울기(하차 몫 −10%당 %p)"].idxmax()]
        w(f"| {g} | {lvl} | {r['U2 기울기(하차 몫 −10%당 %p)']:.2f} | {r['링크']} {r['열차종류']} | {x['U4 기울기(귀속 +5%p당 %p)'].min():.2f} ~ {x['U4 기울기(귀속 +5%p당 %p)'].max():.2f} |")
    w("")
    w("- U4는 9호선 링크에서 +, 5호선 링크에서 −(같은 크기의 인원이 옮겨 감). 링크별 값은 `28_slopes.csv`. [확인됨(계산)]")
    w("")
    w("## 3. 환승 소요시간 U3 (단계 C)")
    w("")
    csv = C["csv"]
    w(f"- CSV: cp949, {len(csv)}행, 열 = 연번·호선(출발, 1~8호선)·환승역명·환승노선·환승거리(m)·환승소요시간(mm:ss → 초로 변환). 쌍은 (출발 호선, 역, 환승 노선) 방향별. [확인됨]")
    w(f"- 망 반영: 같은 역 다른 호선 환승 링크 {C['chg']['평일']}개를 쌍별 값으로 바꿈(나머지 3분). 기점 올림픽공원은 지금처럼 환승 링크 없음(승차 호선 고정). 3분으로 다시 배정하면 현재 f와 차이 {C['repro']:.1e}(재현). [확인됨]")
    w("- 매칭 안 된 쌍(망에 그 환승 링크가 없어 반영되지 않음): " + ", ".join(f"{a}호선 {b}→{c}" for a, b, c in C["unm"]["평일"]) + ". [확인됨]")
    w("- 9호선 쌍: CSV에는 1~8호선 → 9호선 방향만 있다(" + ", ".join(f"{r['호선']}호선 {r['환승역명']} {r['환승소요시간']}" for _, r in C["nine"].iterrows()) + "). 9호선 → 다른 노선 방향(올림픽공원 9호선 기점 승객의 석촌·종합운동장 등 환승)은 자료가 없어 3분. [확인됨]")
    w("- 관심 구간 역 이름은 `26_station_map.csv`와 같은 정규화(괄호 부기 제거)로 맞췄다. [확인됨]")
    w("")
    w("| 요일 | 기점 | 목적지 수 | 경로 바뀜 | 비율(개수) | 비율(초과 절댓값 가중) |\n|---|---|---|---|---|---|")
    for _, r in pc.iterrows():
        w(f"| {r['요일유형']} | {r['기점노선']} | {r['목적지 수']} | {r['경로 바뀜 목적지']} | {r['비율(개수)']:.1%} | {r['비율(|초과| 가중)']:.1%} |")
    w("")
    X = C["X"].assign(a=lambda d: d["변화"].abs()).nlargest(6, "a")
    w("| 요일 | 경로 | 역 | 이탈 비율(3분) | 이탈 비율(쌍별) | 변화 |\n|---|---|---|---|---|---|")
    for _, r in X.iterrows():
        w(f"| {r['요일유형']} | {r['경로'].split('(')[0].strip()} | {r['역']} | {r['비율_3분']:.3f} | {r['비율_쌍별']:.3f} | {r['변화']:+.3f} |")
    cc = C["cells"].assign(a=lambda d: d["변화"].abs())
    w("")
    w("| 요일 | 호선 | 관심 구간 ΔC 변화 최대(%p) | 그 칸 | ΔC 3분 → 쌍별 |\n|---|---|---|---|---|")
    for (g, ln), x in cc.assign(호선=lambda d: d["경로"].str[0]).groupby(["요일유형", "호선"]):
        r = x.loc[x["a"].idxmax()]
        w(f"| {g} | {ln} | {r['변화']:+.2f} | {r['링크']} {r['열차종류']} ({r['입력']}) | {r['ΔC 3분']:.1f} → {r['ΔC 쌍별']:.1f} |")
    w("")
    w("")
    w("**슬롯 τ 대비 ΔC 변화 (평가 대상 칸 = ΔC(3분) > 슬롯 τ50)**")
    w("")
    w("| 요일 | 호선 | 전체 칸 | τ 판정 불가 | 평가 대상 | 변화 절댓값≥τ50 | 변화 절댓값≥τ75 | 가장 큰 칸 |\n|---|---|---|---|---|---|---|---|")
    for _, r in CJ.iterrows():
        w(f"| {r['요일유형']} | {r['호선']} | {r['전체 칸']} | {r['τ 판정 불가 칸']} | {r['평가 대상 칸']} | {r['|변화|≥τ50']} | {r['|변화|≥τ75']} | {r['|변화| 최대 칸']} |")
    w("")
    w("- 반영 여부는 판정하지 않는다. 칸별 값: `28_C_cells.csv`. [확인됨(계산)]")
    w("")
    w("## 4. 하차 방향 분해 (단계 D, 27_prop2 S5의 25개 (역, 요일))")
    w("")
    for (p, g), x in D.assign(a=lambda d: d["차(예측−관측)"].abs()).groupby(["구간", "요일유형"], sort=False):
        w(f"**{p} {g}** (합 비율 {x['예측합'].sum() / x['관측합'].sum():.2f}) — 기여 상위 5곳(|예측합 − 관측합|)")
        w("")
        w("| 역 | 예측합 | 관측합 | 예측 − 관측 | 예측÷관측 |\n|---|---|---|---|---|")
        for _, r in x.nlargest(5, "a").iterrows():
            w(f"| {r['역']} | {r['예측합']:,.0f} | {r['관측합']:,.0f} | {r['차(예측−관측)']:+,.0f} | {r['예측÷관측']:.2f} |")
        w("")
    w("- 역별 전체 표: `28_direction.csv`. 예측합이 음수인 (역, 요일)이 있다(주말 봉은사·선정릉·삼성중앙 등). 원인 해석은 쓰지 않는다. [확인됨(계산)]")
    w("")
    w("## 5. 사용한 기준의 출처")
    w("")
    w("| 기준 | 값 | 출처 |\n|---|---|---|")
    w("| τ50·τ75 (호선·요일유형, 시간대 미구분) | 표 1 | 데이터에서 구함(공식 혼잡도 연도·분기 간 칸 차이) |")
    w("| 슬롯별 τ50·τ75 | 28_tau_slot.csv | 데이터에서 구함(같은 30분 슬롯, 사람 지시의 (가)·(나) 규칙) |")
    w("| 9호선 주말 τ | 휴일 시트 2023·2024·2025 | 데이터에서 구함(사람 지시, 단일 조사일 기준) |")
    w("| 입장 시간대 | 예정 시작 −2시간 ~ 시작 | 사람 지시, 시작 시각은 events_timing_filled.csv |")
    w("| 낮/저녁 피크 시간 범위 | 쓰지 않음 | 사람 지시(슬롯 τ로 대체) |")
    w("| 퇴장 시간대 | 평일 21:00~23:59, 휴일 19:00~22:59 | 지시서(24번과 같음). 시간대 미구분 τ(표 1)만 앞 1시간도 뺐음 |")
    w("| 5호선 주말 오염 칸 | 분기 최댓값÷중앙값 > 1.5 | 기존 v10 A7' 표시(21번) |")
    w("| 90% 구간 반폭 | 5·95 백분위 | 통계 규칙(27_prop2 캐시) |")
    w("| 칸 수 하한 30 | 30 | 지시서(단계 A 5) |")
    w("| U2 −10%, U4 +5%p | 기울기 단위 | 지시서 |")
    w("| 환승 시간 없는 쌍 | 3분 | 지시서(현재 값) |")
    w("")
    w("## 한계와 [미확인]")
    w("- τ는 조사 간 차이라 측정 잡음과 실제 수요 변화가 섞인다. [확인됨]")
    w("- 9호선 링크는 슬롯 τ 칸 수가 30에 못 미쳐 U1·U5·U3 모두 판정 불가다. U1·U5 판정은 5호선 링크로만 났다. [확인됨]")
    w("- 9호선 휴일 τ는 단일 조사일(토·일 2일 평균) 기준이다. [확인됨]")
    w("- 2023~2025 9호선 시트만 읽었다. 이전 실행의 단계 A(시간대 미구분 τ)는 read_all 기본값으로 2026 시트까지 메모리에 읽었다(계산에는 2023→2024, 2024→2025 쌍만 사용). [확인됨]")
    w("- 9호선 → 다른 노선 환승 시간은 자료가 없어 3분 그대로다. 9호선 기점 경로 변화는 그 때문에 작게 나왔을 수 있다. [미확인]")
    w("- 평일 행사일 OD 3일, 9호선 신논현~당산 개찰구 검증 불가는 이전과 같다. [확인됨]")
    w("- 메인 설정이나 기존 스크립트는 바꾸지 않았다. [확인됨]")
    w("")
    w("## 제안")
    w("- 9호선 칸을 판정하려면 슬롯 τ의 칸 수 하한(30)을 어떻게 할지 사람이 정해야 한다(예: 같은 슬롯의 양방향 합침 여부).")
    open(PFX + "report.md", "w", encoding="utf-8").write("\n".join(W) + "\n")


if __name__ == "__main__" and "slot" in sys.argv:
    run_slot()
if __name__ == "__main__" and "report" in sys.argv:
    report()
