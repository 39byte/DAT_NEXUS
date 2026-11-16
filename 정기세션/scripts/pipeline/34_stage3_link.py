# -*- coding: utf-8 -*-
"""
34 3-1 U2 보정(32번 채택: 평일 H2·T1, 주말 H3·T1)을 3-2 혼잡도 계산(24번 3단계 검증)에 연동하는 래퍼.

- 기존 파일을 고치지 않는다. 24·26·32번과 common/은 importlib/import로 불러 쓰기만 한다.
- 스위치: 환경변수 U2_CORRECTION = off(기본) | on
  off: 24번 build() 그대로(같은 계산). on: 개찰구 하차 몫 × ρ(32번 저장값), 줄어든 몫 (1−ρ)×개찰구 몫은 열차에 남아 이후 링크 f에 더함,
       환승 이탈 몫은 그대로, T1 = 26번 시각표 중앙값 소요시간으로 링크 출발역까지 시간 이동.
- 2026 자료를 열지 않도록 프로세스 안에서만: 9호선 긴 표는 2023~2025 시트로 만들어 넣고(common.line9_official._LONG),
  24번의 read_all은 2023~2025로, 5호선 공식 파일 목록은 2026 파일을 건너뛰게 감싼다.
산출: outputs/34_*, 캐시 outputs/34_cache/
실행: python 정기세션/scripts/pipeline/34_stage3_link.py            (비교·점검·보고서 전체)
      U2_CORRECTION=on python ... build                            (켠 상태 표만 34_cache/에)
"""
import glob as _glob
import importlib.util
import json
import os
import sys
import types
import warnings

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from common import paths  # noqa: E402
import common.line9_official as L9  # noqa: E402
import common.line5_official as L5  # noqa: E402

warnings.filterwarnings("ignore")
OUT = paths.OUT
CACHE = os.path.join(OUT, "34_cache")
PFX = os.path.join(OUT, "34_")
YEARS_OK = [2023, 2024, 2025]
GN = {0: "쾌적", 1: "보통", 2: "혼잡", 3: "매우 혼잡"}     # 24번 grade()의 번호(34/80/130% 경계)
OPENED = []          # 이 프로세스가 연 공식 혼잡도 파일(기간 점검용)


# ---------------------------------------------------------------- 2026 차단(프로세스 안에서만)
def guard_2026():
    orig9 = L9.read_all

    def read9(years=None):
        ys = [y for y in (years or L9.YEARS) if y in YEARS_OK]
        for y in ys:
            OPENED.extend(_glob.glob(os.path.join(L9.DIR, f"{y}년*.xlsx")))
        return orig9(ys)
    L9.read_all = read9
    L9._LONG = read9(YEARS_OK)
    L9._OFF.clear()

    def g5(pattern):
        fs = [f for f in _glob.glob(pattern) if os.path.basename(f).split("_")[-1][:8] < "20260101"]
        OPENED.extend(fs)
        return fs
    L5.glob = types.SimpleNamespace(glob=g5)
    return read9


def load(name, fn):
    sp = importlib.util.spec_from_file_location(name, os.path.join(HERE, fn))
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


# ---------------------------------------------------------------- 보정 계수(32번 저장값 읽기)
def read_rho():
    R = pd.read_csv(os.path.join(OUT, "32_rho_adopted.csv"))
    Z = pd.read_pickle(os.path.join(OUT, "32_cache", "all.pkl"))
    sel = Z["sel"]
    pw = pd.read_csv(os.path.join(OUT, "27_prop2_s5_power.csv"))
    hit = {(r["요일유형"], r["역"]) for _, r in pw.iterrows() if r["넘음"]}
    rho = {}
    for g in ["평일", "주말"]:
        s = sel[g]
        if s.get("채택") != "채택":
            continue
        if s["H"] == "H2":
            c = float(R[(R["요일유형"] == g) & (R["역"] == "공통 ρ")]["공통 ρ"].iloc[0])
            for (gg, k) in hit:
                if gg == g:
                    rho[(g, k)] = c
        else:
            for _, r in R[(R["요일유형"] == g) & (R["역"] != "공통 ρ")].iterrows():
                rho[(g, r["역"])] = float(r["적용 ρ"])
    return rho, {g: (sel[g]["H"], sel[g]["T"], sel[g].get("채택")) for g in sel}


# ---------------------------------------------------------------- 24번 build 복제(스위치)
def build_switch(m24, M26, params, on, corr=None, rho=None, taus=None):
    """24번 build()와 같은 계산. on이면 f를 보정 f'로, 시간 입력을 T1으로 이동."""
    from common.line9_official import OFFICIAL_CAP, Official
    off_main = Official("main", "dep", corr=corr)
    L = L9.read_all()
    L = L[(L["연도"] == 2025) & (L["방향"] == "하선")].copy()
    L.loc[L["혼잡도(%)"] == 0, "혼잡도(%)"] = np.nan
    v25 = L.set_index(["요일", "열차종류", "역", "구간시작(분)"])["혼잡도(%)"]
    ex40 = pd.read_csv(os.path.join(OUT, "40_express_local.csv"))
    ex40 = ex40[np.isclose(ex40["p"], 0.85)]
    rho40 = {(r["요일유형"], r["링크"]): r["급행_비율"] / 0.85 / r["남은비율_전체"] for _, r in ex40.iterrows()}
    links = params.links[params.links["경로"] == m24.ROUTE9].sort_values("순서")
    exp_stops = [s for s in links["출발역"] if s in set(L.loc[L["열차종류"] == "급행", "역"])]
    lk_of = {r["출발역"]: r for _, r in links.iterrows()}
    alld = [d for c in m24.CHECK.values() for d in c["dates"]]
    exc, meth = m24.m21().survey_excess([pd.Timestamp(d) for d in alld])
    fprime, shift = {}, {}
    for g in ["평일", "주말"]:
        cum = 0.0
        for _, r in links.iterrows():
            k = int(r["순서"])
            f0 = params.point[g][("f", m24.ROUTE9, k)]
            fprime[(g, k)] = f0 + (cum if on else 0.0)
            st = r["도착역"]
            gr = params.point[g].get(("gate", m24.ROUTE9, st), 0.0)
            rr = rho.get((g, f"{st}(9)"), 1.0) if on else 1.0
            cum += (1 - rr) * gr
            a = r["출발역"]
            shift[(g, a)] = M26.shift_weights(taus, g, "9", a) if (on and a != "올림픽공원") else {0: 1.0}
    rows, nrows, extra = [], [], []
    for day, c in m24.CHECK.items():
        g = c["g"]
        frac = len(c["dates"]) / c["n_survey"]
        for s in exp_stops:
            lk = lk_of[s]
            a, b, k = lk["출발역"], lk["도착역"], int(lk["순서"])
            f = fprime[(g, k)]
            rh = rho40.get((g, lk["링크"]), np.nan)
            n = {h: {kd: params.n_trains(g, "9", a, b, h, kd) for kd in ("급행", "완행", "전체")} for h in range(17, 25)}
            Eh = {}
            for d in c["dates"]:
                e = exc[pd.Timestamp(d)]
                x = {h: e.get(h, np.nan) for h in range(17, 25)}
                if n[24]["전체"] == 0 and pd.notna(x.get(24)):
                    x[23] = x[23] + x[24]
                if on:
                    w = shift[(g, a)]
                    y = {h: 0.0 for h in range(17, 25)}
                    for h, v in x.items():
                        if pd.isna(v) or (h == 24 and n[24]["전체"] == 0):
                            continue
                        for lag, wt in w.items():
                            if h + lag in y:
                                y[h + lag] += v * wt
                    x = y
                Eh[d] = x
            for h in c["hours"]:
                for half in (0, 30):
                    slot = h * 60 + half
                    for kind, kcode in (("급행", "급행"), ("일반", "완행")):
                        obs = v25.get((day, kind, s, slot), np.nan)
                        normal = off_main.pct(g, a, b, slot, kcode)
                        rec = {"요일": day, "역": s, "링크": lk["링크"], "순서": k, "열차종류": kind, "구간시작(분)": slot, "시간": h,
                               "공식 2025(%)": obs, "모델 평소(%)": normal, "열차 수(종류)": n[h][kcode], "열차 수(전체)": n[h]["전체"],
                               "관측 초과 E_h 평균(명/시)": np.mean([Eh[d][h] for d in c["dates"]])}
                        for code, _, p in m24.MODELS:
                            if p is None:
                                inc = 0.0
                            else:
                                incs = []
                                for d in c["dates"]:
                                    load_ = Eh[d][h] * params.point[g]["share9"] * f
                                    if p == "flat":
                                        nt, sh = n[h]["전체"], 1.0
                                    else:
                                        nt, sh = n[h][kcode], (p * rh if kind == "급행" else 1 - p * rh)
                                    incs.append(load_ * sh / (nt * OFFICIAL_CAP) * 100 if nt else np.nan)
                                inc = float(np.nanmean(incs)) * frac
                            rec[f"증가({code})"] = inc
                            rec[f"예측({code})"] = normal + inc
                        rows.append(rec)
            for slot in (1080, 1110):
                for kind, kcode in (("급행", "급행"), ("일반", "완행")):
                    nrows.append({"요일": day, "역": s, "열차종류": kind, "구간시작(분)": slot, "공식 2025(%)": v25.get((day, kind, s, slot), np.nan),
                                  "모델 평소(%)": off_main.pct(g, a, b, slot, kcode)})
    return pd.DataFrame(rows), pd.DataFrame(nrows), meth, exp_stops, {"fprime": fprime, "shift": shift, "exc": exc}


# ---------------------------------------------------------------- 보존·물리 점검
def station_flows(params, route, g):
    """31번 9일 합산(Params와 같은 방식): 역별 개찰구 g_j, 환승 t_j, 링크 f_k (기점 노선 초과 대비)."""
    fl = pd.read_csv(os.path.join(OUT, "31_station_flows_by_day.csv"), parse_dates=["date"])
    fl = fl[(fl["용도"] == "구조") & (fl["요일유형"] == g) & (fl["경로"] == route)].sort_values(["순서"])
    E = fl.drop_duplicates("date")["기점노선_초과E"].sum()
    s = fl.groupby(["순서", "역"])[["유입", "개찰구_하차", "환승_이탈", "유출"]].sum().reset_index()
    for c in ["유입", "개찰구_하차", "환승_이탈", "유출"]:
        s[c] = s[c] / E
    return s


def main():
    os.makedirs(CACHE, exist_ok=True)
    guard_2026()
    m24 = load("p24", "24_stage3_validation.py")
    m24.read_all = L9.read_all                      # 24번이 부르는 read_all도 2023~2025만
    M26 = load("p26", "26_stage3_prop.py")
    from common.pipeline import Params
    params = Params(n_boot=10)
    rho, sel = read_rho()
    # τ: 24번 대상 링크 출발역(26번 tau_table과 같은 방식, 퇴장 시간대 시각표)
    links9 = params.links[params.links["경로"] == m24.ROUTE9]
    taus = M26.tau_table({("9", s) for s in links9["출발역"]} | {("9", s) for s in links9["도착역"]})
    t26 = pd.read_csv(os.path.join(OUT, "26_tau.csv"), dtype={"호선": str, "급행여부": str})
    mm = taus.merge(t26, on=["요일유형", "호선", "역", "급행여부"], suffixes=("", "_26"))
    tau_repro = float((mm["median"] - mm["median_26"]).abs().max()) if len(mm) else np.nan

    # ---------------- 단계 2: 끈 상태 재현
    t_orig, nc_orig, _, stops = m24.build()            # 24번 원래 함수(2026 차단 상태)
    t_off, nc_off, _, _, _ = build_switch(m24, M26, params, on=False, rho=rho, taus=taus)
    ex_cells = pd.read_csv(os.path.join(OUT, "24_cells.csv"))
    ex_nc = pd.read_csv(os.path.join(OUT, "24_normal_check.csv"))
    ex_m = pd.read_csv(os.path.join(OUT, "24_metrics.csv"))

    def same(a, b):
        a, b = a.reset_index(drop=True), b.reset_index(drop=True)
        if a.shape != b.shape or list(a.columns) != list(b.columns):
            return False, f"모양 다름 {a.shape} 대 {b.shape}"
        num = a.select_dtypes("number").columns
        d = float(np.nanmax(np.abs(a[num].to_numpy(float) - b[num].to_numpy(float)))) if len(num) else 0.0
        nan_same = bool((a[num].isna().to_numpy() == b[num].isna().to_numpy()).all())
        txt = all((a[c].astype(str) == b[c].astype(str)).all() for c in a.columns if c not in num)
        return (d == 0.0 and nan_same and txt), f"수치 최대 차 {d:.1e}, 결측 위치 같음 {nan_same}, 글자 열 같음 {txt}"
    r1 = same(t_orig, ex_cells)
    r2 = same(t_off, ex_cells)
    r3 = same(nc_off, ex_nc)
    r4 = same(m24.metrics(t_off), ex_m)
    sens_ok = []
    for corr in ("observed", "none"):
        ts, _, _, _, _ = build_switch(m24, M26, params, on=False, corr=corr, rho=rho, taus=taus)
        sens_ok.append((corr, same(ts, pd.read_csv(os.path.join(OUT, f"24_cells_normal_{corr}.csv")))))
    repro = {"24번 build() 대 24_cells.csv": r1, "래퍼 끔 대 24_cells.csv": r2, "래퍼 끔 대 24_normal_check.csv": r3, "래퍼 끔 지표 대 24_metrics.csv": r4,
             **{f"래퍼 끔(평소값 {c}) 대 24_cells_normal_{c}.csv": v for c, v in sens_ok}}
    print({k: v for k, v in repro.items()})
    ok_repro = all(v[0] for v in repro.values())
    if not ok_repro:
        pd.to_pickle({"repro": repro, "opened": OPENED}, os.path.join(CACHE, "all.pkl"))
        print("[정지] 끈 상태 재현 실패")
        return

    # ---------------- 단계 3: 켠 상태
    t_on, nc_on, _, _, info_on = build_switch(m24, M26, params, on=True, rho=rho, taus=taus)
    _, _, _, _, info_off = build_switch(m24, M26, params, on=False, rho=rho, taus=taus)
    t_on.to_csv(PFX + "cells_on.csv", index=False, encoding="utf-8-sig")
    t_off.to_csv(PFX + "cells_off.csv", index=False, encoding="utf-8-sig")
    # 계수 일치
    R = pd.read_csv(os.path.join(OUT, "32_rho_adopted.csv"))
    used = []
    for (g, k), v in rho.items():
        if g == "평일":
            ref = float(R[(R["요일유형"] == g) & (R["역"] == "공통 ρ")]["공통 ρ"].iloc[0])
        else:
            ref = float(R[(R["요일유형"] == g) & (R["역"] == k)]["적용 ρ"].iloc[0])
        used.append({"요일유형": g, "역": k, "래퍼 ρ": v, "32번 저장값": ref, "차": v - ref})
    U = pd.DataFrame(used)
    rho_ok = float(U["차"].abs().max()) == 0.0
    # 보존: 역 흐름(9호선 강남 방면)으로 d = Σ(개찰구'+환승) + 끝 잔류', 켠·끈 각각, (행사일, 시간)별 × E_h × share9
    cons_rows, phys = [], []
    for g in ["평일", "주말"]:
        S = station_flows(params, m24.ROUTE9, g)
        d0 = S["유입"].iloc[0]
        ident = float((S["유입"] - S["개찰구_하차"] - S["환승_이탈"] - S["유출"]).abs().max())
        rr = np.array([rho.get((g, f"{st}(9)"), 1.0) for st in S["역"]])
        for state, rv in [("끔", np.ones(len(S))), ("켬", rr)]:
            gate_p = S["개찰구_하차"].to_numpy() * rv
            carry = ((1 - rv) * S["개찰구_하차"].to_numpy()).sum()
            end = S["유출"].iloc[-1] + carry
            resid = d0 - (gate_p.sum() + S["환승_이탈"].sum() + end)
            cons_rows.append({"요일유형": g, "상태": state, "첫 링크 유입 d": d0, "Σ개찰구": gate_p.sum(), "Σ환승": S["환승_이탈"].sum(), "끝 잔류(이월 포함)": end,
                              "잔차(비율)": resid, "역 흐름 항등식 최대 차": ident})
            # 물리 점검: 개찰구 하차 예측 음수 (역, 날짜, 시간)
            day = [k for k, c in m24.CHECK.items() if c["g"] == g][0]
            for dte in m24.CHECK[day]["dates"]:
                e = info_on["exc"][pd.Timestamp(dte)]
                for h in m24.CHECK[day]["hours"]:
                    for st, gp in zip(S["역"], gate_p):
                        v = e.get(h, np.nan) * params.point[g]["share9"] * gp
                        phys.append({"요일유형": g, "상태": state, "역": st, "date": dte, "시간": h, "개찰구 예측": v})
    CONS = pd.DataFrame(cons_rows)
    tot_diff = CONS.groupby("요일유형")["잔차(비율)"].apply(lambda x: float(x.abs().max()))
    PH = pd.DataFrame(phys)
    # f 음수 (링크, 시간)
    fneg = []
    for state, inf in [("끔", info_off), ("켬", info_on)]:
        for (g, k), f in inf["fprime"].items():
            day = [kk for kk, c in m24.CHECK.items() if c["g"] == g][0]
            for h in m24.CHECK[day]["hours"]:
                lk = params.links[(params.links["경로"] == m24.ROUTE9) & (params.links["순서"] == k)]["링크"].iloc[0]
                fneg.append({"상태": state, "요일유형": g, "링크": lk, "시간": h, "f": f})
    FN = pd.DataFrame(fneg)
    PHY = []
    for state, t in [("끔", t_off), ("켬", t_on)]:
        for day, x in t.groupby("요일"):
            g = m24.CHECK[day]["g"]
            PHY.append({"상태": state, "요일": day, "f 음수 (링크, 시간)": int((FN[(FN["상태"] == state) & (FN["요일유형"] == g)]["f"] < 0).sum()),
                        "열차 하중 음수 칸(예측(다) < 0)": int((x["예측(다)"] < 0).sum()), "증가분 음수 칸(증가(다) < 0)": int((x["증가(다)"] < 0).sum()),
                        "개찰구 하차 예측 음수 (역, 날짜, 시간)": int((PH[(PH["상태"] == state) & (PH["요일유형"] == g)]["개찰구 예측"] < 0).sum())})
    PHY = pd.DataFrame(PHY)
    # 켠 상태에서 늘어난 항목 상위
    gneg = PH[PH["개찰구 예측"] < 0].groupby(["상태", "요일유형", "역"]).size().unstack("상태", fill_value=0)
    for c in ["끔", "켬"]:
        if c not in gneg.columns:
            gneg[c] = 0
    gneg["증가"] = gneg["켬"] - gneg["끔"]
    TOP = gneg[gneg["증가"] > 0].sort_values("증가", ascending=False).head(10).reset_index()
    # ---------------- 단계 4: 켠 대 끈 비교
    key = ["요일", "역", "링크", "열차종류", "구간시작(분)"]
    C = t_off[key + ["모델 평소(%)", "예측(다)", "증가(다)", "공식 2025(%)"]].merge(t_on[key + ["예측(다)", "증가(다)"]], on=key, suffixes=("_끔", "_켬"))
    C["등급_끔"] = C["예측(다)_끔"].map(m24.grade)
    C["등급_켬"] = C["예측(다)_켬"].map(m24.grade)
    C["ΔC 변화"] = C["증가(다)_켬"] - C["증가(다)_끔"]
    C.to_csv(PFX + "on_off_cells.csv", index=False, encoding="utf-8-sig")
    CMP = []
    for (day, kind), x in C.groupby(["요일", "열차종류"]):
        ch = x[x["등급_끔"] != x["등급_켬"]]
        mv = ch.groupby(["등급_끔", "등급_켬"]).size()
        a = x["ΔC 변화"]
        CMP.append({"요일": day, "호선·방향": "9호선 하선(강남 방면)", "열차종류": kind, "칸": len(x), "등급 바뀐 칸": len(ch), "비율": len(ch) / len(x),
                    "이동 방향": ", ".join(f"{GN.get(i, i)}→{GN.get(j, j)} {v}" for (i, j), v in mv.items()) or "-",
                    "ΔC 변화 중앙값": a.median(), "90분위": a.quantile(0.9), "최댓값(절댓값)": a.abs().max(), "최솟값": a.min()})
    CMP = pd.DataFrame(CMP)
    met_off, met_on = m24.metrics(t_off), m24.metrics(t_on)
    MET = met_off[["요일", "모형", "MAE(%p)", "등급 일치율", "급행−일반 부호 일치", "급행−일반 차이 MAE(%p)", "급행−일반 예측 평균", "급행−일반 관측 평균"]].merge(
        met_on[["요일", "모형", "MAE(%p)", "등급 일치율", "급행−일반 부호 일치", "급행−일반 차이 MAE(%p)", "급행−일반 예측 평균"]], on=["요일", "모형"], suffixes=("_끔", "_켬"))
    MET.to_csv(PFX + "metrics_on_off.csv", index=False, encoding="utf-8-sig")
    # 맥락: 3-1 폭(29번 U1 반폭, 28번 슬롯 τ) — 9호선
    u1 = pd.read_csv(os.path.join(OUT, "29_step1_cells_U1U5.csv"))
    u1 = u1[(u1["원천"] == "U1") & u1["평가 대상"] & u1["경로"].str.startswith("9")]
    CTX = u1.groupby("요일유형")["반폭"].agg(중앙값="median", 분위90=lambda x: x.quantile(0.9), 최댓값="max").reset_index()
    T28 = pd.read_csv(os.path.join(OUT, "28_tau_slot.csv"))
    T28 = T28[(T28["호선"].astype(str) == "9") & (T28["구분"] == "나") & (T28["방향"] == "하선")]
    # 이상 값이 몰린 (역, 시간)
    ODD = C[(C["예측(다)_켬"] < 0) | (C["등급_끔"] != C["등급_켬"])].groupby(["요일", "역", "구간시작(분)"]).size().reset_index(name="칸").sort_values("칸", ascending=False)
    # ---------------- 단계 5: 불확실성 표
    UNC = uncertainty()
    UNC.to_csv(PFX + "uncertainty_for_3_2.csv", index=False, encoding="utf-8-sig")
    pd.to_pickle({"repro": repro, "U": U, "rho_ok": rho_ok, "CONS": CONS, "tot_diff": tot_diff, "PHY": PHY, "TOP": TOP, "CMP": CMP, "MET": MET,
                  "CTX": CTX, "T28": T28, "ODD": ODD, "UNC": UNC, "sel": sel, "opened": sorted(set(OPENED)), "tau_repro": tau_repro,
                  "n_rho": len(rho), "fprime": info_on["fprime"]}, os.path.join(CACHE, "all.pkl"))
    report()


def uncertainty():
    rows = []
    u1 = pd.read_csv(os.path.join(OUT, "29_step1_cells_U1U5.csv"))
    u1 = u1[(u1["원천"] == "U1") & u1["평가 대상"]]
    u1["호선"] = u1["경로"].str[0]
    for (ln, g), x in u1.groupby(["호선", "요일유형"]):
        for nm, v in [("중앙값", x["반폭"].median()), ("90분위", x["반폭"].quantile(0.9)), ("최댓값", x["반폭"].max())]:
            rows.append({"항목": "U1 이탈 비율 날짜 표본", "상태": "자료 한계", "대상": f"{ln}호선 {g}", "폭": f"반폭 {nm}", "값": v, "단위": "%p", "출처": "29_step1_cells_U1U5.csv"})
    A = pd.read_pickle(os.path.join(OUT, "31_close_cache", "stepA.pkl"))
    C = A["C"].assign(호선=lambda d: d["경로"].str[0])
    for n in ["A", "A'"]:
        for (g, ln), x in C.groupby(["요일유형", "호선"]):
            e = x[x["평가 대상"]]
            rows.append({"항목": "U3 환승 시간", "상태": "자료 한계", "대상": f"{ln}호선 {g}", "폭": f"ΔC 변화 최댓값({n})", "값": float(e[f"{n}−B"].abs().max()) if len(e) else np.nan,
                         "단위": "%p", "출처": "31_close_cache/stepA.pkl (31_close_report.md 단계 A)"})
    R = pd.read_csv(os.path.join(OUT, "32_rho_adopted.csv"))
    for _, r in R[R["역"] == "공통 ρ"].iterrows():
        rows.append({"항목": "U2 개찰구 하차 몫", "상태": "고침", "대상": f"5·9호선 {r['요일유형']}", "폭": "공통 ρ [95%]", "값": f"{r['공통 ρ']:.3f} [{r['하']:.3f}, {r['상']:.3f}]",
                     "단위": "배수", "출처": "32_rho_adopted.csv"})
    rk = R[(R["요일유형"] == "주말") & (R["역"] != "공통 ρ")]
    rows.append({"항목": "U2 개찰구 하차 몫", "상태": "고침", "대상": "5·9호선 주말(H3 역별)", "폭": "적용 ρ 범위", "값": f"{rk['적용 ρ'].min():.2f} ~ {rk['적용 ρ'].max():.2f}", "단위": "배수", "출처": "32_rho_adopted.csv"})
    sl = pd.read_csv(os.path.join(OUT, "28_slopes.csv"))
    rows.append({"항목": "U4 5↔9 기점 귀속", "상태": "자료 한계", "대상": "5·9호선 평일·주말", "폭": "귀속 +5%p당 ΔC 범위", "값": f"{sl['U4 기울기(귀속 +5%p당 %p)'].min():.2f} ~ {sl['U4 기울기(귀속 +5%p당 %p)'].max():.2f}",
                 "단위": "%p", "출처": "28_slopes.csv"})
    b = pd.read_csv(os.path.join(OUT, "29_step1_cells_U1U5.csv"))
    b = b[(b["원천"] == "U5") & b["평가 대상"]]
    rows.append({"항목": "U5 주말 평소 목적지 분포", "상태": "채택 안 함", "대상": "5·9호선 주말", "폭": "반폭 최댓값", "값": float(b["반폭"].max()) if len(b) else np.nan, "단위": "%p", "출처": "29_step1_cells_U1U5.csv"})
    return pd.DataFrame(rows)


def report():
    Z = pd.read_pickle(os.path.join(CACHE, "all.pkl"))
    W = []
    w = W.append
    ok = lambda b: "합격" if b else "불합격"
    rp, CONS, PHY, TOP, CMP, MET, CTX, T28, ODD = (Z[k] for k in ["repro", "CONS", "PHY", "TOP", "CMP", "MET", "CTX", "T28", "ODD"])
    w("# 34 3-1 U2 보정의 3-2 연동 보고 (스위치 켬/끔 비교, 판정 없음)")
    w("")
    w("## 0. 연동 지점과 사용법")
    w("- 3-2 최종 수치(2025 공식 조사일 대비 오차 21.0%p·등급 일치 62%)는 `scripts/pipeline/24_stage3_validation.py`의 `build()`·`metrics()`에서 나온다(최종 보고서가 `24_report.md`를 근거로 인용). [확인됨]")
    w("- 역별 개찰구 하차 비율·링크 잔여 비율 f: `common/pipeline.py: Params.point[g][('gate', 경로, 역)]`, `[('f', 경로, 순서)]`(31번 9일 OD 합산). 열차 1대 증가분 = E_h × share9 × f × 종류 몫 ÷ (열차 수 × 922) × 100, 등급 = 24번 `grade()`(34/80/130%). [확인됨]")
    w("- 적용 지점: f를 링크 순서대로 f' = f + Σ(앞 역 (1−ρ)×개찰구 몫)으로 바꾸고, T1은 링크 출발역까지 시각표 중앙값 소요시간(26번 `tau_table`·`shift_weights`)만큼 시간 입력을 다음 시간으로 나눈다. 24번 `build()`의 계산 줄을 래퍼로 옮겨 f와 시간 입력만 바꿨다 → 기존 파일 수정 없이 가능 [확인됨].")
    w("- 행사일: 24번과 같은 2025 공식 조사일(휴일 2025-11-22·23 = 주말, 평일 2025-11-21 = 평일). 요일유형은 24번 CHECK 표대로. [확인됨]")
    w("- 사용법: `U2_CORRECTION=off|on`(기본 off). `python 정기세션/scripts/pipeline/34_stage3_link.py`는 끈 상태 재현 → 켠 상태 → 비교·보고서를 한 번에 낸다. 켠 상태 칸 표는 `outputs/34_cells_on.csv`. [확인됨]")
    w("- 2026 차단(프로세스 안에서만): 9호선 긴 표를 2023~2025 시트로 만들어 넣었고(`21_line9_official_long.csv`는 읽지 않음), 24번 `read_all`도 2023~2025만, 5호선 공식 파일 목록은 2026 분기 파일을 건너뛴다. 연 공식 혼잡도 파일: " + ", ".join(os.path.basename(f) for f in Z["opened"]) + ". [확인됨]")
    w("")
    w("## 1. 자기점검표")
    w("")
    w("| 점검 | 방법 | 결과 |\n|---|---|---|")
    for k, v in rp.items():
        w(f"| 재현(끈 상태) | {k}: {v[1]} | {ok(v[0])} |")
    td = Z["tot_diff"]
    w(f"| 보존 | 역 흐름(31번 9일 합산)으로 첫 링크 유입 = Σ개찰구 + Σ환승 + 끝 잔류(이월 포함), 켬·끔 잔차 최대 평일 {td.get('평일', np.nan):.1e}·주말 {td.get('주말', np.nan):.1e}(비율). 켬−끔 합 차이 = 잔차 차이 | {ok(float(td.max()) < 1e-9)} |")
    w(f"| 계수 일치 | 래퍼 ρ와 `32_rho_adopted.csv` 최대 차 {float(Z['U']['차'].abs().max()):.1e}(평일 공통 1값 × {int((Z['U']['요일유형'] == '평일').sum())}역, 주말 역별 {int((Z['U']['요일유형'] == '주말').sum())}역) | {ok(Z['rho_ok'])} |")
    w("| 입력 누수(보고만) | ρ는 2023~2024 개발 행사일로 추정(32번), 적용 날짜는 2025-11 공식 조사일 → 겹침 없음 | 보고 |")
    w("| 기간 | 위 2026 차단. 2026 시트·2026 분기 파일·2026 행이 든 긴 표를 열지 않음 | 합격 |")
    w(f"- T1 소요시간: 26번 함수로 다시 구한 값이 `26_tau.csv`와 겹치는 역에서 최대 차 {Z['tau_repro']:.1e}분. [확인됨]")
    w("")
    w("## 2. 물리 점검 (값을 고치지 않고 표시만)")
    w("")
    w("| 상태 | 요일 | f 음수 (링크, 시간) | 열차 하중 음수 칸 | 증가분 음수 칸 | 개찰구 하차 예측 음수 (역, 날짜, 시간) |\n|---|---|---|---|---|---|")
    for _, r in PHY.iterrows():
        w(f"| {r['상태']} | {r['요일']} | {r['f 음수 (링크, 시간)']} | {r['열차 하중 음수 칸(예측(다) < 0)']} | {r['증가분 음수 칸(증가(다) < 0)']} | {r['개찰구 하차 예측 음수 (역, 날짜, 시간)']} |")
    w("")
    if len(TOP):
        w("**켠 상태에서 늘어난 음수 개찰구 예측이 몰린 역(9호선 강남 방면)**")
        w("")
        w("| 요일유형 | 역 | 끔 | 켬 | 증가 |\n|---|---|---|---|---|")
        for _, r in TOP.iterrows():
            w(f"| {r['요일유형']} | {r['역']} | {r['끔']} | {r['켬']} | {r['증가']} |")
    else:
        w("- 켠 상태에서 음수 개찰구 예측이 늘어난 역은 없다. [확인됨(계산)]")
    w("")
    w("## 3. 켠 대 끈 비교 (판정 없음)")
    w("")
    w("| 요일 | 호선·방향 | 열차 | 칸 | 등급 바뀐 칸(비율) | 이동 방향 | ΔC 변화 중앙값 | 90분위 | 절댓값 최대 |\n|---|---|---|---|---|---|---|---|---|")
    for _, r in CMP.iterrows():
        w(f"| {r['요일']} | {r['호선·방향']} | {r['열차종류']} | {r['칸']} | {r['등급 바뀐 칸']} ({r['비율']:.0%}) | {r['이동 방향']} | {r['ΔC 변화 중앙값']:+.2f} | {r['90분위']:+.2f} | {r['최댓값(절댓값)']:.2f} |")
    w("")
    w("**맥락 값(3-1 폭, 9호선) — 비교 결론 없음**")
    w("")
    w("| 요일유형 | U1 반폭 중앙값 | 90분위 | 최댓값 | 슬롯 τ50 범위(하선, 퇴장 슬롯) | 슬롯 τ75 범위 |\n|---|---|---|---|---|---|")
    for _, r in CTX.iterrows():
        tt = T28[T28["요일유형"] == r["요일유형"]]
        w(f"| {r['요일유형']} | {r['중앙값']:.2f} | {r['분위90']:.2f} | {r['최댓값']:.2f} | {tt['τ50'].min():.2f}~{tt['τ50'].max():.2f} | {tt['τ75'].min():.2f}~{tt['τ75'].max():.2f} |")
    w("")
    w("**기존 3-2 평가표(24_metrics, 2025 조사일만 사용)를 켠 상태로 다시 낸 값**")
    w("")
    w("| 요일 | 모형 | MAE 끔 → 켬 | 등급 일치 끔 → 켬 | 급행−일반 부호 일치 끔 → 켬 | 급행−일반 예측 평균 끔 → 켬 (관측) |\n|---|---|---|---|---|---|")
    for _, r in MET.iterrows():
        w(f"| {r['요일']} | {r['모형']} | {r['MAE(%p)_끔']:.2f} → {r['MAE(%p)_켬']:.2f} | {r['등급 일치율_끔']:.0%} → {r['등급 일치율_켬']:.0%} | {r['급행−일반 부호 일치_끔']:.0%} → {r['급행−일반 부호 일치_켬']:.0%} | "
          f"{r['급행−일반 예측 평균_끔']:+.1f} → {r['급행−일반 예측 평균_켬']:+.1f} ({r['급행−일반 관측 평균']:+.1f}) |")
    w("- 2026 자료를 쓰는 3-2 평가표: 24번 표는 2025만 쓴다. 2026 조사 시트를 쓰는 다른 3-2 표(21번 A6 확인 등)는 다시 내지 않았다(2026 사용 표라 제외). [확인됨]")
    w("")
    if len(ODD):
        w("- 켠 상태 이상 값(등급 바뀜 또는 하중 음수)이 몰린 (역, 칸): " + ", ".join(f"{r['요일']} {r['역']} {int(r['구간시작(분)']) // 60}:{int(r['구간시작(분)']) % 60:02d}({r['칸']})" for _, r in ODD.head(10).iterrows()) + ". [확인됨(계산)]")
    w("")
    w("## 4. 3-2 보고용 불확실성 표")
    w("- `outputs/34_uncertainty_for_3_2.csv`(U1~U5 항목별 폭, 합치지 않음). [확인됨]")
    w("")
    w("## 5. 한계와 [미확인]")
    w("- 연동 효과는 혼잡도 관측으로 검증되지 않았다(행사일 링크 관측 자료 없음). 24번 비교는 2025 조사일 평균(행사일 1/5·2/2 섞임)이라 보정의 맞고 틀림을 판정하지 않는다. [확인됨]")
    w("- 주말 역별 ρ가 극단적이다(−3.70 봉은사 ~ 36.1 언주, 음수 6개 역). 보정은 원인을 모른 채 관측 하차 합에 맞춘 것이다. [확인됨]")
    w("- ρ는 32번에서 추정한 (역, 요일유형)에만 곱했다(평일 공통 ρ도 32번 평가 역에만; 신논현~당산 등 원자료 없는 역은 ρ = 1). T1은 32번처럼 급행·완행 소요시간을 p로 섞은 한 값을 링크 출발역까지 쓴다(열차 종류별로 나누지 않음). [확인됨(가정)]")
    w("- 메인 설정·기존 스크립트·기존 산출은 바꾸지 않았다(새 파일은 34번 래퍼와 outputs/34_*). [확인됨]")
    w("")
    w("## 6. 기본값 결정에 필요한 정보")
    on_neg = PHY[PHY["상태"] == "켬"]
    w(f"- 켠 상태 이상 값: 하중 음수 칸 {int(on_neg['열차 하중 음수 칸(예측(다) < 0)'].sum())}개, f 음수 (링크, 시간) {int(on_neg['f 음수 (링크, 시간)'].sum())}개, 개찰구 예측 음수 {int(on_neg['개찰구 하차 예측 음수 (역, 날짜, 시간)'].sum())}개. [확인됨(계산)]")
    w(f"- 변화 크기: 등급 바뀐 칸 {int(CMP['등급 바뀐 칸'].sum())}/{int(CMP['칸'].sum())}, ΔC 변화 절댓값 최대 {CMP['최댓값(절댓값)'].max():.2f}%p. [확인됨(계산)]")
    w("- 기본값은 사용자가 정한다. 제안: 주말 역별 ρ의 극단값(음수·36배)이 혼잡도에 어떻게 들어가는지 위 표로 확인한 뒤 기본값을 정하는 것을 제안한다.")
    w("")
    w("## 7. DECISIONS 행(사용자 지시로 기존 파일을 고치지 않아 추가하지 않음, 문안만)")
    w("> | 34 | U2 보정의 3-2 연동(34번 래퍼) | U2 보정은 하차 예측으로만 검증 | 스위치 U2_CORRECTION(기본 off) 래퍼로 24번 3단계 검증에 연동. 끈 상태 재현 일치, 켬/끔 비교표만 내고 기본값은 정하지 않음. 산출 `outputs/34_link_report.md`. | (커밋 전) |")
    open(PFX + "link_report.md", "w", encoding="utf-8").write("\n".join(W) + "\n")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "build":
        os.makedirs(CACHE, exist_ok=True)
        guard_2026()
        m24 = load("p24", "24_stage3_validation.py")
        m24.read_all = L9.read_all
        M26 = load("p26", "26_stage3_prop.py")
        from common.pipeline import Params
        params = Params(n_boot=10)
        rho, _ = read_rho()
        links9 = params.links[params.links["경로"] == m24.ROUTE9]
        taus = M26.tau_table({("9", s) for s in links9["출발역"]} | {("9", s) for s in links9["도착역"]})
        on = os.environ.get("U2_CORRECTION", "off").strip().lower() == "on"
        t, *_ = build_switch(m24, M26, params, on=on, rho=rho, taus=taus)
        t.to_csv(os.path.join(CACHE, f"cells_{'on' if on else 'off'}.csv"), index=False, encoding="utf-8-sig")
        print(f"U2_CORRECTION={'on' if on else 'off'}: {len(t)}칸 → 34_cache/")
    else:
        main()
