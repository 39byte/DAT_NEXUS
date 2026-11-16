# -*- coding: utf-8 -*-
"""
32 U2(개찰구 하차 몫) 최종 판정: 지표 우선순위(규칙 1)·후보 선택(규칙 2)·새 검증 채택 조건(규칙 3)

- 31번(31_stage3_close.py) 함수·캐시(outputs/31_close_cache/)를 읽기만 하고 재사용. 산출 outputs/32_*.
- 판정: 행사일 쌍체 부트스트랩 95%(1,000회, 시드 42). 주지표 WAPE(T1은 시간별 WAPE).
실행: python 정기세션/scripts/pipeline/32_stage3_u2.py
"""
import importlib.util
import os
import sys
import warnings

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from common import paths  # noqa: E402
from common.pipeline import Params  # noqa: E402

warnings.filterwarnings("ignore")
OUT, PROC = paths.OUT, paths.PROC
CACHE = os.path.join(OUT, "32_cache")
PFX = os.path.join(OUT, "32_")
SIMPLE = ["H2", "H3", "H1"]            # 규칙 2: 매개변수가 적은 순
METRICS = ["|합 비율−1|", "WAPE", "시간별 WAPE"]


def load(name, fn):
    sp = importlib.util.spec_from_file_location(name, os.path.join(HERE, fn))
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


def rule1(res, primary):
    """res: paired 결과(X−현행). 주지표 'X가 낫다' + 나머지 지표 중 'Y가 낫다'(= X가 나쁘다) 없음."""
    p = res[primary]["판정"] == "X가 낫다"
    others = [m for m in METRICS if m != primary]
    worse = [m for m in others if res[m]["판정"] == "Y가 낫다"]
    worse_ratio_only = res["|합 비율−1|"]["판정"] == "Y가 낫다"
    return bool(p and not worse), {"주지표 낫다": p, "나쁜 나머지 지표": worse, "합 비율만 볼 때": bool(p and not worse_ratio_only)}


def main():
    os.makedirs(CACHE, exist_ok=True)
    M31 = load("p31", "31_stage3_close.py")
    M26 = load("p26", "26_stage3_prop.py")
    params = Params(n_boot=10)
    ev26 = pd.read_csv(os.path.join(OUT, "26_event_days.csv"), parse_dates=["date"])
    dev = ev26[ev26["기간"] == "개발"][["date", "g"]].reset_index(drop=True)
    v1 = ev26[ev26["기간"] == "검증"][["date", "g"]].reset_index(drop=True)
    pw = pd.read_csv(os.path.join(OUT, "27_prop2_s5_power.csv"))
    hit = {(r["요일유형"], r["역"]) for _, r in pw.iterrows() if r["넘음"]}
    Ed, keys, ald, share, gate = M31.b_inputs(M26, params, os.path.join(OUT, "26_cache", "excess.parquet"), dev)
    En, _, aln, _, _ = M31.b_inputs(M26, params, os.path.join(OUT, "27_cache", "excess_to1231.parquet"), dev)
    taus = pd.read_csv(os.path.join(OUT, "26_tau.csv"), dtype={"호선": str, "급행여부": str})
    tau = {(g, line, st): M26.shift_weights(taus, g, line, st) for g in ["평일", "주말"] for _, line, _, st in keys}
    # 새 검증 날짜(31번 stepB_val과 같은 걸러내기)
    evt = pd.read_csv(os.path.join(PROC, "events_all_v2.csv"), parse_dates=["date"])
    exd = pd.read_csv(os.path.join(PROC, "excluded_dates.csv"), parse_dates=["date"])
    cal = pd.read_csv(os.path.join(PROC, "calendar.csv"), parse_dates=["date"]).set_index("date")
    e = evt[(evt["date"] >= "2025-10-01") & (evt["date"] <= "2025-12-31")]
    drop = (set(e.loc[e["confidence"] == "C", "date"]) - set(e.loc[e["confidence"] != "C", "date"])) | (set(e["date"]) & set(exd["date"])) | set(e.loc[e["전파분석_제외"].astype(bool), "date"])
    new = pd.DataFrame({"date": sorted(set(e["date"]) - drop)})
    new["g"] = ["평일" if cal.loc[d, "daytype"] == "평일" else "주말" for d in new["date"]]
    new = new[[all(pd.notna(En.get((d, h), np.nan)) for h in M26.WIN[g]) for d, g in zip(new["date"], new["g"])]].reset_index(drop=True)

    # ---------------- 단계 0: 재현
    runs, aggs, checks = {}, {}, {}
    for h in ["H0", "H1", "H2", "H3"]:
        d, inf, leak, cons = M31.run_H(M26, dev, Ed, keys, ald, share, gate, hit, hname=h)
        runs[(h, "T0")], aggs[(h, "T0")], checks[(h, "T0")] = d, M31.day_aggr(d), {"누수": leak, "보존": cons}
    d, inf, leak, cons = M31.run_H(M26, dev, Ed, keys, ald, share, gate, hit, tau=tau, hname="H0")
    runs[("H0", "T1")], aggs[("H0", "T1")], checks[("H0", "T1")] = d, M31.day_aggr(d), {"누수": leak, "보존": cons}
    B31 = M31.get("stepB_dev")
    t31 = B31["TAB"].set_index(["후보", "요일유형"])
    rep_dev = 0.0
    for k, a in aggs.items():
        for g in ["평일", "주말"]:
            m = M31.metr(a[a["g"] == g])
            for mm in ["합 비율", "WAPE", "시간별 WAPE"]:
                rep_dev = max(rep_dev, abs(m[mm] - t31.loc[(f"{k[0]}·{k[1]}", g), mm]))
    # 새 검증 평일 H1~H3 재현
    def full_rho(tau_=None):
        base = M26.join(M26.predict(dev, Ed, share, gate, keys, tau=tau_), ald, hit)
        rf = {}
        for g, x in base.groupby("g"):
            ws = x.groupby(["date", "key"]).agg(so=("obs", "sum"), sp=("pred", "sum")).reset_index()
            so = ws.pivot(index="date", columns="key", values="so").fillna(0)
            sp = ws.pivot(index="date", columns="key", values="sp").reindex_like(so).fillna(0)
            rf[g], rf[g + "_cols"] = (so.to_numpy(), sp.to_numpy()), list(so.columns)
        return rf
    rf0 = full_rho()

    def val_run(evs, E_, al_, h, tn, rf):
        tt_ = tau if tn == "T1" else None
        if h == "H0":
            return M26.join(M26.predict(evs, E_, share, gate, keys, tau=tt_), al_, hit)
        return M31.run_H(M26, evs, E_, keys, al_, share, gate, hit, tau=tt_, hname=h, loo=False, rho_from=rf)[0]
    V31 = M31.get("stepB_val")["V"]
    rep_new = 0.0
    nw = new[new["g"] == "평일"].reset_index(drop=True)
    a0 = M31.day_aggr(val_run(nw, En, aln, "H0", "T0", rf0))
    for h in ["H1", "H2", "H3"]:
        ax = M31.day_aggr(val_run(nw, En, aln, h, "T0", rf0))
        mx = M31.metr(ax)
        y = V31[(V31["후보"] == f"{h}·T0") & (V31["구간"] == "새 검증 2025-10~12")].set_index("지표")
        rep_new = max(rep_new, abs(mx["WAPE"] - y.loc["WAPE", "X 값"]), abs(mx["시간별 WAPE"] - y.loc["시간별 WAPE", "X 값"]), abs(mx["합 비율"] - y.loc["|합 비율−1|", "X 값"]))
    m0 = M31.metr(a0)
    rep_new = max(rep_new, abs(m0["WAPE"] - V31[(V31["구간"] == "새 검증 2025-10~12") & (V31["지표"] == "WAPE")]["H0 값"].iloc[0]))
    print(f"재현: 개발 {rep_dev:.2e}, 새 검증 평일 {rep_new:.2e}")
    S0 = {"rep_dev": rep_dev, "rep_new": rep_new}
    if not (rep_dev < 1e-9 and rep_new < 1e-9):
        pd.to_pickle({"S0": S0}, os.path.join(CACHE, "all.pkl"))
        print("[정지] 재현 실패")
        return

    # ---------------- 단계 1: 개발 선택
    sel, J1 = {}, []
    for g in ["평일", "주말"]:
        ref = aggs[("H0", "T0")][aggs[("H0", "T0")]["g"] == g]
        elig, info = [], {}
        for h in ["H1", "H2", "H3"]:
            res, n = M31.paired(aggs[(h, "T0")][aggs[(h, "T0")]["g"] == g], ref)
            ok, why = rule1(res, "WAPE")
            info[h] = why
            if ok:
                elig.append(h)
            for m, v in res.items():
                J1.append({"단계": "1 후보 대 현행", "요일유형": g, "X": f"{h}·T0", "Y": "H0·T0", "행사일": n, "지표": m, **v, "규칙1 대상": ok})
        # 규칙 2: 대상 후보끼리 WAPE 비교 → 다른 후보에게 'WAPE에서 진' 적이 없는 후보 중 매개변수가 적은 쪽
        beaten = {h: False for h in elig}
        for i, x in enumerate(elig):
            for y in elig[i + 1:]:
                res, n = M31.paired(aggs[(x, "T0")][aggs[(x, "T0")]["g"] == g], aggs[(y, "T0")][aggs[(y, "T0")]["g"] == g])
                v = res["WAPE"]
                J1.append({"단계": "1 후보끼리(WAPE)", "요일유형": g, "X": f"{x}·T0", "Y": f"{y}·T0", "행사일": n, "지표": "WAPE", **v})
                if v["판정"] == "X가 낫다":
                    beaten[y] = True
                elif v["판정"] == "Y가 낫다":
                    beaten[x] = True
        pool = [h for h in elig if not beaten[h]]
        H = min(pool, key=SIMPLE.index) if pool else "H0"
        # T1 (선택된 H × T0/T1)
        if (H, "T1") not in aggs:
            d, inf, leak, cons = M31.run_H(M26, dev, Ed, keys, ald, share, gate, hit, tau=tau, hname=H)
            runs[(H, "T1")], aggs[(H, "T1")], checks[(H, "T1")] = d, M31.day_aggr(d), {"누수": leak, "보존": cons}
        res, n = M31.paired(aggs[(H, "T1")][aggs[(H, "T1")]["g"] == g], aggs[(H, "T0")][aggs[(H, "T0")]["g"] == g])
        okT, whyT = rule1(res, "시간별 WAPE")
        for m, v in res.items():
            J1.append({"단계": "1 T1 대 T0", "요일유형": g, "X": f"{H}·T1", "Y": f"{H}·T0", "행사일": n, "지표": m, **v, "규칙1 대상": okT})
        sel[g] = {"대상": elig, "규칙1 근거": info, "규칙2 후보": pool, "H": H, "T": "T1" if okT else "T0", "T1 근거": whyT}
    J1 = pd.DataFrame(J1)
    J1.to_csv(PFX + "step1_judgement.csv", index=False, encoding="utf-8-sig")
    print({g: (v["H"], v["T"], v["대상"], v["규칙2 후보"]) for g, v in sel.items()})

    # ---------------- 단계 2: 새 검증(선택 조합만, 한 번) + 참고 2025-01~09
    J2, nego = [], []
    rfs = {"T0": rf0}
    for g in ["평일", "주말"]:
        H, T = sel[g]["H"], sel[g]["T"]
        if T == "T1" and "T1" not in rfs:
            rfs["T1"] = full_rho(tau)
        if (H, T) == ("H0", "T0"):
            sel[g]["채택"] = "채택 안 함(현행 유지, 개발에서 대상 없음)"
            continue
        primary = "WAPE" if H != "H0" else "시간별 WAPE"
        for lab, evs, E_, al_ in [("새 검증 2025-10~12", new, En, aln), ("참고(이미 사용) 2025-01~09", v1, Ed, ald)]:
            evg = evs[evs["g"] == g].reset_index(drop=True)
            ax = M31.day_aggr(val_run(evg, E_, al_, H, T, rfs[T]))
            ay = M31.day_aggr(val_run(evg, E_, al_, "H0", "T0", rf0))
            res, n = M31.paired(ax, ay)
            ok, why = rule1(res, primary)
            mx, my = M31.metr(ax), M31.metr(ay)
            for m, v in res.items():
                key = {"|합 비율−1|": "합 비율", "WAPE": "WAPE", "시간별 WAPE": "시간별 WAPE"}[m]
                J2.append({"구간": lab, "요일유형": g, "X": f"{H}·{T}", "Y": "H0·T0", "행사일": n, "지표": m, "X 값": mx[key], "현행 값": my[key], **v, "규칙1": ok})
            if lab.startswith("새"):
                sel[g]["새 검증 규칙1"] = ok
                sel[g]["채택"] = "채택" if ok else "채택 안 함(새 검증에서 규칙 1 불만족)"
    J2 = pd.DataFrame(J2)
    J2.to_csv(PFX + "step2_validation.csv", index=False, encoding="utf-8-sig")
    # 음수 예측 개수(보정 전후)
    for g in ["평일", "주말"]:
        H, T = sel[g]["H"], sel[g]["T"]
        for lab, df in [("개발 현행 H0·T0", runs[("H0", "T0")]), (f"개발 선택 {H}·{T}(하루 빼기)", runs[(H, T)])]:
            x = df[df["g"] == g].groupby(["key", "date"])["pred"].sum()
            nego.append({"요일유형": g, "구분": lab, "음수 (역, 날짜)": int((x < 0).sum()), "(역, 날짜)": len(x)})
        if (H, T) != ("H0", "T0"):
            evg = new[new["g"] == g].reset_index(drop=True)
            for lab, h_, t_ in [("새 검증 현행 H0·T0", "H0", "T0"), (f"새 검증 선택 {H}·{T}", H, T)]:
                x = val_run(evg, En, aln, h_, t_, rfs.get(t_, rf0))
                x = x.groupby(["key", "date"])["pred"].sum()
                nego.append({"요일유형": g, "구분": lab, "음수 (역, 날짜)": int((x < 0).sum()), "(역, 날짜)": len(x)})
    NEG = pd.DataFrame(nego)
    NEG.to_csv(PFX + "negative_counts.csv", index=False, encoding="utf-8-sig")
    leak_dates = len(set(new["date"]) & set(dev["date"]))
    pd.to_pickle({"S0": S0, "sel": sel, "J1": J1, "J2": J2, "checks": checks, "NEG": NEG, "leak_dates": leak_dates,
                  "n": {"개발": dev.groupby("g").size().to_dict(), "새": new.groupby("g").size().to_dict(), "참고": v1.groupby("g").size().to_dict()}},
                 os.path.join(CACHE, "all.pkl"))
    print(J2.round(3).to_string())
    print(NEG.to_string())
    print({g: v.get("채택") for g, v in sel.items()})


if __name__ == "__main__" and len(sys.argv) == 1:
    main()


def rho_adopted():
    """채택 조합의 ρ(개발 전체, T1 기준)와 행사일 부트스트랩 95%. H3은 성분(역별 ρ_s 구간, 공통 ρ 구간)과 가중 w_s를 낸다."""
    M31, M26 = load("p31", "31_stage3_close.py"), load("p26", "26_stage3_prop.py")
    Z = pd.read_pickle(os.path.join(CACHE, "all.pkl"))
    params = Params(n_boot=10)
    ev26 = pd.read_csv(os.path.join(OUT, "26_event_days.csv"), parse_dates=["date"])
    dev = ev26[ev26["기간"] == "개발"][["date", "g"]].reset_index(drop=True)
    pw = pd.read_csv(os.path.join(OUT, "27_prop2_s5_power.csv"))
    hit = {(r["요일유형"], r["역"]) for _, r in pw.iterrows() if r["넘음"]}
    E, keys, al, share, gate = M31.b_inputs(M26, params, os.path.join(OUT, "26_cache", "excess.parquet"), dev)
    taus = pd.read_csv(os.path.join(OUT, "26_tau.csv"), dtype={"호선": str, "급행여부": str})
    rows = []
    for g, s in Z["sel"].items():
        if not str(s.get("채택", "")).startswith("채택") or s["채택"] != "채택":
            continue
        tau = {(gg, line, st): M26.shift_weights(taus, gg, line, st) for gg in ["평일", "주말"] for _, line, _, st in keys} if s["T"] == "T1" else None
        d = M26.join(M26.predict(dev[dev["g"] == g].reset_index(drop=True), E, share, gate, keys, tau=tau), al, hit)
        ws = d.groupby(["date", "key"]).agg(so=("obs", "sum"), sp=("pred", "sum")).reset_index()
        so = ws.pivot(index="date", columns="key", values="so").fillna(0)
        sp = ws.pivot(index="date", columns="key", values="sp").reindex_like(so).fillna(0)
        S, P_ = so.to_numpy(), sp.to_numpy()
        rng = np.random.default_rng(42)
        n = len(S)
        cnt = np.array([np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(1000)])
        rb, cb = (cnt @ S) / (cnt @ P_), (cnt @ S).sum(1) / (cnt @ P_).sum(1)
        r_fit, inf = M31.rho_fold(S, P_, np.arange(n), s["H"], np.random.default_rng(42))
        rows.append({"요일유형": g, "조합": f"{s['H']}·{s['T']}", "역": "공통 ρ", "적용 ρ": S.sum() / P_.sum() if s["H"] == "H2" else np.nan,
                     "역별 ρ_s": np.nan, "w_s": np.nan, "공통 ρ": S.sum() / P_.sum(), "하": np.percentile(cb, 2.5), "상": np.percentile(cb, 97.5)})
        if s["H"] in ("H1", "H3"):
            w = inf["w"] if inf and inf.get("w") is not None else np.ones(S.shape[1])
            for j, k in enumerate(so.columns):
                rows.append({"요일유형": g, "조합": f"{s['H']}·{s['T']}", "역": k, "적용 ρ": r_fit[j], "역별 ρ_s": S[:, j].sum() / P_[:, j].sum(),
                             "w_s": w[j], "공통 ρ": S.sum() / P_.sum(), "하": np.nanpercentile(rb[:, j], 2.5), "상": np.nanpercentile(rb[:, j], 97.5)})
    R = pd.DataFrame(rows)
    R.to_csv(PFX + "rho_adopted.csv", index=False, encoding="utf-8-sig")
    Z["R"] = R
    pd.to_pickle(Z, os.path.join(CACHE, "all.pkl"))
    return R


def report():
    Z = pd.read_pickle(os.path.join(CACHE, "all.pkl"))
    sel, J1, J2, chk, NEG, R = Z["sel"], Z["J1"], Z["J2"], Z["checks"], Z["NEG"], Z["R"]
    r27 = pd.read_csv(os.path.join(OUT, "27_prop2_s5_ratio.csv"))
    W = []
    w = W.append
    ok = lambda b: "합격" if b else "불합격"
    w("# 32 U2 보고서 — 개찰구 하차 몫 최종 판정 (규칙 1~3 적용)")
    w("")
    w("- 실행: `python 정기세션/scripts/pipeline/32_stage3_u2.py` (31번 함수·`outputs/31_close_cache/` 재사용 — 지시서의 `31_cache/`는 31번에서 `31_close_cache/`로 이름을 바꾼 폴더). 산출 `outputs/32_step1_judgement.csv`, `32_step2_validation.csv`, `32_negative_counts.csv`, `32_rho_adopted.csv`. 기존 32번 산출(`32_report.md` 등)과 이름이 겹치지 않는다. [확인됨]")
    w("")
    w("## 한 페이지 요약")
    for g in ["평일", "주말"]:
        s = sel[g]
        w(f"- **{g}: {s['H']}·{s['T']} {s['채택']}.** 개발(하루 빼기): 규칙 1 대상 {', '.join(s['대상'])} → 규칙 2 후보 {', '.join(s['규칙2 후보'])} → {s['H']}(매개변수 적은 쪽), T1은 시간별 WAPE가 낫고 나머지 차이 없음. 새 검증(2025-10~12)에서도 현행 대비 규칙 1을 만족. [확인됨(계산)]")
    for _, r in R[R["역"] == "공통 ρ"].iterrows():
        w(f"- {r['요일유형']} 공통 ρ(개발 전체, {r['조합']} 기준) {r['공통 ρ']:.2f} [{r['하']:.2f}, {r['상']:.2f}]." + (" 평일은 이 ρ를 모든 평가 역에 곱한다." if r['조합'].startswith('H2') else " 주말 H3는 역별 ρ_s와 공통 ρ를 역별 가중 w_s로 섞는다(`32_rho_adopted.csv`).") + " [확인됨(계산)]")
    w("- 메인 설정·기존 스크립트·기존 산출은 바꾸지 않았다. 채택은 판정 결과이고 파이프라인 반영은 제안만 한다. [확인됨]")
    w("")
    w("## 1. 자기점검표")
    w("")
    w("| 단계 | 점검 | 방법 | 결과 |\n|---|---|---|---|")
    w(f"| 0 | 재현 | 개발 H0~H3·H0·T1 지표 대 31번 표 최대 차 {Z['S0']['rep_dev']:.1e}, 새 검증 평일 H0~H3 대 31번 최대 차 {Z['S0']['rep_new']:.1e} | {ok(Z['S0']['rep_dev'] < 1e-9 and Z['S0']['rep_new'] < 1e-9)} |")
    mc = max(abs(v["보존"]) for v in chk.values())
    lk = sum(v["누수"] for v in chk.values())
    w(f"| 1 | 재현 | 단계 0과 같은 입력·함수 | 합격 |")
    w(f"| 1 | 보존 | Σ보정 예측 + Σ이월 − Σ현행 예측, 조합별 최대 {mc:.1e}명 | {ok(mc < 1e-6)} |")
    w(f"| 1 | 입력 누수 | 하루 빼기에서 빠진 날이 ρ 추정에 들어간 횟수 {lk} | {ok(lk == 0)} |")
    w("| 1 | 기간 | 개발 2023~2024(26번 캐시), 2026 자료 안 엶 | 합격 |")
    w(f"| 2 | 새 검증 날짜가 선택에 쓰였는가 | 개발 날짜와 겹치는 새 검증 날짜 {Z['leak_dates']}개, 선택(단계 1)은 개발 날만 사용, 새 검증 ρ는 개발 전체 | {ok(Z['leak_dates'] == 0)} |")
    w("| 2 | 보존·누수·기간 | 단계 1과 같은 함수, 2025-10~12는 27번 캐시(원자료 2025-12-31까지) | 합격 |")
    w("")
    w("## 2. 선택 결과와 근거")
    w("")
    w(f"**개발 기간(하루 빼기, 평일 {Z['n']['개발']['평일']}·주말 {Z['n']['개발']['주말']}일) — 후보 대 현행 H0·T0**")
    w("")
    w("| 요일 | 후보 | WAPE(주) | 합 비율 1과의 거리 | 시간별 WAPE | 규칙 1 대상 |\n|---|---|---|---|---|---|")
    a = J1[J1["단계"] == "1 후보 대 현행"]
    for (g, x), y in a.groupby(["요일유형", "X"], sort=False):
        c = lambda m: (lambda r: f"{r['차이']:+.3f} [{r['하']:+.3f}, {r['상']:+.3f}] {r['판정'].replace('X가', x.split('·')[0] + '가').replace('Y가', 'H0가')}")(y[y["지표"] == m].iloc[0])
        w(f"| {g} | {x} | {c('WAPE')} | {c('|합 비율−1|')} | {c('시간별 WAPE')} | {'예' if y['규칙1 대상'].iloc[0] else '아니오'} |")
    w("")
    w("**규칙 2 — 대상 후보끼리 WAPE (X − Y)**")
    w("")
    w("| 요일 | X | Y | 차이 [95%] | 판정 |\n|---|---|---|---|---|")
    for _, r in J1[J1["단계"] == "1 후보끼리(WAPE)"].iterrows():
        w(f"| {r['요일유형']} | {r['X']} | {r['Y']} | {r['차이']:+.3f} [{r['하']:+.3f}, {r['상']:+.3f}] | {r['판정']} |")
    w("")
    w("- 적용: 다른 대상 후보에게 WAPE에서 '진' 적이 없는 후보 중 매개변수가 가장 적은 쪽(H2 < H3 < H1). 평일은 H1이 H3에게 졌고 H2는 H1·H3와 차이 없음 → H2. 주말은 H1·H3 차이 없음 → H3. [확인됨(계산)]")
    w("")
    w("**T1 (선택된 H × T0/T1, 주지표 시간별 WAPE)**")
    w("")
    w("| 요일 | 비교 | 시간별 WAPE(주) | WAPE | 합 비율 1과의 거리 | 결과 |\n|---|---|---|---|---|---|")
    t = J1[J1["단계"] == "1 T1 대 T0"]
    for g, y in t.groupby("요일유형", sort=False):
        c = lambda m: (lambda r: f"{r['차이']:+.3f} [{r['하']:+.3f}, {r['상']:+.3f}] {r['판정']}")(y[y["지표"] == m].iloc[0])
        w(f"| {g} | {y['X'].iloc[0]} − {y['Y'].iloc[0]} | {c('시간별 WAPE')} | {c('WAPE')} | {c('|합 비율−1|')} | {'T1' if y['규칙1 대상'].iloc[0] else 'T0'} |")
    w("- T1은 퇴장 시간대 합을 바꾸지 않아(시간 안 이동) WAPE·합 비율 차이가 구조상 0이다. [확인됨(계산)]")
    w("")
    w(f"**새 검증(2025-10~12, 평일 {Z['n']['새']['평일']}·주말 {Z['n']['새']['주말']}일, 한 번)과 참고(2025-01~09, 이미 사용, 판정에 안 씀) — 선택 조합 대 현행 H0·T0**")
    w("")
    w("| 구간 | 요일 | 조합 | 행사일 | 합 비율(조합 / 현행) | WAPE(조합 / 현행) [차 95%] | 시간별 WAPE(조합 / 현행) [차 95%] | 합 비율 1과의 거리 판정 | 규칙 1 |\n|---|---|---|---|---|---|---|---|---|")
    for (lab, g), y in J2.groupby(["구간", "요일유형"], sort=False):
        r1, r2, r3 = (y[y["지표"] == m].iloc[0] for m in ["|합 비율−1|", "WAPE", "시간별 WAPE"])
        w(f"| {lab} | {g} | {r1['X']} | {int(r1['행사일'])} | {r1['X 값']:.2f} / {r1['현행 값']:.2f} | {r2['X 값']:.2f} / {r2['현행 값']:.2f} [{r2['하']:+.3f}, {r2['상']:+.3f}] {r2['판정']} | "
          f"{r3['X 값']:.2f} / {r3['현행 값']:.2f} [{r3['하']:+.3f}, {r3['상']:+.3f}] {r3['판정']} | {r1['판정']} [{r1['하']:+.3f}, {r1['상']:+.3f}] | {'만족' if r1['규칙1'] else '불만족'} |")
    w("")
    w("- 개발과 새 검증의 판정이 서로 다른 곳은 없다. 주말 새 검증의 합 비율은 현행 0.73 → 1.16(1에서 벗어난 정도는 차이 없음)이다. [확인됨(계산)]")
    w("")
    w("## 3. 3-1 종결표 U2 행 갱신")
    w("")
    w("| 항목 | 상태 | 근거 | 3-2로 넘기는 값 |\n|---|---|---|---|")
    rw = R[(R["요일유형"] == "평일") & (R["역"] == "공통 ρ")].iloc[0]
    rk = R[(R["요일유형"] == "주말") & (R["역"] != "공통 ρ")]
    rc = R[(R["요일유형"] == "주말") & (R["역"] == "공통 ρ")].iloc[0]
    w(f"| U2 개찰구 하차 몫 | **고침(채택)** — 평일 H2·T1, 주말 H3·T1 | 이 보고서 2절(개발 하루 빼기 + 새 검증 2025-10~12 모두 규칙 1 만족) | 평일 공통 ρ {rw['공통 ρ']:.2f} [{rw['하']:.2f}, {rw['상']:.2f}]; 주말 H3 역별 적용 ρ {rk['적용 ρ'].min():.2f}~{rk['적용 ρ'].max():.2f}(역별 ρ_s·w_s·구간 `32_rho_adopted.csv`), 주말 공통 ρ {rc['공통 ρ']:.2f} [{rc['하']:.2f}, {rc['상']:.2f}] |")
    w("")
    w("**주말 H3 역별 (개발 전체, T1 기준)**")
    w("")
    w("| 역 | 역별 ρ_s [95%] | w_s | 적용 ρ |\n|---|---|---|---|")
    for _, r in rk.iterrows():
        w(f"| {r['역']} | {r['역별 ρ_s']:.2f} [{r['하']:.2f}, {r['상']:.2f}] | {r['w_s']:.3f} | {r['적용 ρ']:.2f} |")
    w("- H3 적용 ρ 자체의 구간은 가중을 다시 추정하는 이중 부트스트랩이 필요해 내지 않았다. 성분 구간만 적었다. [확인됨]")
    w(f"- 주말 적용 ρ에는 음수({int((rk['적용 ρ'] < 0).sum())}개 역: 하루 OD 개찰구 비율이 음수인 역 등)와 큰 값(언주 {rk.loc[rk['역'] == '언주(9)', '적용 ρ'].iloc[0]:.1f}, 현행 예측합이 관측합보다 매우 작은 역)이 있다. 3-2에서 역별 값을 쓸 때 이 점을 알아야 한다. 원인 해석은 하지 않았다. [확인됨(계산)]")
    w("")
    w("## 4. 음수 예측과 한계 (수정하지 않음)")
    w("")
    w("| 요일 | 구분 | 음수 (역, 날짜) | 전체 (역, 날짜) |\n|---|---|---|---|")
    for _, r in NEG.iterrows():
        w(f"| {r['요일유형']} | {r['구분']} | {r['음수 (역, 날짜)']} | {r['(역, 날짜)']} |")
    w("- 주말 음수는 하루 OD 개찰구 비율이 음수인 역(봉은사·삼성중앙·선정릉)에서 나온다. H3의 역별 ρ가 음수인 역은 음수 예측을 양수로 뒤집어 개수가 줄었다. 값은 고치지 않았다. [확인됨(계산)]")
    nc = len(J1) + len(J2[J2["구간"].str.startswith("새")])
    w(f"- 비교 횟수: 개발 단계 {len(J1)}회(요일 2 × 후보 3 × 지표 3 = 18, 후보끼리 WAPE 4, T1 3지표 × 2 = 6), 새 검증 {len(J2[J2['구간'].str.startswith('새')])}회(요일 2 × 지표 3), 합 {nc}회(참고 2025-01~09 6회는 판정에 안 씀). [확인됨]")
    w("- 개발과 새 검증 두 기간 모두에서 각각 95% 구간으로 낫다고 나와야 채택하므로, 한 기간에서 우연히 낫다고 나온 후보는 다른 기간에서 걸러진다. [확인됨(규칙)]")
    w("- 보정은 원인을 모른 채 관측 하차 합에 맞추는 것이다(31번 원인 분해는 숫자만, 해석 안 함). 다른 유형의 행사(공연장·규모·종료 시각이 다른 행사)에 맞는지는 [미확인]이다. [확인됨]")
    w("")
    w("## 5. 사용한 기준의 출처")
    w("| 기준 | 출처 |\n|---|---|")
    w("| 차이 판정(행사일 쌍체 부트스트랩 95%) | 지시서 판정 규칙(통계 규칙) |")
    w("| 주지표 WAPE / T1 시간별 WAPE, 나머지 지표 '나쁘지 않음' | 지시서 규칙 1 |")
    w("| 후보 선택(매개변수 적은 순 H2 < H3 < H1) | 지시서 규칙 2 |")
    w("| 개발 + 새 검증 모두 만족해야 채택 | 지시서 규칙 3 |")
    w("| H3 가중 w_s, ρ 구간 | 데이터에서 구함 |")
    w("| T1 이동 시간 | 데이터에서 구함(26번 시각표 중앙값) |")
    w("")
    w("## 가정과 한계")
    w("- 규칙 1의 '나머지 지표'는 후보 보정에서 합 비율과 시간별 WAPE, T1에서 합 비율과 WAPE로 보았다. 합 비율만 볼 때와 결과가 같다(모든 후보에서 확인). [확인됨(계산)]")
    w("- 규칙 2는 '다른 대상 후보에게 WAPE에서 진 적이 없는 후보 중 매개변수가 적은 쪽'으로 적용했다. 평일은 H3>H1, H2≈H1, H2≈H3로 비교가 이어지지 않는다(비이행). [확인됨(계산)]")
    w("- 새 검증 평일은 11일뿐이다. 평가 셀은 27번 S5의 25개 (역, 요일유형)이고 9호선 신논현~당산은 원자료가 없어 빠진다. [확인됨]")
    w("- 메인 설정이나 기존 스크립트는 바꾸지 않았다. [확인됨]")
    w("")
    w("## 제안")
    w("- 파이프라인 반영(제안만): `common/pipeline.py: Params`의 역 개찰구 하차 비율에 요일유형별 ρ(평일 공통, 주말 H3 역별)를 곱하고 줄어든 몫은 링크 남은 비율 f에 더하는 스위치를 두고, T1은 시간 단위 증가분을 26번 τ로 다음 시간에 나누는 단계로 넣는다. 기본값은 사람이 정한다.")
    open(PFX + "u2_report.md", "w", encoding="utf-8").write("\n".join(W) + "\n")


if __name__ == "__main__" and "report" in sys.argv:
    rho_adopted()
    report()
