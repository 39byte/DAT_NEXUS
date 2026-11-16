# -*- coding: utf-8 -*-
"""
29 3-1 마무리 A: 9호선 판정 완료(τ 부트스트랩 구간) + U1 원인 분해(방향 비율 / 역별 이탈 비율 / 날짜)

- 27·28번 코드는 importlib로 불러 함수만 쓴다(읽기 전용). 산출 outputs/29_*, 중간 결과 outputs/29_cache/.
- 공식 혼잡도는 28번 slot_tau(9호선 2023~2025만 읽음)로 칸 단위 차이를 다시 만든다.
실행: python 정기세션/scripts/pipeline/29_stage3_u1.py
"""
import importlib.util
import json
import os
import sys
import warnings

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from common import paths  # noqa: E402
from common.pipeline import CORRIDOR_ROUTES, N_BOOT, SEED, Params  # noqa: E402

warnings.filterwarnings("ignore")
OUT = paths.OUT
C27, C28 = os.path.join(OUT, "27_cache"), os.path.join(OUT, "28_cache")
CACHE = os.path.join(OUT, "29_cache")
PFX = os.path.join(OUT, "29_")
NB = 1000


def load(name, fn):
    sp = importlib.util.spec_from_file_location(name, os.path.join(HERE, fn))
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


# ---------------------------------------------------------------- 단계 1
def tau_boot(R):
    """(나) 슬롯 그룹별 τ50·τ75와 칸 단위 부트스트랩 95% 구간."""
    rng = np.random.default_rng(SEED)
    rows = []
    for k, x in R[R["구분"] == "나"].groupby(["호선", "요일유형", "방향", "열차종류", "슬롯"]):
        v = x["abs"].to_numpy()
        b = v[rng.integers(0, len(v), (NB, len(v)))]
        m50, m75 = np.median(b, axis=1), np.quantile(b, 0.75, axis=1)
        rows.append(dict(zip(["호선", "요일유형", "방향", "열차종류", "슬롯"], k)) | {
            "칸": len(v), "τ50": np.median(v), "τ50_하": np.percentile(m50, 2.5), "τ50_상": np.percentile(m50, 97.5),
            "τ75": np.quantile(v, 0.75), "τ75_하": np.percentile(m75, 2.5), "τ75_상": np.percentile(m75, 97.5)})
    return pd.DataFrame(rows)


def classify(v, lo, hi):
    if pd.isna(lo):
        return "판정 불가(τ 없음)"
    if v >= hi:
        return "개선"
    if v < lo:
        return "아님"
    return "판정 불가"


def judge(cells, TB, val_col, base_col):
    """평가 대상 칸 = 기준 ΔC > 슬롯 τ50 점추정(28번과 같음). 칸별 τ50·τ75 구간 판정."""
    tb = TB.set_index(["호선", "요일유형", "방향", "열차종류", "슬롯"])
    kmap = {"급행": "급행", "완행": "일반", "전체": "전체"}
    out = []
    for _, r in cells.iterrows():
        k = (str(r["경로"])[0], r["요일유형"], r["방향"], kmap[r["열차종류"]], int(r["칸"]))
        t = tb.loc[k] if k in tb.index else None
        rec = r.to_dict()
        if t is None:
            rec.update({"τ50": np.nan, "τ50_하": np.nan, "τ50_상": np.nan, "τ75": np.nan, "τ75_하": np.nan, "τ75_상": np.nan, "평가 대상": False})
        else:
            rec.update({c: t[c] for c in ["τ50", "τ50_하", "τ50_상", "τ75", "τ75_하", "τ75_상"]})
            rec["평가 대상"] = bool(r[base_col] > t["τ50"])
        v = abs(r[val_col])
        rec["판정50"] = classify(v, rec["τ50_하"], rec["τ50_상"]) if rec["평가 대상"] else "-"
        rec["판정75"] = classify(v, rec["τ75_하"], rec["τ75_상"]) if rec["평가 대상"] else "-"
        out.append(rec)
    return pd.DataFrame(out)


def counts(J, keys):
    e = J[J["평가 대상"]]
    rows = []
    for k, x in J.groupby(keys):
        y = e[(e[keys] == pd.Series(dict(zip(keys, k)))).all(axis=1)] if len(e) else e
        rows.append(dict(zip(keys, k)) | {"전체 칸": len(x), "평가 대상": len(y),
                    "τ50 개선": int((y["판정50"] == "개선").sum()), "τ50 아님": int((y["판정50"] == "아님").sum()),
                    "τ50 판정 불가": int(y["판정50"].str.startswith("판정 불가").sum()),
                    "τ75 강한 개선": int((y["판정75"] == "개선").sum()), "τ75 아님": int((y["판정75"] == "아님").sum()),
                    "τ75 판정 불가": int(y["판정75"].str.startswith("판정 불가").sum())})
    t = pd.DataFrame(rows)
    t["결론"] = np.where(t["τ75 강한 개선"] > 0, "강한 개선 대상", np.where(t["τ50 개선"] > 0, "개선 대상",
                        np.where(t["평가 대상"] == 0, "평가 칸 없음", np.where(t["τ50 판정 불가"] > 0, "판정 불가 남음", "아님"))))
    return t


# ---------------------------------------------------------------- 단계 2
def boot_parts(params):
    """Params와 같은 날짜 재표집(같은 시드·순서)을 다시 만들어 f = d(방향 몫) × g(첫 링크 대비 남은 몫)로 나눈다."""
    fl = pd.read_csv(os.path.join(OUT, "31_station_flows_by_day.csv"), parse_dates=["date"])
    fl = fl[fl["용도"] == "구조"]
    exd = pd.read_csv(os.path.join(OUT, "31_event_day_od_excess.csv"), parse_dates=["date"])
    exd = exd[exd["용도"] == "구조"].pivot_table(index=["요일유형", "date"], columns="기점노선", values="OD_초과_E")
    rng = np.random.default_rng(SEED)
    P = {}
    for g in ["평일", "주말"]:
        days = sorted(fl.loc[fl["요일유형"] == g, "date"].unique())
        idx = rng.integers(0, len(days), (N_BOOT, len(days)))
        E = exd.loc[g].reindex(days)
        e9, e5 = E["9호선"].to_numpy(), E["5호선"].to_numpy()
        d = {"days": days, "idx": idx, "e9": e9, "e5": e5, "inflow": {}, "Ed": {}}
        for (r, k, st), x in fl[(fl["요일유형"] == g) & fl["경로"].isin(CORRIDOR_ROUTES)].groupby(["경로", "순서", "역"]):
            x = x.set_index("date").reindex(days)
            d["inflow"][(r, k)] = x["유입"].to_numpy(float)
            d["Ed"][r] = x["기점노선_초과E"].to_numpy(float)
        P[g] = d
        # 재현 점검
        sh = e9[idx].sum(1) / (e9 + e5)[idx].sum(1)
        assert np.allclose(sh, params.boot[g]["share9"]), "share9 재표집 재현 실패"
        for (r, k), v in d["inflow"].items():
            assert np.allclose(v[idx].sum(1) / d["Ed"][r][idx].sum(1), params.boot[g][("f", r, k)]), f"f 재현 실패 {r} {k}"
    return P


def draws(P, g, L, mode, idx=None):
    """mode: 원래 / 방향만 / 역별만 / 고정(9일 합산). idx가 주어지면 그 날짜 선택(하루 빼기). 반환 (share9 배열, {(경로, 순서): f 배열})."""
    d = P[g]
    ix = d["idx"] if idx is None else idx
    allix = np.arange(len(d["days"]))[None, :]
    share = lambda I: d["e9"][I].sum(1) / (d["e9"] + d["e5"])[I].sum(1)
    f = {}
    for r, x in L.groupby("경로"):
        x = x.sort_values("순서")
        k1 = int(x["순서"].iloc[0])
        Ed, in1 = d["Ed"][r], d["inflow"][(r, k1)]
        dir_b, dir_0 = in1[ix].sum(1) / Ed[ix].sum(1), in1[allix].sum(1) / Ed[allix].sum(1)
        for _, rr in x.iterrows():
            ik = d["inflow"][(r, int(rr["순서"]))]
            g_b, g_0 = ik[ix].sum(1) / in1[ix].sum(1), ik[allix].sum(1) / in1[allix].sum(1)
            dd = dir_b if mode in ("원래", "방향만") else dir_0
            gg = g_b if mode in ("원래", "역별만") else g_0
            f[(r, int(rr["순서"]))] = dd * gg
    sh = share(ix) if mode in ("원래", "방향만") else share(allix)
    return sh, f


def halfwidths(M, params, L, rep, P, g, lvl, mode):
    phi = {lk: params.phi.get((g, lk), np.nan) for lk in L["링크"]}
    h = rep[g]["피크시간"]
    sh, f = draws(P, g, L, mode)
    n = max(len(sh), max(len(v) for v in f.values()))
    pick = lambda a, b: a[b] if len(a) > 1 else a[0]
    vals = []
    for b in range(n):
        vals.append([c[5] for c in M.dC_cells(params, L, g, rep[g][lvl], h, pick(sh, b), {k: pick(v, b) for k, v in f.items()}, phi)])
    arr = np.array(vals, float)
    keys = [c[:5] for c in M.dC_cells(params, L, g, rep[g][lvl], h, sh[0], {k: v[0] for k, v in f.items()}, phi)]
    lo, hi = np.nanpercentile(arr, [5, 95], axis=0)
    return {k: (hi[j] - lo[j]) / 2 for j, k in enumerate(keys)}


def loo(M, params, L, rep, P, g, lvl):
    phi = {lk: params.phi.get((g, lk), np.nan) for lk in L["링크"]}
    h = rep[g]["피크시간"]
    days = P[g]["days"]
    out = {}
    for j, d in enumerate(days):
        ix = np.array([[i for i in range(len(days)) if i != j]])
        sh, f = draws(P, g, L, "원래", idx=ix)
        for c in M.dC_cells(params, L, g, rep[g][lvl], h, sh[0], {k: v[0] for k, v in f.items()}, phi):
            out.setdefault(c[:5], {})[pd.Timestamp(d).strftime("%Y-%m-%d")] = c[5]
    return out


def main():
    os.makedirs(CACHE, exist_ok=True)
    M27, M28 = load("p27", "27_stage3_prop2.py"), load("p28", "28_stage3_prop2b.py")
    # 중단 조건: 28 캐시 읽기·재현
    SL = pd.read_pickle(os.path.join(C28, "slot.pkl"))
    B28 = pd.read_csv(os.path.join(OUT, "28_B_cells.csv"))
    C28c = pd.read_csv(os.path.join(OUT, "28_C_cells.csv"))
    T28 = pd.read_csv(os.path.join(OUT, "28_tau_slot.csv"))
    c27 = pd.read_parquet(os.path.join(C27, "s1_cells.parquet"))
    c27 = c27[c27["원천"].isin(["U1", "U5"])]
    rep27 = ((c27["90% 상"] - c27["90% 하"]) / 2).to_numpy()
    d_hw = float(np.nanmax(np.abs(rep27 - B28["반폭"].to_numpy())))
    params = Params(n_boot=N_BOOT)
    L = M27.link_table(params)
    rp = os.path.join(CACHE, "R.parquet")
    if not os.path.exists(rp):
        R, T = M28.slot_tau(params)
        R.to_parquet(rp)
    R = pd.read_parquet(rp)
    T = R[R["구분"] == "나"].groupby(["호선", "요일유형", "방향", "열차종류", "슬롯"])["abs"].agg(칸="size", τ50="median").reset_index()
    t28 = T28[T28["구분"] == "나"].merge(T, on=["호선", "요일유형", "방향", "열차종류", "슬롯"], suffixes=("_28", "_29")) if False else None
    T28n = T28[T28["구분"] == "나"].copy()
    T28n["호선"] = T28n["호선"].astype(str)
    T["호선"] = T["호선"].astype(str)
    mm = T28n.merge(T, on=["호선", "요일유형", "방향", "열차종류", "슬롯"], suffixes=("_28", "_29"))
    d_tau = float(np.nanmax(np.abs(mm["τ50_28"] - mm["τ50_29"]))) if len(mm) else np.nan
    print(f"재현: 반폭 최대 차 {d_hw:.2e}, τ50 최대 차 {d_tau:.2e}, 비교 그룹 {len(mm)}/{len(T28n)}")
    if not (d_hw < 1e-9 and d_tau < 1e-9 and len(mm) == len(T28n)):
        json.dump({"d_hw": d_hw, "d_tau": d_tau}, open(os.path.join(CACHE, "stop.json"), "w"))
        print("[정지] 28번 재현 실패")
        return
    # 단계 1
    TB = tau_boot(R)
    TB["호선"] = TB["호선"].astype(str)
    TB.to_csv(PFX + "tau_boot.csv", index=False, encoding="utf-8-sig")
    JB = judge(B28, TB, "반폭", "ΔC 기준")
    JB["호선"] = JB["경로"].str[0]
    JC = judge(C28c, TB, "변화", "ΔC 3분")
    JC["호선"] = JC["경로"].str[0]
    JC["원천"] = "U3"
    JB.to_csv(PFX + "step1_cells_U1U5.csv", index=False, encoding="utf-8-sig")
    JC.to_csv(PFX + "step1_cells_U3.csv", index=False, encoding="utf-8-sig")
    S1 = pd.concat([counts(JB, ["원천", "호선", "요일유형"]), counts(JC, ["원천", "호선", "요일유형"])], ignore_index=True)
    S1.to_csv(PFX + "step1_summary.csv", index=False, encoding="utf-8-sig")
    print(S1.to_string())
    # 단계 2
    rep = json.load(open(os.path.join(C27, "s1_meta.json"), encoding="utf-8"))["rep"]
    P = boot_parts(params)
    u1 = JB[(JB["원천"] == "U1") & JB["평가 대상"]].copy()
    tgt = pd.concat([u1[(u1["호선"] == "5") & (u1["요일유형"] == "평일")].nlargest(10, "반폭"),
                     u1[(u1["호선"] == "5") & (u1["요일유형"] == "주말")].nlargest(5, "반폭")])
    nine = u1[(u1["호선"] == "9") & (u1["판정50"] == "개선")]
    for g in ["평일", "주말"]:
        tgt = pd.concat([tgt, nine[nine["요일유형"] == g].nlargest(5, "반폭")])
    rows = []
    hw = {}
    for g in ["평일", "주말"]:
        for lvl in ["중앙값", "90분위"]:
            if not ((tgt["요일유형"] == g) & (tgt["입력"] == lvl)).any():
                continue
            hw[(g, lvl)] = {m: halfwidths(M27, params, L, rep, P, g, lvl, m) for m in ["원래", "방향만", "역별만"]}
            hw[(g, lvl)]["loo"] = loo(M27, params, L, rep, P, g, lvl)
    for _, r in tgt.iterrows():
        k = (r["경로"], int(r["순서"]), r["링크"], r["열차종류"], int(r["칸"]))
        H = hw[(r["요일유형"], r["입력"])]
        lo_ = H["loo"][k]
        base = r["ΔC 기준"]
        far = max(lo_, key=lambda d: abs(lo_[d] - base))
        rows.append({"호선": r["호선"], "요일유형": r["요일유형"], "입력": r["입력"], "링크": r["링크"], "열차종류": r["열차종류"],
                     "칸": f"{int(r['칸']) // 60}:{int(r['칸']) % 60:02d}", "ΔC 기준": base, "원래 반폭(28)": r["반폭"],
                     "원래 반폭(재계산)": H["원래"][k], "방향만": H["방향만"][k], "역별만": H["역별만"][k],
                     "더 큰 쪽": "방향 비율" if H["방향만"][k] > H["역별만"][k] else "역별 이탈 비율",
                     "하루 빼기 최소": min(lo_.values()), "하루 빼기 최대": max(lo_.values()), "최대 영향 날짜": far,
                     "최대 영향 ΔC 변화": lo_[far] - base, "2024-05-31 뺐을 때 ΔC 변화": lo_.get("2024-05-31", np.nan) - base if "2024-05-31" in lo_ else np.nan})
    S2 = pd.DataFrame(rows)
    S2.to_csv(PFX + "step2_decomp.csv", index=False, encoding="utf-8-sig")
    print(S2.round(2).to_string())
    pd.to_pickle({"d_hw": d_hw, "d_tau": d_tau, "TB": TB, "S1": S1, "S2": S2, "JB": JB, "JC": JC, "days": {g: [pd.Timestamp(x).strftime("%Y-%m-%d") for x in P[g]["days"]] for g in P}},
                 os.path.join(CACHE, "all.pkl"))


if __name__ == "__main__" and len(sys.argv) == 1:
    main()


def report():
    Z = pd.read_pickle(os.path.join(CACHE, "all.pkl"))
    S1, S2, JB, JC, TB = Z["S1"], Z["S2"], Z["JB"], Z["JC"], Z["TB"]
    c28 = {("U1", "5", "평일"): "강한 개선 대상", ("U1", "5", "주말"): "강한 개선 대상", ("U5", "5", "주말"): "아님",
           ("U1", "9", "평일"): "판정 불가", ("U1", "9", "주말"): "판정 불가", ("U5", "9", "주말"): "판정 불가",
           ("U3", "5", "평일"): "판정 안 함", ("U3", "5", "주말"): "판정 안 함", ("U3", "9", "평일"): "판정 불가", ("U3", "9", "주말"): "판정 불가"}
    W = []
    w = W.append
    w("# 29번 보고서 — 3-1 마무리 A: 9호선 판정 완료 + 날짜 표본 불확실성(U1) 원인 분해")
    w("")
    w("- 실행: `python 정기세션/scripts/pipeline/29_stage3_u1.py` (27·28번 함수·캐시 읽기만, 중간 결과 `outputs/29_cache/`)")
    w("- 산출: 29_tau_boot.csv, 29_step1_summary.csv, 29_step1_cells_U1U5.csv, 29_step1_cells_U3.csv, 29_step2_decomp.csv")
    w(f"- 재현 점검(중단 조건): 28번 반폭과 27 캐시 반폭 최대 차 {Z['d_hw']:.1e}, 슬롯 τ50(84개 그룹) 최대 차 {Z['d_tau']:.1e}. 칸 단위 τ 차이는 28번 `slot_tau`로 다시 만들었다(9호선 시트 2023~2025만 읽음). [확인됨]")
    w("")
    w("## 한 페이지 요약")
    for _, r in S1.iterrows():
        w(f"- **{r['원천']} {r['호선']}호선 {r['요일유형']}: {r['결론']}** (28번: {c28.get((r['원천'], r['호선'], r['요일유형']), '-')}) — 평가 칸 {r['평가 대상']}: τ50 기준 개선 {r['τ50 개선']}·아님 {r['τ50 아님']}·불가 {r['τ50 판정 불가']}, τ75 기준 강한 개선 {r['τ75 강한 개선']}. [확인됨(계산)]")
    w("- **U1 원인:** 분해한 25칸 중 5호선 평일·주말과 9호선 평일 칸은 모두 **방향 비율**(share9와 경로 첫 링크 진입 몫)이 역별 이탈 비율보다 크다. 9호선 주말 칸은 **역별 이탈 비율**이 더 크다. [확인됨(계산)]")
    w("- **특정 날짜:** 평일 5호선·9호선 대상 칸은 모두 **2024-05-31**을 뺄 때 ΔC가 가장 크게 바뀐다(5호선 둔촌동→강동 90분위 −23.5%p, 9호선 올림픽공원→한성백제 급행 +10.4%p). 주말은 5호선 2024-03-31(+1.9%p 이하), 9호선 2024-06-30(−2.2%p 이하). [확인됨(계산)]")
    w("- 메인 설정·기존 스크립트·기존 산출은 바꾸지 않았다. [확인됨]")
    w("")
    w("## 1. 단계 1 — 9호선 판정 완료 (칸 수 하한 30 폐기)")
    w("")
    w("판정(지시서 고정): 반폭(U3는 ΔC 변화 절댓값) ≥ 슬롯 τ50 95% 구간 상한 → 개선, < 하한 → 아님, 사이 → 판정 불가. τ75도 같은 방식(강한 개선). 평가 대상 칸 = 기준 ΔC > 슬롯 τ50 점추정(28번과 같음), 양방향 합치지 않음. τ 구간은 칸 단위 부트스트랩 1,000회(시드 42).")
    w("")
    w("| 원천 | 호선 | 요일 | 평가 칸 | τ50 개선 | τ50 아님 | τ50 불가 | τ75 강한 개선 | τ75 아님 | τ75 불가 | 결론 | 28번 결론 |\n|---|---|---|---|---|---|---|---|---|---|---|---|")
    for _, r in S1.iterrows():
        w(f"| {r['원천']} | {r['호선']} | {r['요일유형']} | {r['평가 대상']} | {r['τ50 개선']} | {r['τ50 아님']} | {r['τ50 판정 불가']} | {r['τ75 강한 개선']} | {r['τ75 아님']} | {r['τ75 판정 불가']} | **{r['결론']}** | {c28.get((r['원천'], r['호선'], r['요일유형']), '-')} |")
    w("")
    w("- 결론 규칙: τ75 강한 개선 칸이 하나라도 있으면 '강한 개선 대상', 없고 τ50 개선 칸이 있으면 '개선 대상', 둘 다 없고 판정 불가 칸이 남으면 '판정 불가 남음', 모두 아님이면 '아님'(28번의 '한 칸이라도' 규칙을 구간 판정에 그대로 적용). [확인됨]")
    w("- 28번 대비: 5호선 결론은 바뀌지 않았다(U1 평일·주말 강한 개선 대상, U5 주말 아님). 9호선은 '판정 불가'에서 U1 평일 강한 개선 대상·U1 주말 개선 대상·U5 주말 아님·U3 주말 아님·U3 평일 판정 불가 남음으로 바뀌었다. [확인됨(계산)]")
    tb9 = TB[(TB["호선"] == "9") & (TB["방향"] == "하선") & TB["슬롯"].isin([1260, 1290, 1320, 1350])]
    tb9 = tb9[((tb9["요일유형"] == "평일") & tb9["슬롯"].isin([1320, 1350])) | ((tb9["요일유형"] == "주말") & tb9["슬롯"].isin([1260, 1290]))]
    w("")
    w("**9호선 하선 퇴장 슬롯 τ와 95% 구간 (관심 구간 밖 칸)**")
    w("")
    w("| 요일 | 종류 | 슬롯 | 칸 | τ50 [95%] | τ75 [95%] |\n|---|---|---|---|---|---|")
    for _, r in tb9.sort_values(["요일유형", "열차종류", "슬롯"]).iterrows():
        w(f"| {r['요일유형']}{' (휴일 시트, 단일 조사일 기준)' if r['요일유형'] == '주말' else ''} | {r['열차종류']} | {int(r['슬롯']) // 60}:{int(r['슬롯']) % 60:02d} | {int(r['칸'])} | {r['τ50']:.2f} [{r['τ50_하']:.2f}~{r['τ50_상']:.2f}] | {r['τ75']:.2f} [{r['τ75_하']:.2f}~{r['τ75_상']:.2f}] |")
    w("")
    rem = pd.concat([JB, JC])
    rem = rem[rem["평가 대상"] & rem["판정50"].str.startswith("판정 불가")]
    w(f"- **τ50 기준 판정 불가가 남은 칸 {len(rem)}개**: " + ", ".join(f"{u} {ln}호선 {g} {n}칸" for (u, ln, g), n in rem.groupby(["원천", "호선", "요일유형"]).size().items())
      + ". 이유: 반폭(또는 변화)이 τ50 95% 구간 안에 있다. 9호선은 τ 칸 수가 10~28로 적어 구간이 넓다(급행 10칸). 칸별 값: `29_step1_cells_*.csv`. [확인됨(계산)]")
    w("")
    w("## 2. 단계 2 — U1 원인 분해")
    w("")
    w("- **코드 확인:** 27·28번 U1은 `Params.boot`를 그대로 쓴다. 행사일 OD 9일을 요일유형 안에서 날짜 단위로 재표집(같은 날짜 인덱스 1,000회)해 share9 = Σ9호선 초과 ÷ Σ(5+9) 초과와 링크 f = Σ링크 유입 ÷ Σ기점 노선 초과를 다시 계산한다. "
      "f는 정확히 **f = d × g**로 나뉜다: d = 경로 첫 링크 유입 ÷ 기점 노선 초과(그 방향으로 가는 몫, (가) 방향 비율), g = 링크 유입 ÷ 첫 링크 유입(역별 이탈 뒤 남은 몫, (나) 역별 이탈 비율). 같은 재표집 인덱스에서 합의 비율이라 곱이 원래 f와 같다. "
      "(가)에는 share9(5·9호선 나눔)도 넣었다. 같은 인덱스·시드로 Params 재표집을 재현했다(share9·f 일치). → 분리 가능. [확인됨]")
    w("- 방향만 = (가) 재표집, (나) 9일 합산 고정. 역별만 = (나) 재표집, (가) 고정. 경로 첫 링크는 g = 1이라 역별만 반폭이 0이다. 반폭 = 1,000회 ΔC의 5~95 백분위 반폭(27번과 같음). 대상 칸은 5호선 평일 상위 10, 주말 상위 5, 단계 1에서 개선으로 판정된 9호선 칸 평일·주말 각 상위 5. 같은 시간 두 30분 칸은 값이 같아 쌍으로 나온다. [확인됨]")
    w("")
    w("| 호선 | 요일 | 입력 | 링크 | 종류 | 칸 | ΔC 기준 | 원래 반폭 | 방향만 | 역별만 | 더 큰 쪽 | 하루 빼기 범위 | 최대 영향 날짜 (ΔC 변화) | 2024-05-31 뺐을 때 |\n|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for _, r in S2.iterrows():
        x = "" if pd.isna(r["2024-05-31 뺐을 때 ΔC 변화"]) else f"{r['2024-05-31 뺐을 때 ΔC 변화']:+.2f}"
        w(f"| {r['호선']} | {r['요일유형']} | {r['입력']} | {r['링크']} | {r['열차종류']} | {r['칸']} | {r['ΔC 기준']:.1f} | {r['원래 반폭(재계산)']:.2f} | {r['방향만']:.2f} | {r['역별만']:.2f} | {r['더 큰 쪽']} | "
          f"{r['하루 빼기 최소']:.1f} ~ {r['하루 빼기 최대']:.1f} | {r['최대 영향 날짜']} ({r['최대 영향 ΔC 변화']:+.2f}) | {x if x else '주말(해당 없음)'} |")
    w("")
    w(f"- 원래 반폭(재계산)과 28번 반폭이 모든 대상 칸에서 같다(최대 차 {float((S2['원래 반폭(재계산)'] - S2['원래 반폭(28)']).abs().max()):.1e}). [확인됨]")
    w(f"- OD 날짜: 평일 {', '.join(Z['days']['평일'])}; 주말 {', '.join(Z['days']['주말'])}. 2024-05-31은 평일 3일 중 하나다. [확인됨]")
    w("- **요약:** 5호선(평일·주말)과 9호선 평일 대상 칸의 U1은 주로 방향 비율에서 온다(방향만 반폭이 원래와 거의 같고 역별만은 0~2.3%p). 평일은 2024-05-31 하루를 빼면 ΔC가 가장 크게 바뀐다. 9호선 주말(석촌~종합운동장 구간)은 역별 이탈 비율 쪽이 더 크다. [확인됨(계산)]")
    w("")
    w("## 3. 사용한 기준의 출처")
    w("")
    w("| 기준 | 출처 |\n|---|---|")
    w("| 슬롯 τ50·τ75 | 데이터에서 구함(28번과 같은 칸 차이) |")
    w("| τ 95% 구간 | 통계 규칙(칸 단위 부트스트랩 1,000회, 2.5·97.5 백분위) |")
    w("| 판정(상한·하한 비교) | 지시서 고정 |")
    w("| 평가 대상 칸(ΔC > τ50 점추정) | 지시서(28번과 같음) |")
    w("| ΔC 90% 구간 반폭 | 통계 규칙(5·95 백분위, 27번과 같음) |")
    w("| 하루 빼기 | 지시서(요일유형 안) |")
    w("| 칸 수 하한 | 없음(30 폐기, 지시서) |")
    w("")
    w("## 4. 한계와 [미확인]")
    w("- 9호선 τ는 관심 구간 밖 칸이 10~28개라 구간이 넓고, 휴일 시트는 단일 조사일 기준이다. [확인됨]")
    w("- 칸 단위 부트스트랩은 같은 역의 두 기간 쌍 차이를 독립으로 본다. [확인됨]")
    w("- 평일 OD는 3일뿐이라 '방향 비율'·'2024-05-31' 결과는 그 3일에 묶여 있다. [확인됨]")
    w("- 방향 비율이 날짜마다 왜 다른지는 보지 않았다. [미확인]")
    w("- 메인 설정이나 기존 스크립트는 바꾸지 않았다. [확인됨]")
    w("")
    w("## 제안")
    w("- 평일 방향 비율이 2024-05-31 하루에 크게 좌우되므로, 행사일 OD 날짜 추가(정보공개청구 결과)가 들어오면 같은 분해를 다시 돌려 볼 만하다.")
    open(PFX + "report.md", "w", encoding="utf-8").write("\n".join(W) + "\n")


if __name__ == "__main__" and "report" in sys.argv:
    report()
