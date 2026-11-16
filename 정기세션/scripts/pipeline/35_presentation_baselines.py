# -*- coding: utf-8 -*-
"""
35 발표용 입력·baseline·정확도 표 (기존 평가 틀·캐시만 사용, 새 방법 없음)

A. 입력(실측): 올림픽공원(5+9) 퇴장 시간대 관측 초과 승차(26번 캐시 = 통일 기준선 대칭 창 × 대조군 k), 행사일 수·행사일당 합 분포
B. 3-1 baseline: 영 예측 / 개선 전 현행 H0·T0 / 최종 채택(평일 H2·T1, 주말 H3·T1) — 평가 셀 25개, 개발(하루 빼기)·새 검증 2025-10~12
C. 3-2 baseline: 24번 기존 표(24_metrics_by_normal.csv)에서 휴일 평소값 선택별 · 모형별 값(행사 효과 0 = 모형 (가))
D. outputs/35_presentation_numbers.csv
- 26·31·32번 함수는 importlib로 불러 쓰기만 한다. 32번 결과 표와 값이 같은지 점검한다.
실행: python 정기세션/scripts/pipeline/35_presentation_baselines.py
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

warnings.filterwarnings("ignore")
OUT, PROC = paths.OUT, paths.PROC
PFX = os.path.join(OUT, "35_")
SEED, NB = 42, 1000
YEARS_OK = [2023, 2024, 2025]


def load(name, fn):
    sp = importlib.util.spec_from_file_location(name, os.path.join(HERE, fn))
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


def guard_2026():
    """Params가 2026 혼잡도를 읽지 않게 프로세스 안에서만(34번 래퍼와 같은 방식)."""
    M34 = load("p34", "34_stage3_link.py")
    M34.guard_2026()
    return M34


def ci(a, f):
    rng = np.random.default_rng(SEED)
    v = [f(a.iloc[rng.integers(0, len(a), len(a))]) for _ in range(NB)]
    return np.percentile(v, [2.5, 97.5])


def main():
    M34 = guard_2026()
    M26, M31 = load("p26", "26_stage3_prop.py"), load("p31", "31_stage3_close.py")
    from common.pipeline import Params
    params = Params(n_boot=10)
    ev26 = pd.read_csv(os.path.join(OUT, "26_event_days.csv"), parse_dates=["date"])
    dev = ev26[ev26["기간"] == "개발"][["date", "g"]].reset_index(drop=True)
    pw = pd.read_csv(os.path.join(OUT, "27_prop2_s5_power.csv"))
    hit = {(r["요일유형"], r["역"]) for _, r in pw.iterrows() if r["넘음"]}
    Ed, keys, ald, share, gate = M31.b_inputs(M26, params, os.path.join(OUT, "26_cache", "excess.parquet"), dev)
    En, _, aln, _, _ = M31.b_inputs(M26, params, os.path.join(OUT, "27_cache", "excess_to1231.parquet"), dev)
    taus = pd.read_csv(os.path.join(OUT, "26_tau.csv"), dtype={"호선": str, "급행여부": str})
    tau = {(g, line, st): M26.shift_weights(taus, g, line, st) for g in ["평일", "주말"] for _, line, _, st in keys}
    # 새 검증 날짜(32번과 같은 걸러내기)
    evt = pd.read_csv(os.path.join(PROC, "events_all_v2.csv"), parse_dates=["date"])
    exd = pd.read_csv(os.path.join(PROC, "excluded_dates.csv"), parse_dates=["date"])
    cal = pd.read_csv(os.path.join(PROC, "calendar.csv"), parse_dates=["date"]).set_index("date")
    e = evt[(evt["date"] >= "2025-10-01") & (evt["date"] <= "2025-12-31")]
    drop = (set(e.loc[e["confidence"] == "C", "date"]) - set(e.loc[e["confidence"] != "C", "date"])) | (set(e["date"]) & set(exd["date"])) | set(e.loc[e["전파분석_제외"].astype(bool), "date"])
    new = pd.DataFrame({"date": sorted(set(e["date"]) - drop)})
    new["g"] = ["평일" if cal.loc[d, "daytype"] == "평일" else "주말" for d in new["date"]]
    new = new[[all(pd.notna(En.get((d, h), np.nan)) for h in M26.WIN[g]) for d, g in zip(new["date"], new["g"])]].reset_index(drop=True)
    Z32 = pd.read_pickle(os.path.join(OUT, "32_cache", "all.pkl"))
    sel = Z32["sel"]

    # ---------------- A. 입력
    rowsA = []
    for lab, evs, E_ in [("개발 2023~2024", dev, Ed), ("새 검증 2025-10~12", new, En)]:
        for g in ["평일", "주말"]:
            ds = evs[evs["g"] == g]["date"]
            tot = np.array([sum(E_.get((d, h), 0.0) for h in M26.WIN[g]) for d in ds])
            rowsA.append({"구간": lab, "요일유형": g, "행사일": len(ds), "퇴장 시간대": f"{M26.WIN[g][0]}:00~{M26.WIN[g][-1]}:59",
                          "행사일당 초과 승차 합 중앙값": np.median(tot), "최솟값": tot.min(), "최댓값": tot.max()})
    A = pd.DataFrame(rowsA)

    # ---------------- B. 3-1 baseline
    def full_rho(tau_=None):
        base = M26.join(M26.predict(dev, Ed, share, gate, keys, tau=tau_), ald, hit)
        rf = {}
        for g, x in base.groupby("g"):
            ws = x.groupby(["date", "key"]).agg(so=("obs", "sum"), sp=("pred", "sum")).reset_index()
            so = ws.pivot(index="date", columns="key", values="so").fillna(0)
            sp = ws.pivot(index="date", columns="key", values="sp").reindex_like(so).fillna(0)
            rf[g], rf[g + "_cols"] = (so.to_numpy(), sp.to_numpy()), list(so.columns)
        return rf
    rf1 = full_rho(tau)
    aggs = {}
    for g in ["평일", "주말"]:
        H, T = sel[g]["H"], sel[g]["T"]
        tt_ = tau if T == "T1" else None
        # 개발: 현행, 최종(하루 빼기), 영 예측
        h0 = M26.join(M26.predict(dev, Ed, share, gate, keys), ald, hit)
        fin = M31.run_H(M26, dev, Ed, keys, ald, share, gate, hit, tau=tt_, hname=H)[0]
        aggs[("개발", g, "현행 H0·T0")] = M31.day_aggr(h0[h0["g"] == g])
        aggs[("개발", g, f"최종 {H}·{T}")] = M31.day_aggr(fin[fin["g"] == g])
        aggs[("개발", g, "영 예측")] = M31.day_aggr(h0[h0["g"] == g].assign(pred=0.0))
        # 새 검증: ρ는 개발 전체(32번과 같음)
        evg = new[new["g"] == g].reset_index(drop=True)
        h0n = M26.join(M26.predict(evg, En, share, gate, keys), aln, hit)
        finn = M31.run_H(M26, evg, En, keys, aln, share, gate, hit, tau=tt_, hname=H, loo=False, rho_from=rf1 if T == "T1" else full_rho())[0]
        aggs[("새 검증", g, "현행 H0·T0")] = M31.day_aggr(h0n)
        aggs[("새 검증", g, f"최종 {H}·{T}")] = M31.day_aggr(finn)
        aggs[("새 검증", g, "영 예측")] = M31.day_aggr(h0n.assign(pred=0.0))
    rowsB, judge = [], []
    for (per, g, name), a in aggs.items():
        m = M31.metr(a)
        r = {"구간": per, "요일유형": g, "방식": name, "행사일": len(a)}
        for k, f in [("합 비율", lambda x: M31.metr(x)["합 비율"]), ("WAPE", lambda x: M31.metr(x)["WAPE"]), ("시간별 WAPE", lambda x: M31.metr(x)["시간별 WAPE"])]:
            lo, hi = ci(a, f)
            r[k], r[k + " 하"], r[k + " 상"] = m[k], lo, hi
        rowsB.append(r)
    B = pd.DataFrame(rowsB)
    for per in ["개발", "새 검증"]:
        for g in ["평일", "주말"]:
            fn = [k for k in aggs if k[0] == per and k[1] == g and k[2].startswith("최종")][0]
            for other in ["영 예측", "현행 H0·T0"]:
                res, n = M31.paired(aggs[fn], aggs[(per, g, other)])
                for mtr, v in res.items():
                    judge.append({"구간": per, "요일유형": g, "비교": f"{fn[2]} − {other}", "지표": mtr, **v,
                                  "판정 표시": v["판정"].replace("X가", "최종이").replace("Y가", other + "이")})
    J = pd.DataFrame(judge)
    # 자기점검: 32번 표와 일치
    v32 = pd.read_csv(os.path.join(OUT, "32_step2_validation.csv"))
    v32 = v32[v32["구간"].str.startswith("새")]
    chk = []
    for g in ["평일", "주말"]:
        y = v32[v32["요일유형"] == g].set_index("지표")
        fb = B[(B["구간"] == "새 검증") & (B["요일유형"] == g) & B["방식"].str.startswith("최종")].iloc[0]
        hb = B[(B["구간"] == "새 검증") & (B["요일유형"] == g) & (B["방식"] == "현행 H0·T0")].iloc[0]
        chk.append(abs(fb["WAPE"] - y.loc["WAPE", "X 값"]))
        chk.append(abs(fb["시간별 WAPE"] - y.loc["시간별 WAPE", "X 값"]))
        chk.append(abs(fb["합 비율"] - y.loc["|합 비율−1|", "X 값"]))
        chk.append(abs(hb["WAPE"] - y.loc["WAPE", "현행 값"]))
        chk.append(abs(hb["합 비율"] - y.loc["|합 비율−1|", "현행 값"]))
    t31 = pd.read_pickle(os.path.join(OUT, "31_close_cache", "stepB_dev.pkl"))["TAB"].set_index(["후보", "요일유형"])
    j1 = Z32["J1"]
    for g in ["평일", "주말"]:
        hb = B[(B["구간"] == "개발") & (B["요일유형"] == g) & (B["방식"] == "현행 H0·T0")].iloc[0]
        for mm in ["합 비율", "WAPE", "시간별 WAPE"]:
            chk.append(abs(hb[mm] - t31.loc[("H0·T0", g), mm]))
        fb = B[(B["구간"] == "개발") & (B["요일유형"] == g) & B["방식"].str.startswith("최종")].iloc[0]
        H = sel[g]["H"]
        d1 = j1[(j1["단계"] == "1 후보 대 현행") & (j1["요일유형"] == g) & (j1["X"] == f"{H}·T0") & (j1["지표"] == "WAPE")]["차이"].iloc[0]
        d2 = j1[(j1["단계"] == "1 T1 대 T0") & (j1["요일유형"] == g) & (j1["지표"] == "WAPE")]["차이"].iloc[0]
        chk.append(abs((fb["WAPE"] - hb["WAPE"]) - (d1 + d2)))
    max_chk = float(max(chk))
    leak = len(set(new["date"]) & set(dev["date"]))

    # ---------------- C. 3-2 (24번 기존 표)
    m24 = pd.read_csv(os.path.join(OUT, "24_metrics_by_normal.csv"))
    C = m24[["평소값", "요일", "모형", "칸 수", "MAE(%p)", "평균 오차(%p, +과대)", "등급 일치율", "급행−일반 부호 일치", "급행−일반 예측 평균", "급행−일반 관측 평균"]].copy()

    # ---------------- D. 한 장 요약
    D = []
    for _, r in A.iterrows():
        D.append({"단계": "입력(실측)", "항목": f"{r['구간']} {r['요일유형']} 행사일당 초과 승차 합(명)", "정의": "올림픽공원역 5·9호선 퇴장 시간대 실측 승차 − 평소 기준선",
                  "baseline 값": "", "개선 전 값": "", "최종 값": f"중앙값 {r['행사일당 초과 승차 합 중앙값']:.0f}", "구간": f"최소 {r['최솟값']:.0f} ~ 최대 {r['최댓값']:.0f} ({r['행사일']}일)",
                  "출처 파일": "26_cache/excess.parquet, 27_cache/excess_to1231.parquet, 26_event_days.csv"})
    for per in ["개발", "새 검증"]:
        for g in ["평일", "주말"]:
            x = B[(B["구간"] == per) & (B["요일유형"] == g)].set_index("방식")
            fn = [i for i in x.index if i.startswith("최종")][0]
            for mm, desc in [("WAPE", "역별 하차 초과 오차 합 ÷ 관측 합(작을수록 좋음)"), ("합 비율", "예측 하차 합 ÷ 관측 하차 합(1이 이상적)"), ("시간별 WAPE", "시간대별로 본 오차 합 ÷ 관측 합")]:
                jz = J[(J["구간"] == per) & (J["요일유형"] == g) & (J["비교"] == f"{fn} − 영 예측") & (J["지표"] == ("|합 비율−1|" if mm == "합 비율" else mm))].iloc[0]
                D.append({"단계": "3-1 전파", "항목": f"{per} {g} {mm}", "정의": desc,
                          "baseline 값": f"영 예측 {x.loc['영 예측', mm]:.2f}", "개선 전 값": f"{x.loc['현행 H0·T0', mm]:.2f}", "최종 값": f"{x.loc[fn, mm]:.2f} ({fn.replace('최종 ', '')})",
                          "구간": f"최종 [{x.loc[fn, mm + ' 하']:.2f}, {x.loc[fn, mm + ' 상']:.2f}]; 영 예측 대비: {jz['판정 표시']}",
                          "출처 파일": "35_baselines_3_1.csv (26·31·32번 함수, 26_cache·27_cache)"})
    for _, r in C[C["요일"] == "휴일"].iterrows():
        if r["모형"].startswith("(가)") or r["모형"].startswith("(다)"):
            D.append({"단계": "3-2 혼잡도", "항목": f"휴일 2025 조사일 · 평소값 {r['평소값']} · {r['모형']}", "정의": "구간×열차 종류×30분 칸 혼잡도 예측과 공식 값의 평균 절대 오차(%p)",
                      "baseline 값": "", "개선 전 값": "", "최종 값": f"MAE {r['MAE(%p)']:.1f}%p, 등급 일치 {r['등급 일치율']:.0%}, 치우침 {r['평균 오차(%p, +과대)']:+.1f}",
                      "구간": "", "출처 파일": "24_metrics_by_normal.csv"})
    D = pd.DataFrame(D)
    A.to_csv(PFX + "inputs.csv", index=False, encoding="utf-8-sig")
    B.to_csv(PFX + "baselines_3_1.csv", index=False, encoding="utf-8-sig")
    J.to_csv(PFX + "baselines_3_1_judgement.csv", index=False, encoding="utf-8-sig")
    C.to_csv(PFX + "baselines_3_2.csv", index=False, encoding="utf-8-sig")
    D.to_csv(PFX + "presentation_numbers.csv", index=False, encoding="utf-8-sig")
    pd.to_pickle({"A": A, "B": B, "J": J, "C": C, "max_chk": max_chk, "leak": leak, "opened": sorted(set(M34.OPENED))}, os.path.join(OUT, "35_cache.pkl") if False else os.path.join(PFX + "cache.pkl"))
    print(A.round(1).to_string())
    print(B[["구간", "요일유형", "방식", "행사일", "합 비율", "WAPE", "시간별 WAPE"]].round(3).to_string())
    print(J[J["비교"].str.contains("영 예측")][["구간", "요일유형", "지표", "차이", "하", "상", "판정 표시"]].round(3).to_string())
    print("32번 표와 최대 차", max_chk, "새 검증·개발 날짜 겹침", leak, "연 공식 혼잡도 파일", [os.path.basename(f) for f in set(M34.OPENED)])


if __name__ == "__main__":
    main()
