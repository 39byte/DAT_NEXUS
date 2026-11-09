# -*- coding: utf-8 -*-
"""
17 '쓸만한 모델' 최소 기준 (v9 G2).

**사전 고정(계산 전, next_phase_prompt_v9.md G2와 같음, 결과를 보고 바꾸지 않는다):**
비교 대상: B0 상수 분위수(학습 접기의 요일유형[평일·주말]별 분위수), B1 (a) 공연장 × 유형 경험 분위수, B2 수용 인원 하나만 쓰는 분위수 회귀.
벤치마크 모두 메인과 같은 요일유형별 교차 보정을 한다.
기준(모두 만족해야 '쓸만함', 2023~2024 접기 밖 결과만):
 (1) 메인(앙상블 A1)의 0.8 분위수 손실이 B0·B1·B2보다 두 검증(행사 그룹·시간순) 모두에서 10% 이상 낮다(기술 점수 = 1 − 손실/벤치마크 손실).
 (2) 그 차이의 행사 그룹 부트스트랩 95% CI(2,000회)가 0을 포함하지 않는다.
 (3) 평일·주말 0.8 피복률이 각각 70~90%다.
 (4) 의사결정 수준: 27번 위험 등급(9호선 첫 링크, 평일 22시·주말 20시)을 실제 관측 초과로 계산한 등급과 비교해
     메인의 일치율이 B1보다 높고, '실제 높음을 낮음으로' 낸 비율이 10% 이하다.

위험 등급 계산: 예측 = 27번 접기 밖 '보정후_q0.8'(명/시) × 첫 링크 f 점추정 / (통과 열차 수 × 960) × 100,
실제 = 같은 시간 9호선 기점 관측 초과 승차 × f / 같은 용량. 등급 경계는 27번 사전값(5·15%p).
(27번의 f 재추출 대신 점추정을 썼다: 첫 링크 f의 재추출 폭이 작아 0.8 분위수 근사에 영향이 작다.)

2025·2026은 쓰지 않는다(2026 사후 탐색 41%는 G1 결과를 인용만).
실행 (프로젝트 루트): .venv/bin/python 정기세션/scripts/pipeline/17_usable_benchmarks.py
산출: outputs/g2_report.md, g2_losses.csv, g2_criteria.csv, g2_risk.csv
"""
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import paths  # noqa: E402
from common.pipeline import CAP, RISK_BINS, Params, risk  # noqa: E402
from common.stage2 import (DEV_YEARS, QS, CellModel, EnsGLC, ExpAtt, cross_calibrate, metric_row, monotone, run_cv, segments, splits_group,  # noqa: E402
                           splits_time)

warnings.filterwarnings("ignore")
T0 = time.time()
OUT = paths.OUT
N_BOOT, SEED = 2000, 42
MIN_SKILL, COVER = 0.10, (70.0, 90.0)
HIGH_AS_LOW_MAX = 10.0
ROUTE9 = "9호선 강남 방면(→언주)"
lines = []


def say(s=""):
    print(s, flush=True)
    lines.append(s)


class B0Const:
    """B0: 학습 접기의 평일·주말별 경험 분위수."""
    name = "B0 상수 분위수(평일·주말)"

    def fit(self, tr):
        self.q = {(w, q): float(tr.loc[tr["is_weekend"] == w, "y"].quantile(q)) for w in (0, 1) for q in QS}
        return self

    def predict(self, te):
        w = te["is_weekend"].to_numpy()
        return monotone({q: np.array([self.q[(int(x), q)] for x in w]) for q in QS})


class B2Capacity:
    """B2: y ~ capacity_sum 하나만 쓰는 선형 분위수 회귀."""
    name = "B2 수용 인원 비례(분위수 회귀)"

    def fit(self, tr):
        from sklearn.linear_model import QuantileRegressor
        X = tr[["capacity_sum"]].to_numpy(float)
        self.m = {q: QuantileRegressor(quantile=q, alpha=0.0, solver="highs").fit(X, tr["y"]) for q in QS}
        return self

    def predict(self, te):
        X = te[["capacity_sum"]].to_numpy(float)
        return monotone({q: self.m[q].predict(X) for q in QS})


def main_model():
    return ExpAtt(EnsGLC)


def main():
    de = pd.read_csv(os.path.join(OUT, "stage2_event_days.csv"), parse_dates=["date"])
    dev = de[de["y"].notna() & ~de["psy_excluded"] & de["year"].isin(DEV_YEARS)].reset_index(drop=True)
    assert dev["capacity_sum"].notna().all(), "수용 인원 결측이 있으면 B2 정의를 다시 봐야 한다"
    g_ev = dev["group"].to_numpy()
    grp = np.where(dev["is_weekend"] == 1, "주말", "평일")
    y = dev["y"].to_numpy()
    splits = {"행사 그룹 5겹": splits_group(g_ev), "시간순 확장 창": splits_time(dev["date"].to_numpy(), g_ev)}
    models = {"메인(앙상블 A1)": main_model, "B0": B0Const, "B1": CellModel, "B2": B2Capacity}
    names = {"메인(앙상블 A1)": "메인(앙상블 A1)", "B0": B0Const.name, "B1": CellModel.name, "B2": B2Capacity.name}
    Cal, rows = {}, []
    for s, folds in splits.items():
        for key, fn in models.items():
            print(f"[CV] {s} / {key}", flush=True)
            Cal[(s, key)] = cross_calibrate(y, run_cv(fn, dev, folds), folds, grp)
            for seg, sel in segments(dev).items():
                rows.append({"분할": s, "모델": names[key], "구간": seg, **metric_row(y, Cal[(s, key)], sel)})
    tab = pd.DataFrame(rows)
    tab.to_csv(os.path.join(OUT, "g2_losses.csv"), index=False, encoding="utf-8-sig")
    # 10번 산출과 일치 점검
    a = pd.read_csv(os.path.join(OUT, "stage2_attendance_versions.csv"))
    ref = a[(a["버전"] == "A1") & (a["모델"].str.startswith("(i)")) & (a["구간"] == "전체")].set_index("분할")["0.8 분위수 손실"]
    mine = {s: float(tab[(tab["분할"] == s) & (tab["모델"].str.startswith("메인")) & (tab["구간"] == "전체")]["0.8 분위수 손실"].iloc[0]) for s in splits}
    chk = {"행사 그룹 5겹": ref["행사 그룹 5겹(메인)"], "시간순 확장 창": ref["시간순 확장 창(분기)"]}
    for s in splits:
        assert abs(mine[s] - chk[s]) < 0.5, f"10번 A1과 다름: {s} {mine[s]} vs {chk[s]}"

    day_loss = {k: np.maximum(0.8 * (y - v[0.8]), -0.2 * (y - v[0.8])) for k, v in Cal.items()}

    def paired(s, b):
        ok = ~np.isnan(Cal[(s, "메인(앙상블 A1)")][0.8])
        lm, lb, g = day_loss[(s, "메인(앙상블 A1)")][ok], day_loss[(s, b)][ok], g_ev[ok]
        ug = np.unique(g)
        sm = pd.Series(lm).groupby(g).sum().reindex(ug).to_numpy()
        sb = pd.Series(lb).groupby(g).sum().reindex(ug).to_numpy()
        n = pd.Series(lm).groupby(g).size().reindex(ug).to_numpy()
        rng = np.random.default_rng(SEED)
        pk = rng.integers(0, len(ug), (N_BOOT, len(ug)))
        sM, sB, N = sm[pk].sum(1), sb[pk].sum(1), n[pk].sum(1)
        diff = (sB - sM) / N
        skill = 1 - sM / sB
        return {"벤치마크 손실": lb.mean(), "메인 손실": lm.mean(), "기술 점수(%)": (1 - lm.mean() / lb.mean()) * 100, "차이(벤치마크−메인)": (lb - lm).mean(),
                "차이_CI_하": np.percentile(diff, 2.5), "차이_CI_상": np.percentile(diff, 97.5),
                "기술점수_CI_하(%)": np.percentile(skill, 2.5) * 100, "기술점수_CI_상(%)": np.percentile(skill, 97.5) * 100, "평가일수": int(ok.sum()), "행사 그룹 수": len(ug)}

    pr = pd.DataFrame([{"분할": s, "벤치마크": names[b], **paired(s, b)} for s in splits for b in ("B0", "B1", "B2")])
    crit = []
    pass1, pass2 = True, True
    say("## 1. 기준 (1)·(2): 메인 vs 벤치마크 0.8 분위수 손실")
    say("| 분할 | 벤치마크 | 메인 손실 | 벤치마크 손실 | 기술 점수 | 기술 점수 95% CI | 차이 95% CI(명) | (1) ≥ 10% | (2) CI에 0 없음 |")
    say("|---|---|---|---|---|---|---|---|---|")
    for _, r in pr.iterrows():
        p1, p2 = r["기술 점수(%)"] >= MIN_SKILL * 100, r["차이_CI_하"] > 0
        pass1 &= p1
        pass2 &= p2
        crit.append({"기준": "(1) 기술 점수 ≥ 10%", "대상": f"{r['분할']} / {r['벤치마크']}", "값": f"{r['기술 점수(%)']:.1f}%", "통과": bool(p1)})
        crit.append({"기준": "(2) 차이 CI가 0 제외", "대상": f"{r['분할']} / {r['벤치마크']}", "값": f"[{r['차이_CI_하']:.0f}, {r['차이_CI_상']:.0f}]명", "통과": bool(p2)})
        say(f"| {r['분할']} | {r['벤치마크']} | {r['메인 손실']:.0f} | {r['벤치마크 손실']:.0f} | {r['기술 점수(%)']:.1f}% | [{r['기술점수_CI_하(%)']:.1f}, {r['기술점수_CI_상(%)']:.1f}]% | "
            f"[{r['차이_CI_하']:.0f}, {r['차이_CI_상']:.0f}] | {'통과' if p1 else '실패'} | {'통과' if p2 else '실패'} |")

    say("\n## 2. 기준 (3): 메인 평일·주말 0.8 피복률 (70~90%)")
    say("| 분할 | 구간 | 평가일수 | 0.8 피복률 | 판정 |")
    say("|---|---|---|---|---|")
    pass3 = True
    for s in splits:
        for seg in ["평일", "주말·공휴일"]:
            x = tab[(tab["분할"] == s) & (tab["모델"].str.startswith("메인")) & (tab["구간"] == seg)].iloc[0]
            c = x["0.8 분위수 피복률(%)"]
            ok = COVER[0] <= c <= COVER[1]
            pass3 &= ok
            crit.append({"기준": "(3) 피복률 70~90%", "대상": f"{s} / {seg}", "값": f"{c:.1f}%", "통과": bool(ok)})
            say(f"| {s} | {seg} | {int(x['평가일수'])} | {c:.1f}% | {'통과' if ok else '실패'} |")

    # ---------- 기준 (4)
    say("\n## 3. 기준 (4): 의사결정 수준 (9호선 첫 링크, 평일 22시·주말 20시)")
    params = Params(n_boot=10)
    lk = params.links[params.links["경로"] == ROUTE9].sort_values("순서").iloc[0]
    ev = pd.read_csv(os.path.join(OUT, "27_eval_origin.csv"), parse_dates=["date"])
    ev = ev[(ev["노선"] == "9호선") & (((ev["요일유형"] == "평일") & (ev["시간"] == 22)) | ((ev["요일유형"] == "주말") & (ev["시간"] == 20)))]
    out = []
    for key, lab in [("메인", "메인(앙상블 A1)"), ("대안", "B1 (a) 공연장 × 유형")]:
        x = ev[ev["총량모델"] == key].dropna(subset=["실제"]).copy()
        f = x["요일유형"].map(lambda g: params.point[g][("f", ROUTE9, lk["순서"])]).to_numpy()
        n = np.array([params.n_trains(g, "9", lk["출발역"], lk["도착역"], int(h), "전체") for g, h in zip(x["요일유형"], x["시간"])])
        cap = n * CAP["9"]
        x["실제_증가"] = x["실제"].to_numpy() * f / cap * 100
        x["예측_증가"] = x["보정후_q0.8"].to_numpy() * f / cap * 100
        x["실제등급"], x["예측등급"], x["모델"] = x["실제_증가"].map(risk), x["예측_증가"].map(risk), lab
        out.append(x)
    rd = pd.concat(out, ignore_index=True)
    rd[["모델", "date", "요일유형", "시간", "실제", "보정후_q0.8", "실제_증가", "예측_증가", "실제등급", "예측등급"]].to_csv(os.path.join(OUT, "g2_risk.csv"), index=False, encoding="utf-8-sig")
    say(f"- 첫 링크 {lk['링크']}, f 평일 {params.point['평일'][('f', ROUTE9, lk['순서'])]:.3f}·주말 {params.point['주말'][('f', ROUTE9, lk['순서'])]:.3f}. 등급 경계 {RISK_BINS}%p(사전값).")
    say("\n| 모델 | 일수 | 등급 일치율 | 실제 높음 일수 | 실제 높음을 낮음으로 | 실제 높음을 낮음 또는 보통으로 |")
    say("|---|---|---|---|---|---|")
    res = {}
    for lab, x in rd.groupby("모델", sort=False):
        hi = x[x["실제등급"] == "높음"]
        res[lab] = {"일치": (x["실제등급"] == x["예측등급"]).mean() * 100, "fn": (hi["예측등급"] == "낮음").mean() * 100 if len(hi) else np.nan, "n": len(x)}
        say(f"| {lab} | {len(x)} | {res[lab]['일치']:.1f}% | {len(hi)} | {res[lab]['fn']:.1f}% | {(hi['예측등급'] != '높음').mean() * 100 if len(hi) else float('nan'):.1f}% |")
    for lab, x in rd.groupby("모델", sort=False):
        say(f"\n**{lab} — 실제(행) × 예측(열)**\n")
        ct = pd.crosstab(x["실제등급"], x["예측등급"]).reindex(index=["낮음", "보통", "높음"], columns=["낮음", "보통", "높음"]).fillna(0).astype(int)
        say("| 실제 \\\\ 예측 | 낮음 | 보통 | 높음 |")
        say("|---|---|---|---|")
        for idx, row in ct.iterrows():
            say(f"| {idx} | {row['낮음']} | {row['보통']} | {row['높음']} |")
    M, B = res["메인(앙상블 A1)"], res["B1 (a) 공연장 × 유형"]
    p4a, p4b = M["일치"] > B["일치"], M["fn"] <= HIGH_AS_LOW_MAX
    crit.append({"기준": "(4a) 등급 일치율 메인 > B1", "대상": "9호선 첫 링크", "값": f"{M['일치']:.1f}% 대 {B['일치']:.1f}%", "통과": bool(p4a)})
    crit.append({"기준": "(4b) 실제 높음→낮음 ≤ 10%", "대상": "9호선 첫 링크", "값": f"{M['fn']:.1f}%", "통과": bool(p4b)})

    cdf = pd.DataFrame(crit)
    cdf.to_csv(os.path.join(OUT, "g2_criteria.csv"), index=False, encoding="utf-8-sig")
    overall = pass1 and pass2 and pass3 and p4a and p4b
    return cdf, pr, tab, res, overall, (pass1, pass2, pass3, p4a, p4b), rd


def write_report(res):
    cdf, pr, tab, rk, overall, ps, rd = res
    head = ["# G2 보고서 — '쓸만한 모델' 최소 기준", "", f"- 실행: `.venv/bin/python 정기세션/scripts/pipeline/17_usable_benchmarks.py` / 걸린 시간 {time.time() - T0:.0f}초",
            "- 기준은 계산 전에 `next_phase_prompt_v9.md` G2로 고정했고 결과를 보고 바꾸지 않았다. 2023~24 접기 밖만 썼다.", "", "## 한 페이지 요약"]
    head.append(f"- **판정: {'쓸만함 기준 통과' if overall else '쓸만함 기준 실패'}** (모두 만족해야 통과).")
    head.append("\n| 기준 | 통과 | 내용 |")
    head.append("|---|---|---|")
    bad = lambda k: "; ".join(f"{r['대상']} {r['값']}" for _, r in cdf[(cdf["기준"].str.startswith(k)) & (~cdf["통과"])].iterrows())
    for lab, k, p in [("(1) 기술 점수 ≥ 10%(B0·B1·B2, 두 검증)", "(1)", ps[0]), ("(2) 차이 CI가 0 제외", "(2)", ps[1]), ("(3) 평일·주말 피복률 70~90%", "(3)", ps[2]),
                      ("(4a) 등급 일치율 메인 > B1", "(4a)", ps[3]), ("(4b) 실제 높음→낮음 ≤ 10%", "(4b)", ps[4])]:
        head.append(f"| {lab} | {'통과' if p else '실패'} | {('실패 항목: ' + bad(k)) if not p else cdf[cdf['기준'].str.startswith(k)].iloc[0]['값'] if k.startswith('(4') else '전부 통과'} |")
    head.append("")
    head.append("- **2026 사후 탐색(G1):** 메인 61일 0.8 피복률 41.0%, 실제/0.5 예측 1.51 → 기준 (3)을 통과하지 못한 사례다(사후 탐색이라 공식 판정에는 넣지 않음).")
    head.append("- **결론 문구(지시대로): 2023~24 안에서만 쓸만함을 판단할 수 있고, 시간 밖 일반화는 미입증이다.**" if overall else "- **결론 문구: 2023~24 안에서도 '쓸만함' 기준을 다 통과하지 못했고, 시간 밖 일반화는 미입증이다.**")
    head.append("")
    with open(os.path.join(OUT, "g2_report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(head + lines) + "\n")
    print(f"\n저장: {os.path.join(OUT, 'g2_report.md')} ({time.time() - T0:.0f}초)")


if __name__ == "__main__":
    write_report(main())
