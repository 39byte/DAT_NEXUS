# -*- coding: utf-8 -*-
"""
23 v10 비교표 (v10 D): v9(outputs_legacy/v9_before_v10) 대 v10(outputs) 추천·혼잡·위험 등급, 민감도(outputs/v10_sens/<라벨>).

민감도 폴더는 각각 outputs 사본에 스위치 하나(또는 둘)를 바꿔 11 → 13 → 15를 다시 돌린 결과다(switches.txt).
분해 사슬(바뀐 이유 판정): v9 → n960p85(공식 평소값, 정원 960, p 0.85) → p85(정원 922, p 0.85) → v10 메인(p 추정값).
  도착 모양 메인이 v9와 같으면(C30) 도착 모양은 이유에서 빠진다.

실행 (프로젝트 루트):  python 정기세션/scripts/pipeline/23_v10_compare.py
산출: outputs/v10_compare.md, outputs/v10_compare_pairs.csv
"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import paths  # noqa: E402

OUT = paths.OUT
V9 = os.path.join(paths.ROOT, "outputs_legacy", "v9_before_v10")
SENS = os.path.join(OUT, "v10_sens")
KEY = ["시나리오", "행선지"]
lines = []


def say(s=""):
    print(s, flush=True)
    lines.append(s)


def f0(v, suf=""):
    return "-" if pd.isna(v) else f"{v:.0f}{suf}"


def load(d, name):
    p = os.path.join(d, name)
    return pd.read_csv(p) if os.path.exists(p) else None


def sens(lab, name):
    return load(os.path.join(SENS, lab), name)


def rec_label(r):
    if r["추천"] in ("기본 유지", "판단 불가(혼잡 자료 부족)"):
        return r["추천"]
    return f"{r['추천']}({r['추천 등급']}, +{r['추가 시간(분)']:.0f}분)"


def main():
    r9, r10 = load(V9, "15_recommendations.csv"), load(OUT, "15_recommendations.csv")
    t9, t10 = load(V9, "15_train_results.csv"), load(OUT, "15_train_results.csv")
    rep9 = sens("v9_repro", "15_recommendations.csv")
    obs = json.load(open(os.path.join(OUT, "20_arrival_obs.json"), encoding="utf-8")) if os.path.exists(os.path.join(OUT, "20_arrival_obs.json")) else {"main": "C30"}
    pr = json.load(open(os.path.join(OUT, "22_p_result.json"), encoding="utf-8"))
    main_shape = obs["main"]
    say("# v10 비교표 — v9(32번 추정·960명·p 0.85·C30) 대 v10(공식 혼잡도·922명·p 추정·도착 모양 검증)\n")
    say(f"- v10 메인: 9호선 평소 = 공식 혼잡도 2023·2024 평균(조사일 행사 보정: 평일 observed, 주말 weekday_scaled), 5호선 평소 = 서울교통공사 공식 혼잡도 5판 중앙값, "
        f"9호선 정원 922명, p = {pr['p_main']:.2f}(22번), 도착 모양 메인 = {main_shape}(20번 B3{' 축소판' if obs.get('reduced') else ''}), 정원 한계 150%, 수요 0.8 분위수.")
    say("- v9: `outputs_legacy/v9_before_v10/`. 민감도: `outputs/v10_sens/<라벨>/`(switches.txt).\n")

    # ---------- 1. 12쌍
    chain = [("v9", r9), ("공식 평소값(960·p0.85)", sens("n960p85", "15_recommendations.csv")), ("+정원 922(p0.85)", sens("p85", "15_recommendations.csv")), ("+p 추정(v10)", r10)]
    rows = []
    for _, a in r10.iterrows():
        k = (a["시나리오"], a["행선지"])
        b = r9.set_index(KEY).loc[k]
        res = []
        for lab, d in chain:
            if d is None:
                res.append(None)
                continue
            x = d.set_index(KEY).loc[k]
            res.append((x["추천"], x["기본 등급"], x["기본 열차종류"]))
        why = []
        if res[0] != res[-1]:
            for i in range(1, len(res)):
                if res[i] is not None and res[i - 1] is not None and res[i] != res[i - 1]:
                    why.append({1: "평소 혼잡 변경(공식값)", 2: "정원 960→922", 3: f"p 0.85→{pr['p_main']:.2f}"}[i])
            if main_shape != "C30":
                why.append(f"도착 모양 C30→{main_shape}")
        rows.append({"시나리오": k[0], "행선지": k[1],
                     "v9 기본": f"{b['기본 열차종류']}, {b['기본 등급']}, {f0(b['기본 최대 혼잡도'], '%')}",
                     "v10 기본": f"{a['기본 열차종류']}, {a['기본 등급']}, {f0(a['기본 최대 혼잡도'], '%')}",
                     "v10 가장 붐비는 링크": a.get("기본 최대 링크", "-"),
                     "v9 추천": rec_label(b), "v10 추천": rec_label(a), "v9 유지": b["유지 비율"], "v10 유지": a["유지 비율"], "v10 판정": a["판정"],
                     "바뀜": "예" if (b["추천"] != a["추천"] or b["기본 등급"] != a["기본 등급"]) else "아니오", "이유": "; ".join(why) if why else ("-" if res[0] == res[-1] else "단계별로 되돌아옴(합산 효과)")})
    pt = pd.DataFrame(rows)
    pt.to_csv(os.path.join(OUT, "v10_compare_pairs.csv"), index=False, encoding="utf-8-sig")
    say("## 1. 12쌍 열차 단위 추천 (15번, 메인 조합)")
    say("| 시나리오 | 행선지 | v9 기본(열차, 등급, 최대) | v10 기본 | v10 가장 붐비는 링크 | v9 추천 | v10 추천 | 유지 v9→v10 | v10 판정 | 바뀜 | 이유 |")
    say("|---|---|---|---|---|---|---|---|---|---|---|")
    for _, r in pt.iterrows():
        say(f"| {r['시나리오']} | {r['행선지']} | {r['v9 기본']} | {r['v10 기본']} | {r['v10 가장 붐비는 링크']} | {r['v9 추천']} | {r['v10 추천']} | "
            f"{r['v9 유지'] * 100:.0f}%→{r['v10 유지'] * 100:.0f}% | {r['v10 판정']} | {r['바뀜']} | {r['이유']} |")
    say("- 이유 판정: 분해 사슬 v9 → 공식 평소값(정원 960, p 0.85) → 정원 922 → p 추정. 쌍의 (추천, 기본 등급, 기본 열차)가 처음 바뀐 단계를 적었다. "
        "v10 유지 비율의 가정 조합은 도착 모양 × p × 공식 값 연도 × 정원 한계 × 수요 분위수다(v9는 m 2개).")
    # 분해 사슬 표
    say("\n**분해 사슬별 추천(15번 메인 조합)**")
    say("| 시나리오 | 행선지 | " + " | ".join(l for l, _ in chain) + " |")
    say("|---|---|" + "---|" * len(chain))
    for _, a in r10.iterrows():
        k = (a["시나리오"], a["행선지"])
        cells = []
        for _, d in chain:
            if d is None:
                cells.append("-")
                continue
            x = d.set_index(KEY).loc[k]
            cells.append(f"{x['기본 열차종류']} {x['기본 등급']} {f0(x['기본 최대 혼잡도'], '%')} → {x['추천']}")
        say(f"| {k[0]} | {k[1]} | " + " | ".join(cells) + " |")

    # ---------- 2. 시간 단위(13번)
    s9, s10 = load(V9, "35_recommendations.csv"), load(OUT, "35_recommendations.csv")
    say("\n## 2. 시간 단위 추천 (13번, 쾌적 등급 + 15분 규칙)")
    say("| 시나리오 | 행선지 | v9 기본(등급, 최대 0.8) | v10 기본 | v9 추천 | v10 추천 | 유지 v9→v10 |")
    say("|---|---|---|---|---|---|---|")
    for _, a in s10.iterrows():
        b = s9.set_index(KEY).loc[(a["시나리오"], a["행선지"])]
        say(f"| {a['시나리오']} | {a['행선지']} | {b['기본 선택지']}, {b['기본 등급']}, {f0(b['기본 최대 혼잡도_0.8(%)'], '%')} | {a['기본 선택지']}, {a['기본 등급']}, "
            f"{f0(a['기본 최대 혼잡도_0.8(%)'], '%')} | {b['추천']}({b['추천 등급']}, +{b['추가 시간(분)']:.0f}분) | {a['추천']}({a['추천 등급']}, +{a['추가 시간(분)']:.0f}분) | "
            f"{b['유지 비율'] * 100:.0f}%→{a['유지 비율'] * 100:.0f}% |")
    say(f"- 추천 건수: v9 {int((s9['추천'] != '기본 유지').sum())}/12 → v10 {int((s10['추천'] != '기본 유지').sum())}/12.")

    # ---------- 3. 열차별 최대 혼잡 링크·급행 등급
    say(f"\n## 3. 메인 도착 모양({main_shape}) 열차별 최대 혼잡도와 그 링크 (9호선)")
    for lab, t in [("v9", t9), ("v10", t10)]:
        if t is None:
            continue
        x = t[(t["도착모양"] == ("C30" if lab == "v9" else main_shape)) & (t["노선"] == "9호선")]
        say(f"\n**{lab}**")
        say("| 시나리오 | 열차 | 열차 수 | 최대 혼잡도 최대 | 중앙값 | 등급 분포 | 최대 링크(빈도) |")
        say("|---|---|---|---|---|---|---|")
        for (sc, k), g in x.groupby(["시나리오", "kind"]):
            dist = g["등급"].value_counts()
            lk = g["최대링크"].value_counts().head(3) if "최대링크" in g else pd.Series(dtype=int)
            say(f"| {sc} | {k} | {len(g)} | {g['최대혼잡도'].max():.0f}% | {g['최대혼잡도'].median():.0f}% | " + ", ".join(f"{i} {v}" for i, v in dist.items()) + " | "
                + (", ".join(f"{i} {v}" for i, v in lk.items()) if len(lk) else "(v9 산출에 없음)") + " |")
    if t10 is not None:
        e = t10[(t10["도착모양"] == main_shape) & (t10["노선"] == "9호선") & (t10["kind"] == "급행")]
        e9 = t9[(t9["도착모양"] == "C30") & (t9["노선"] == "9호선") & (t9["kind"] == "급행")]
        hb = lambda q: (q["등급"].isin(["혼잡", "매우 혼잡"])).mean()
        say(f"- 급행 열차 중 '혼잡·매우 혼잡' 비율(시간 창 안 열차): v9 {hb(e9) * 100:.0f}% → v10 {hb(e) * 100:.0f}%.")

    # ---------- 4. 민감도
    say("\n## 4. 민감도별 추천 변화 (15번 메인 조합 기준, 12쌍 중 v10 메인과 다른 쌍)")
    say("| 민감도 | 스위치 | 추천 건수(15번) | 메인과 다른 쌍(15번) | 추천 건수(13번) | 메인과 다른 쌍(13번) |")
    say("|---|---|---|---|---|---|")
    SL = [("p85", "p 0.85(v9 가정)"), ("n960p85", "정원 960 + p 0.85"), ("rule_avg", "A2 구간 대응 앞뒤 평균"), ("corr_observed", "A6 주말 observed"),
          ("corr_none", "A6 보정 없음"), ("l5_est32", "A7 5호선 32번 추정"), ("l5_mean", "A7' 5호선 분기 평균"), ("shape_obs", "도착 모양 OBS 메인")]
    nrec = lambda d: int((~d["추천"].isin(["기본 유지", "판단 불가(혼잡 자료 부족)"])).sum())
    for lab, desc in SL:
        a, s_ = sens(lab, "15_recommendations.csv"), sens(lab, "35_recommendations.csv")
        if a is None:
            continue
        sw = open(os.path.join(SENS, lab, "switches.txt"), encoding="utf-8").read().strip().replace("\n", ", ")
        m = r10.set_index(KEY)
        diff = [f"{r['시나리오']} {r['행선지']}: {m.loc[(r['시나리오'], r['행선지']), '추천']}[기본 {m.loc[(r['시나리오'], r['행선지']), '기본 등급']}]→{r['추천']}[기본 {r['기본 등급']}]" for _, r in a.iterrows()
                if (r["추천"], r["기본 등급"]) != (m.loc[(r["시나리오"], r["행선지"]), "추천"], m.loc[(r["시나리오"], r["행선지"]), "기본 등급"])]
        m13 = s10.set_index(KEY)
        d13 = [f"{r['시나리오']} {r['행선지']}: {m13.loc[(r['시나리오'], r['행선지']), '추천']}→{r['추천']}" for _, r in s_.iterrows()
               if r["추천"] != m13.loc[(r["시나리오"], r["행선지"]), "추천"]]
        say(f"| {desc} | `{sw}` | {nrec(a)} | " + ("; ".join(diff) if diff else "없음") + f" | {int((s_['추천'] != '기본 유지').sum())} | " + ("; ".join(d13) if d13 else "없음") + " |")
    say(f"- v10 메인 추천 건수: 15번 {nrec(r10)}, 13번 {int((s10['추천'] != '기본 유지').sum())}.")

    # ---------- 5. 위험 등급(11번)
    e9, e10 = load(V9, "27_examples.csv"), load(OUT, "27_examples.csv")
    say("\n## 5. 위험 등급 변화 (11번 예시, 관심 구간 링크 × 18~24시 × 열차 종류)")
    k_ = ["예시", "총량모델", "경로", "순서", "링크", "시간", "열차종류"]
    e9, e10 = e9[e9["총량모델"].str.startswith("메인")], e10[e10["총량모델"].str.startswith("메인")]
    m = e9[k_ + ["위험등급", "증가_0.8(%p)", "평상시_혼잡도(%)"]].merge(e10[k_ + ["위험등급", "증가_0.8(%p)", "평상시_혼잡도(%)"]], on=k_, suffixes=("_v9", "_v10"))
    ct = pd.crosstab(m["위험등급_v9"], m["위험등급_v10"])
    say("| v9 \\ v10 | " + " | ".join(ct.columns) + " |")
    say("|---|" + "---|" * len(ct.columns))
    for i, r in ct.iterrows():
        say(f"| {i} | " + " | ".join(str(v) for v in r) + " |")
    ch = m[m["위험등급_v9"] != m["위험등급_v10"]]
    say(f"- 총량 모델 = 메인. 등급이 바뀐 칸 {len(ch)}/{len(m)}. 9호선 칸: {int(ch['경로'].str.startswith('9').sum())}, 5호선 칸: {int(ch['경로'].str.startswith('5').sum())}. "
        "증가분(%p)은 정원 960→922(9호선 ×1.041)과 p(급행·완행 몫)로 바뀌고, 위험 등급은 증가분 기준이라 평소값 교체는 등급에 직접 들어가지 않는다.")
    fl = m[(m["순서"] == 1) & m["시간"].isin([20, 22, 23]) & m["예시"].str.contains("KSPO")]
    say("\n**첫 링크 예시(0.8 분위수 증가분 %p, 평소 혼잡도 %)**")
    say("| 예시 | 링크 | 시간 | 열차 | v9 증가 | v10 증가 | v9 평소 | v10 평소 | v9 등급 | v10 등급 |")
    say("|---|---|---|---|---|---|---|---|---|---|")
    for _, r in fl.iterrows():
        say(f"| {r['예시']} | {r['링크']} | {r['시간']} | {r['열차종류']} | {r['증가_0.8(%p)_v9']:.1f} | {r['증가_0.8(%p)_v10']:.1f} | {f0(r['평상시_혼잡도(%)_v9'])} | "
            f"{f0(r['평상시_혼잡도(%)_v10'])} | {r['위험등급_v9']} | {r['위험등급_v10']} |")

    # ---------- 6. 검산
    say("\n## 6. 검산")
    ck = load(OUT, "15_check_u60.csv")
    k8 = ck[(ck["분위수"] == 0.8) | (ck["분위수"].astype(str) == "0.8")]
    say(f"- U60 열차 단위 합산 vs 11번 시간 단위(전체 열차): 차이 절댓값 최대 {k8[k8['열차종류'] == '전체']['차이(%p)'].abs().max():.1f}%p (v9도 0.0%p).")
    if rep9 is not None:
        same = []
        for name in ["15_recommendations.csv", "35_recommendations.csv", "27_examples.csv", "15_train_results.csv", "15_check_u60.csv"]:
            a, b = load(V9, name), sens("v9_repro", name)
            if a is None or b is None:
                continue
            cols = [c for c in a.columns if c in b.columns]
            eq = a[cols].equals(b[cols]) or np.allclose(a[cols].select_dtypes("number").to_numpy(float), b[cols].select_dtypes("number").to_numpy(float), equal_nan=True, rtol=0, atol=1e-9) \
                and a[cols].select_dtypes(exclude="number").fillna("").astype(str).equals(b[cols].select_dtypes(exclude="number").fillna("").astype(str))
            same.append(f"{name} {'같음' if eq else '다름'}" + (f"(새 열 {len(b.columns) - len(cols)}개 제외)" if len(b.columns) > len(cols) else ""))
        say("- 스위치를 v9로 되돌린 재현(NEXUS_LINE9_SOURCE=estimate32, NEXUS_LINE9_CAP=960, NEXUS_LINE5_SOURCE=estimate32, NEXUS_P_EXPRESS=0.85): " + ", ".join(same) + ".")
    # ---------- 7. 서비스 문구
    say("\n## 7. 서비스 문구 후보 (v10 메인)")
    for _, r in r10[r10["문구"].fillna("") != ""].iterrows():
        say(f"- 열차 단위 · {r['시나리오']} {r['행선지']}: \"퇴장 직후 30분 안이면 처음 오는 급행을 보내고 다음 완행: {r['기본 등급']} → {r['추천 등급']}, +{r['추가 시간(분)']:.0f}분\" "
            f"({r['판정']}, 유지 {r['유지 비율'] * 100:.0f}%; {main_shape}에서만 나옴)")
    for _, r in s10[s10["추천"] != "기본 유지"].iterrows():
        say(f"- 시간 단위 · {r['시나리오']} {r['행선지']}: \"{r['추천']} 이용 시 {r['기본 등급']} → {r['추천 등급']}, +{r['추가 시간(분)']:.0f}분\" ({r['판정']}, 유지 {r['유지 비율'] * 100:.0f}%)")
    say("- 평일 22시 강남 방면은 v10에서 열차 단위 추천이 사라졌다(급행 첫 링크 증가분이 p 0.60에서 줄어 기본 급행이 '보통'). 대신 급행은 동작·노량진 쪽 하류에서 평소 혼잡이 높아 "
        "고속터미널 너머로 가는 승객에게는 '혼잡'이 될 수 있다(3절).")
    with open(os.path.join(OUT, "v10_compare.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("저장: v10_compare.md")


if __name__ == "__main__":
    main()
