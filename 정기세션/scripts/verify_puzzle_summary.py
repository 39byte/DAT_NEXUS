"""
data/baseline_congestion_puzzle.csv(원본)를 호선/방면/요일/시 기준으로 독립적으로 다시 집계해
data/puzzle_observed_summary.csv 와 값이 일치하는지 검증한다.

- 칸평균은 저장된 값을 믿지 않고 칸1~칸10에서 직접 다시 계산한다 (9호선은 6칸 → 비어 있는 칸 제외).
- 요약 파일 생성 규칙과 동일하게: 모든 칸이 0인 행은 결측으로 제외,
  종착역이 중앙보훈병원/마천이면 '종점방면', 아니면 '도심방면'.

실행:  python src/verify_puzzle_summary.py      (불일치가 있으면 exit 1)
"""
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "baseline_congestion_puzzle.csv")
SUMMARY = os.path.join(ROOT, "data", "puzzle_observed_summary.csv")
TERMINALS = {"중앙보훈병원역", "마천역"}
CARS = [f"칸{i}" for i in range(1, 11)]
KEYS = ["호선", "요일", "시", "방면"]
TOL = 1e-6


def reaggregate(raw, drop_all_zero=True):
    df = raw.copy()
    if drop_all_zero:
        df = df[df[CARS].fillna(0).sum(axis=1) > 0]
    df["호선"] = df["호선"].str.extract(r"(\d+)")[0].astype(int)
    df["방면"] = np.where(df["방향"].str.split("→").str[-1].str.strip().isin(TERMINALS), "종점방면", "도심방면")
    df["칸평균_재계산"] = df[CARS].mean(axis=1)
    df["칸최대"] = df[CARS].max(axis=1)
    return df.groupby(KEYS, as_index=False).agg(
        평균혼잡도=("칸평균_재계산", "mean"), 최대칸혼잡도=("칸최대", "max"),
        운행계통수=("방향", "nunique"), 슬롯수=("방향", "size"))


def main():
    raw = pd.read_csv(RAW, encoding="utf-8-sig")
    summary = pd.read_csv(SUMMARY, encoding="utf-8-sig")
    ok = True

    # 0) 원본 자체 점검: 저장된 칸평균이 칸1~10 평균과 맞는지 (원본 기록은 소수 1자리 반올림)
    stored_gap = (raw["칸평균"] - raw[CARS].mean(axis=1)).abs()
    print(f"[원본] {len(raw)}행, 저장된 칸평균 vs 재계산 최대 차이 {stored_gap.max():.3f} (반올림 허용 0.05)")
    ok &= bool(stored_gap.max() <= 0.05 + TOL)

    # 1) 요약 파일과 비교
    re = reaggregate(raw)
    m = summary.merge(re, on=KEYS, how="outer", suffixes=("_요약", "_재집계"), indicator=True)
    unmatched = m[m["_merge"] != "both"]
    print(f"[키] 요약 {len(summary)}그룹 / 재집계 {len(re)}그룹 / 한쪽에만 있는 그룹 {len(unmatched)}개")
    ok &= unmatched.empty

    both = m[m["_merge"] == "both"]
    print(f"\n{'항목':<10}{'최대 절대차':>12}  판정")
    for col in ["평균혼잡도", "최대칸혼잡도", "운행계통수", "슬롯수"]:
        diff = (both[f"{col}_요약"] - both[f"{col}_재집계"]).abs().max()
        # 평균혼잡도: 요약은 반올림된 칸평균을 평균, 재집계는 원값 평균 → 반올림 오차(≤0.05)까지 허용
        tol = 0.05 if col == "평균혼잡도" else TOL
        passed = diff <= tol
        ok &= bool(passed)
        print(f"{col:<10}{diff:>12.4f}  {'일치' if passed else '불일치 ← 집계 로직 확인 필요'}")

    # 참고: 전 칸 0 행을 제외하지 않았다면 얼마나 달라지는지
    re0 = reaggregate(raw, drop_all_zero=False)
    cmp0 = re.merge(re0, on=KEYS, suffixes=("", "_0포함"))
    affected = cmp0[(cmp0["평균혼잡도"] - cmp0["평균혼잡도_0포함"]).abs() > TOL]
    print(f"\n[참고] 전 칸 0 행({(raw[CARS].fillna(0).sum(axis=1) == 0).sum()}개)을 포함했다면 바뀌는 그룹:")
    print(affected[KEYS + ["평균혼잡도", "평균혼잡도_0포함"]].to_string(index=False, float_format=lambda x: f"{x:.2f}"))

    print("\n결론:", "요약 파일과 원본 재집계가 일치합니다." if ok else "불일치 발견 — 집계 로직 버그 의심.")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
