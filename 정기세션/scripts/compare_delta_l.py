"""
ΔL_api(실측) = event_observed − baseline  을 산출하고, 혼잡 전파 모델의 ΔL_model 과 비교한다.

입력
- --event    : 행사 당일 관측 CSV. baseline 과 같은 스키마
               (호선, 역명, stationCode, 방향, 요일, 시, 분, 칸1~칸10, 칸평균)
- --baseline : data/baseline_congestion_puzzle.csv  (PUZZLE 통계, 같은 요일·시 매칭)
- --model    : data/delta_l_model_week4.csv  (4주차 보고서 3장 표를 옮긴 값, 평일 행사일 22시·도심방면)

비교 두 가지
1) 혼잡도(%) 공간: event 관측 칸평균(%)  vs  모델의 기점 차내혼잡도(%)   ← 단위 변환 없음
2) 인원 공간  : ΔL_api(%p) × 정원(160명/칸) × 편성 칸수 / 100  vs  ΔL_model(명)
   ※ 정원 160명/칸, 편성(9호선 6칸, 5호선 8칸)은 가정. ΔL_model 이 '열차 1편성당 인원'인지 '시간당 인원'인지
     보고서에 명시되어 있지 않아 2)는 단위 확인 전까지 참고용.

9호선 모델값은 급행/완행 두 개인데 PUZZLE '방향'에는 급행 구분이 없어 두 값의 평균과 비교한다.
매칭 키: (stationCode, 시, 방면). n<3 이면 상관계수는 계산하지 않는다.

실행:
    python src/compare_delta_l.py --event data/event_observed_20261005.csv
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
TERMINALS = {"중앙보훈병원역", "마천역"}
CARS = [f"칸{i}" for i in range(1, 11)]
CAPACITY_PER_CAR = 160               # 가정: 1칸 정원
CARS_PER_TRAIN = {"936": 6, "P550": 8}  # 가정: 편성 칸수 (9호선 6칸, 5호선 8칸)


def hourly_by_direction(path):
    df = pd.read_csv(path, encoding="utf-8-sig")
    df = df[df[CARS].fillna(0).sum(axis=1) > 0].copy()   # 전 칸 0 = 결측
    df["stationCode"] = df["stationCode"].astype(str)
    df["칸평균"] = df[CARS].mean(axis=1)
    df["방면"] = np.where(df["방향"].str.split("→").str[-1].str.strip().isin(TERMINALS), "종점방면", "도심방면")
    return df.groupby(["stationCode", "요일", "시", "방면"], as_index=False)["칸평균"].mean()


def main():
    ap = argparse.ArgumentParser(description="ΔL_api(실측) vs ΔL_model 비교")
    ap.add_argument("--event", required=True)
    ap.add_argument("--baseline", default=os.path.join(DATA, "baseline_congestion_puzzle.csv"))
    ap.add_argument("--model", default=os.path.join(DATA, "delta_l_model_week4.csv"))
    ap.add_argument("--out", default=os.path.join(DATA, "delta_l_comparison.csv"))
    args = ap.parse_args()

    ev = hourly_by_direction(args.event).rename(columns={"칸평균": "event_%"})
    bl = hourly_by_direction(args.baseline).rename(columns={"칸평균": "baseline_%"})
    obs = ev.merge(bl, on=["stationCode", "요일", "시", "방면"], how="left")
    missing_bl = obs["baseline_%"].isna()
    if missing_bl.any():
        print("※ baseline 이 없는 관측 (같은 요일·시 PUZZLE 미수집):")
        print(obs[missing_bl][["stationCode", "요일", "시", "방면"]].to_string(index=False))
    obs["ΔL_api_%p"] = obs["event_%"] - obs["baseline_%"]
    obs["ΔL_api_명(가정)"] = (obs["ΔL_api_%p"] / 100 * CAPACITY_PER_CAR
                             * obs["stationCode"].map(CARS_PER_TRAIN))

    model = pd.read_csv(args.model, encoding="utf-8-sig", dtype={"stationCode": str})
    model = (model.groupby(["stationCode", "시", "방면"], as_index=False)
                  .agg(ΔL_model_명=("ΔL_model_명", "mean"), C_model_pct=("기점_차내혼잡도_model_%", "mean"),
                       모델_열차종류=("열차종류", lambda s: "/".join(s))))

    m = obs.merge(model, on=["stationCode", "시", "방면"], how="inner")
    obs.to_csv(args.out.replace(".csv", "_observed.csv"), index=False, encoding="utf-8-sig")

    pd.set_option("display.unicode.east_asian_width", True)
    pd.set_option("display.width", 180)
    print("[관측 ΔL_api]")
    print(obs.to_string(index=False, float_format=lambda x: f"{x:.1f}"))

    if m.empty:
        print("\n⚠️ 모델과 겹치는 (역, 시, 방면)이 없습니다. "
              f"모델 제공 시각: {sorted(model['시'].unique())}시 / 관측 시각: {sorted(obs['시'].unique())}시")
        sys.exit(1)

    m.to_csv(args.out, index=False, encoding="utf-8-sig")
    print("\n[모델 대조]")
    print(m[["stationCode", "요일", "시", "방면", "모델_열차종류", "event_%", "C_model_pct",
             "ΔL_api_%p", "ΔL_api_명(가정)", "ΔL_model_명"]].to_string(index=False, float_format=lambda x: f"{x:.1f}"))

    n = len(m)
    mae_pct = (m["event_%"] - m["C_model_pct"]).abs().mean()
    mae_n = (m["ΔL_api_명(가정)"] - m["ΔL_model_명"]).abs().mean()
    print(f"\nn = {n}")
    print(f"MAE  혼잡도(%)  event vs 모델 기점혼잡도 : {mae_pct:.1f} %p")
    print(f"MAE  인원(가정) ΔL_api vs ΔL_model     : {mae_n:.0f} 명")
    if n >= 3:
        print(f"Pearson r (혼잡도)  : {m['event_%'].corr(m['C_model_pct']):.3f}")
        print(f"Pearson r (ΔL 인원) : {m['ΔL_api_명(가정)'].corr(m['ΔL_model_명']):.3f}")
    else:
        print("상관계수: n<3 이라 계산 불가 (점 2개는 항상 r=±1)")
    print(f"\n저장: {args.out}")


if __name__ == "__main__":
    main()
