"""
서울교통공사 공식 혼잡도 통계(data.go.kr 15071311 「서울교통공사_지하철혼잡도정보」)와
PUZZLE baseline(data/baseline_congestion_puzzle.csv)의 상관관계 재확인.

공식 데이터 특성 (포털 설명 기준)
- 1~8호선만 포함 → 올림픽공원역은 5호선(P550)만 비교 가능, 9호선은 비교 불가
- 요일구분: 평일/토요일/일요일 (월·수는 모두 '평일'로 매칭)
- 30분 단위 컬럼(예: '18시00분', '18시30분'), 상하구분(상선/하선)
- 혼잡도 정의: 정원 대비 승차 인원(%), 좌석 만석 = 34%

매칭 규칙
- PUZZLE 10분 슬롯 mm 00/10/20 → 공식 'HH시00분', 30/40/50 → 'HH시30분' 구간으로 평균
- 방향: 5호선 상선 = 방화 방면 = PUZZLE '도심방면', 하선 = 마천/하남 방면 = '종점방면'  (가정, 확인 필요)

실행 (data.go.kr에서 CSV를 받아 data/ 아래에 둔 뒤):
    python src/compare_official_congestion.py --official "data/서울교통공사_지하철혼잡도정보_20260630.csv"
결과: data/official_vs_puzzle_merged.csv + 콘솔 요약 (Pearson/Spearman, MAE, bias)
"""
import argparse
import os
import re
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PUZZLE = os.path.join(ROOT, "data", "baseline_congestion_puzzle.csv")
TERMINALS = {"중앙보훈병원역", "마천역"}
CARS = [f"칸{i}" for i in range(1, 11)]
DOW_GROUP = {"MON": "평일", "TUE": "평일", "WED": "평일", "THU": "평일", "FRI": "평일",
             "SAT": "토요일", "SUN": "일요일"}
UPDOWN_TO_DIR = {"상선": "도심방면", "하선": "종점방면"}
TIME_COL = re.compile(r"^\s*(\d{1,2})시\s*(\d{2})분\s*$")


def read_csv_any(path):
    for enc in ("utf-8-sig", "cp949", "euc-kr"):
        try:
            return pd.read_csv(path, encoding=enc)
        except UnicodeDecodeError:
            continue
    sys.exit(f"인코딩을 알 수 없습니다: {path}")


def load_official(path, station="올림픽공원", line="5"):
    df = read_csv_any(path)
    df.columns = [str(c).strip() for c in df.columns]
    pick = lambda *names: next((c for c in names if c in df.columns), None)
    c_dow, c_line = pick("요일구분", "요일"), pick("호선")
    c_stn, c_ud = pick("출발역", "역명"), pick("상하구분", "상하선구분", "상하선")
    if None in (c_dow, c_line, c_stn, c_ud):
        sys.exit(f"공식 CSV 컬럼을 인식하지 못했습니다: {list(df.columns)[:10]} → load_official 수정 필요")

    time_cols = [c for c in df.columns if TIME_COL.match(c)]
    sub = df[(df[c_line].astype(str).str.extract(r"(\d+)")[0] == line)
             & (df[c_stn].astype(str).str.replace("역", "").str.strip() == station)]
    if sub.empty:
        sys.exit(f"공식 데이터에 {line}호선 {station} 행이 없습니다.")

    long = sub.melt(id_vars=[c_dow, c_ud], value_vars=time_cols, var_name="시각", value_name="공식")
    hm = long["시각"].str.extract(TIME_COL)
    long["시"] = hm[0].astype(int)
    long["반시간"] = hm[1].astype(int)
    long["요일구분"] = long[c_dow].astype(str).str.strip()
    long["방면"] = long[c_ud].astype(str).str.strip().map(UPDOWN_TO_DIR)
    long["공식"] = pd.to_numeric(long["공식"], errors="coerce")
    return long.dropna(subset=["방면", "공식"])[["요일구분", "시", "반시간", "방면", "공식"]]


def load_puzzle_halfhour(path, station_code="P550"):
    df = pd.read_csv(path, encoding="utf-8-sig")
    df = df[(df["stationCode"] == station_code) & (df[CARS].fillna(0).sum(axis=1) > 0)].copy()
    df["칸평균"] = df[CARS].mean(axis=1)
    df["방면"] = np.where(df["방향"].str.split("→").str[-1].str.strip().isin(TERMINALS), "종점방면", "도심방면")
    df["요일구분"] = df["요일"].map(DOW_GROUP)
    df["반시간"] = np.where(df["분"] < 30, 0, 30)
    # 평일은 월·수 등 여러 요일이 섞일 수 있음 → 같은 요일구분 안에서 평균
    return (df.groupby(["요일구분", "시", "반시간", "방면"], as_index=False)
              .agg(PUZZLE=("칸평균", "mean"), PUZZLE_요일=("요일", lambda s: ",".join(sorted(set(s))))))


def main():
    ap = argparse.ArgumentParser(description="서울교통공사 공식 혼잡도 vs PUZZLE baseline 상관 재확인 (5호선)")
    ap.add_argument("--official", required=True, help="data.go.kr 서울교통공사_지하철혼잡도정보 CSV 경로")
    ap.add_argument("--puzzle", default=PUZZLE)
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "official_vs_puzzle_merged.csv"))
    args = ap.parse_args()

    m = load_puzzle_halfhour(args.puzzle).merge(
        load_official(args.official), on=["요일구분", "시", "반시간", "방면"], how="inner")
    if m.empty:
        sys.exit("매칭된 구간이 없습니다 (요일구분/시각/상하선 표기 확인).")
    m["diff"] = m["PUZZLE"] - m["공식"]
    m.to_csv(args.out, index=False, encoding="utf-8-sig")

    def stats(g):
        n = len(g)
        return pd.Series({
            "n": n,
            "pearson_r": g["PUZZLE"].corr(g["공식"]) if n >= 3 else np.nan,
            "spearman_r": g["PUZZLE"].corr(g["공식"], method="spearman") if n >= 3 else np.nan,
            "MAE(%p)": g["diff"].abs().mean(),
            "bias(PUZZLE-공식)": g["diff"].mean(),
            "PUZZLE/공식 비율": g["PUZZLE"].sum() / g["공식"].sum() if g["공식"].sum() else np.nan,
        })

    summary = pd.DataFrame({"전체": stats(m), **{k: stats(g) for k, g in m.groupby("방면")}}).T
    pd.set_option("display.unicode.east_asian_width", True)
    print(f"5호선 올림픽공원 매칭 {len(m)}개 (30분 × 방면)\n")
    print(m.to_string(index=False, float_format=lambda x: f"{x:.1f}"))
    print("\n" + summary.to_string(float_format=lambda x: f"{x:.3f}"))
    if len(m) < 10:
        print("\n※ n<10: 상관계수는 참고용입니다.")
    print(f"\n저장: {args.out}")


if __name__ == "__main__":
    main()
