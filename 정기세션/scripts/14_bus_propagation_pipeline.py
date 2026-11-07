# -*- coding: utf-8 -*-
"""
14_bus_propagation_pipeline.py
NEXUS DETOUR 프로젝트: 버스 재차인원 추정 및 시공간 전파 파이프라인

목적:
  1. data/bus/ (2023.01 ~ 2025.12, 36개월) 서울시 버스 승하차 원자료에서
     올림픽공원(KSPO DOME) 경유 13개 노선 추출.
  2. 정류장 순번(Seq) 기반 1차원 선형 경로 복원.
  3. 질량 보존 경계 선형 드리프트 보정 및 비음수 투영 누적 모델 적용 -> 시간대별 일평균 재차인원 산출.
  4. 올림픽공원 기점 잔류 프로파일 r(m) 및 혼잡 반감 홉수(m_half) 산출.
  5. 지하철 5호선·9호선 혼잡 전파 모델 이식용 파라미터 저장.
"""

import os
import glob
import re
import calendar
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# -------------------------------------------------------------
# 0. 환경 설정 및 상수 정의
# -------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data", "bus")
PROCESSED_DIR = os.path.join(BASE_DIR, "data", "processed")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")

os.makedirs(PROCESSED_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 시각화 서체 및 색상 설정
plt.rcParams['font.sans-serif'] = ['Malgun Gothic', 'Noto Sans CJK KR', 'AppleGothic', 'sans-serif']
plt.rcParams['axes.unicode_minus'] = False

COLOR_LINE9 = "#B07A12"  # 9호선 brass
COLOR_LINE5 = "#6F4FA0"  # 5호선 violet
COLOR_BUS = "#2B6CB0"    # 버스 블루

# 올림픽공원 및 인근 3개 접근역(올림픽공원, 한성백제, 몽촌토성) 경유 노선
TARGET_ROUTES = [
    "3412", "3413", "340", "3216", "3414", "341", 
    "3411", "3319", "3220", "3214", "333", "N31", "송파01"
]

print("=" * 80)
print("NEXUS DETOUR: 버스 재차인원 추정 및 혼잡 전파 파이프라인 가동")
print(f"대상 디렉터리: {DATA_DIR}")
print(f"대상 노선 ({len(TARGET_ROUTES)}개): {', '.join(TARGET_ROUTES)}")
print("=" * 80)


# -------------------------------------------------------------
# 1. 파일 목록 확인 및 정렬
# -------------------------------------------------------------
def get_sorted_bus_files(data_dir):
    files = glob.glob(os.path.join(data_dir, "bus_*.csv"))
    def parse_key(f):
        m = re.search(r"bus_(\d+)_(\d+)\.csv", os.path.basename(f))
        if m:
            return int(m.group(1)), int(m.group(2))
        return 0, 0
    return sorted(files, key=parse_key)

bus_files = get_sorted_bus_files(DATA_DIR)
print(f"총 {len(bus_files)}개 버스 파일 감지됨 (2023.01 ~ 2025.12).")


# -------------------------------------------------------------
# 2. 단일 파일 처리 함수 (노선별 정류장 순번 정렬 & 누적 모델)
# -------------------------------------------------------------
def process_single_bus_month(file_path):
    """
    1개 월 CSV 파일을 읽어 대상 노선의 시간대별 일평균 재차인원을 산출.
    """
    df = pd.read_csv(file_path, encoding="cp949", low_memory=False)
    
    # 올림픽공원 경유 대상 노선 필터링
    df = df[df["노선번호"].astype(str).isin(TARGET_ROUTES)].copy()
    if df.empty:
        return None
    
    # 사용년월 및 일수 계산
    ym_val = int(df["사용년월"].iloc[0])
    year = ym_val // 100
    month = ym_val % 100
    days_in_month = calendar.monthrange(year, month)[1]
    
    # 정류장 순번 추출
    df["seq"] = df["역명"].astype(str).str.extract(r"\((\d+)\)").astype(float)
    df = df.dropna(subset=["seq"])
    df["seq"] = df["seq"].astype(int)
    
    # 순수 역명 추출
    df["station_name"] = df["역명"].astype(str).str.replace(r"\(\d+\)", "", regex=True).str.strip()
    
    records = []
    
    # 노선별 그룹화
    for route_id, r_df in df.groupby("노선번호"):
        r_sorted = r_df.sort_values("seq").reset_index(drop=True)
        K = len(r_sorted)
        if K < 2:
            continue
        
        route_name = r_sorted["노선명"].iloc[0]
        
        # 24개 시간대에 대해 동적 누적 모델 적용
        # load_matrix: (K, 24)
        load_matrix = np.zeros((K, 24), dtype=np.float32)
        boarding_matrix = np.zeros((K, 24), dtype=np.float32)
        alighting_matrix = np.zeros((K, 24), dtype=np.float32)
        
        for h in range(24):
            b_col = "00시승차총승객수" if h == 0 else f"{h}시승차총승객수"
            a_col = "00시하차총승객수" if h == 0 else f"{h}시하차총승객수"
            
            if b_col not in r_sorted.columns or a_col not in r_sorted.columns:
                continue
            
            B_month = r_sorted[b_col].fillna(0).values.astype(np.float64)
            A_month = r_sorted[a_col].fillna(0).values.astype(np.float64)
            
            # 일평균 승하차량
            b_daily = B_month / float(days_in_month)
            a_daily = A_month / float(days_in_month)
            
            boarding_matrix[:, h] = b_daily
            alighting_matrix[:, h] = a_daily
            
            # 질량 보존 선형 드리프트 보정
            diff = b_daily.sum() - a_daily.sum()
            drift_per_stop = diff / float(K)
            adj_flow = (b_daily - a_daily) - drift_per_stop
            
            # 누적합 계산 (동적 재차인원 누적식)
            cs = np.cumsum(adj_flow)
            min_val = cs.min()
            
            # 비음수 제약 투영 (Shift to non-negative)
            L_daily = cs - min(0.0, min_val)
            load_matrix[:, h] = L_daily
            
        for i in range(K):
            rec = {
                "ym": ym_val,
                "year": year,
                "month": month,
                "days_in_month": days_in_month,
                "route_id": str(route_id),
                "route_name": route_name,
                "seq": r_sorted.loc[i, "seq"],
                "station_id": r_sorted.loc[i, "표준버스정류장ID"],
                "station_ars": r_sorted.loc[i, "버스정류장ARS번호"],
                "station_name": r_sorted.loc[i, "station_name"],
                "raw_station_name": r_sorted.loc[i, "역명"],
            }
            for h in range(24):
                rec[f"load_h{h:02d}"] = float(load_matrix[i, h])
                rec[f"board_h{h:02d}"] = float(boarding_matrix[i, h])
                rec[f"alight_h{h:02d}"] = float(alighting_matrix[i, h])
            records.append(rec)
            
    return pd.DataFrame(records)


# -------------------------------------------------------------
# 3. 전체 36개월 일괄 실행 파이프라인
# -------------------------------------------------------------
all_frames = []
print("\n[단계 1] 36개월 버스 데이터 순차 처리 중...")
for idx, fpath in enumerate(bus_files, 1):
    fname = os.path.basename(fpath)
    res_df = process_single_bus_month(fpath)
    if res_df is not None and not res_df.empty:
        all_frames.append(res_df)
        print(f"  ({idx:02d}/{len(bus_files)}) {fname} 완료: {len(res_df):,}개 정류장-시간 레코드 생성")
    else:
        print(f"  ({idx:02d}/{len(bus_files)}) {fname} 경고: 데이터 누락 또는 대상 노선 없음")

full_bus_df = pd.concat(all_frames, ignore_index=True)
full_bus_df["station_id"] = full_bus_df["station_id"].astype(str)
full_bus_df["station_ars"] = full_bus_df["station_ars"].astype(str)
parquet_out = os.path.join(PROCESSED_DIR, "bus_load_profiles.parquet")
full_bus_df.to_parquet(parquet_out, index=False)
print(f"\n[성공] 버스 구간별 재차인원 프로파일 저장 완료: {parquet_out}")
print(f"  총 행 수: {len(full_bus_df):,}행, 고유 노선 수: {full_bus_df['route_id'].nunique()}개")


# -------------------------------------------------------------
# 4. 올림픽공원 기점 잔류 프로파일 r(m) 및 반감 홉수(m_half) 산출
# -------------------------------------------------------------
print("\n[단계 2] 올림픽공원 인근 기점 잔류 프로파일 r(m) 및 반감 홉수(m_half) 분석")

# 올림픽공원 인접 주요 정류장 키워드
OLYMPIC_KEYWORDS = ["올림픽공원", "한성백제", "몽촌토성"]

propagation_records = []

# 주요 피크 시간대 분석:
# 22시: 공연 종료 귀가 피크 시간대
# 18시: 평일 퇴근 일반 피크 시간대 (비교 대조군)
ANALYSIS_HOURS = [18, 21, 22, 23]

# 최근 1개년(2025년 전체) 평균으로 신뢰성 높은 대표 전파 특성 산출
df_2025 = full_bus_df[full_bus_df["year"] == 2025].copy()

for route_id, r_df in df_2025.groupby("route_id"):
    # 2025년 월별 평균 계산 (정류장별)
    agg_dict = {"seq": "first", "station_name": "first", "raw_station_name": "first"}
    for h in ANALYSIS_HOURS:
        agg_dict[f"load_h{h:02d}"] = "mean"
        agg_dict[f"board_h{h:02d}"] = "mean"
        agg_dict[f"alight_h{h:02d}"] = "mean"
        
    r_mean = r_df.groupby("seq", as_index=False).agg(agg_dict).sort_values("seq").reset_index(drop=True)
    
    # 올림픽공원 관련 정류장 찾기
    mask = r_mean["station_name"].str.contains("|".join(OLYMPIC_KEYWORDS), na=False)
    origin_indices = r_mean[mask].index.tolist()
    
    for o_idx in origin_indices:
        origin_name = r_mean.loc[o_idx, "station_name"]
        origin_seq = r_mean.loc[o_idx, "seq"]
        
        for h in ANALYSIS_HOURS:
            load_col = f"load_h{h:02d}"
            base_load = r_mean.loc[o_idx, load_col]
            
            if base_load < 5.0:  # 재차인원이 너무 적은 시간대는 노이즈 방지 위해 스킵
                continue
            
            downstream = r_mean.iloc[o_idx:].copy().reset_index(drop=True)
            downstream["m"] = downstream.index
            downstream["r_m"] = downstream[load_col] / float(base_load)
            
            # 반감 홉수(m_half) 산출: r_m <= 0.5 최초 지점
            half_candidates = downstream[downstream["r_m"] <= 0.5]
            if not half_candidates.empty:
                m_half = int(half_candidates.iloc[0]["m"])
                half_station = half_candidates.iloc[0]["station_name"]
                half_r_m = float(half_candidates.iloc[0]["r_m"])
            else:
                m_half = len(downstream) - 1
                half_station = downstream.iloc[-1]["station_name"]
                half_r_m = float(downstream.iloc[-1]["r_m"])
                
            # 잔류 프로파일 포인트 기록 (최대 20홉까지)
            profile_points = downstream.head(21)[["m", "r_m"]].to_dict(orient="records")
            
            propagation_records.append({
                "route_id": str(route_id),
                "origin_seq": origin_seq,
                "origin_station": origin_name,
                "hour": h,
                "origin_load": round(base_load, 1),
                "m_half": m_half,
                "half_station": half_station,
                "half_r_m": round(half_r_m, 3),
                "total_downstream_hops": len(downstream) - 1,
            })

prop_df = pd.DataFrame(propagation_records)
summary_csv = os.path.join(OUTPUT_DIR, "bus_propagation_summary.csv")
prop_df.to_csv(summary_csv, index=False, encoding="utf-8-sig")
print(f"[성공] 혼잡 반감 홉수(m_half) 요약 저장 완료: {summary_csv}")

# 주요 결과 터미널 요약 출력 (22시 귀가 피크 기준)
print("\n" + "=" * 80)
print("  [핵심 결과] 올림픽공원 통과 버스 노선의 22시(공연 종료 피크) 전파 거리 (m_half)")
print("=" * 80)
p_22 = prop_df[prop_df["hour"] == 22].sort_values("origin_load", ascending=False)
if not p_22.empty:
    for _, row in p_22.head(10).iterrows():
        print(f" 노선 {row['route_id']:>5s} | 기점: {row['origin_station']:<18s} (부하 {row['origin_load']:>5.1f}명) "
              f"-> 반감 홉수 m_half = {row['m_half']:>2d} 정거장 ({row['half_station']}에서 r={row['half_r_m']:.2f})")


# -------------------------------------------------------------
# 5. 시각화: 버스 잔류 프로파일 곡선 (3412, 3413, 340 중심)
# -------------------------------------------------------------
print("\n[단계 3] 혼잡 잔류 감쇠 곡선 시각화 차트 생성...")

fig, axes = plt.subplots(1, 2, figsize=(15, 6), sharey=True)

# 2025년 기준 핵심 노선 3412, 3413
key_routes = ["3412", "3413", "340"]
colors = {"3412": "#E53E3E", "3413": "#3182CE", "340": "#38A169"}

for ax_idx, target_h in enumerate([18, 22]):
    ax = axes[ax_idx]
    title_suffix = "18시 (일반 퇴근 피크)" if target_h == 18 else "22시 (행사 종료 귀가 피크)"
    ax.set_title(f"올림픽공원 기점 버스 잔류 프로파일 r(m) — {title_suffix}", fontsize=13, fontweight="bold", pad=12)
    ax.axhline(0.5, color="gray", linestyle="--", linewidth=1.2, label="혼잡 반감 기준선 (50%)")
    
    for r_id in key_routes:
        sub_r = df_2025[df_2025["route_id"] == r_id]
        if sub_r.empty:
            continue
        # 평균 계산
        r_m = sub_r.groupby("seq", as_index=False)[f"load_h{target_h:02d}"].mean().sort_values("seq").reset_index(drop=True)
        r_name_map = sub_r.groupby("seq")["station_name"].first().to_dict()
        r_m["station_name"] = r_m["seq"].map(r_name_map)
        
        # '올림픽공원역' 정류장 선택
        ol_rows = r_m[r_m["station_name"].str.contains("올림픽공원역", na=False)]
        if ol_rows.empty:
            continue
        
        # 첫 번째 올림픽공원역 정류장 기준
        o_idx = ol_rows.index[0]
        base_L = r_m.loc[o_idx, f"load_h{target_h:02d}"]
        
        down = r_m.iloc[o_idx:].copy().reset_index(drop=True)
        down["m"] = down.index
        down["r_m"] = down[f"load_h{target_h:02d}"] / float(base_L + 1e-6)
        
        # 15홉까지 표시
        down_plot = down.head(16)
        ax.plot(down_plot["m"], down_plot["r_m"], marker="o", linewidth=2.2, label=f"노선 {r_id} (기점 L={base_L:.1f}명)", color=colors[r_id])
        
        # m_half 포인트 표시
        half = down_plot[down_plot["r_m"] <= 0.5]
        if not half.empty:
            h_m = half.iloc[0]["m"]
            h_r = half.iloc[0]["r_m"]
            ax.scatter([h_m], [h_r], s=120, color=colors[r_id], edgecolors="black", zorder=5)
            ax.annotate(f"m_half={int(h_m)}", xy=(h_m, h_r), xytext=(h_m + 0.3, h_r + 0.06),
                        fontsize=10, fontweight="bold", color=colors[r_id])

    ax.set_xlabel("기점역으로부터 하류 정류장 수 (m, 홉)", fontsize=11)
    if ax_idx == 0:
        ax.set_ylabel("혼잡 잔류율 r(m) [재차인원 / 기점 재차인원]", fontsize=11)
    ax.set_ylim(0.0, 1.5)
    ax.set_xlim(0, 15)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="upper right", frameon=True)

plt.tight_layout()
chart_path = os.path.join(OUTPUT_DIR, "bus_propagation_curves.png")
plt.savefig(chart_path, dpi=200)
plt.close()
print(f"[성공] 혼잡 전파 곡선 시각화 저장 완료: {chart_path}")

print("\n" + "=" * 80)
print("파이프라인 전체 완료. 지하철 전파 모델(15_subway_propagation.py) 연계 준비 완료.")
print("=" * 80)
