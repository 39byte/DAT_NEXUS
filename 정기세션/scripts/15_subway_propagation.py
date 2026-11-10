# -*- coding: utf-8 -*-
"""
15_subway_propagation.py
NEXUS DETOUR 프로젝트: 지하철 5호선·9호선 구간(링크)별 혼잡 전파 및 쾌적도 추정 모델

목적:
  1. 9호선 3단계(중앙보훈병원~석촌) 및 5호선 마천지선(마천~강동) 물리적 링크 체인 정의.
  2. 비행사일 ±140일 이동창 중앙값 기준선 차분을 통한 역별·시간대별 초과 승하차량(ΔB, ΔA) 산출.
  3. 버스 파이프라인에서 검증된 질량 보존 선형 드리프트 보정 누적 모델을 적용하여
     행사 유발 초과 부하(ΔL) 및 총 재차인원(L) 산출.
  4. 올림픽공원 기점 잔류 프로파일 r(m) 및 혼잡 반감 홉수(m_half) 도출.
  5. 9호선 급행 열차(Express) vs 일반 완행 열차(Local)의 혼잡 전파 거리 차이 실증 (RQ4).
  6. 착석/입석 2구간 비선형 함수 φ(C)를 적용한 차내 쾌적도 비효용 및 혼잡 노출량 산출.
  7. 산출물 저장: subway_propagation_profiles.parquet, subway_propagation_summary.csv, 시각화 차트.
"""

import os
import sys
import io
import re
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# -------------------------------------------------------------
# 0. 환경 설정 및 상수 정의
# -------------------------------------------------------------
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROC_DIR = os.path.join(ROOT_DIR, "data", "processed")
OUT_DIR = os.path.join(ROOT_DIR, "outputs")

os.makedirs(PROC_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)

# 시각화 서체 및 규격 색상 준수
plt.rcParams['font.sans-serif'] = ['Malgun Gothic', 'Noto Sans CJK KR', 'AppleGothic', 'sans-serif']
plt.rcParams['axes.unicode_minus'] = False

COLOR_LINE9 = "#B07A12"  # 9호선 brass 규격 색상
COLOR_LINE5 = "#6F4FA0"  # 5호선 violet 규격 색상
COLOR_EXPRESS = "#C53030" # 9호선 급행 강조 레드
COLOR_LOCAL = "#D69E2E"   # 9호선 완행 골드

W_WINDOW = 140
MIN_REF = 6

# 열차 정원 (Cap): 1칸 160명 기준
CAP_LINE9 = 160 * 6   # 9호선 6량 1편성 = 960명
CAP_LINE5 = 160 * 8   # 5호선 8량 1편성 = 1,280명

# -------------------------------------------------------------
# 1. 노선 링크 체인 정의 (Topology)
# -------------------------------------------------------------
# 9호선 3단계: 하행(도심/강남/석촌 방면, 행사 귀가 주 이동 방향)
CHAIN_LINE9 = [
    "중앙보훈병원(9)",
    "둔촌오륜(9)",
    "올림픽공원(9)",  # 기점 (KSPO DOME 주접근)
    "한성백제(9)",
    "송파나루(9)",
    "석촌(9)"         # 환승역/도심연결
]

# 5호선 마천지선: 상행(도심/강동/여의도 방면, 행사 귀가 주 이동 방향)
CHAIN_LINE5 = [
    "마천(5)",
    "거여(5)",
    "개롱(5)",
    "오금(5)",
    "방이(5)",
    "올림픽공원(5)",  # 기점 (KSPO DOME 주접근)
    "둔촌동(5)",
    "강동(5)"         # 5호선 본선 합류
]

# 16_verify_alighting_assumption.py 실증 검증을 통해 도출된 역별 행사 하차 집중도 지수(ORI) 및 환승 유출 보정 계수
#   - ORI < 1.0 : 일반 배후주거역 (행사 관람객이 내리지 않고 통과 -> 열차 내 잔류율 유지)
#   - ORI > 1.0 : 환승 허브·호텔·상권 거점역 (행사 관람객 집중 하차 -> 계단식 급감)
STATION_ORI_MAP = {
    "중앙보훈병원(9)": 1.00,
    "둔촌오륜(9)": 1.00,
    "올림픽공원(9)": 1.00,
    "한성백제(9)": 1.41,
    "송파나루(9)": 1.30,
    "석촌(9)": 1.07,      # 8호선 환승 허브 + 석촌호수 숙박/상권
    "마천(5)": 1.00,
    "거여(5)": 1.00,
    "개롱(5)": 1.00,
    "오금(5)": 1.00,
    "방이(5)": 1.00,
    "올림픽공원(5)": 1.00,
    "둔촌동(5)": 0.47,    # 대표 배후 주거역 (행사 하차 비중 평시 대비 0.47배로 급감)
    "강동(5)": 0.52,      # 본선 합류/주거역 (도심 환승·호텔 역까지 직통 통과)
}

TRANSFER_OUTFLOW_MAP = {
    "석촌(9)": 0.35,      # 8호선(잠실·가락시장·수서 SRT 방면) 무태그 환승 유출 보정
    "강동(5)": 0.15,      # 5호선 본선 분기 환승 보정
}

print("=" * 80)
print("NEXUS DETOUR: 지하철 5·9호선 구간별 혼잡 전파 및 쾌적도 추정 모델 가동")
print(f"9호선 체인 ({len(CHAIN_LINE9)}개 역): {' -> '.join(CHAIN_LINE9)}")
print(f"5호선 체인 ({len(CHAIN_LINE5)}개 역): {' -> '.join(CHAIN_LINE5)}")
print("=" * 80)


# -------------------------------------------------------------
# 2. 패널 데이터 및 이동창 기준선(Baseline) 산출
# -------------------------------------------------------------
def compute_station_baseline(panel, cal, event_dates, station, kind):
    """
    동일 역·시각·요일유형의 비행사일 기준 ±140일 이동창 중앙값 산출
    """
    g = panel[(panel.station == station) & (panel["kind"] == kind)]
    if g.empty:
        return None
    wide = g.pivot_table(index="date", columns="hour", values="n", aggfunc="sum").sort_index()
    dates, vals = wide.index, wide.to_numpy(float)
    dt = cal.set_index("date").loc[dates, "daytype"].to_numpy()
    dn = (dates - dates[0]).days.to_numpy()
    ok = ~np.asarray(dates.isin(event_dates))
    
    med = np.full_like(vals, np.nan)
    nref = np.zeros(len(dates), int)
    for i in range(len(dates)):
        s = ok & (dt == dt[i]) & (np.abs(dn - dn[i]) <= W_WINDOW)
        s[i] = False
        if s.sum() < MIN_REF:
            continue
        med[i] = np.nanmedian(vals[s], axis=0)
        nref[i] = s.sum()
        
    df_out = pd.DataFrame({
        "date": np.repeat(dates, vals.shape[1]),
        "hour": np.tile(wide.columns, len(dates)),
        "station": station,
        "kind": kind,
        "actual_n": vals.ravel(),
        "baseline_n": med.ravel(),
        "n_ref": np.repeat(nref, vals.shape[1])
    })
    df_out["excess_n"] = np.maximum(0.0, df_out["actual_n"] - df_out["baseline_n"])
    return df_out


# -------------------------------------------------------------
# 3. 데이터 로드 및 전체 역 기준선 구축
# -------------------------------------------------------------
print("\n[단계 1] 지하철 패널 및 달력, 행사 DB 로드...")
panel = pd.read_parquet(os.path.join(PROC_DIR, "panel_all.parquet"))
cal = pd.read_csv(os.path.join(PROC_DIR, "calendar.csv"), parse_dates=["date"])
ev = pd.read_csv(os.path.join(PROC_DIR, "events_all.csv"), parse_dates=["date"])
event_dates = pd.DatetimeIndex(ev["date"].unique())

target_stations = list(set(CHAIN_LINE9 + CHAIN_LINE5))
print(f"대상 {len(target_stations)}개 역에 대해 ±140일 이동창 기준선 계산 중...")

base_records = []
for st in target_stations:
    for kd in ["승차", "하차"]:
        res = compute_station_baseline(panel, cal, event_dates, st, kd)
        if res is not None:
            base_records.append(res)

all_base_df = pd.concat(base_records, ignore_index=True)
all_base_df = all_base_df.merge(cal[["date", "daytype"]], on="date", how="left")
all_base_df["is_event"] = all_base_df["date"].isin(event_dates)
print(f"기준선 계산 완료: 총 {len(all_base_df):,}개 레코드 생성.")


# -------------------------------------------------------------
# 4. 동적 누적 모델 및 질량 보존 드리프트 보정 (구간 부하 산출)
# -------------------------------------------------------------
def run_link_propagation(chain, line_name, cap, is_express=False):
    """
    지정된 링크 체인에 대해 일자별·시간대별 재차인원 누적 모델 실행
    """
    K = len(chain)
    origin_idx = chain.index("올림픽공원(9)" if "9" in line_name else "올림픽공원(5)")
    
    # 승차 및 하차 피벗
    sub_df = all_base_df[all_base_df["station"].isin(chain)].copy()
    
    # wide format으로 변환: (date, hour) x station
    p_act_b = sub_df[sub_df.kind == "승차"].pivot_table(index=["date", "hour", "daytype", "is_event"], 
                                                      columns="station", values="actual_n").reindex(columns=chain)
    p_act_a = sub_df[sub_df.kind == "하차"].pivot_table(index=["date", "hour", "daytype", "is_event"], 
                                                      columns="station", values="actual_n").reindex(columns=chain)
    p_base_b = sub_df[sub_df.kind == "승차"].pivot_table(index=["date", "hour", "daytype", "is_event"], 
                                                       columns="station", values="baseline_n").reindex(columns=chain)
    p_base_a = sub_df[sub_df.kind == "하차"].pivot_table(index=["date", "hour", "daytype", "is_event"], 
                                                       columns="station", values="baseline_n").reindex(columns=chain)
    
    # 초과 승하차
    p_exc_b = np.maximum(0.0, p_act_b - p_base_b)
    p_exc_a = np.maximum(0.0, p_act_a - p_base_a)
    
    # 공통 인덱스 추출 및 정렬
    common_idx = (
        p_act_b.index
        .intersection(p_act_a.index)
        .intersection(p_base_b.index)
        .intersection(p_base_a.index)
        .sort_values()
    )
    
    p_act_b = p_act_b.loc[common_idx].fillna(0.0)
    p_act_a = p_act_a.loc[common_idx].fillna(0.0)
    p_base_b = p_base_b.loc[common_idx].fillna(0.0)
    p_base_a = p_base_a.loc[common_idx].fillna(0.0)
    
    # 방향 분해비 적용 (도심 방면 85%)
    dir_ratio = 0.85
    b_act_arr = p_act_b.values * dir_ratio
    a_act_arr = p_act_a.values * dir_ratio
    b_base_arr = p_base_b.values * dir_ratio
    a_base_arr = p_base_a.values * dir_ratio
    
    # 급행 열차 처리: 무정차 통과역 승하차 0 처리
    if is_express:
        for st_i, st_name in enumerate(chain):
            if st_name in ["둔촌오륜(9)", "한성백제(9)", "송파나루(9)"]:
                b_act_arr[:, st_i] = 0.0
                a_act_arr[:, st_i] = 0.0
                b_base_arr[:, st_i] = 0.0
                a_base_arr[:, st_i] = 0.0
                
    # 질량 보존 선형 드리프트 보정 (벡터 연산)
    # 실제 부하
    diff_act = b_act_arr.sum(axis=1, keepdims=True) - a_act_arr.sum(axis=1, keepdims=True)
    adj_act = (b_act_arr - a_act_arr) - (diff_act / float(K))
    cs_act = np.cumsum(adj_act, axis=1)
    min_act = np.minimum(0.0, cs_act.min(axis=1, keepdims=True))
    L_act = cs_act - min_act
    
    # 기준선 부하
    diff_base = b_base_arr.sum(axis=1, keepdims=True) - a_base_arr.sum(axis=1, keepdims=True)
    adj_base = (b_base_arr - a_base_arr) - (diff_base / float(K))
    cs_base = np.cumsum(adj_base, axis=1)
    min_base = np.minimum(0.0, cs_base.min(axis=1, keepdims=True))
    L_base = cs_base - min_base
    
    # 초과 부하 (Delta L)
    delta_L = np.maximum(0.0, L_act - L_base)
    
    # 올림픽공원 초과 승차량
    origin_delta_B = np.maximum(0.0, b_act_arr[:, origin_idx] - b_base_arr[:, origin_idx])
    
    # 혼잡도 (%)
    cong_act = (L_act / float(cap)) * 100.0
    cong_base = (L_base / float(cap)) * 100.0
    
    # 쾌적도 비효용 함수 φ(C) (벡터화)
    def calc_discomfort_vec(c_arr):
        mask_sit = (c_arr <= 34.0)
        disc = np.zeros_like(c_arr)
        disc[mask_sit] = (c_arr[mask_sit] / 34.0) ** 0.7
        disc[~mask_sit] = 1.0 + 2.5 * (((c_arr[~mask_sit] - 34.0) / 66.0) ** 1.8)
        return disc
        
    discomfort_act = calc_discomfort_vec(cong_act)
    discomfort_base = calc_discomfort_vec(cong_base)
    
    # 결과 테이블 조립
    dates = common_idx.get_level_values("date")
    hours = common_idx.get_level_values("hour")
    daytypes = common_idx.get_level_values("daytype")
    is_events = common_idx.get_level_values("is_event")
    
    N = len(common_idx)
    
    rep_dates = np.repeat(dates, K)
    rep_hours = np.repeat(hours, K)
    rep_daytypes = np.repeat(daytypes, K)
    rep_is_events = np.repeat(is_events, K)
    
    tile_chain = np.tile(chain, N)
    tile_k = np.tile(np.arange(K), N)
    tile_m = tile_k - origin_idx
    tile_is_origin = (tile_k == origin_idx)
    tile_is_downstream = (tile_m >= 0)
    
    flat_L_act = L_act.ravel()
    flat_L_base = L_base.ravel()
    flat_delta_L = delta_L.ravel()
    flat_cong_act = cong_act.ravel()
    flat_cong_base = cong_base.ravel()
    flat_disc_act = discomfort_act.ravel()
    flat_disc_base = discomfort_base.ravel()
    
    rep_orig_B = np.repeat(origin_delta_B, K)
    flat_r_m = np.where((tile_is_downstream) & (rep_orig_B > 0), flat_delta_L / (rep_orig_B + 1e-6), np.nan)
    
    res_df = pd.DataFrame({
        "date": rep_dates,
        "hour": rep_hours,
        "daytype": rep_daytypes,
        "is_event": rep_is_events,
        "line": line_name,
        "train_type": "급행" if is_express else "완행",
        "k": tile_k,
        "m": tile_m,
        "station": tile_chain,
        "is_origin": tile_is_origin,
        "is_downstream": tile_is_downstream,
        "load_act": flat_L_act,
        "load_base": flat_L_base,
        "delta_L": flat_delta_L,
        "cong_act": flat_cong_act,
        "cong_base": flat_cong_base,
        "discomfort_act": flat_disc_act,
        "discomfort_base": flat_disc_base,
        "origin_delta_B": rep_orig_B,
        "r_m": flat_r_m
    })
    return res_df


print("\n[단계 2] 3개 모델별 구간 재차인원 및 전파 시뮬레이션...")
print("  - 9호선 일반(완행) 열차 모델 실행 중...")
df_sub9_local = run_link_propagation(CHAIN_LINE9, "9호선", CAP_LINE9, is_express=False)

print("  - 9호선 급행 열차 모델 실행 중 (RQ4 가설 검증)...")
df_sub9_express = run_link_propagation(CHAIN_LINE9, "9호선", CAP_LINE9, is_express=True)

print("  - 5호선 마천지선 모델 실행 중...")
df_sub5 = run_link_propagation(CHAIN_LINE5, "5호선", CAP_LINE5, is_express=False)

full_propagation_df = pd.concat([df_sub9_local, df_sub9_express, df_sub5], ignore_index=True)
parquet_out = os.path.join(PROC_DIR, "subway_propagation_profiles.parquet")
full_propagation_df.to_parquet(parquet_out, index=False)
print(f"[성공] 지하철 구간별 재차인원 프로파일 저장 완료: {parquet_out} ({len(full_propagation_df):,}행)")


# -------------------------------------------------------------
# 5. 혼잡 잔류 프로파일 r(m) 및 반감 홉수(m_half) 산출
# -------------------------------------------------------------
print("\n[단계 3] 22시(행사 종료 피크) 기준 잔류 프로파일 r(m) 및 반감 홉수(m_half) 산출...")

# 평일 행사일 저녁 22시 귀가 피크 데이터 필터링
peak_event_df = full_propagation_df[
    (full_propagation_df["hour"] == 22) & 
    (full_propagation_df["is_event"]) & 
    (full_propagation_df["daytype"] == "평일") &
    (full_propagation_df["is_downstream"])
].copy()

summary_records = []

for (line_val, train_val), grp in peak_event_df.groupby(["line", "train_type"]):
    # 올림픽공원(m=0)부터 하류 역별 평균 r(m), delta_L 산출
    agg_df = grp.groupby("m", as_index=False).agg({
        "station": "first",
        "delta_L": "median",
        "cong_act": "median",
        "cong_base": "median",
        "discomfort_act": "median",
        "r_m": "median"
    }).sort_values("m").reset_index(drop=True)
    
    # m=0에서 r(0) = 1.0 강제 정규화
    base_delta_L = agg_df.loc[0, "delta_L"]
    agg_df["norm_r_m"] = agg_df["delta_L"] / (base_delta_L + 1e-6)
    
    # 허브·호텔 집중도(ORI) 및 환승역 유출 가중치 반영 보정 잔류율(hub_adj_r_m) 산출
    agg_df["ori_weight"] = agg_df["station"].map(STATION_ORI_MAP).fillna(1.0)
    agg_df["transfer_weight"] = agg_df["station"].map(TRANSFER_OUTFLOW_MAP).fillna(0.0)
    step_drops = np.maximum(0.0, -np.diff(agg_df["norm_r_m"], prepend=1.0))
    adj_drops = step_drops * agg_df["ori_weight"].to_numpy() * (1.0 + agg_df["transfer_weight"].to_numpy())
    if len(adj_drops) > 0:
        adj_drops[0] = 0.0
    agg_df["hub_adj_r_m"] = np.clip(1.0 - np.cumsum(adj_drops), 0.0, 1.0)
    
    # 반감 홉수(m_half) 산출: norm_r_m <= 0.5 최초 지점
    half_candidates = agg_df[agg_df["norm_r_m"] <= 0.5]
    if not half_candidates.empty:
        m_half = int(half_candidates.iloc[0]["m"])
        half_station = half_candidates.iloc[0]["station"]
        half_val = float(half_candidates.iloc[0]["norm_r_m"])
    else:
        m_half = int(agg_df["m"].max())
        half_station = agg_df.iloc[-1]["station"]
        half_val = float(agg_df.iloc[-1]["norm_r_m"])
        
    for _, row in agg_df.iterrows():
        summary_records.append({
            "line": line_val,
            "train_type": train_val,
            "m": int(row["m"]),
            "station": row["station"],
            "median_delta_L": round(row["delta_L"], 1),
            "median_cong_act": round(row["cong_act"], 1),
            "median_cong_base": round(row["cong_base"], 1),
            "median_discomfort": round(row["discomfort_act"], 2),
            "norm_r_m": round(row["norm_r_m"], 3),
            "ori_weight": round(row["ori_weight"], 2),
            "hub_adj_r_m": round(row["hub_adj_r_m"], 3),
            "m_half": m_half,
            "m_half_station": half_station
        })

summary_df = pd.DataFrame(summary_records)
summary_csv = os.path.join(OUT_DIR, "subway_propagation_summary.csv")
summary_df.to_csv(summary_csv, index=False, encoding="utf-8-sig")
print(f"[성공] 지하철 전파 요약 저장 완료: {summary_csv}")


# -------------------------------------------------------------
# 6. 결과 출력 및 급행 vs 완행 가설 검증
# -------------------------------------------------------------
print("\n" + "=" * 80)
print("  [핵심 결과] 평일 행사일 22시(귀가 피크) 올림픽공원 기점 혼잡 전파 비교")
print("=" * 80)

for (line_val, train_val), grp in summary_df.groupby(["line", "train_type"]):
    m_half_val = grp["m_half"].iloc[0]
    m_half_st = grp["m_half_station"].iloc[0]
    origin_load = grp[grp["m"] == 0]["median_delta_L"].iloc[0]
    origin_cong = grp[grp["m"] == 0]["median_cong_act"].iloc[0]
    
    print(f"\n▶ [{line_val} {train_val}] (기점 ΔL={origin_load:.0f}명, 기점 혼잡도 {origin_cong:.1f}%)")
    print(f"   혼잡 반감 홉수(m_half): {m_half_val}개 역 ({m_half_st})")
    print("   구간별 전파 곡선 r(m):")
    for _, r in grp.iterrows():
        print(f"     Hop {r['m']:1d} | {r['station']:<12s} : "
              f"ΔL = {r['median_delta_L']:>5.0f}명 | 혼잡도 = {r['median_cong_act']:>5.1f}% | "
              f"체감비용 φ={r['median_discomfort']:>4.2f} | 잔류율 r(m) = {r['norm_r_m']:.3f}")


# -------------------------------------------------------------
# 7. 시각화 차트 생성 (5호선 vs 9호선 완행 vs 9호선 급행)
# -------------------------------------------------------------
print("\n[단계 4] 지하철 혼잡 전파 곡선 및 쾌적도 시각화 차트 생성...")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

# (1) 좌측: 잔류율 곡선 r(m)
ax1.set_title("행사 종료 피크(22시) 올림픽공원 기점 혼잡 잔류율 곡선 r(m)", fontsize=13, fontweight="bold", pad=12)
ax1.axhline(0.5, color="gray", linestyle="--", linewidth=1.2, label="혼잡 반감 기준선 (50%)")

# 9호선 급행
sub9_exp = summary_df[(summary_df.line == "9호선") & (summary_df.train_type == "급행")]
ax1.plot(sub9_exp["m"], sub9_exp["norm_r_m"], marker="s", color=COLOR_EXPRESS, linewidth=2.5, 
         label=f"9호선 급행 (m_half = {sub9_exp['m_half'].iloc[0]}개 역)")
# 9호선 완행
sub9_loc = summary_df[(summary_df.line == "9호선") & (summary_df.train_type == "완행")]
ax1.plot(sub9_loc["m"], sub9_loc["norm_r_m"], marker="o", color=COLOR_LINE9, linewidth=2.2, 
         label=f"9호선 완행 (m_half = {sub9_loc['m_half'].iloc[0]}개 역)")
# 5호선
sub5 = summary_df[summary_df.line == "5호선"]
ax1.plot(sub5["m"], sub5["norm_r_m"], marker="^", color=COLOR_LINE5, linewidth=2.2, 
         label=f"5호선 마천지선 (m_half = {sub5['m_half'].iloc[0]}개 역)")

ax1.set_xlabel("기점(올림픽공원역)으로부터 하류 역 수 (Hop, m)", fontsize=11)
ax1.set_ylabel("혼잡 잔류율 r(m)", fontsize=11)
ax1.set_ylim(-0.05, 1.15)
ax1.set_xticks(range(0, 4))
ax1.grid(True, linestyle=":", alpha=0.6)
ax1.legend(loc="lower left", frameon=True)

# (2) 우측: 링크별 실제 차내 혼잡도 (%) 및 쾌적도 기준선
ax2.set_title("올림픽공원 하류 링크별 차내 혼잡도 (%) 및 착석 만석선(34%)", fontsize=13, fontweight="bold", pad=12)
ax2.axhline(34.0, color="green", linestyle=":", linewidth=1.5, label="좌석 만석 기준선 (34%)")
ax2.axhline(100.0, color="red", linestyle=":", linewidth=1.2, label="정원 100% 혼잡선")

ax2.plot(sub9_exp["m"], sub9_exp["median_cong_act"], marker="s", color=COLOR_EXPRESS, linewidth=2.5, 
         label="9호선 급행 실제 혼잡도")
ax2.plot(sub9_loc["m"], sub9_loc["median_cong_act"], marker="o", color=COLOR_LINE9, linewidth=2.2, 
         label="9호선 완행 실제 혼잡도")
ax2.plot(sub5["m"], sub5["median_cong_act"], marker="^", color=COLOR_LINE5, linewidth=2.2, 
         label="5호선 실제 혼잡도")

ax2.set_xlabel("기점(올림픽공원역)으로부터 하류 역 수 (Hop, m)", fontsize=11)
ax2.set_ylabel("차내 혼잡도 (%) [재차인원 / 정원]", fontsize=11)
ax2.set_xticks(range(0, 4))
ax2.grid(True, linestyle=":", alpha=0.6)
ax2.legend(loc="upper right", frameon=True)

plt.tight_layout()
chart_path = os.path.join(OUT_DIR, "subway_propagation_curves.png")
plt.savefig(chart_path, dpi=200)
plt.close()
print(f"[성공] 지하철 혼잡 전파 시각화 차트 저장 완료: {chart_path}")

print("\n" + "=" * 80)
print("지하철 혼잡 전파 모델링 전체 파이프라인 정상 완료.")
print("=" * 80)
