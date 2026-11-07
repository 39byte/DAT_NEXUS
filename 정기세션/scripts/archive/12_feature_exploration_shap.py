# -*- coding: utf-8 -*-
"""
선행연구 기반 변수 후보군 탐색 및 SHAP 검증 스크립트.

이 스크립트는:
1. 올림픽공원역(5+9호선) 3개년(2023~2025) 데이터와 행사 DB를 결합하여 데이터셋을 구축합니다.
2. 선행연구(박재흥·김경원 2025, 장진영 외 2023, 김동현 외 2019, Shi et al. 2024 등) 및
   DETOUR 도메인 지식을 바탕으로 5개 영역 20여 개 피처를 엔지니어링합니다.
3. 기존 규칙 기반 중앙값 벤치마크(CASE 0 ~ CASE 2-1)를 재현 평가합니다.
4. LightGBM 회귀 모델(L1 loss / MAE 최적화)을 학습합니다.
5. SHAP(TreeExplainer)를 통해 각 변수의 설명력(Global Importance)과 영향 방향을 산출합니다.
6. 설명력 상위 핵심 변수를 선별하고 정제 모델의 성능을 비교 검증합니다.
"""
import sys, io, os, re, glob
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
import pandas as pd
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PROC = os.path.join(ROOT, "data", "processed")
OUT = os.path.join(ROOT, "outputs")
os.makedirs(OUT, exist_ok=True)

MAIN_STATION = "올림픽공원(5+9)"
W_WINDOW = 140
MIN_REF = 6

# 콘서트류 키워드
CONCERT_TYPES = {"콘서트", "페스티벌", "팬콘서트", "팬미팅", "오페라", "쇼케이스"}

# 야외 시설
OUTDOOR_VENUES = {"88잔디마당", "평화의광장", "올림픽공원 일대"}


def compute_baseline_and_excess(panel, cal, event_dates, station, kind="승차"):
    """
    비행사일 ±140일 이동창 중앙값 기준선 및 초과 수요 산출
    """
    g = panel[(panel.station == station) & (panel["kind"] == kind)]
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
        "actual_n": vals.ravel(),
        "baseline_n": med.ravel(),
        "n_ref": np.repeat(nref, vals.shape[1])
    })
    df_out["excess"] = df_out["actual_n"] - df_out["baseline_n"]
    return df_out


def build_event_daily_features(ev):
    """
    행사 DB로부터 일자별 집계 피처 생성
    """
    # 텍스트에서 시작 시각 파싱 헬퍼
    def parse_start_hour(note):
        if pd.isna(note):
            return np.nan
        m = re.search(r"(\d{1,2}):(\d{2})", str(note))
        if m:
            return float(m.group(1)) + float(m.group(2)) / 60.0
        m2 = re.search(r"(\d{1,2})시", str(note))
        if m2:
            return float(m2.group(1))
        return np.nan

    ev["start_hour"] = ev["time_note"].apply(parse_start_hour)
    
    # 아티스트/주체 파싱 헬퍼 (event_name 앞단 또는 주요 키워드)
    def parse_actor(name):
        n = str(name).strip()
        # 영문/한글 대표 이름 추출
        m = re.match(r"^([A-Za-z0-9가-힣\s&]+?)(?:\s+(?:콘서트|투어|팬미팅|FANMEETING|LIVE|TOUR|월드투어|앙코르|FESTA|페스티벌)|$)", n)
        return m.group(1).strip() if m else n[:10]

    ev["actor"] = ev["event_name"].apply(parse_actor)
    
    # 일자별 집계
    daily_records = []
    for d, grp in ev.groupby("date"):
        evt_types = grp["event_type"].dropna().tolist()
        is_concert_like = int(any(t in CONCERT_TYPES for t in evt_types))
        concurrent_count = len(grp)
        max_venue_capacity = grp["capacity"].max() if "capacity" in grp else 10000
        sum_venue_capacity = grp["capacity"].sum() if "capacity" in grp else 10000
        scale_total = grp["scale_total"].sum() if "scale_total" in grp else sum_venue_capacity
        is_multiday = int(any(grp["is_multiday"] == True))
        max_day_index = grp["day_index"].max() if "day_index" in grp else 1
        n_days = grp["n_days"].max() if "n_days" in grp else 1
        is_final_day = int(max_day_index == n_days)
        has_outdoor_event = int(any(v in OUTDOOR_VENUES for v in grp["venue"].fillna("")))
        
        # 시작 시각: 가장 큰 행사 또는 첫 행사 기준
        start_h = grp["start_hour"].median()
        primary_actor = grp.sort_values(by="capacity", ascending=False).iloc[0]["actor"]
        
        daily_records.append({
            "date": pd.to_datetime(d),
            "is_concert_like": is_concert_like,
            "concurrent_count": concurrent_count,
            "max_venue_capacity": max_venue_capacity,
            "sum_venue_capacity": sum_venue_capacity,
            "scale_total": scale_total,
            "is_multiday": is_multiday,
            "max_day_index": max_day_index,
            "n_days": n_days,
            "is_final_day": is_final_day,
            "has_outdoor_event": has_outdoor_event,
            "start_hour": start_h,
            "primary_actor": primary_actor
        })
    df_events = pd.DataFrame(daily_records)
    
    # 아티스트 빈도(3개년 출현 일수) 및 재방문 여부
    actor_counts = df_events["primary_actor"].value_counts().to_dict()
    df_events["actor_freq"] = df_events["primary_actor"].map(actor_counts)
    df_events["actor_is_repeat"] = (df_events["actor_freq"] > 1).astype(int)
    
    return df_events


def extract_features(df, cal, ev_daily, afternoon_inflow):
    """
    모든 데이터소스를 결합하여 머신러닝용 피처 매트릭스 구성
    """
    # 1. 캘린더 정보 결합
    m = df.merge(cal, on="date", how="left")
    
    # 2. 행사 일자 피처 결합
    m = m.merge(ev_daily, on="date", how="inner")  # 행사일만 보존
    
    # 3. 오후 하차 초과량 결합
    m = m.merge(afternoon_inflow, on="date", how="left")
    m["afternoon_inflow_excess"] = m["afternoon_inflow_excess"].fillna(0)
    
    # 4. 시간/달력 파생 피처
    m["slot_2h"] = m["hour"] // 2
    daytype_map = {"평일": 0, "토": 1, "일·공휴일": 2}
    m["daytype_code"] = m["daytype"].map(daytype_map).fillna(0).astype(int)
    m["dow"] = m["dow"].astype(int)
    m["is_weekend"] = (m["dow"] >= 5).astype(int)
    m["is_holiday"] = m["is_holiday"].astype(int)
    m["month"] = m["date"].dt.month
    # 계절: 0: 겨울(12,1,2), 1: 봄(3,4,5), 2: 여름(6,7,8), 3: 가을(9,10,11)
    m["season"] = m["month"].map(lambda mo: 0 if mo in [12,1,2] else (1 if mo in [3,4,5] else (2 if mo in [6,7,8] else 3)))
    m["is_evening_peak"] = m["hour"].isin([21, 22, 23]).astype(int)
    
    # 5. 활동 단계 피처
    # 비활동: 0~16시(0), 하차몰림: 17~19시(1), 전환: 20~21시(2), 승차몰림: 22~23시(3)
    def map_activity_phase(h):
        if h <= 16: return 0
        elif h <= 19: return 1
        elif h <= 21: return 2
        else: return 3
    m["activity_phase"] = m["hour"].map(map_activity_phase)
    
    # 6. 일정 및 피크 맥락 피처
    # 시작 시각 결측 대체: 평일 19시, 토요일 18시, 일·공휴일 17시 (도메인 통례)
    default_start = m["daytype_code"].map({0: 19.0, 1: 18.0, 2: 17.0})
    m["start_hour_imputed"] = m["start_hour"].fillna(default_start)
    m["delta_hours_from_start"] = m["hour"] - m["start_hour_imputed"]
    m["expected_end_hour"] = m["start_hour_imputed"] + 3.0  # 평균 공연 시간 약 3시간
    m["hours_since_expected_end"] = m["hour"] - m["expected_end_hour"]
    
    return m


def evaluate_benchmarks(train, test):
    """
    승하차 인원 예측 모델.md에 기록된 벤치마크 모델 성능 재현 및 평가
    """
    y_test = test["excess"].values
    
    # CASE 0: 영 모델 (모든 예측 0)
    pred_case0 = np.zeros_like(y_test)
    mae_case0 = np.mean(np.abs(y_test - pred_case0))
    
    # CASE 1: 1시간 기본 모델 (daytype × hour 중앙값)
    t1 = train.groupby(["daytype", "hour"])["excess"].median().rename("pred_case1")
    test1 = test.merge(t1, on=["daytype", "hour"], how="left")
    mae_case1 = np.mean(np.abs(y_test - test1["pred_case1"].fillna(0).values))
    
    # CASE 1-1A: 1시간 + 콘서트류
    t1_1a = train.groupby(["daytype", "hour", "is_concert_like"])["excess"].median().rename("pred_case1_1a")
    test1_1a = test.merge(t1_1a, on=["daytype", "hour", "is_concert_like"], how="left")
    # fallback to case 1 if nan
    test1_1a["pred"] = test1_1a["pred_case1_1a"].combine_first(test1["pred_case1"]).fillna(0)
    mae_case1_1a = np.mean(np.abs(y_test - test1_1a["pred"].values))
    
    # CASE 1-1B: 1시간 + 동시개최
    t1_1b = train.groupby(["daytype", "hour", "concurrent_count"])["excess"].median().rename("pred_case1_1b")
    test1_1b = test.merge(t1_1b, on=["daytype", "hour", "concurrent_count"], how="left")
    test1_1b["pred"] = test1_1b["pred_case1_1b"].combine_first(test1["pred_case1"]).fillna(0)
    mae_case1_1b = np.mean(np.abs(y_test - test1_1b["pred"].values))

    # CASE 2: 2시간 기본 모델 (daytype × slot_2h 중앙값)
    t2 = train.groupby(["daytype", "slot_2h"])["excess"].median().rename("pred_case2")
    test2 = test.merge(t2, on=["daytype", "slot_2h"], how="left")
    mae_case2 = np.mean(np.abs(y_test - test2["pred_case2"].fillna(0).values))
    
    # CASE 2-1: 2시간 + 콘서트류 (daytype × slot_2h × is_concert_like)
    t2_1 = train.groupby(["daytype", "slot_2h", "is_concert_like"])["excess"].median().rename("pred_case2_1")
    test2_1 = test.merge(t2_1, on=["daytype", "slot_2h", "is_concert_like"], how="left")
    test2_1["pred"] = test2_1["pred_case2_1"].combine_first(test2["pred_case2"]).fillna(0)
    mae_case2_1 = np.mean(np.abs(y_test - test2_1["pred"].values))
    
    # 활동 기반 + 콘서트류 (daytype × activity_phase × is_concert_like)
    tact = train.groupby(["daytype", "activity_phase", "is_concert_like"])["excess"].median().rename("pred_act")
    test_act = test.merge(tact, on=["daytype", "activity_phase", "is_concert_like"], how="left")
    mae_act = np.mean(np.abs(y_test - test_act["pred_act"].fillna(0).values))
    
    bench_results = [
        {"model": "영 모델 (B0, 초과=0)", "mae": mae_case0, "improvement": 0.0},
        {"model": "1시간 기본 모델 (요일유형 × 시각 중앙값)", "mae": mae_case1, "improvement": (1 - mae_case1/mae_case0)*100},
        {"model": "1시간 + 콘서트류 여부", "mae": mae_case1_1a, "improvement": (1 - mae_case1_1a/mae_case0)*100},
        {"model": "1시간 + 동시개최 여부", "mae": mae_case1_1b, "improvement": (1 - mae_case1_1b/mae_case0)*100},
        {"model": "2시간 기본 모델 (요일유형 × 2시간대 중앙값)", "mae": mae_case2, "improvement": (1 - mae_case2/mae_case0)*100},
        {"model": "2시간 + 콘서트류 여부", "mae": mae_case2_1, "improvement": (1 - mae_case2_1/mae_case0)*100},
        {"model": "활동 기반 + 콘서트류 여부", "mae": mae_act, "improvement": (1 - mae_act/mae_case0)*100},
    ]
    return bench_results, mae_case0


def main():
    print("=" * 80)
    print("NEXUS DETOUR: 선행연구 기반 승하차 인원 예측 변수 탐색 및 SHAP 검증")
    print("=" * 80)
    
    # 1. 데이터 로드
    print("\n[1/6] 데이터 로드 및 기준선/초과수요 산출 중...")
    panel = pd.read_parquet(os.path.join(PROC, "panel_all.parquet"))
    cal = pd.read_csv(os.path.join(PROC, "calendar.csv"), parse_dates=["date"])
    ev = pd.read_csv(os.path.join(PROC, "events_all.csv"), parse_dates=["date"])
    event_dates = pd.DatetimeIndex(ev["date"].unique())
    print(f"  - 전체 행사일: {len(event_dates)}일")
    
    # 승차 기준선 및 초과수요 산출
    df_board = compute_baseline_and_excess(panel, cal, event_dates, MAIN_STATION, kind="승차")
    
    # 하차 기준선 및 초과수요 산출 (오후 유입 지표용)
    df_alight = compute_baseline_and_excess(panel, cal, event_dates, MAIN_STATION, kind="하차")
    # 16~18시 하차 초과 인원 합계
    afternoon_alight = (df_alight[df_alight["hour"].isin([16, 17, 18])]
                        .groupby("date", as_index=False)["excess"]
                        .sum()
                        .rename(columns={"excess": "afternoon_inflow_excess"}))
    
    # 일자별 행사 피처 생성
    ev_daily = build_event_daily_features(ev)
    
    # 2. 통합 피처 매트릭스 구성
    print("\n[2/6] 선행연구 기반 다차원 피처 엔지니어링 수행 중...")
    dataset = extract_features(df_board, cal, ev_daily, afternoon_alight)
    # 결측치 정제
    dataset = dataset.dropna(subset=["excess", "baseline_n"]).copy()
    print(f"  - 전체 행사일 유효 데이터: {len(dataset)}행 (20개 시간 슬롯 × 행사일)")
    
    # Train / Test 시간순 분할 (2023~2024 vs 2025)
    train = dataset[dataset["date"].dt.year.isin([2023, 2024])].copy()
    test = dataset[dataset["date"].dt.year == 2025].copy()
    print(f"  - Train 셋 (2023~2024년): {len(train)}행 ({train['date'].nunique()}일)")
    print(f"  - Test 셋 (2025년):       {len(test)}행 ({test['date'].nunique()}일)")
    
    # 3. 벤치마크 평가
    print("\n[3/6] 기존 규칙 기반 중앙값 벤치마크 평가...")
    bench_results, mae_zero = evaluate_benchmarks(train, test)
    for res in bench_results:
        print(f"  - {res['model']:<38} | MAE: {res['mae']:6.2f}명 | 개선율: {res['improvement']:5.2f}%")
        
    # 4. 머신러닝(LightGBM) 모델 학습
    print("\n[4/6] LightGBM 다변량 회귀 모델 학습 및 평가...")
    
    candidate_features = [
        # 시간 및 달력
        "hour", "slot_2h", "daytype_code", "dow", "is_weekend", "is_holiday", "month", "season", "is_evening_peak",
        # 행사 고유
        "is_concert_like", "max_venue_capacity", "sum_venue_capacity", "scale_total", "is_multiday", "max_day_index", "n_days", "is_final_day",
        # 복합 및 동시개최
        "concurrent_count", "has_outdoor_event",
        # 일정 및 맥락
        "baseline_n", "activity_phase", "delta_hours_from_start", "hours_since_expected_end",
        # 선행 지표 및 이력
        "afternoon_inflow_excess", "actor_is_repeat", "actor_freq"
    ]
    
    X_train = train[candidate_features]
    y_train = train["excess"]
    X_test = test[candidate_features]
    y_test = test["excess"]
    
    import lightgbm as lgb
    lgb_model = lgb.LGBMRegressor(
        objective="regression_l1",
        n_estimators=350,
        learning_rate=0.03,
        num_leaves=31,
        min_child_samples=10,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        verbose=-1
    )
    lgb_model.fit(X_train, y_train)
    
    pred_lgb_train = lgb_model.predict(X_train)
    pred_lgb_test = lgb_model.predict(X_test)
    
    mae_lgb_train = np.mean(np.abs(y_train - pred_lgb_train))
    mae_lgb_test = np.mean(np.abs(y_test - pred_lgb_test))
    imp_lgb = (1 - mae_lgb_test / mae_zero) * 100
    
    print(f"\n  [LightGBM 전체 변수 모델]")
    print(f"    - Train MAE : {mae_lgb_train:6.2f}명")
    print(f"    - Test MAE  : {mae_lgb_test:6.2f}명")
    print(f"    - 영 모델 대비 개선율: {imp_lgb:5.2f}%")
    print(f"    - 기존 최고(2시간+콘서트 MAE 193.13) 대비 추가 개선율: {(1 - mae_lgb_test/193.13)*100:5.2f}%")
    
    # 5. SHAP 중요도 분석
    print("\n[5/6] SHAP(TreeExplainer) 기법을 통한 설명력 검증 및 변수 영향 분석...")
    import shap
    explainer = shap.TreeExplainer(lgb_model)
    shap_values = explainer.shap_values(X_test)
    
    # 평균 절대 SHAP 값 (Global Importance)
    mean_abs_shap = np.mean(np.abs(shap_values), axis=0)
    
    # 피처 값과 SHAP 값의 피어슨 상관계수 (영향의 방향성: 양/음)
    directions = []
    for idx, col in enumerate(candidate_features):
        feat_vals = X_test[col].values
        s_vals = shap_values[:, idx]
        if np.std(feat_vals) > 1e-6 and np.std(s_vals) > 1e-6:
            corr = np.corrcoef(feat_vals, s_vals)[0, 1]
            if corr > 0.15:
                direction = "양(+)의 기여 (값이 클수록 초과 증가)"
            elif corr < -0.15:
                direction = "음(-)의 기여 (값이 클수록 초과 감소)"
            else:
                direction = "비선형 / 복합 상호작용"
        else:
            direction = "영향 미미"
        directions.append(direction)
        
    df_shap = pd.DataFrame({
        "feature": candidate_features,
        "mean_abs_shap": mean_abs_shap,
        "direction": directions
    }).sort_values(by="mean_abs_shap", ascending=False).reset_index(drop=True)
    df_shap["rank"] = df_shap.index + 1
    
    # 카테고리 태깅
    def tag_category(f):
        if f in ["hour", "slot_2h", "daytype_code", "dow", "is_weekend", "is_holiday", "month", "season", "is_evening_peak"]:
            return "시간/달력"
        elif f in ["is_concert_like", "max_venue_capacity", "sum_venue_capacity", "scale_total", "is_multiday", "max_day_index", "n_days", "is_final_day"]:
            return "행사 고유"
        elif f in ["concurrent_count", "has_outdoor_event"]:
            return "복합/동시개최"
        elif f in ["baseline_n", "activity_phase", "delta_hours_from_start", "hours_since_expected_end"]:
            return "일정/피크 맥락"
        else:
            return "선행지표/이력"
            
    df_shap["category"] = df_shap["feature"].map(tag_category)
    
    # 선별 기준: 상위 누적 기여도 변수 또는 절대 SHAP 임계값 이상
    # threshold: 평균 10명 이상 초과 승차량에 변동을 주는 변수
    df_shap["selection_status"] = df_shap["mean_abs_shap"].map(
        lambda val: "핵심 선정 (Core)" if val >= 15.0 else ("보조 선정 (Secondary)" if val >= 5.0 else "제외 (Noise/Redundant)")
    )
    
    print("\n  [SHAP 기반 변수 중요도 Top 10]")
    for _, row in df_shap.head(10).iterrows():
        print(f"    {row['rank']:2d}위 | {row['feature']:<25} ({row['category']:<7}) | 평균|SHAP|: {row['mean_abs_shap']:6.2f}명 | {row['direction']}")
        
    # 결과 CSV 저장
    df_shap.to_csv(os.path.join(OUT, "shap_feature_importance.csv"), index=False, encoding="utf-8-sig")
    print(f"\n  >> SHAP 중요도 전체 표 저장 완료: outputs/shap_feature_importance.csv")
    
    # 6. 최적 변수 세트(Top-K Features) 재학습 및 성능 검증
    print("\n[6/6] SHAP 선별 핵심 변수 기반 정제 모델 학습 및 검증...")
    selected_features = df_shap[df_shap["selection_status"].isin(["핵심 선정 (Core)", "보조 선정 (Secondary)"])]["feature"].tolist()
    print(f"  - 선별된 변수 수: {len(selected_features)}개 (총 {len(candidate_features)}개 중)")
    print(f"  - 선별 변수 목록: {', '.join(selected_features)}")
    
    lgb_refined = lgb.LGBMRegressor(
        objective="regression_l1",
        n_estimators=300,
        learning_rate=0.03,
        num_leaves=25,
        min_child_samples=12,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        verbose=-1
    )
    lgb_refined.fit(train[selected_features], y_train)
    
    pred_refined_test = lgb_refined.predict(test[selected_features])
    mae_refined_test = np.mean(np.abs(y_test - pred_refined_test))
    imp_refined = (1 - mae_refined_test / mae_zero) * 100
    
    print(f"\n  [SHAP 선별 정제 모델 검증 결과]")
    print(f"    - 정제 모델 Test MAE: {mae_refined_test:6.2f}명")
    print(f"    - 영 모델 대비 개선율: {imp_refined:5.2f}%")
    print(f"    - 기존 최고(2시간+콘서트 MAE 193.13) 대비 개선: {193.13 - mae_refined_test:+6.2f}명 ({(1 - mae_refined_test/193.13)*100:5.2f}% 추가 개선)")

    # 7. 종합 비교표 저장
    benchmark_summary = bench_results + [
        {"model": "LightGBM (전체 26개 후보 변수)", "mae": mae_lgb_test, "improvement": imp_lgb},
        {"model": "LightGBM (SHAP 선별 정제 변수)", "mae": mae_refined_test, "improvement": imp_refined}
    ]
    df_summary = pd.DataFrame(benchmark_summary)
    df_summary.to_csv(os.path.join(OUT, "model_benchmark_comparison.csv"), index=False, encoding="utf-8-sig")
    print(f"  >> 모델 벤치마크 종합 비교표 저장 완료: outputs/model_benchmark_comparison.csv")
    print("\n" + "=" * 80)
    print("실행 완료.")
    print("=" * 80)

if __name__ == "__main__":
    main()
