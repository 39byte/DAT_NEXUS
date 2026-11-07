# -*- coding: utf-8 -*-
"""
주체(Actor)·시리즈 기준 GroupKFold 교차검증 및 하이퍼파라미터 최적화(Optuna) 스크립트.

이 스크립트는:
1. SHAP 검증을 통해 선별된 핵심 변수 세트를 기반으로 데이터셋을 구성합니다.
2. 2023~2024년(228일) Train 데이터를 주체(아티스트)·시리즈 기준으로 GroupKFold(5-Fold) 분할하여
   동일 아티스트/투어로 인한 정보 누수(Data Leakage)를 원천 차단합니다.
3. Optuna 베이지안 최적화(TPE Sampler)를 활용해 5-Fold CV MAE를 최소화하는 LightGBM 최적 하이퍼파라미터를 탐색합니다.
4. 최적 하이퍼파라미터로 2023~2024년 전체를 학습한 뒤, 2025년 Test셋(142일)에서 최종 일반화 성능을 평가합니다.
5. 전체 시간대 MAE, 귀가 피크 시간대(21~23시) MAE, 과소예측 비율을 정밀 산출합니다.
"""
import sys, io, os, re, json
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
import pandas as pd
import numpy as np
from sklearn.model_selection import GroupKFold
import lightgbm as lgb
import optuna

# Optuna 로깅 레벨 조정 (경고만 출력)
optuna.logging.set_verbosity(optuna.logging.WARNING)

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PROC = os.path.join(ROOT, "data", "processed")
OUT = os.path.join(ROOT, "outputs")
os.makedirs(OUT, exist_ok=True)

MAIN_STATION = "올림픽공원(5+9)"
W_WINDOW = 140
MIN_REF = 6
CONCERT_TYPES = {"콘서트", "페스티벌", "팬콘서트", "팬미팅", "오페라", "쇼케이스"}
OUTDOOR_VENUES = {"88잔디마당", "평화의광장", "올림픽공원 일대"}


def compute_baseline_and_excess(panel, cal, event_dates, station, kind="승차"):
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
    def parse_start_hour(note):
        if pd.isna(note): return np.nan
        m = re.search(r"(\d{1,2}):(\d{2})", str(note))
        if m: return float(m.group(1)) + float(m.group(2)) / 60.0
        m2 = re.search(r"(\d{1,2})시", str(note))
        if m2: return float(m2.group(1))
        return np.nan

    ev["start_hour"] = ev["time_note"].apply(parse_start_hour)
    
    # 주체(아티스트) 표준화 파싱
    def parse_actor(name):
        n = str(name).strip()
        m = re.match(r"^([A-Za-z0-9가-힣\s&]+?)(?:\s+(?:콘서트|투어|팬미팅|FANMEETING|LIVE|TOUR|월드투어|앙코르|FESTA|페스티벌)|$)", n)
        return m.group(1).strip() if m else n[:10]

    ev["actor"] = ev["event_name"].apply(parse_actor)
    
    daily_records = []
    for d, grp in ev.groupby("date"):
        evt_types = grp["event_type"].dropna().tolist()
        is_concert_like = int(any(t in CONCERT_TYPES for t in evt_types))
        concurrent_count = len(grp)
        sum_venue_capacity = grp["capacity"].sum() if "capacity" in grp else 10000
        scale_total = grp["scale_total"].sum() if "scale_total" in grp else sum_venue_capacity
        has_outdoor_event = int(any(v in OUTDOOR_VENUES for v in grp["venue"].fillna("")))
        start_h = grp["start_hour"].median()
        primary_actor = grp.sort_values(by="capacity", ascending=False).iloc[0]["actor"]
        
        daily_records.append({
            "date": pd.to_datetime(d),
            "is_concert_like": is_concert_like,
            "concurrent_count": concurrent_count,
            "scale_total": scale_total,
            "has_outdoor_event": has_outdoor_event,
            "start_hour": start_h,
            "primary_actor": primary_actor
        })
    df_events = pd.DataFrame(daily_records)
    
    # 아티스트 빈도
    actor_counts = df_events["primary_actor"].value_counts().to_dict()
    df_events["actor_freq"] = df_events["primary_actor"].map(actor_counts)
    
    # 교차검증용 Group 키: 아티스트명
    df_events["group_key"] = df_events["primary_actor"]
    return df_events


def extract_features(df, cal, ev_daily, afternoon_alight):
    m = df.merge(cal, on="date", how="left")
    m = m.merge(ev_daily, on="date", how="inner")
    m = m.merge(afternoon_alight, on="date", how="left")
    m["afternoon_inflow_excess"] = m["afternoon_inflow_excess"].fillna(0)
    
    m["slot_2h"] = m["hour"] // 2
    daytype_map = {"평일": 0, "토": 1, "일·공휴일": 2}
    m["daytype_code"] = m["daytype"].map(daytype_map).fillna(0).astype(int)
    m["dow"] = m["dow"].astype(int)
    m["is_weekend"] = (m["dow"] >= 5).astype(int)
    m["month"] = m["date"].dt.month
    m["season"] = m["month"].map(lambda mo: 0 if mo in [12,1,2] else (1 if mo in [3,4,5] else (2 if mo in [6,7,8] else 3)))
    
    default_start = m["daytype_code"].map({0: 19.0, 1: 18.0, 2: 17.0})
    m["start_hour_imputed"] = m["start_hour"].fillna(default_start)
    m["delta_hours_from_start"] = m["hour"] - m["start_hour_imputed"]
    m["expected_end_hour"] = m["start_hour_imputed"] + 3.0
    m["hours_since_expected_end"] = m["hour"] - m["expected_end_hour"]
    
    return m


def main():
    print("=" * 80)
    print("NEXUS DETOUR: 주체(Actor) GroupKFold 교차검증 및 하이퍼파라미터 최적화")
    print("=" * 80)
    
    # 1. 데이터 로드 및 피처 생성
    print("\n[1/5] 데이터 로드 및 피처 매트릭스 구성 중...")
    panel = pd.read_parquet(os.path.join(PROC, "panel_all.parquet"))
    cal = pd.read_csv(os.path.join(PROC, "calendar.csv"), parse_dates=["date"])
    ev = pd.read_csv(os.path.join(PROC, "events_all.csv"), parse_dates=["date"])
    event_dates = pd.DatetimeIndex(ev["date"].unique())
    
    df_board = compute_baseline_and_excess(panel, cal, event_dates, MAIN_STATION, kind="승차")
    df_alight = compute_baseline_and_excess(panel, cal, event_dates, MAIN_STATION, kind="하차")
    afternoon_alight = (df_alight[df_alight["hour"].isin([16, 17, 18])]
                        .groupby("date", as_index=False)["excess"]
                        .sum()
                        .rename(columns={"excess": "afternoon_inflow_excess"}))
    
    ev_daily = build_event_daily_features(ev)
    dataset = extract_features(df_board, cal, ev_daily, afternoon_alight)
    dataset = dataset.dropna(subset=["excess", "baseline_n"]).copy()
    
    # 선별된 핵심 피처 (SHAP 검증 결과 기반)
    features = [
        "delta_hours_from_start", "hour", "baseline_n", "afternoon_inflow_excess",
        "scale_total", "hours_since_expected_end", "season", "slot_2h",
        "actor_freq", "month", "has_outdoor_event", "daytype_code", "is_weekend"
    ]
    
    # Train(2023~2024) / Test(2025) 분할
    train = dataset[dataset["date"].dt.year.isin([2023, 2024])].copy().reset_index(drop=True)
    test = dataset[dataset["date"].dt.year == 2025].copy().reset_index(drop=True)
    
    print(f"  - Train 풀 (2023~2024년): {len(train)}행 ({train['date'].nunique()}일, 고유 주체: {train['group_key'].nunique()}개)")
    print(f"  - Test 셋 (2025년):       {len(test)}행 ({test['date'].nunique()}일, 고유 주체: {test['group_key'].nunique()}개)")
    
    X_train = train[features]
    y_train = train["excess"]
    groups_train = train["group_key"]
    
    X_test = test[features]
    y_test = test["excess"]
    
    # 2. GroupKFold (5-Fold) 분할 확인
    print("\n[2/5] 주체(Actor) 기준 5-Fold GroupKFold 분할 검증...")
    gkf = GroupKFold(n_splits=5)
    splits = list(gkf.split(X_train, y_train, groups=groups_train))
    
    for fold_idx, (trn_idx, val_idx) in enumerate(splits, 1):
        trn_actors = set(groups_train.iloc[trn_idx])
        val_actors = set(groups_train.iloc[val_idx])
        leakage = trn_actors.intersection(val_actors)
        print(f"  - Fold {fold_idx}: Train {len(trn_idx):4d}행 ({len(trn_actors):2d}개 주체) | Val {len(val_idx):4d}행 ({len(val_actors):2d}개 주체) | 주체 누수: {len(leakage)}개")
        assert len(leakage) == 0, "GroupKFold 누수 발생!"
        
    # 3. 튜닝 전 기본 모델의 GroupKFold CV MAE 측정
    print("\n[3/5] 튜닝 전 기본 LightGBM 모델의 5-Fold CV MAE 평가...")
    base_params = {
        "objective": "regression_l1",
        "n_estimators": 250,
        "learning_rate": 0.03,
        "num_leaves": 31,
        "random_state": 42,
        "verbose": -1
    }
    
    base_cv_maes = []
    for trn_idx, val_idx in splits:
        model = lgb.LGBMRegressor(**base_params)
        model.fit(X_train.iloc[trn_idx], y_train.iloc[trn_idx])
        preds = model.predict(X_train.iloc[val_idx])
        base_cv_maes.append(np.mean(np.abs(y_train.iloc[val_idx] - preds)))
        
    mean_base_cv_mae = np.mean(base_cv_maes)
    print(f"  - 기본 모델 5-Fold CV 평균 Val MAE: {mean_base_cv_mae:6.2f}명 (폴드별: {[round(m, 1) for m in base_cv_maes]})")
    
    # 4. Optuna 하이퍼파라미터 최적화
    print("\n[4/5] Optuna 베이지안 최적화 실행 중 (50 Trials)...")
    
    def objective(trial):
        params = {
            "objective": "regression_l1",
            "random_state": 42,
            "verbose": -1,
            "n_estimators": trial.suggest_int("n_estimators", 150, 450, step=50),
            "learning_rate": trial.suggest_float("learning_rate", 0.015, 0.08, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 15, 45),
            "max_depth": trial.suggest_int("max_depth", 4, 8),
            "min_child_samples": trial.suggest_int("min_child_samples", 8, 30),
            "subsample": trial.suggest_float("subsample", 0.65, 0.95),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.65, 0.95),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 5.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 5.0, log=True)
        }
        
        cv_scores = []
        for trn_idx, val_idx in splits:
            model = lgb.LGBMRegressor(**params)
            model.fit(X_train.iloc[trn_idx], y_train.iloc[trn_idx])
            val_preds = model.predict(X_train.iloc[val_idx])
            cv_scores.append(np.mean(np.abs(y_train.iloc[val_idx] - val_preds)))
        return np.mean(cv_scores)

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(objective, n_trials=50, timeout=180)
    
    best_params = study.best_params
    best_cv_mae = study.best_value
    best_params.update({"objective": "regression_l1", "random_state": 42, "verbose": -1})
    
    print(f"  - 최적화 완료! Best 5-Fold CV Val MAE: {best_cv_mae:6.2f}명")
    print(f"  - 기본 모델 대비 CV MAE 개선: {mean_base_cv_mae - best_cv_mae:+6.2f}명 ({(1 - best_cv_mae/mean_base_cv_mae)*100:5.2f}% 개선)")
    print("  - 최적 하이퍼파라미터:")
    for k, v in best_params.items():
        if k not in ["objective", "verbose", "random_state"]:
            print(f"      {k:<20}: {v}")
            
    # 최적 파라미터 JSON 저장
    with open(os.path.join(OUT, "hyperparameter_best_params.json"), "w", encoding="utf-8") as fp:
        json.dump(best_params, fp, indent=2, ensure_ascii=False)
        
    # 5. 최적 모델 전체 Train 재학습 및 2025년 Test셋 최종 평가
    print("\n[5/5] 최적 모델 전체 Train 재학습 및 2025년 Hold-out Test 최종 평가...")
    
    # 튜닝 전 기본 모델 Test 평가
    base_full = lgb.LGBMRegressor(**base_params)
    base_full.fit(X_train, y_train)
    pred_base_test = base_full.predict(X_test)
    mae_base_test = np.mean(np.abs(y_test - pred_base_test))
    
    # 튜닝 후 최적 모델 Test 평가
    best_full = lgb.LGBMRegressor(**best_params)
    best_full.fit(X_train, y_train)
    pred_best_test = best_full.predict(X_test)
    mae_best_test = np.mean(np.abs(y_test - pred_best_test))
    
    # 귀가 피크 시간대 (21~23시) 한정 오차 산출
    peak_mask = test["hour"].isin([21, 22, 23])
    mae_peak_base = np.mean(np.abs(y_test[peak_mask] - pred_base_test[peak_mask]))
    mae_peak_best = np.mean(np.abs(y_test[peak_mask] - pred_best_test[peak_mask]))
    
    # 과소예측 비율 (혼잡을 낮게 예측한 비율 - 위험 방향)
    underest_base = np.mean(y_test > pred_base_test) * 100
    underest_best = np.mean(y_test > pred_best_test) * 100
    
    # 영 모델 (B0) Test MAE
    mae_zero = np.mean(np.abs(y_test))
    mae_peak_zero = np.mean(np.abs(y_test[peak_mask]))
    
    print("\n" + "=" * 80)
    print("최종 성능 검증 요약 (2025년 Test 셋 기준, 2,100건)")
    print("=" * 80)
    print(f"1. 전체 시간대 Test MAE:")
    print(f"   - 영 모델 (B0)            : {mae_zero:6.2f}명")
    print(f"   - 기본 LightGBM 모델      : {mae_base_test:6.2f}명 (개선율: {(1 - mae_base_test/mae_zero)*100:5.2f}%)")
    print(f"   - 튜닝된 LightGBM 모델    : {mae_best_test:6.2f}명 (개선율: {(1 - mae_best_test/mae_zero)*100:5.2f}%)")
    print(f"   - 튜닝 효과 (기본 대비)   : {mae_base_test - mae_best_test:+6.2f}명 ({(1 - mae_best_test/mae_base_test)*100:5.2f}% 개선)")
    
    print(f"\n2. 귀가 피크 시간대(21~23시) Test MAE (가장 중요한 실사용 구간):")
    print(f"   - 영 모델 (B0)            : {mae_peak_zero:6.2f}명")
    print(f"   - 기본 LightGBM 모델      : {mae_peak_base:6.2f}명")
    print(f"   - 튜닝된 LightGBM 모델    : {mae_peak_best:6.2f}명")
    print(f"   - 피크 오차 개선 (기본 대비): {mae_peak_base - mae_peak_best:+6.2f}명 ({(1 - mae_peak_best/mae_peak_base)*100:5.2f}% 개선)")
    
    print(f"\n3. 과소예측(Under-estimation) 비율:")
    print(f"   - 기본 모델               : {underest_base:5.2f}%")
    print(f"   - 튜닝 모델               : {underest_best:5.2f}%")
    
    # 최종 비교표 저장
    df_comparison = pd.DataFrame([
        {"metric": "전체 시간대 Test MAE (명)", "Zero_Model": mae_zero, "Base_LGBM": mae_base_test, "Tuned_LGBM": mae_best_test, "Tuning_Improvement": f"{(1 - mae_best_test/mae_base_test)*100:5.2f}%"},
        {"metric": "귀가 피크(21~23시) Test MAE (명)", "Zero_Model": mae_peak_zero, "Base_LGBM": mae_peak_base, "Tuned_LGBM": mae_peak_best, "Tuning_Improvement": f"{(1 - mae_peak_best/mae_peak_base)*100:5.2f}%"},
        {"metric": "과소예측 비율 (%)", "Zero_Model": 100.0, "Base_LGBM": underest_base, "Tuned_LGBM": underest_best, "Tuning_Improvement": f"{underest_base - underest_best:+5.2f}%p"},
        {"metric": "5-Fold GroupKFold CV Val MAE (명)", "Zero_Model": np.nan, "Base_LGBM": mean_base_cv_mae, "Tuned_LGBM": best_cv_mae, "Tuning_Improvement": f"{(1 - best_cv_mae/mean_base_cv_mae)*100:5.2f}%"}
    ])
    df_comparison.to_csv(os.path.join(OUT, "tuning_final_comparison.csv"), index=False, encoding="utf-8-sig")
    print(f"\n>> 최종 비교표 저장 완료: outputs/tuning_final_comparison.csv")
    print("=" * 80)


if __name__ == "__main__":
    main()
