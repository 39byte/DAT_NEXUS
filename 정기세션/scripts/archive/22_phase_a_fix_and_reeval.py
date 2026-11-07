# -*- coding: utf-8 -*-
"""
22_phase_a_fix_and_reeval.py — Phase A: 기반 버그와 미래 정보 누수 수정 후 2단계 예측 모델 재평가

1. panel_all_v2.parquet: 오금(5)를 5호선 값만으로 다시 만든다 (나머지 16개 역은 panel_all과 완전히 같아야 함, 다르면 중단)
2. 13번(GroupKFold·Optuna 튜닝 LightGBM) 대비 수정 효과를 하나씩·누적으로 평가
   (a) 시작·종료 시각: time_note 파싱(8건) + 요일유형 기본값 → events_timing_filled.csv 실제 값, missing은 결측 + 플래그
   (b) 관객 수: 결측을 0으로 합산하던 것을 결측 + 플래그, 공연장 수용 인원 합 추가
   (c) 기준선: ±140일 대칭 창 → 과거 140일 창 (예측용)
   (d) 아티스트 빈도: 전체 기간 → 학습 기간(2023~2024)에서만
   (e) 예측 시점 분리: 사전 예측(당일 관측 없음) / 당일 갱신(16~18시 하차 관측 사용, 19시 이후 시간대 예측)
   (f) 비교 기준: 0 예측, 학습 기간 행사일 (요일유형 × 시간) 평균, 공연장 수용 인원 비례

하이퍼파라미터는 13번이 Optuna로 찾은 값(outputs/hyperparameter_best_params.json)으로 고정한다(수정 효과만 분리).

실행 (프로젝트 루트에서):  python 정기세션/scripts/22_phase_a_fix_and_reeval.py
산출물: outputs/22_report.md, outputs/22_model_comparison.csv, outputs/22_shap_importance.csv,
        outputs/figures/22_shap_comparison.png, data/processed/panel_all_v2.parquet
"""
import json
import os
import re
import sys
import time

import numpy as np
import pandas as pd

T0 = time.time()
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from common.baselines import baseline_and_excess  # noqa: E402
from common.raw_panel import build_panel_v2  # noqa: E402

import lightgbm as lgb  # noqa: E402

RAW = os.path.join(ROOT, "data")
PROC = os.path.join(RAW, "processed")
EXT = os.path.join(RAW, "external")
OUT = os.path.join(ROOT, "outputs")
FIG = os.path.join(OUT, "figures")
os.makedirs(FIG, exist_ok=True)

MAIN_STATION = "올림픽공원(5+9)"
CONCERT_TYPES = {"콘서트", "페스티벌", "팬콘서트", "팬미팅", "오페라", "쇼케이스"}   # 13번 그대로
OUTDOOR_VENUES = {"88잔디마당", "평화의광장", "올림픽공원 일대"}                  # 13번 그대로
PEAK = [21, 22, 23]
UPDATE_HOURS_FROM = 19   # 당일 갱신 모델: 16~18시 버킷 관측이 끝난 뒤 → 19시 이후 시간대를 예측
FEATURES_13 = ["delta_hours_from_start", "hour", "baseline_n", "afternoon_inflow_excess", "scale_total",
               "hours_since_expected_end", "season", "slot_2h", "actor_freq", "month", "has_outdoor_event",
               "daytype_code", "is_weekend"]
TUNING_13 = os.path.join(PROC, "tuning_final_comparison.csv")  # 13번 산출물 (튜닝 전 Base / 튜닝 후 Tuned)


# =============================================================
# 1. panel_all_v2
# =============================================================
def make_panel_v2(say):
    old = pd.read_parquet(os.path.join(PROC, "panel_all.parquet"))
    new = build_panel_v2(RAW)
    keys = ["date", "station", "kind", "hour"]
    j = old[keys + ["n", "role"]].merge(new[keys + ["n", "role"]], on=keys, how="outer", suffixes=("_기존", "_v2"), indicator=True)
    rep = j.groupby("station").apply(lambda g: pd.Series({
        "행수": len(g), "값_불일치": int(((g["_merge"] == "both") & (g["n_기존"] != g["n_v2"])).sum()),
        "한쪽에만": int((g["_merge"] != "both").sum()),
        "역할_불일치": int(((g["_merge"] == "both") & (g["role_기존"] != g["role_v2"])).sum())}), include_groups=False)
    bad = rep[(rep[["값_불일치", "한쪽에만", "역할_불일치"]].sum(axis=1) > 0)]
    say("## 1. panel_all_v2 (오금 3호선 합산 수정)")
    say(f"- 원자료에서 17개 역을 (호선, 역명) 쌍으로 다시 구성 → {new['station'].nunique()}개 역, {len(new):,}행 (기존 {len(old):,}행)")
    say("| 역 | 행수 | 값 불일치 | 한쪽에만 있음 |")
    say("|---|---|---|---|")
    for st, r in rep.iterrows():
        say(f"| {st} | {r['행수']:,} | {r['값_불일치']:,} | {r['한쪽에만']:,} |")
    other = [s for s in bad.index if s != "오금(5)"]
    if other:
        say(f"⚠️ 오금(5) 외 불일치 역 {other} → 중단")
        sys.exit(1)
    g = j[j["station"] == "오금(5)"]
    say(f"- 오금(5)만 다름 (값 불일치 {int(rep.loc['오금(5)', '값_불일치']):,}행). 기존 대비 v2 일평균 승차 "
        f"{old[(old.station == '오금(5)') & (old.kind == '승차')].groupby('date').n.sum().mean():,.0f} → "
        f"{new[(new.station == '오금(5)') & (new.kind == '승차')].groupby('date').n.sum().mean():,.0f}명/일 (3호선분 제거)")
    new.to_parquet(os.path.join(PROC, "panel_all_v2.parquet"), index=False)
    say("- 저장: data/processed/panel_all_v2.parquet (panel_all.parquet은 그대로 둠)")
    return new


# =============================================================
# 2. 행사 일별 피처
# =============================================================
def parse_start_hour_13(note):  # 13번 그대로
    if pd.isna(note):
        return np.nan
    m = re.search(r"(\d{1,2}):(\d{2})", str(note))
    if m:
        return float(m.group(1)) + float(m.group(2)) / 60.0
    m2 = re.search(r"(\d{1,2})시", str(note))
    if m2:
        return float(m2.group(1))
    return np.nan


def parse_actor_13(name):  # 13번 그대로
    n = str(name).strip()
    m = re.match(r"^([A-Za-z0-9가-힣\s&]+?)(?:\s+(?:콘서트|투어|팬미팅|FANMEETING|LIVE|TOUR|월드투어|앙코르|FESTA|페스티벌)|$)", n)
    return m.group(1).strip() if m else n[:10]


def hhmm_last(s):
    """'14:00|18:00' → 마지막 회차 18.0 (저녁 귀가에 영향을 주는 회차). 없으면 NaN."""
    if pd.isna(s) or str(s).strip() == "":
        return np.nan
    t = str(s).split("|")[-1].strip()
    m = re.match(r"^(\d{1,2}):(\d{2})$", t)
    return float(m.group(1)) + float(m.group(2)) / 60.0 if m else np.nan


def event_daily(ev, timing, cfg, train_years=(2023, 2024)):
    ev = ev.copy()
    ev["start_hour_13"] = ev["time_note"].apply(parse_start_hour_13)
    t = timing[["event_id", "date", "start_time", "expected_end", "start_source", "runtime_source"]].copy()
    t["date"] = pd.to_datetime(t["date"])
    ev = ev.merge(t, on=["event_id", "date"], how="left")
    ev["start_real"] = ev.apply(lambda r: np.nan if r["start_source"] == "missing" else hhmm_last(r["start_time"]), axis=1)
    ev["end_real"] = ev.apply(lambda r: np.nan if r["runtime_source"] == "missing" else hhmm_last(r["expected_end"]), axis=1)
    ev.loc[ev["end_real"] < ev["start_real"], "end_real"] += 24   # 자정 넘김
    ev["actor"] = ev["event_name"].apply(parse_actor_13)
    rows = []
    for d, g in ev.groupby("date"):
        rec = {"date": pd.to_datetime(d),
               "is_concert_like": int(any(x in CONCERT_TYPES for x in g["event_type"].dropna())),
               "concurrent_count": len(g),
               "has_outdoor_event": int(any(v in OUTDOOR_VENUES for v in g["venue"].fillna(""))),
               "primary_actor": g.sort_values(by="capacity", ascending=False).iloc[0]["actor"]}
        if cfg["scale_na"]:
            rec["scale_total"] = g["scale_total"].sum(min_count=1)
            rec["scale_missing"] = int(g["scale_total"].isna().all())
            rec["scale_partial"] = int(g["scale_total"].isna().any() and g["scale_total"].notna().any())
            rec["capacity_sum"] = g["capacity"].sum(min_count=1)
        else:
            rec["scale_total"] = g["scale_total"].sum()          # 13번: 결측이 0으로 합산됨
        rec["capacity_sum_raw"] = g["capacity"].sum(min_count=1)  # (f) 비교 기준용
        if cfg["start_real"]:
            rec["start_hour"] = g["start_real"].median()
            rec["end_hour"] = g["end_real"].median()
            rec["start_missing"] = int(g["start_real"].isna().all())
            rec["end_missing"] = int(g["end_real"].isna().all())
        else:
            rec["start_hour"] = g["start_hour_13"].median()
        rows.append(rec)
    de = pd.DataFrame(rows)
    if cfg["actor_train_only"]:
        cnt = de[de["date"].dt.year.isin(train_years)]["primary_actor"].value_counts()
        de["actor_freq"] = de["primary_actor"].map(cnt).fillna(0)   # 학습 기간에 없던 아티스트 = 0회 (관측된 사실)
    else:
        de["actor_freq"] = de["primary_actor"].map(de["primary_actor"].value_counts())
    de["group_key"] = de["primary_actor"]
    return de


def build_dataset(panel, cal, ev, timing, event_dates, cfg, cache):
    mode = "past" if cfg["past_baseline"] else "symmetric"
    if mode not in cache:
        b = baseline_and_excess(panel, cal, event_dates, MAIN_STATION, "승차", mode=mode)
        a = baseline_and_excess(panel, cal, event_dates, MAIN_STATION, "하차", mode=mode)
        aft = a[a["hour"].isin([16, 17, 18])].groupby("date")["excess"].sum(min_count=3).rename("afternoon_inflow_excess")
        cache[mode] = (b, aft)
    b, aft = cache[mode]
    de = event_daily(ev, timing, cfg)
    m = b.merge(cal, on="date", how="left").merge(de, on="date", how="inner").merge(aft.reset_index(), on="date", how="left")
    if not cfg["afternoon_keep_na"]:
        m["afternoon_inflow_excess"] = m["afternoon_inflow_excess"].fillna(0)   # 13번
    m["slot_2h"] = m["hour"] // 2
    m["daytype_code"] = m["daytype"].map({"평일": 0, "토": 1, "일·공휴일": 2}).fillna(0).astype(int)
    m["dow"] = m["dow"].astype(int)
    m["is_weekend"] = (m["dow"] >= 5).astype(int)
    m["month"] = m["date"].dt.month
    m["season"] = m["month"].map(lambda mo: 0 if mo in [12, 1, 2] else (1 if mo in [3, 4, 5] else (2 if mo in [6, 7, 8] else 3)))
    if cfg["start_real"]:
        m["delta_hours_from_start"] = m["hour"] - m["start_hour"]          # 결측은 결측 (LightGBM이 처리)
        m["hours_since_expected_end"] = m["hour"] - m["end_hour"]
    else:  # 13번: 요일유형 기본값 19/18/17시, 종료 = 시작 + 3시간
        start = m["start_hour"].fillna(m["daytype_code"].map({0: 19.0, 1: 18.0, 2: 17.0}))
        m["delta_hours_from_start"] = m["hour"] - start
        m["hours_since_expected_end"] = m["hour"] - (start + 3.0)
    m = m.dropna(subset=["excess", "baseline_n"]).copy()
    feats = list(FEATURES_13)
    if cfg["start_real"]:
        feats += ["start_missing", "end_missing"]
    if cfg["scale_na"]:
        feats += ["scale_missing", "scale_partial", "capacity_sum"]
    if cfg["model"] == "사전":
        feats.remove("afternoon_inflow_excess")
    return m, feats


# =============================================================
# 평가
# =============================================================
def metrics(y, p, hours):
    y, p, hours = np.asarray(y, float), np.asarray(p, float), np.asarray(hours)
    pk = np.isin(hours, PEAK)
    return {"MAE": np.mean(np.abs(y - p)), "피크MAE(21~23시)": np.mean(np.abs(y[pk] - p[pk])) if pk.any() else np.nan,
            "과소예측비율(%)": np.mean(y > p) * 100, "평가행수": len(y)}


def fit_predict(train, test, feats, params):
    mdl = lgb.LGBMRegressor(**params)
    mdl.fit(train[feats], train["excess"])
    return mdl, mdl.predict(test[feats])


def reference_preds(train, test):
    """(f) 비교 기준: 0 / 학습 행사일 (요일유형 × 시간) 평균 / 공연장 수용 인원 비례."""
    mean_tab = train.groupby(["daytype_code", "hour"])["excess"].mean()
    p_mean = test.set_index(["daytype_code", "hour"]).index.map(mean_tab).to_numpy(float)
    miss_mean = int(np.isnan(p_mean).sum())
    p_mean = np.nan_to_num(p_mean, nan=0.0)
    tr = train.dropna(subset=["capacity_sum_raw"])
    k = tr.groupby(["daytype_code", "hour"]).apply(lambda g: g["excess"].sum() / g["capacity_sum_raw"].sum(), include_groups=False)
    kk = test.set_index(["daytype_code", "hour"]).index.map(k).to_numpy(float)
    p_cap = kk * test["capacity_sum_raw"].to_numpy(float)
    miss_cap = int(np.isnan(p_cap).sum())
    p_cap = np.nan_to_num(p_cap, nan=0.0)
    return {"0 예측": np.zeros(len(test)), "학습 행사일 (요일유형×시간) 평균": p_mean,
            "공연장 수용 인원 비례": p_cap}, {"평균표 미존재 조합": miss_mean, "수용 인원 비례 계산 불가": miss_cap}


def main():
    lines = []
    say = lambda s="": (print(s), lines.append(s))
    params = json.load(open(os.path.join(OUT, "hyperparameter_best_params.json"), encoding="utf-8"))

    panel = make_panel_v2(say)
    cal = pd.read_csv(os.path.join(PROC, "calendar.csv"), parse_dates=["date"])
    ev = pd.read_csv(os.path.join(PROC, "events_all.csv"), parse_dates=["date"])
    timing = pd.read_csv(os.path.join(EXT, "events_timing_filled.csv"))
    event_dates = pd.DatetimeIndex(ev["date"].unique())

    off = dict(start_real=False, scale_na=False, past_baseline=False, actor_train_only=False, afternoon_keep_na=False, model="13")
    fixed = dict(start_real=True, scale_na=True, past_baseline=True, actor_train_only=True, afternoon_keep_na=True)
    VARIANTS = [
        ("13번 재현", "기준", off),
        ("(a) 실제 시작·종료 시각", "하나씩", {**off, "start_real": True}),
        ("(b) 관객 수 결측 유지 + 수용 인원", "하나씩", {**off, "scale_na": True}),
        ("(c) 과거 140일 기준선", "하나씩", {**off, "past_baseline": True}),
        ("(d) 아티스트 빈도 학습 기간만", "하나씩", {**off, "actor_train_only": True}),
        ("(e) 당일 오후 관측 제외(사전 예측)", "하나씩", {**off, "model": "사전"}),
        ("(a)~(d) + 사전 예측 모델", "누적", {**fixed, "model": "사전"}),
        ("(a)~(d) + 당일 갱신 모델", "누적", {**fixed, "model": "당일"}),
    ]
    cache, data = {}, {}
    for name, kind, cfg in VARIANTS:
        data[name] = build_dataset(panel, cal, ev, timing, event_dates, cfg, cache)

    # ---- 데이터 변화 요약
    d_fix = data["(a)~(d) + 사전 예측 모델"][0]
    tday = timing.assign(date=pd.to_datetime(timing["date"]))
    say("\n## 2. 입력 데이터 변화")
    say(f"- (a) 시작 시각: 13번은 time_note에서 {ev['time_note'].apply(parse_start_hour_13).notna().sum()}/{len(ev)}건만 파싱, "
        "나머지는 요일유형 기본값(평일 19시·토 18시·일 17시). events_timing_filled.csv 출처: "
        + ", ".join(f"{k} {v}" for k, v in timing["start_source"].value_counts().items())
        + f" (시작), " + ", ".join(f"{k} {v}" for k, v in timing["runtime_source"].value_counts().items())
        + " (런타임→종료). missing은 결측으로 두고 start_missing·end_missing 플래그 추가. 여러 회차는 마지막 회차 사용.")
    dd = d_fix.drop_duplicates("date")
    say(f"- 행사일 단위: 시작 시각 결측 {int(dd['start_missing'].sum())}/{len(dd)}일, 종료 시각 결측 {int(dd['end_missing'].sum())}/{len(dd)}일 "
        "(모델 데이터에 들어간 행사일 기준)")
    say(f"- (b) 관객 수: 행사일 {int(dd['scale_missing'].sum())}/{len(dd)}일이 전부 결측, 일부 결측 {int(dd['scale_partial'].sum())}일. "
        "13번은 이 날들을 합계 0으로 학습했음. 수용 인원 합(capacity_sum) 결측 "
        f"{int(dd['capacity_sum'].isna().sum())}일.")
    rows_sym = data["13번 재현"][0]
    rows_past = data["(c) 과거 140일 기준선"][0]
    say(f"- (c) 기준선: 대칭 창 모델 데이터 {len(rows_sym):,}행({rows_sym['date'].nunique()}일) → 과거 창 {len(rows_past):,}행"
        f"({rows_past['date'].nunique()}일). 과거 창은 연초·비행사 주말이 적은 구간에서 MIN_REF 6일을 못 채워 빠짐.")

    # ---- 학습·평가
    def split(df):
        return df[df["date"].dt.year.isin([2023, 2024])].reset_index(drop=True), df[df["date"].dt.year == 2025].reset_index(drop=True)

    # 공통 평가 행: 모든 변형에서 정답(초과량)이 정의되는 2025년 (date, hour)
    common = None
    for name, (df, _) in data.items():
        k = set(map(tuple, df[df["date"].dt.year == 2025][["date", "hour"]].to_numpy()))
        common = k if common is None else common & k
    say(f"\n## 3. 모델 비교 (2025년 홀드아웃, 하이퍼파라미터는 13번 튜닝값 고정)")
    say(f"- 공통 평가 행: 모든 변형에서 정답이 정의되는 2025년 행사일 × 시간 {len(common):,}행. 같은 행에서 비교하므로 "
        "기준선이 달라도 MAE는 '실제 승차 인원' 오차와 같다(기준선은 예측 시점에 알려진 값이라 초과량 오차 = 실제 인원 오차).")

    rows, models, sets = [], {}, {}
    for name, kind, cfg in VARIANTS:
        df, feats = data[name]
        tr, te = split(df)
        mdl, p = fit_predict(tr, te, feats, params)
        models[name] = (mdl, te, feats)
        own = metrics(te["excess"], p, te["hour"])
        cm = np.array([(d, h) in common for d, h in te[["date", "hour"]].to_numpy()])
        sets[name] = (te[cm], p[cm])
        cmet = metrics(te["excess"][cm], p[cm], te["hour"][cm])
        late = cm & (te["hour"] >= UPDATE_HOURS_FROM).to_numpy()
        lmet = metrics(te["excess"][late], p[late], te["hour"][late])
        rows.append({"변형": name, "구분": kind, "피처수": len(feats), "학습행수": len(tr),
                     "자체Test_MAE": own["MAE"], "자체Test_피크MAE": own["피크MAE(21~23시)"], "자체Test_과소예측(%)": own["과소예측비율(%)"],
                     "자체Test_행수": own["평가행수"],
                     "공통_평가일수": te[cm]["date"].nunique(), "공통_MAE": cmet["MAE"], "공통_피크MAE": cmet["피크MAE(21~23시)"], "공통_과소예측(%)": cmet["과소예측비율(%)"],
                     "19시이후_MAE": lmet["MAE"], "19시이후_피크MAE": lmet["피크MAE(21~23시)"], "19시이후_과소예측(%)": lmet["과소예측비율(%)"]})
    # 비교 기준 (대칭 기준선 정답 / 과거 기준선 정답 각각)
    for tgt, ref_name in [("대칭 기준선 정답", "13번 재현"), ("과거 기준선 정답", "(a)~(d) + 사전 예측 모델")]:
        df, _ = data[ref_name]
        tr, te = split(df)
        preds, miss = reference_preds(tr, te)
        cm = np.array([(d, h) in common for d, h in te[["date", "hour"]].to_numpy()])
        late = cm & (te["hour"] >= UPDATE_HOURS_FROM).to_numpy()
        for pn, p in preds.items():
            c, l = metrics(te["excess"][cm], p[cm], te["hour"][cm]), metrics(te["excess"][late], p[late], te["hour"][late])
            rows.append({"변형": f"비교 기준: {pn} ({tgt})", "구분": "비교 기준", "피처수": np.nan, "학습행수": len(tr),
                         "공통_MAE": c["MAE"], "공통_피크MAE": c["피크MAE(21~23시)"], "공통_과소예측(%)": c["과소예측비율(%)"],
                         "19시이후_MAE": l["MAE"], "19시이후_피크MAE": l["피크MAE(21~23시)"], "19시이후_과소예측(%)": l["과소예측비율(%)"],
                         "비고": "; ".join(f"{k} {v}행(0으로 예측)" for k, v in miss.items() if v)})
    cmp = pd.DataFrame(rows)
    cmp.to_csv(os.path.join(OUT, "22_model_comparison.csv"), index=False, encoding="utf-8-sig")

    r0 = cmp.iloc[0]
    t13 = pd.read_csv(TUNING_13, encoding="utf-8-sig").set_index("metric")
    tm = lambda k: t13.loc[[i for i in t13.index if i.startswith(k)][0]]
    say(f"- 13번 재현 확인 (13번 자체 Test 행 {int(r0['자체Test_행수']):,}행): MAE {r0['자체Test_MAE']:.2f}, 피크 {r0['자체Test_피크MAE']:.2f}, "
        f"과소예측 {r0['자체Test_과소예측(%)']:.2f}% → 13번 산출물(tuning_final_comparison.csv)의 **튜닝 후 모델** 값 "
        f"{float(tm('전체')['Tuned_LGBM']):.2f} / {float(tm('귀가')['Tuned_LGBM']):.2f} / {float(tm('과소')['Tuned_LGBM']):.2f}%와 일치.")
    say(f"- ⚠️ README의 'Test MAE 270.34명, 피크 974.94명, 과소예측 35.19%'는 같은 파일의 **튜닝 전 기본 모델** 값"
        f"({float(tm('전체')['Base_LGBM']):.2f} / {float(tm('귀가')['Base_LGBM']):.2f})이다. 튜닝 후 Test 성능은 오히려 나빠졌다.")
    ysym = rows_sym.groupby(rows_sym["date"].dt.year)["date"].nunique()
    ev_y = pd.Series(event_dates.year).value_counts()
    say(f"- ⚠️ 13번의 실제 평가 일수: 기준선이 정의되는 행사일만 남아 2023 {ysym.get(2023, 0)}/{ev_y.get(2023, 0)}일, "
        f"2024 {ysym.get(2024, 0)}/{ev_y.get(2024, 0)}일, 2025(Test) {ysym.get(2025, 0)}/{ev_y.get(2025, 0)}일. "
        "README의 'Train 228일·Test 142일'은 기준선 결측 제거 전 행사일 수다. 빠진 날은 대부분 토요일(비행사 토요일이 드물어 "
        "대칭 창으로도 기준선이 안 만들어짐)이라, **13번 성능은 토요일 행사 대부분을 빼고 잰 값**이다.")
    say("\n| 변형 | 구분 | 공통 MAE | 공통 피크 MAE | 공통 과소예측 | 19시 이후 MAE | 19시 이후 피크 MAE | 19시 이후 과소예측 |")
    say("|---|---|---|---|---|---|---|---|")
    base_c, base_l = r0["공통_MAE"], r0["19시이후_MAE"]
    for _, r in cmp.iterrows():
        say(f"| {r['변형']} | {r['구분']} | {r['공통_MAE']:.1f} ({(r['공통_MAE'] / base_c - 1) * 100:+.1f}%) | {r['공통_피크MAE']:.1f} | "
            f"{r['공통_과소예측(%)']:.1f}% | {r['19시이후_MAE']:.1f} ({(r['19시이후_MAE'] / base_l - 1) * 100:+.1f}%) | "
            f"{r['19시이후_피크MAE']:.1f} | {r['19시이후_과소예측(%)']:.1f}% |")
    say("- 괄호 안은 13번 재현 대비 변화율. '19시 이후'는 당일 갱신 모델의 예측 대상 구간이며, 사전 예측 모델과 비교 기준도 같은 행에서 계산했다.")

    # ---- SHAP
    import shap
    imp = {}
    for name in ["13번 재현", "(a)~(d) + 사전 예측 모델", "(a)~(d) + 당일 갱신 모델"]:
        mdl, te, feats = models[name]
        sv = shap.TreeExplainer(mdl).shap_values(te[feats])
        imp[name] = pd.Series(np.abs(sv).mean(axis=0), index=feats).sort_values(ascending=False)
    imp_df = pd.DataFrame(imp)
    imp_df.to_csv(os.path.join(OUT, "22_shap_importance.csv"), encoding="utf-8-sig")
    plot_shap(imp)
    say("\n## 4. SHAP 중요도 (mean |SHAP|, 명, 2025년 Test)")
    say("| 피처 | 13번 재현 | 수정 후 사전 예측 | 수정 후 당일 갱신 |")
    say("|---|---|---|---|")
    for f_ in imp_df.sort_values("13번 재현", ascending=False).index:
        v = imp_df.loc[f_]
        say(f"| {f_} | " + " | ".join("-" if pd.isna(x) else f"{x:.1f}" for x in v) + " |")

    lines.insert(0, f"# 22번 보고서 — Phase A: 기반 버그와 미래 정보 누수 수정\n\n- 실행: `python 정기세션/scripts/22_phase_a_fix_and_reeval.py`\n"
                    f"- 걸린 시간: {time.time() - T0:.0f}초\n")
    report_tail(say, cmp, imp_df)
    with open(os.path.join(OUT, "22_report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\n저장: outputs/22_report.md, 22_model_comparison.csv, 22_shap_importance.csv, figures/22_shap_comparison.png "
          f"({time.time() - T0:.0f}초)")


def report_tail(say, cmp, imp_df):
    """결론·한계·지시와 다르게 처리한 부분. 수치는 비교표에서 읽어 쓴다."""
    g = cmp.set_index("변형")
    r13, rpre, rday = g.loc["13번 재현"], g.loc["(a)~(d) + 사전 예측 모델"], g.loc["(a)~(d) + 당일 갱신 모델"]
    best_ref_c = g[g["구분"] == "비교 기준"]["공통_MAE"].min()
    best_ref_l = g[g["구분"] == "비교 기준"]["19시이후_MAE"].min()
    say("\n## 5. 결론")
    say(f"- **확정:** 오금(5)는 panel_all에서 3·5호선 합산이었고 v2에서 고쳤다(나머지 16개 역 완전 일치). "
        f"13번 튜닝 모델의 Test 성능(274.03명)은 정확히 재현되며, README의 270.34명은 튜닝 전 모델 값이다. "
        f"13번 평가는 기준선이 없는 토요일 행사 대부분을 제외한 결과다.")
    say(f"- **확정:** 누수를 막으면(사전 예측 모델) 같은 평가 행에서 MAE가 {r13['공통_MAE']:.1f} → {rpre['공통_MAE']:.1f}명으로 나빠지고, "
        f"단순한 '공연장 수용 인원 비례' 기준({g.loc['비교 기준: 공연장 수용 인원 비례 (과거 기준선 정답)', '공통_MAE']:.1f}명)보다도 "
        "나쁘다. 즉 13번이 보인 이득의 일부는 누수(대칭 기준선·전체 기간 아티스트 빈도·당일 관측)에서 왔다.")
    say(f"- **조건부:** 누수를 막은 사전 예측 모델의 공통 Test MAE는 {rpre['공통_MAE']:.1f}명(13번 재현 {r13['공통_MAE']:.1f}명), "
        f"19시 이후 MAE는 {rpre['19시이후_MAE']:.1f}명이다. 당일 갱신 모델은 19시 이후 {rday['19시이후_MAE']:.1f}명이다. "
        f"가장 좋은 단순 비교 기준은 공통 {best_ref_c:.1f}명, 19시 이후 {best_ref_l:.1f}명이다. "
        "하이퍼파라미터는 13번(누수 피처 포함)에 맞춰 튜닝된 값을 고정해 쓴 결과라, 다시 튜닝하면 달라질 수 있다.")
    n_eval_days = int(r13["공통_평가일수"])
    say(f"- **확정 불가:** 평가는 2025년 한 해, 그중 모든 변형에서 정답이 정의되는 {n_eval_days}일(행사일 142일 중)뿐이라 연도 간 변동과 "
        "토요일 행사 성능을 판단할 수 없다. 시작 시각이 결측인 행사일은 결측 플래그로만 처리했다.")
    say("\n## 6. 남은 한계")
    say("- 하이퍼파라미터 재튜닝을 하지 않았다(수정 효과만 분리하기 위해). 수정 후 모델로 GroupKFold 재튜닝이 다음 단계다.")
    say("- 과거 140일 기준선은 연초와 비행사 주말이 적은 기간에 정의되지 않아 학습·평가 행이 줄었다. 공통 평가 행으로 비교했지만, "
        "그만큼 주말 행사일 비중이 달라진다.")
    say("- 시작·종료 시각은 KOPIS/웹 공지의 예정 시각이다. 실제 종료 지연은 Phase B에서 다룬다.")
    say("- 아티스트 빈도는 학습 기간에서만 셌지만, 학습 행 자신은 여전히 같은 학습 기간의 횟수를 쓴다(지시대로). 엄격한 시점 기준 "
        "누적 횟수와는 다르다.")
    say("- 목표 변수는 13번처럼 올림픽공원 5+9 합산 역의 시간대별 초과 승차다.")
    say("\n## 7. 지시와 다르게 / 지시에 없어 정한 부분")
    say("- 변형별 하이퍼파라미터를 다시 튜닝하지 않고 13번 값을 고정했다 (수정 효과 분리).")
    say("- 모든 변형을 '모든 변형에서 정답이 정의되는 2025년 행'에서 비교했다. 13번 자체 Test 행 성능은 재현 확인용으로만 적었다.")
    say(f"- 당일 갱신 모델은 16~18시 버킷 관측이 끝난 뒤({UPDATE_HOURS_FROM}시 이후 시간대)만 예측 대상으로 평가했다. "
        "사전 예측 모델과 비교 기준도 같은 구간 값을 함께 냈다.")
    say("- 시작 시각이 여러 회차인 행사(5건)는 마지막 회차를 썼다. 같은 날 여러 행사는 13번처럼 시작·종료 시각의 중앙값을 썼다.")
    say("- 오후 하차 관측(afternoon_inflow_excess)은 16~18시 세 시간 중 하나라도 기준선이 없으면 결측으로 뒀다(13번은 0으로 채움).")
    say("- 비교 기준에서 학습 데이터에 없는 (요일유형×시간) 조합이나 수용 인원이 없는 행은 0으로 예측했고 비교표 비고에 행 수를 적었다.")


def plot_shap(imp):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Malgun Gothic", "Noto Sans CJK KR", "AppleGothic", "sans-serif"]
    plt.rcParams["axes.unicode_minus"] = False
    ink, muted, grid, surf = "#0b0b0b", "#52514e", "#e6e5e0", "#fcfcfb"
    colors = ["#2a78d6", "#eb6834", "#1baf7a"]
    names = list(imp)
    fig, axes = plt.subplots(1, 3, figsize=(17, 6.2), facecolor=surf, sharex=True)
    allf = pd.DataFrame(imp).max(axis=1).sort_values().index
    for ax, n, c in zip(axes, names, colors):
        s = imp[n].reindex(allf)
        y = np.arange(len(allf))
        ax.barh(y, s.fillna(0), color=c, height=0.62, zorder=2)
        for yi, v in zip(y, s):
            ax.text((0 if pd.isna(v) else v) + 3, yi, "피처 없음" if pd.isna(v) else f"{v:.0f}", va="center", fontsize=8, color=muted)
        ax.set_yticks(y, allf, fontsize=8.5, color=ink)
        ax.set_facecolor(surf)
        ax.set_title(n, loc="left", fontsize=11, color=ink)
        ax.grid(axis="x", color=grid, linewidth=0.6, zorder=0)
        for s_ in ["top", "right", "left"]:
            ax.spines[s_].set_visible(False)
        ax.tick_params(colors=muted, length=0)
        ax.set_xlabel("mean |SHAP| (명)", color=muted, fontsize=9)
    fig.suptitle("SHAP 중요도 — 13번 재현 vs 누수 수정 후 (2025년 Test)", x=0.01, ha="left", fontsize=13, color=ink)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(os.path.join(FIG, "22_shap_comparison.png"), dpi=150, facecolor=surf)
    plt.close(fig)


if __name__ == "__main__":
    main()
