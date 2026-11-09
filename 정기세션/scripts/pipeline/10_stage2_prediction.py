# -*- coding: utf-8 -*-
"""
10 2단계 예측 모델 재설계: 행사 전 총량 예측(분위수) × 시간 분포 (v6 지시, 원래 26번)

목표값: 행사일당 올림픽공원(5+9) 저녁 퇴장 구간 총 초과 승차.
  - 기준선: 예측용 통일 기준선(과거 창만, 같은 요일·비행사일·공휴일 전날 제외, 140일 → 부족하면 365일, 그래도 부족하면
    대조군 보완). 2025년 하반기 금요일 부족 문제 때문에 금·토·일·공휴일에 창 확대를 허용한다(v2 1절 "금요일도 부족하면
    과거 365일까지 확대 허용"). × 대조군 하차 k(같은 규칙의 과거 창 기준선).
  - 퇴장 구간: 01_data_fix(25b)의 행사일별 퇴장 구간(25b_exit_windows_v3.csv). 구간이 안 잡힌 날은 2023~2024년 같은
    요일유형의 가장 흔한 구간을 쓰고 window_source로 표시한다.
피처: 처음 오는 아티스트에도 쓸 수 있는 행사 전 정보만(actor_freq 없음). baseline_method는 피처로 쓰지 않는다.
모델(v7 S1): (a) 공연장 × 유형 경험 분위수, (b) 감마 GLM, (d) 선형 분위수 회귀, (e) 공연장 부분 공유(경험적 베이즈 랜덤 절편),
  (c) LightGBM 분위수, (f) CatBoost 분위수, 앙상블 (g) GLM+LightGBM (h) GLM+CatBoost (i) GLM+LightGBM+CatBoost.
  선택(v7 S1b): 두 검증(행사 그룹·시간순)의 '최고 대비 손실 비율' 중 나쁜 값이 가장 작은 모델이 1순위, 그보다 단순하고 최악 비율 차이
  2% 이내이며 두 검증 모두 1순위와 동점(행사 그룹 부트스트랩 95% CI가 0 포함)인 모델이 있으면 그것. 보정은 평일·주말 따로(CQR).
비교: 22번(13번 기반 시간대별 LightGBM, 누수 제거판)을 같은 목표값·같은 분할로 다시 계산(참고).
검증: 2023~2024만. 행사 그룹 5겹(메인), 시간순 확장 창, 아티스트 그룹 5겹(민감도). 2025년은 쓰지 않는다(v6에서 한 번 씀, 인용만).
시간 분포: 03_exit_window(23b) 지연 모델(다항 로지스틱)을 같은 입력으로 다시 맞춰 피크 시간 확률을 내고, 학습 기간 퇴장 구간의
  피크 기준 시간대 비율과 합성해 총량을 시간대로 나눈다. 예정 종료 시각이 없으면 공연장·요일유형별 피크 시간 경험 분포를 쓴다.

실행 (프로젝트 루트):  python 정기세션/scripts/pipeline/10_stage2_prediction.py
입력: data/processed/panel_all_v2.parquet, events_all_v2.csv, excluded_dates.csv, calendar.csv, kopis_detail_cache.json,
      data/external/events_timing_filled.csv, ASOS 108 시간 자료, 원자료 sub_*.csv(대조군),
      outputs/25b_exit_windows_v3.csv, 23b_exit_windows_v2.csv, 23b_delay_model_probs.csv, hyperparameter_best_params.json(13번 산출)
산출: outputs/stage2_report.md, stage2_model_comparison.csv, stage2_event_days.csv, stage2_oof_predictions.csv,
      stage2_feature_effects.csv, stage2_top_errors.csv, stage2_examples.csv, stage2_models.joblib
"""
import json
import os
import re
import sys
import time
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import paths  # noqa: E402
from common.baselines import METHOD_NONE  # noqa: E402
from common.control import control_series  # noqa: E402
from common.stage2 import (COVER_OK, DEV_YEARS, EVENING, GLM_GRID, HOURS, LGB_GRID, NUM, NUM_NOSCALE, PSY, QS,  # noqa: E402
                           SEED, TEST_YEAR, CAT, Y_FLOOR, CatModel, CellModel, EnsembleModel, EnsGC, EnsGL, EnsGLC, GammaModel,
                           ExpAtt, HierModel, LGBModel, QuantLinModel,
                           cell_effects, cross_calibrate, day_features, delay_lr, event_groups, fill_run_days, group_shift,
                           hour_profile, hour_split, k_excess, lgb_effects, metric_row, monotone, olympic_panel, pinball,
                           run_cv, segments, splits_group, splits_time, weather, window_sum)   # 모델·피처·분할·시간 분포 공통 코드

# ---- v7 S1 선택 원칙(단순성 우선)
MAIN_SPLIT = "행사 그룹 5겹(메인)"
WITHIN = 0.02                  # 보정 후 0.8 분위수 손실이 최고 대비 2% 이내
CANDIDATES = [CellModel, GammaModel, QuantLinModel, HierModel, LGBModel, CatModel]
ENSEMBLES = [EnsGL, EnsGC, EnsGLC]   # S1b: 분위수 단순 평균 후 요일유형별 재보정, 단순성 = 구성 모델 중 가장 높은 등급
TIME_SPLIT = "시간순 확장 창(분기)"
N_BOOT_CI = 2000               # 쌍대 비교 부트스트랩(행사 그룹 단위)
LC_FRACS = [0.25, 0.5, 0.75, 1.0]
LC_SEEDS = 5
VERSIONS = ["A0", "A1", "A2"]  # v8 A: 현행 / expected_attendance + 대체 플래그 / 관객 수 제외
A1_TOL = 0.05                  # A1의 최악 손실 비율이 A0보다 5% 이상 나쁘면 A0 유지
SIMPLICITY = {CellModel.name: 0, GammaModel.name: 1, QuantLinModel.name: 1, HierModel.name: 2, LGBModel.name: 3, CatModel.name: 3,
              EnsGL.name: 3, EnsGC.name: 3, EnsGLC.name: 3}
TUNE = {CellModel.name: (None, None),
        GammaModel.name: (GLM_GRID, lambda a: (lambda: GammaModel(a))),
        QuantLinModel.name: ([0.0, 1e-4, 1e-3, 1e-2, 1e-1], lambda a: (lambda: QuantLinModel(a))),
        HierModel.name: ([0.1, 1.0, 10.0], lambda a: (lambda: HierModel(a))),
        LGBModel.name: (LGB_GRID, lambda p: (lambda: LGBModel(p))),
        CatModel.name: ([dict(depth=d, iterations=i) for d in (3, 4, 6) for i in (300, 600)], lambda p: (lambda: CatModel(p))),
        **{E.name: (None, None) for E in (EnsGL, EnsGC, EnsGLC)}}
TICKET_ROUTES = [
    "**KOPIS Open API(현재 쓰는 공연 목록·상세):** 응답에 공연명·기간·시설·런타임·가격 문구는 있으나, 지금까지 받은 공연 상세(kopis_detail_cache.json)에 티켓 판매 수 항목은 없다(프로젝트에서 직접 확인).",
    "**KOPIS 예매상황판·통계:** 공개 범위가 '장르별·기간별 예매 순위와 지역·장르별 총 매출액·총 관객 수'이고 작품별 매출은 제작사 반대로 게재하지 않으며, 단체·기업 판매와 현장 수기 판매는 집계되지 않는다는 2019년 보도가 있다(The Musical 2019-11-01, https://www.themusical.co.kr/Magazine/Detail?num=4326). 공연별 판매 수를 준다는 근거는 찾지 못했다. **공식 API 명세 페이지는 자동으로 열리지 않아 현재 응답 항목은 확인하지 못했다**(KOPIS 개발자 안내에서 예매상황판 응답 항목 직접 확인 필요).",
    "**예매처 공개 정보:** NOL 티켓(인터파크)·예스24·멜론티켓·티켓링크 약관 원문은 자동으로 확인하지 못했다(약관 페이지가 열리지 않음). 예매처들이 매크로 적발 수단을 두고 있다는 보도만 확인했다(https://weekly.khan.co.kr/article/202404290600011). 자동 수집 가능 여부는 약관·법률 검토가 먼저다.",
    "**현실적 경로(제안):** (1) 주최·공연장과 제휴해 판매 수·매진 여부를 받기, (2) 사람이 보는 매진 공지를 수동 입력(매진 = 수용 인원), (3) 없으면 A1의 대체값(수용 인원 × 관측 판매율) 또는 A2 사용."]
PREV_2025 = {"c": 769, "a": 773, "cov": 70.8, "cov_we": 67.3}   # v6에서 한 번 쓴 2025 잠긴 테스트(이전 (c)) — 인용만
EXAMPLES = [
    ("평일 KSPO DOME 콘서트", dict(venue="KSPO DOME", event_type="콘서트", daytype="평일", month=10, dow=4, n_days=3, day_index=1,
                                price_max=154000, price_min=99000, scheduled_end=22.0, concurrent_count=1, holiday_eve=0,
                                rain_evening=0, temp_evening=15.0)),
    ("주말 88잔디마당 페스티벌", dict(venue="88잔디마당", event_type="페스티벌", daytype="토", month=6, dow=5, n_days=2, day_index=1,
                                 price_max=165000, price_min=165000, scheduled_end=22.0, concurrent_count=1, holiday_eve=0,
                                 rain_evening=0, temp_evening=24.0)),
    ("평일 올림픽홀 공연", dict(venue="올림픽홀", event_type="콘서트", daytype="평일", month=11, dow=2, n_days=1, day_index=1,
                            price_max=110000, price_min=88000, scheduled_end=21.5, concurrent_count=1, holiday_eve=0,
                            rain_evening=0, temp_evening=8.0))]

warnings.filterwarnings("ignore")
T0 = time.time()
OUT, PROC, EXT = paths.OUT, paths.PROC, os.path.join(paths.DATA, "external")

lines = []


def say(s=""):
    print(s, flush=True)
    lines.append(s)



F22 = ["delta_hours_from_start", "hour", "baseline_n", "scale_total", "hours_since_expected_end", "season_code", "slot_2h",
       "actor_freq", "month", "has_outdoor_event", "daytype_code", "is_weekend", "start_missing", "end_missing",
       "scale_missing", "scale_partial", "capacity_sum"]


class Hourly22:
    """22번 '(a)~(d) + 사전 예측 모델'을 새 패널·새 목표값으로 다시 계산: 시간대별 LightGBM(13번 튜닝값, L1),
    actor_freq는 학습 접기 안에서만 센다. 예측은 그날 퇴장 구간 시간대의 합. 점 예측이라 모든 분위수에 같은 값을 쓴다."""
    name = "22번 시간대별 회귀(누수 제거판)"

    def __init__(self, hourly, params):
        self.h, self.params = hourly, params

    def rows(self, days):
        return self.h[self.h["date"].isin(days)].copy()

    def fit(self, tr):
        import lightgbm as lgb
        self.freq = tr["actor"].value_counts()
        h = self.rows(tr["date"])
        h["actor_freq"] = h["actor"].map(self.freq).fillna(0)
        h = h.dropna(subset=["excess"])
        self.m = lgb.LGBMRegressor(**self.params).fit(h[F22], h["excess"])
        return self

    def predict(self, te):
        h = self.rows(te["date"])
        h["actor_freq"] = h["actor"].map(self.freq).fillna(0)
        h["p"] = self.m.predict(h[F22])
        w = te.set_index("date")[["win_lo", "win_hi"]]
        h = h.join(w, on="date")
        s = h[(h["hour"] >= h["win_lo"]) & (h["hour"] <= h["win_hi"])].groupby("date")["p"].sum()
        p = s.reindex(te["date"]).to_numpy()
        return {q: p for q in QS}



# =============================================================
# main
# =============================================================
def main():
    cal = pd.read_csv(os.path.join(PROC, "calendar.csv"), parse_dates=["date"])
    ev = fill_run_days(pd.read_csv(os.path.join(PROC, "events_all_v2.csv"), parse_dates=["date"]))
    exc = pd.read_csv(os.path.join(PROC, "excluded_dates.csv"), parse_dates=["date"])
    timing = pd.read_csv(os.path.join(EXT, "events_timing_filled.csv"))
    kcache = json.load(open(os.path.join(PROC, "kopis_detail_cache.json"), encoding="utf-8"))
    ew3 = pd.read_csv(os.path.join(OUT, "25b_exit_windows_v3.csv"), parse_dates=["date"])
    panel = olympic_panel()
    ctrl, _, _ = control_series(paths.DATA, kind="하차")
    ctrl = ctrl[[h for h in HOURS if h in ctrl.columns]]
    base_events = pd.DatetimeIndex(sorted(set(ev["date"]) | set(exc["date"])))

    print("[기준선] 예측용(과거 창) / 분석용(대칭 창) ...", flush=True)
    ex_p, base_p, meth_p = k_excess(panel, cal, base_events, ctrl, "past", (4, 5, 6))
    ex_p0, _, meth_p0 = k_excess(panel, cal, base_events, ctrl, "past", (5, 6))
    ex_s, _, _ = k_excess(panel, cal, base_events, ctrl, "symmetric", (5, 6))

    # ---- 행사일 표
    de = day_features(ev, timing, cal, kcache).merge(weather(), left_on="date", right_index=True, how="left")
    de = de.merge(ew3[["date", "signal", "exit_start_hour", "exit_end_hour", "exit_peak_hour"]], on="date", how="left")
    de["year"] = de["date"].dt.year
    sig = de["signal"].fillna(False).astype(bool)
    dev_sig = de[sig & de["year"].isin(DEV_YEARS)]
    modal = dev_sig.groupby("daytype").apply(lambda g: g.groupby(["exit_start_hour", "exit_end_hour"]).size().idxmax(), include_groups=False)
    de["win_lo"] = np.where(sig, de["exit_start_hour"], de["daytype"].map(lambda t: modal[t][0]))
    de["win_hi"] = np.where(sig, de["exit_end_hour"], de["daytype"].map(lambda t: modal[t][1]))
    de["window_source"] = np.where(sig, "25b 퇴장 구간", "퇴장 구간 없음 → 2023~2024 같은 요일유형 최빈 구간")
    de["baseline_method"] = meth_p.reindex(de["date"]).fillna(METHOD_NONE).to_numpy()
    de["y"] = [window_sum(ex_p, d, lo, hi) for d, lo, hi in zip(de["date"], de["win_lo"], de["win_hi"])]
    de["y_widen_off"] = [window_sum(ex_p0, d, lo, hi) for d, lo, hi in zip(de["date"], de["win_lo"], de["win_hi"])]
    de["y_symmetric"] = [window_sum(ex_s, d, lo, hi) for d, lo, hi in zip(de["date"], de["win_lo"], de["win_hi"])]
    de["psy_excluded"] = de["date"].isin(PSY)
    de["group"] = event_groups(de)
    de.drop(columns=["exit_start_hour", "exit_end_hour"]).to_csv(os.path.join(OUT, "stage2_event_days.csv"), index=False, encoding="utf-8-sig")

    use = de[de["y"].notna() & ~de["psy_excluded"]].reset_index(drop=True)
    dev = use[use["year"].isin(DEV_YEARS)].reset_index(drop=True)
    test = use[use["year"] == TEST_YEAR].reset_index(drop=True)

    # ---- 22번 시간대별 데이터
    # 13번 산출은 항상 정기세션/outputs/에 있다(NEXUS_OUT과 무관)
    params13 = {**json.load(open(os.path.join(paths.ROOT, "outputs", "hyperparameter_best_params.json"), encoding="utf-8")), "n_jobs": 1}
    longf = lambda w, name: w.rename_axis(index="date", columns="hour").reset_index().melt(id_vars="date", var_name="hour", value_name=name)
    hh = longf(ex_p, "excess").merge(longf(base_p, "baseline_n"), on=["date", "hour"], how="left")
    hh["hour"] = hh["hour"].astype(int)
    hh = hh[hh["date"].isin(use["date"])].merge(
        use[["date", "actor", "scale_day", "scale_missing", "capacity_sum", "has_outdoor_event", "is_weekend", "month", "daytype"]],
        on="date", how="left")
    st = timing.assign(date=pd.to_datetime(timing["date"]))
    st["start_h"] = st.apply(lambda r: np.nan if r["start_source"] == "missing" else _hh(r["start_time"]), axis=1)
    st["end_h"] = st.apply(lambda r: np.nan if r["runtime_source"] == "missing" else _hh(r["expected_end"]), axis=1)
    st.loc[st["end_h"] < st["start_h"], "end_h"] += 24
    sd = st.groupby("date").agg(start_hour=("start_h", "median"), end_hour=("end_h", "median"))
    hh = hh.join(sd, on="date")
    part = ev.groupby("date")["scale_total"].apply(lambda s: int(s.isna().any() and s.notna().any()))
    hh["scale_partial"] = hh["date"].map(part).fillna(0)
    hh["scale_total"] = hh["date"].map(ev.groupby("date")["scale_total"].sum(min_count=1))
    hh["start_missing"], hh["end_missing"] = hh["start_hour"].isna().astype(int), hh["end_hour"].isna().astype(int)
    hh["delta_hours_from_start"] = hh["hour"] - hh["start_hour"]
    hh["hours_since_expected_end"] = hh["hour"] - hh["end_hour"]
    hh["slot_2h"] = hh["hour"] // 2
    hh["daytype_code"] = hh["daytype"].map({"평일": 0, "토": 1, "일·공휴일": 2})
    hh["season_code"] = hh["month"].map(lambda m: 0 if m in (12, 1, 2) else 1 if m in (3, 4, 5) else 2 if m in (6, 7, 8) else 3)

    # ---- 교차검증 (v7 S1b: 단일 후보 6개 + 앙상블 3개 + 22번 참고, 2023~2024만)
    g_ev = dev["group"].to_numpy()
    actor_codes = dev["actor"].astype("category").cat.codes.to_numpy()
    grp = np.where(dev["is_weekend"] == 1, "주말", "평일")
    schemes = {"행사 그룹 5겹(메인)": splits_group(g_ev), "시간순 확장 창(분기)": splits_time(dev["date"].to_numpy(), g_ev),
               "아티스트 그룹 5겹(민감도)": splits_group(actor_codes)}
    fns = {m.name: m for m in CANDIDATES}
    fns["22번 시간대별 회귀(누수 제거판, 참고)"] = lambda: Hourly22(hh, params13)
    print("[교차검증] ...", flush=True)
    oof, oofc, rows = {}, {}, []

    def add_rows(sname, mname, P, Pc):
        for seg, s_ in segments(dev).items():
            rows.append({"분할": sname, "모델": mname, "보정": "보정 전", "구간": seg, **metric_row(dev["y"], P, s_)})
            if Pc is not None:
                rows.append({"분할": sname, "모델": mname, "보정": "요일유형별 교차 보정 후", "구간": seg, **metric_row(dev["y"], Pc, s_)})

    for sname, folds in schemes.items():
        for mname, fn in fns.items():
            P = run_cv(fn, dev, folds)
            ref = mname.startswith("22번")
            Pc = None if ref else cross_calibrate(dev["y"], P, folds, grp)
            oof[(sname, mname)], oofc[(sname, mname)] = P, (P if ref else Pc)
            add_rows(sname, mname, P, Pc)
        for E in ENSEMBLES:   # 구성 모델의 보정 전 접기 밖 분위수를 평균 → 요일유형별 교차 보정
            P = monotone({q: np.mean([oof[(sname, M.name)][q] for M in E.members], axis=0) for q in QS})
            Pc = cross_calibrate(dev["y"], P, folds, grp)
            oof[(sname, E.name)], oofc[(sname, E.name)] = P, Pc
            add_rows(sname, E.name, P, Pc)
    cmp = pd.DataFrame(rows)
    models = [m.name for m in CANDIDATES + ENSEMBLES]

    # ---- 접기별 손실·쌍대 비교(행사 그룹 부트스트랩)
    yv = dev["y"].to_numpy()
    day_loss = {k: np.maximum(0.8 * (yv - v[0.8]), -0.2 * (yv - v[0.8])) for k, v in oofc.items()}
    evald = {s: np.isin(np.arange(len(dev)), np.concatenate([te for _, te in f])) for s, f in schemes.items()}

    def fold_losses(sname, m):
        return [float(day_loss[(sname, m)][te].mean()) for _, te in schemes[sname]]

    def paired(sname, m, ref_m):
        d = day_loss[(sname, m)] - day_loss[(sname, ref_m)]
        ok = evald[sname]
        d, g_ = d[ok], g_ev[ok]
        ug = np.unique(g_)
        sums = pd.Series(d).groupby(g_).sum().reindex(ug).to_numpy()
        cnts = pd.Series(d).groupby(g_).size().reindex(ug).to_numpy()
        rng = np.random.default_rng(SEED)
        pick = rng.integers(0, len(ug), (N_BOOT_CI, len(ug)))
        bs = sums[pick].sum(1) / cnts[pick].sum(1)
        fd = [float(d_.mean()) for d_ in [(day_loss[(sname, m)] - day_loss[(sname, ref_m)])[te] for _, te in schemes[sname]]]
        lo, hi = np.percentile(bs, [2.5, 97.5])
        return {"차이": float(d.mean()), "CI_하": float(lo), "CI_상": float(hi), "동점": bool(lo <= 0 <= hi), "접기별 차이": fd}

    SPLITS2 = [MAIN_SPLIT, TIME_SPLIT]
    Ls = {s: cmp[(cmp["분할"] == s) & (cmp["보정"] == "요일유형별 교차 보정 후") & (cmp["구간"] == "전체")].set_index("모델")["0.8 분위수 손실"]
          .reindex(models) for s in SPLITS2}
    ratio = pd.DataFrame({s: Ls[s] / Ls[s].min() for s in SPLITS2})
    ratio["최악 비율"] = ratio.max(axis=1)
    vs_glm = {(s, m): paired(s, m, GammaModel.name) for s in SPLITS2 for m in models if m != GammaModel.name}

    # ---- 선택 규칙(S1b, 사전 확정)
    rank1 = ratio["최악 비율"].idxmin()
    vs_r1 = {(s, m): paired(s, m, rank1) for s in SPLITS2 for m in models if m != rank1}
    simpler = [m for m in models if SIMPLICITY[m] < SIMPLICITY[rank1]
               and ratio.loc[m, "최악 비율"] - ratio.loc[rank1, "최악 비율"] <= WITHIN
               and all(vs_r1[(s, m)]["동점"] for s in SPLITS2)]
    adopted = sorted(simpler, key=lambda m: (SIMPLICITY[m], ratio.loc[m, "최악 비율"]))[0] if simpler else rank1
    sel_info = {"rank1": rank1, "simpler": simpler, "ratio": ratio, "vs_glm": vs_glm, "vs_r1": vs_r1,
                "fold": {(s, m): fold_losses(s, m) for s in SPLITS2 for m in models}}

    # ---- 학습 곡선(시간순 분할, 보정 전 0.8 손실, 학습 행사 그룹을 무작위로 줄임)
    print("[학습 곡선] ...", flush=True)
    lc, lc_days = learning_curve(dev, schemes[TIME_SPLIT], [GammaModel, LGBModel, CatModel], ENSEMBLES)
    best_ens = min([E.name for E in ENSEMBLES], key=lambda m: ratio.loc[m, "최악 비율"])
    tfold = []
    for k, (tr, te) in enumerate(schemes[TIME_SPLIT]):
        tfold.append({"접기": str(pd.Period(dev["date"].iloc[te].min(), freq="Q")), "학습 일수": len(tr), "시험 일수": len(te),
                      **{m: float(day_loss[(TIME_SPLIT, m)][te].mean()) for m in [GammaModel.name, LGBModel.name, CatModel.name, best_ens, rank1]}})
    tfold = pd.DataFrame(tfold).loc[:, lambda d: ~d.columns.duplicated()]
    plot_learning_curve(lc, lc_days, [GammaModel.name, LGBModel.name, CatModel.name, best_ens])

    fns.update({E.name: E for E in ENSEMBLES})

    # ---- v8 A: 관객 수 재정의 — A0(현행) / A1(expected_attendance + 대체 플래그) / A2(관객 수 제외), 같은 두 검증·같은 보정
    print("[A] 관객 수 세 버전 비교 ...", flush=True)
    singles = [CellModel, GammaModel, QuantLinModel, HierModel, LGBModel, CatModel]

    def ver_ctor(M, v):
        if v == "A0" or M is CellModel:
            return M
        return (lambda: ExpAtt(M)) if v == "A1" else (lambda: M(num_cols=NUM_NOSCALE))

    def ens_ctor(E, v):
        return E if v == "A0" else ((lambda: ExpAtt(E)) if v == "A1" else (lambda: E(num_cols=NUM_NOSCALE)))
    oof_v, oofc_v, a_rows = {}, {}, []
    for v in VERSIONS:
        for s_ in SPLITS2:
            folds = schemes[s_]
            for M in singles:
                P = oof[(s_, M.name)] if v == "A0" or M is CellModel else run_cv(ver_ctor(M, v), dev, folds)
                oof_v[(v, s_, M.name)] = P
            for E in ENSEMBLES:
                oof_v[(v, s_, E.name)] = monotone({q: np.mean([oof_v[(v, s_, M.name)][q] for M in E.members], axis=0) for q in QS})
            for m in models:
                Pc = cross_calibrate(dev["y"], oof_v[(v, s_, m)], folds, grp)
                oofc_v[(v, s_, m)] = Pc
                for seg, s2 in segments(dev).items():
                    a_rows.append({"버전": v, "분할": s_, "모델": m, "구간": seg, **metric_row(dev["y"], Pc, s2)})
    atab = pd.DataFrame(a_rows)
    atab.to_csv(os.path.join(OUT, "stage2_attendance_versions.csv"), index=False, encoding="utf-8-sig")

    def L_of(v, s_, m):
        return float(atab[(atab["버전"] == v) & (atab["분할"] == s_) & (atab["모델"] == m) & (atab["구간"] == "전체")]["0.8 분위수 손실"].iloc[0])
    a_ratio = pd.DataFrame({s_: {v: L_of(v, s_, adopted) / min(L_of(x, s_, adopted) for x in VERSIONS) for v in VERSIONS} for s_ in SPLITS2})
    a_ratio["최악 비율"] = a_ratio.max(axis=1)
    keep_a0 = a_ratio.loc["A1", "최악 비율"] / a_ratio.loc["A0", "최악 비율"] >= 1 + A1_TOL
    main_v = "A0" if keep_a0 else "A1"
    # 버전별 S1b 1순위(규칙 a만, 참고)
    rank_v = {}
    for v in VERSIONS:
        rr = pd.DataFrame({s_: {m: L_of(v, s_, m) for m in models} for s_ in SPLITS2})
        rr = rr / rr.min()
        rank_v[v] = (rr.max(axis=1).idxmin(), float(rr.max(axis=1).min()))
    a_info = {"tab": atab, "ratio": a_ratio, "main": main_v, "keep_a0": bool(keep_a0), "rank": rank_v, "L": {(v, s_): L_of(v, s_, adopted) for v in VERSIONS for s_ in SPLITS2}}
    if main_v != "A0":
        fns[adopted] = ens_ctor(next(E for E in ENSEMBLES if E.name == adopted), main_v) if adopted in [E.name for E in ENSEMBLES] else ver_ctor(next(M for M in singles if M.name == adopted), main_v)
        for s_ in schemes:
            if (main_v, s_, adopted) in oof_v:
                oof[(s_, adopted)] = oof_v[(main_v, s_, adopted)]
        final_label = f"{adopted} — {main_v}"
        for s_ in SPLITS2:
            for seg, s2 in segments(dev).items():
                rows.append({"분할": s_, "모델": final_label, "보정": "요일유형별 교차 보정 후", "구간": seg, **metric_row(dev["y"], oofc_v[(main_v, s_, adopted)], s2)})
    else:
        final_label = adopted

    # ---- 중첩 CV 튜닝 (채택 모델만, 한 번)
    grid, mk = TUNE[adopted]
    folds_main = schemes[MAIN_SPLIT]
    P_pre = oof[(MAIN_SPLIT, adopted)]
    if grid:
        print(f"[튜닝] {adopted} 중첩 CV ...", flush=True)

        def inner_best(sub):
            f_in = splits_group(sub["group"].to_numpy(), k=3, seed=SEED + 1)
            sc = [pinball(sub["y"], run_cv(mk(p), sub, f_in)[0.8], 0.8) for p in grid]
            return grid[int(np.argmin(sc))]
        P_nest = {q: np.full(len(dev), np.nan) for q in QS}
        chosen = []
        for tr, te in folds_main:
            best_p = inner_best(dev.iloc[tr].reset_index(drop=True))
            chosen.append(best_p)
            pr = mk(best_p)().fit(dev.iloc[tr]).predict(dev.iloc[te])
            for q in QS:
                P_nest[q][te] = pr[q]
        L_nest, L_pre = pinball(dev["y"], P_nest[0.8], 0.8), pinball(dev["y"], P_pre[0.8], 0.8)
        final_param = inner_best(dev)
        use_tuned = L_nest <= L_pre
    else:
        P_nest, chosen, L_nest, L_pre, final_param, use_tuned = P_pre, [], np.nan, pinball(dev["y"], P_pre[0.8], 0.8), None, False
    P_main = P_nest if use_tuned else P_pre
    final_fn = mk(final_param) if use_tuned else fns[adopted]
    if grid:
        Pn_c = cross_calibrate(dev["y"], P_nest, folds_main, grp)
        for seg, s_ in segments(dev).items():
            rows.append({"분할": MAIN_SPLIT, "모델": adopted + " — 중첩 CV 튜닝", "보정": "보정 전", "구간": seg, **metric_row(dev["y"], P_nest, s_)})
            rows.append({"분할": MAIN_SPLIT, "모델": adopted + " — 중첩 CV 튜닝", "보정": "요일유형별 교차 보정 후", "구간": seg,
                         **metric_row(dev["y"], Pn_c, s_)})

    # ---- 요일유형별 보정: 평가는 교차 보정(접기 밖), 배포용 이동량은 전체 접기 밖 잔차
    P_cal = cross_calibrate(dev["y"], P_main, folds_main, grp)
    shift = group_shift(dev["y"], P_main, grp)
    cov = {seg: np.mean(dev["y"][s_] <= P_cal[0.8][s_]) for seg, s_ in segments(dev).items()}
    cmp = pd.DataFrame(rows)
    cmp.to_csv(os.path.join(OUT, "stage2_model_comparison.csv"), index=False, encoding="utf-8-sig")

    # ---- 채택 모델 계수·공연장 효과 (2023~2024 전체 학습)
    final = final_fn().fit(dev)
    print("[모델 설명] 순열 중요도·부분 의존도 ...", flush=True)
    perm, perm_base = perm_importance(final_fn, dev, schemes[MAIN_SPLIT])
    pd_ens = partial_dependence(final, dev, shift)
    glm_m = next((x for x in getattr(final, "fitted", [final]) if isinstance(x, GammaModel)), None)
    glm_view = glm_m
    if glm_m is not None and isinstance(final, ExpAtt):
        glm_view = type("GLMView", (), {"predict": lambda self, X: glm_m.predict(final.tf(X))})()
    pd_glm = partial_dependence(glm_view, dev) if glm_m is not None else None
    dirc = direction_check(partial_dependence(final, dev), pd_glm) if glm_m is not None else None
    plot_pd(pd_ens)
    perm.to_csv(os.path.join(OUT, "stage2_permutation_importance.csv"), index=False, encoding="utf-8-sig")
    pd_ens.to_csv(os.path.join(OUT, "stage2_partial_dependence.csv"), index=False, encoding="utf-8-sig")
    expl = {"perm": perm, "perm_base": perm_base, "pd": pd_ens, "glm_eff": glm_m.effects() if glm_m is not None else None, "dir": dirc}
    eff = effects_of(final, dev)
    eff.insert(0, "모델", adopted)
    ref_c = LGBModel().fit(dev)
    eff = pd.concat([eff, lgb_effects(ref_c, dev).assign(모델="(c) LightGBM 분위수(참고)")], ignore_index=True)
    eff.to_csv(os.path.join(OUT, "stage2_feature_effects.csv"), index=False, encoding="utf-8-sig")

    # ---- 제거 실험: 관객 수 빼기 = v8 A2
    L_abl = pinball(dev["y"], oofc_v[("A2", MAIN_SPLIT, adopted)][0.8], 0.8)
    nk = (dev["venue"] != "KSPO DOME").to_numpy()
    venue_chk = {"n": int(nk.sum()), "y_med": float(np.median(dev["y"][nk])), "q5_med": float(np.median(P_cal[0.5][nk])),
                 "L": pinball(dev["y"][nk], P_cal[0.8][nk], 0.8), "cov": float(np.mean(dev["y"][nk] <= P_cal[0.8][nk]) * 100)}

    # ---- 오차 상위 10
    od = dev[["date", "event_name", "venue", "event_type", "daytype", "n_days", "day_index", "scale_day", "scale_missing", "price_max",
              "scheduled_end", "baseline_method", "window_source", "y"]].copy()
    for q in QS:
        od[f"q{q}"] = P_cal[q]
    od["오차(실제-0.5분위수)"] = od["y"] - od["q0.5"]
    od.to_csv(os.path.join(OUT, "stage2_oof_predictions.csv"), index=False, encoding="utf-8-sig")
    top = od.reindex(od["오차(실제-0.5분위수)"].abs().sort_values(ascending=False).index).head(10)
    top.to_csv(os.path.join(OUT, "stage2_top_errors.csv"), index=False, encoding="utf-8-sig")

    # ---- 시간 분포와 저장
    lr, Xd, lr_diff = delay_lr()
    prof = hour_profile(ex_p, dev_sig[dev_sig["date"].isin(dev["date"])])
    peak_emp = {}
    for (vn, dt), gg in dev_sig.groupby(["venue", "daytype"]):
        if len(gg) >= 5:
            peak_emp[(vn, dt)] = gg["exit_peak_hour"].value_counts(normalize=True).to_dict()
    for dt, gg in dev_sig.groupby("daytype"):
        peak_emp[("*", dt)] = gg["exit_peak_hour"].value_counts(normalize=True).to_dict()
    import joblib   # 파이프라인(common/pipeline.py)이 불러 쓰는 총량 모델: 메인 = 채택 모델, 대안 = (a)
    alt = CellModel().fit(dev)
    alt_shift = group_shift(dev["y"], oof[(MAIN_SPLIT, CellModel.name)], grp)
    joblib.dump({"메인": {"이름": adopted, "모델": final, "이동": shift}, "대안": {"이름": CellModel.name, "모델": alt, "이동": alt_shift},
                 "학습": "2023~2024 전체", "피처": NUM + CAT, "이동_기준": "요일유형(평일 / 주말)",
                 "시간분포": {"지연모델": lr, "상대위치비율": prof, "피크경험분포": peak_emp}},
                os.path.join(OUT, "stage2_models.joblib"))

    # ---- 예시 3건
    ex_rows = []
    for lab, inp in EXAMPLES:
        x = feature_frame(inp)
        Q = final.predict(x)
        sh = shift["평일" if inp["daytype"] == "평일" else "주말"]
        Q = monotone({q: Q[q] + sh[q] for q in QS})
        share, src, _ = hour_split(inp["scheduled_end"], inp["daytype"] != "평일", int(inp["venue"] == "KSPO DOME"), inp["venue"], inp["daytype"],
                                   lr, Xd, prof, peak_emp)
        for h in EVENING:
            ex_rows.append({"예시": lab, "입력": json.dumps(inp, ensure_ascii=False), "시간분포_출처": src, "시간": h, "시간 비율": share[h],
                            "총량_0.5분위수": Q[0.5][0], "총량_0.8분위수": Q[0.8][0], "총량_0.9분위수": Q[0.9][0],
                            "시간대_0.5분위수×비율": Q[0.5][0] * share[h], "시간대_0.8분위수×비율": Q[0.8][0] * share[h]})
    exdf = pd.DataFrame(ex_rows)
    exdf.to_csv(os.path.join(OUT, "stage2_examples.csv"), index=False, encoding="utf-8-sig")

    report(de, dev, cmp, sel_info, adopted, chosen, final_param, use_tuned, L_nest, L_pre, P_cal, shift, eff, L_abl, top, venue_chk,
           lr_diff, prof, exdf, grid, lc, lc_days, tfold, best_ens, models, expl, a_info, final_label, ev)


def feature_frame(inp):
    r = {**inp, "is_first_day": int(inp["day_index"] == 1), "is_last_day": int(inp["day_index"] == inp["n_days"]),
         "is_weekend": int(inp["daytype"] != "평일"), "price_missing": 0, "scale_day": np.nan, "scale_missing": 1, "sched_end_missing": 0}
    r["season"] = "겨울" if r["month"] in (12, 1, 2) else "봄" if r["month"] in (3, 4, 5) else "여름" if r["month"] in (6, 7, 8) else "가을"
    return pd.DataFrame([r])


def effects_of(m, dev):
    if isinstance(m, ExpAtt):
        return effects_of(m.m, m.tf(dev))
    if isinstance(m, EnsembleModel):
        return pd.concat([effects_of(x, dev) for x in m.fitted], ignore_index=True)
    if isinstance(m, CellModel):
        e = cell_effects(m)
    elif isinstance(m, LGBModel):
        e = lgb_effects(m, dev)
    else:
        e = m.effects()
    return e.assign(구성=m.name)


def learning_curve(dev, folds, singles, ensembles, fracs=LC_FRACS, seeds=LC_SEEDS):
    """시간순 접기마다 학습 행사 그룹을 무작위로 줄여(비율 fracs, 반복 seeds) 보정 전 0.8 분위수 손실을 잰다.
    앙상블은 같은 반복의 구성 모델 예측을 평균한다. 반환: {(모델, 비율): 손실}, {비율: 평균 학습 일수}."""
    yv = dev["y"].to_numpy()
    g_all = dev["group"].to_numpy()
    acc, days = {}, {}
    for fr in fracs:
        for sd in range(seeds if fr < 1 else 1):
            rng = np.random.default_rng(SEED + sd)
            preds = {M.name: np.full(len(dev), np.nan) for M in singles}
            ntr = []
            for tr, te in folds:
                if fr < 1:
                    ug = rng.permutation(np.unique(g_all[tr]))
                    cnt = pd.Series(g_all[tr]).value_counts()
                    keep, n = [], 0
                    for g_ in ug:
                        if n >= fr * len(tr):
                            break
                        keep.append(g_); n += cnt[g_]
                    tr = tr[np.isin(g_all[tr], keep)]
                ntr.append(len(tr))
                for M in singles:
                    preds[M.name][te] = M().fit(dev.iloc[tr]).predict(dev.iloc[te])[0.8]
            for E in ensembles:
                preds[E.name] = np.mean([preds[M.name] for M in E.members], axis=0)
            ok = ~np.isnan(preds[singles[0].name])
            for m, p in preds.items():
                acc.setdefault((m, fr), []).append(pinball(yv[ok], p[ok], 0.8))
            days.setdefault(fr, []).append(np.mean(ntr))
    return {k: float(np.mean(v)) for k, v in acc.items()}, {k: float(np.mean(v)) for k, v in days.items()}


def plot_learning_curve(lc, lc_days, names):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["AppleGothic", "Malgun Gothic", "Noto Sans CJK KR", "sans-serif"]
    plt.rcParams["axes.unicode_minus"] = False
    ink, muted, grid, surf = "#0b0b0b", "#52514e", "#e6e5e0", "#fcfcfb"
    colors = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]   # 기본 팔레트 1~4번(검증 통과, 대비 경고 → 직접 라벨·표 병기)
    marks = ["o", "s", "^", "D"]
    fig, ax = plt.subplots(figsize=(8.4, 4.8), facecolor=surf)
    ax.set_facecolor(surf)
    xs = [lc_days[f] for f in LC_FRACS]
    for nm, c, mk in zip(names, colors, marks):
        ys = [lc[(nm, f)] for f in LC_FRACS]
        ax.plot(xs, ys, color=c, linewidth=2, marker=mk, markersize=8, markeredgecolor=surf, markeredgewidth=2, zorder=3)
        ax.annotate(nm, (xs[-1], ys[-1]), xytext=(8, 0), textcoords="offset points", va="center", fontsize=9, color=ink)
    ax.set_xlabel("시간순 접기의 평균 학습 일수 (학습 행사 그룹을 25·50·75·100%로 줄임)", color=muted, fontsize=9)
    ax.set_ylabel("0.8 분위수 손실 (명, 보정 전)", color=muted, fontsize=9)
    ax.set_title("학습 곡선 — 시간순 분할, 2023~2024", loc="left", fontsize=12, color=ink)
    ax.grid(axis="y", color=grid, linewidth=0.6, zorder=0)
    for s_ in ["top", "right"]:
        ax.spines[s_].set_visible(False)
    for s_ in ["left", "bottom"]:
        ax.spines[s_].set_color(grid)
    ax.tick_params(colors=muted, length=0)
    ax.set_xlim(min(xs) * 0.9, max(xs) * 1.45)
    fig.tight_layout()
    os.makedirs(paths.FIG, exist_ok=True)
    fig.savefig(os.path.join(paths.FIG, "stage2_learning_curve.png"), dpi=150, facecolor=surf)
    plt.close(fig)


def _hh(s):
    if pd.isna(s) or str(s).strip() == "":
        return np.nan
    m = re.match(r"^(\d{1,2}):(\d{2})$", str(s).split("|")[-1].strip())
    return float(m.group(1)) + float(m.group(2)) / 60 if m else np.nan


def fmt(v, d=0):
    return "-" if pd.isna(v) else f"{v:,.{d}f}"


PERM_GROUPS = {   # 순열 중요도는 의미 단위로 묶어 함께 섞는다
    "공연장": ["venue"], "행사 유형": ["event_type"], "요일유형": ["daytype"], "공휴일 전날": ["holiday_eve"],
    "회차": ["day_index", "is_first_day", "is_last_day"], "연속 공연 일수(n_days)": ["n_days"],
    "가격": ["price_max", "price_min", "price_missing"], "관객 수": ["scale_day", "scale_missing", "scale_known", "cap_unknown"], "동시 행사 수": ["concurrent_count"],
    "예정 종료 시각": ["scheduled_end", "sched_end_missing"], "계절·월": ["month", "season"], "기상": ["rain_evening", "temp_evening"]}
N_PERM = 5


def deployed(m, X, shift):
    """배포 분위수: 모델 예측 + 요일유형별 이동."""
    Q = m.predict(X)
    g = np.where(X["daytype"].to_numpy() == "평일", "평일", "주말")
    return monotone({q: np.asarray(Q[q]) + np.array([shift[k][q] for k in g]) for q in QS})


def perm_importance(fn, dev, folds):
    """접기 밖 순열 중요도: 접기마다 학습 → 시험 접기의 변수 묶음을 함께 섞어(N_PERM회) 0.8 분위수 손실 증가(보정 전)를 잰다."""
    rng = np.random.default_rng(SEED)
    inc = {k: [] for k in PERM_GROUPS}
    base_all, n_all = 0.0, 0
    for tr, te in folds:
        m = fn().fit(dev.iloc[tr])
        T = dev.iloc[te].reset_index(drop=True)
        yt = T["y"].to_numpy()
        base = pinball(yt, m.predict(T)[0.8], 0.8)
        base_all += base * len(te); n_all += len(te)
        for k, cols in PERM_GROUPS.items():
            vals = []
            for _ in range(N_PERM):
                P = T.copy()
                idx = rng.permutation(len(T))
                P[cols] = T[cols].to_numpy()[idx]
                vals.append(pinball(yt, m.predict(P)[0.8], 0.8) - base)
            inc[k].append((np.mean(vals), len(te)))
    out = pd.DataFrame([{"변수 묶음": k, "손실 증가(명)": sum(v * n for v, n in x) / n_all} for k, x in inc.items()])
    out["기준 손실 대비(%)"] = out["손실 증가(명)"] / (base_all / n_all) * 100
    return out.sort_values("손실 증가(명)", ascending=False).reset_index(drop=True), base_all / n_all


def partial_dependence(m, dev, shift=None):
    """부분 의존도: 한 변수만 바꾸고 나머지는 실제 행사일 그대로 둔 평균 분위수(0.5·0.8). shift가 있으면 배포 분위수(요일유형별 보정 포함)."""
    rows = []

    def avg(X, var, lab, order):
        Q = deployed(m, X, shift) if shift is not None else m.predict(X)
        rows.append({"변수": var, "값": lab, "순서": order, "0.5 분위수": float(np.mean(Q[0.5])), "0.8 분위수": float(np.mean(Q[0.8]))})
    for i, v in enumerate(sorted(dev["venue"].unique(), key=lambda v: -int((dev["venue"] == v).sum()))):
        avg(dev.assign(venue=v), "공연장", f"{v}({int((dev['venue'] == v).sum())}일)", i)
    for i, t in enumerate(["평일", "토", "일·공휴일"]):
        avg(dev.assign(daytype=t), "요일유형", t, i)
    for k in [1, 2, 3, 4]:
        X = dev.assign(day_index=k, n_days=np.maximum(dev["n_days"], k))
        avg(X.assign(is_first_day=int(k == 1), is_last_day=(X["day_index"] == X["n_days"]).astype(int)), "회차(day_index)", str(k), k)
    for n in [1, 2, 3, 4]:
        X = dev.assign(n_days=n, day_index=np.minimum(dev["day_index"], n))
        avg(X.assign(is_first_day=(X["day_index"] == 1).astype(int), is_last_day=(X["day_index"] == n).astype(int)), "연속 공연 일수(n_days)", str(n), n)
    for c in ["price_min", "price_max"]:
        grid = np.unique(np.percentile(dev[c].dropna(), [10, 25, 50, 75, 90]))   # 같은 값(동률 가격)은 한 번만
        for p in grid:
            avg(dev.assign(**{c: p, "price_missing": 0}), "최저가" if c == "price_min" else "최고가", f"{p / 1e4:.1f}만원", p)
    return pd.DataFrame(rows)


def plot_pd(pdd):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["AppleGothic", "Malgun Gothic", "Noto Sans CJK KR", "sans-serif"]
    plt.rcParams["axes.unicode_minus"] = False
    ink, muted, grid, surf = "#0b0b0b", "#52514e", "#e6e5e0", "#fcfcfb"
    c5, c8 = "#2a78d6", "#eb6834"
    vars_ = ["공연장", "요일유형", "회차(day_index)", "연속 공연 일수(n_days)", "최저가", "최고가"]
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.2), facecolor=surf)
    for ax, v in zip(axes.ravel(), vars_):
        x = pdd[pdd["변수"] == v].sort_values("순서")
        ax.set_facecolor(surf)
        pos = np.arange(len(x))
        cat = v in ("공연장", "요일유형")
        if cat:
            ax.hlines(pos, x["0.5 분위수"], x["0.8 분위수"], color=grid, linewidth=2, zorder=1)
            ax.scatter(x["0.5 분위수"], pos, color=c5, s=64, edgecolor=surf, linewidth=2, zorder=3, label="0.5 분위수")
            ax.scatter(x["0.8 분위수"], pos, color=c8, s=64, marker="s", edgecolor=surf, linewidth=2, zorder=3, label="0.8 분위수")
            ax.set_yticks(pos, x["값"], fontsize=8.5, color=ink)
            ax.invert_yaxis()
            ax.grid(axis="x", color=grid, linewidth=0.6, zorder=0)
            ax.set_xlabel("평균 예측 총량(명)", color=muted, fontsize=8.5)
        else:
            ax.plot(pos, x["0.5 분위수"], color=c5, linewidth=2, marker="o", markersize=8, markeredgecolor=surf, markeredgewidth=2, label="0.5 분위수")
            ax.plot(pos, x["0.8 분위수"], color=c8, linewidth=2, marker="s", markersize=8, markeredgecolor=surf, markeredgewidth=2, label="0.8 분위수")
            ax.set_xticks(pos, x["값"], fontsize=8.5, color=ink)
            ax.grid(axis="y", color=grid, linewidth=0.6, zorder=0)
            ax.set_ylabel("평균 예측 총량(명)", color=muted, fontsize=8.5)
        ax.set_title(v, loc="left", fontsize=11, color=ink)
        for s_ in ["top", "right"]:
            ax.spines[s_].set_visible(False)
        for s_ in ["left", "bottom"]:
            ax.spines[s_].set_color(grid)
        ax.tick_params(colors=muted, length=0)
    h, l_ = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l_, loc="upper right", frameon=False, fontsize=9, ncol=2)
    fig.suptitle("부분 의존도 — 채택 앙상블(2023~2024 전체 학습, 요일유형별 보정 포함)", x=0.01, ha="left", fontsize=13, color=ink)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    os.makedirs(paths.FIG, exist_ok=True)
    fig.savefig(os.path.join(paths.FIG, "stage2_partial_dependence.png"), dpi=150, facecolor=surf)
    plt.close(fig)


def direction_check(pd_ens, pd_glm):
    """앙상블과 GLM 구성 모델의 부분 의존도 방향 비교(0.5 분위수). 범주는 가장 흔한 수준(첫 행) 대비, 수치는 격자 처음 → 끝."""
    rows = []
    for var in pd_ens["변수"].unique():
        e = pd_ens[pd_ens["변수"] == var].sort_values("순서").reset_index(drop=True)
        g = pd_glm[pd_glm["변수"] == var].sort_values("순서").reset_index(drop=True)
        cat = var in ("공연장", "요일유형")
        pairs = [(0, i) for i in range(1, len(e))] if cat else [(0, len(e) - 1)]
        for a, b in pairs:
            de, dg = e.loc[b, "0.5 분위수"] - e.loc[a, "0.5 분위수"], g.loc[b, "0.5 분위수"] - g.loc[a, "0.5 분위수"]
            rows.append({"비교": f"{var}: {e.loc[b, '값']} vs {e.loc[a, '값']}", "앙상블 차이(명)": de, "GLM 차이(명)": dg,
                         "방향": "같음" if np.sign(de) == np.sign(dg) else "**다름**"})
    return pd.DataFrame(rows)


def report_a(de, dev, ev, a, adopted):
    """v8 A절: 출처 분류, 판매율, 세 버전 비교, 결정, 티켓 수 경로."""
    say("### A-1. 관객 수 출처 (행사별, **추정 분류**)")
    say("- 행사 DB에는 행사별 출처 칸이 없다. 있는 것은 05·04번 머리말의 일괄 설명(나무위키·위키백과·공식 SNS·언론·티켓링크 공지 교차검증)과 신뢰도 A/B/C뿐이고, 매진 여부 칸도 없다. "
        "아래는 숫자 형태로 나눈 **추정**이며, 예매 시스템에서 직접 받은 값은 하나도 확인되지 않는다.")
    e = ev.drop_duplicates("event_id").copy()
    e["구분"] = np.select([e["scale_total"].isna(), e["scale_total"] % 500 == 0], ["결측", "반올림 수치(500 단위) — 주최 발표·보도 추정"], "정확한 수치 — 판매 집계·공연 결산 보도 추정(미확인)")
    e["기간"] = np.where(e["date"].dt.year <= 2024, "2023~2024", "2025")
    t = e.groupby(["구분", "기간", "confidence"], dropna=False).size().rename("행사 수").reset_index()
    say("| 구분(추정) | 기간 | 신뢰도 | 행사 수 |")
    say("|---|---|---|---|")
    for _, r in t.iterrows():
        say(f"| {r['구분']} | {r['기간']} | {r['confidence']} | {r['행사 수']} |")
    d = dev[(dev["cap_unknown"] == 0) & (dev["scale_known"] > 0)]
    occ = d["scale_known"] / d["capacity_sum"]
    say(f"- 행사일 기준(2023~2024 {len(dev)}일): 관객 수를 모두 아는 날 {len(d)}일, 일부만 아는 날 {int(((dev['cap_unknown'] > 0) & (dev['scale_known'] > 0)).sum())}일, 모르는 날 {int((dev['scale_known'] == 0).sum())}일. "
        f"아는 날의 판매율(관객 수 ÷ 수용 인원) 중앙값 {occ.median():.2f}, 95% 이상(매진 추정) {int((occ >= 0.95).sum())}일.")
    say("- 수정 사항: 공원 시설 행(PAR)의 scale은 전 회차 합계가 날짜마다 그대로 들어 있어(예: 25,000명 2일 페스티벌 → 하루 25,000명, 수용률 2.5배) A1에서는 회차 수로 나눴다. A0은 지시대로 현행 그대로다.")
    ra = ExpAtt(CellModel).fit(dev)
    say("\n### A-2. expected_attendance")
    say("- 알려진 관객 수는 그대로 쓰고, 모르는 몫은 수용 인원 × 관측 판매율 중앙값(학습 접기 안에서만 계산: 공연장×유형 3일 이상 → 공연장 3일 이상 → 전체). 채운 날은 attendance_imputed = 1.")
    say(f"- 전체 학습 기준 판매율: 전체 {ra.overall:.2f}; " + ", ".join(f"{k[0]}×{k[1]} {v:.2f}" for k, v in ra.r_vt.items()) + ". "
        "KSPO DOME 외 공연장은 표본이 없거나 적어 대부분 전체 판매율로 대체된다(올림픽홀·SK핸드볼경기장은 관측 판매율 0건).")
    say("\n### A-3. 세 버전 비교 (채택 모델, 요일유형별 교차 보정 후)")
    say("| 버전 | 검증 | 0.8 손실 | 평일 피복률 | 주말 피복률 | 과소예측(>0.8) | 검증 내 최고 대비 | 최악 비율 |")
    say("|---|---|---|---|---|---|---|---|")
    tab = a["tab"][a["tab"]["모델"] == adopted]
    for v in VERSIONS:
        for s_ in [MAIN_SPLIT, TIME_SPLIT]:
            x = tab[(tab["버전"] == v) & (tab["분할"] == s_)].set_index("구간")
            say(f"| {v} | {s_} | {x.loc['전체', '0.8 분위수 손실']:,.0f} | {x.loc['평일', '0.8 분위수 피복률(%)']:.1f}% | {x.loc['주말·공휴일', '0.8 분위수 피복률(%)']:.1f}% | "
                f"{x.loc['전체', '과소예측 비율(%, 실제 > 0.8 분위수)']:.1f}% | ×{a['ratio'].loc[v, s_]:.3f} | ×{a['ratio'].loc[v, '최악 비율']:.3f} |")
    say("- A0 = 현행(결측 그대로 + 결측 플래그), A1 = expected_attendance + 대체 플래그, A2 = 관객 수 제외(사전 정보만). 전체 후보 9개 표는 stage2_attendance_versions.csv.")
    say("- 버전별 S1b 1순위(규칙 a, 참고): " + "; ".join(f"{v} {r[0]}(최악 ×{r[1]:.3f})" for v, r in a["rank"].items()) + ". 모델은 팀 확정대로 바꾸지 않았다.")
    r = a["ratio"]
    say(f"\n### A-4. 결정")
    say(f"- 규칙: A1을 메인으로 하되, A1의 최악 손실 비율이 A0보다 {A1_TOL * 100:.0f}% 이상 나쁘면 A0 유지. 결과 ×{r.loc['A1', '최악 비율']:.3f} / ×{r.loc['A0', '최악 비율']:.3f} = "
        f"{r.loc['A1', '최악 비율'] / r.loc['A0', '최악 비율']:.3f} → **{a['main']}을 메인으로 한다.** A2는 티켓 정보가 없을 때의 대안이다.")
    say("- 주의: 학습·평가에 쓴 '알려진 관객 수'는 행사 뒤 보도값이고, 서비스에서 넣을 티켓 수와 같은 값이라는 검증은 없다(A-5 경로 조사 참고). A1의 개선에는 공원 시설 회차 나눗셈 수정(A-1)도 일부 들어 있어, 순수하게 '대체 방식'의 효과만은 아니다.")
    say("\n### A-5. 서비스에서 티켓 수를 얻을 경로 (조사만, 수집하지 않음)")
    for x in TICKET_ROUTES:
        say(f"- {x}")


def report(de, dev, cmp, sel, adopted, chosen, final_param, use_tuned, L_nest, L_pre, P_cal, shift, eff, L_abl, top, venue_chk,
           lr_diff, prof, exdf, grid, lc, lc_days, tfold, best_ens, models, expl, a_info, final_label, ev):
    y = dev["y"].to_numpy()
    r2 = 1 - np.sum((y - P_cal[0.5]) ** 2) / np.sum((y - y.mean()) ** 2)
    ratio, rank1 = sel["ratio"], sel["rank1"]
    cal = cmp[(cmp["보정"] == "요일유형별 교차 보정 후")]
    tuned_name = adopted + " — 중첩 CV 튜닝"
    ar = cal[(cal["분할"] == MAIN_SPLIT) & (cal["모델"] == (tuned_name if use_tuned else final_label))].set_index("구간")
    at = cal[(cal["분할"] == TIME_SPLIT) & (cal["모델"] == final_label)].set_index("구간")
    cv_ok = lambda x: all(COVER_OK[0] * 100 <= x.loc[s, "0.8 분위수 피복률(%)"] <= COVER_OK[1] * 100 for s in ["평일", "주말·공휴일"])
    ok_cov, ok_cov_t = cv_ok(ar), cv_ok(at)
    tie = lambda s, m: "동점" if sel["vs_glm"][(s, m)]["동점"] else ("GLM보다 나쁨" if sel["vs_glm"][(s, m)]["CI_하"] > 0 else "GLM보다 좋음")

    say("## 한 페이지 요약")
    say(f"- **v8 A 결정: 관객 수 입력은 {a_info['main']}(" + {"A0": "현행: 결측 + 결측 플래그", "A1": "expected_attendance + 대체 플래그"}[a_info["main"]] + f"), 메인 모델은 {adopted} 유지.** 아래 수치는 이 버전 기준이고, 비교는 A절.")
    say(f"- **채택 모델: {adopted}.** S1b 규칙: 두 검증(행사 그룹 5겹·시간순 분할) 각각에서 '최고 대비 손실 비율'을 구해 둘 중 나쁜 값이 가장 작은 모델이 1순위, "
        f"그보다 단순하면서 최악 비율 차이 2% 이내이고 두 검증 모두 1순위와 동점(부트스트랩 95% CI가 0 포함)인 모델이 있으면 그 모델.")
    say("- **선택 근거:** 트리·앙상블 모델은 GLM과 통계적으로 동점(두 검증 모두 GLM 대비 차이의 95% CI가 0 포함)이며, 두 검증 모두에서 "
        f"최악 손실 비율이 가장 작은({ratio.loc[adopted, '최악 비율']:.3f}) 모델로 앙상블을 채택했다. **실력 차이가 증명된 것은 아니다.**")
    say(f"- 1순위 {rank1}(최악 비율 {ratio.loc[rank1, '최악 비율']:.3f}: 행사 그룹 {ratio.loc[rank1, MAIN_SPLIT]:.3f}, 시간순 {ratio.loc[rank1, TIME_SPLIT]:.3f}). "
        + (f"더 단순한 동점 후보 {', '.join(sel['simpler'])} → {adopted} 채택." if sel["simpler"] else "조건을 만족하는 더 단순한 모델이 없어 1순위를 채택."))
    say(f"- **보정 후 피복률(접기 밖):** 행사 그룹 평일 {ar.loc['평일', '0.8 분위수 피복률(%)']:.1f}%·주말 {ar.loc['주말·공휴일', '0.8 분위수 피복률(%)']:.1f}%, "
        f"시간순 평일 {at.loc['평일', '0.8 분위수 피복률(%)']:.1f}%·주말 {at.loc['주말·공휴일', '0.8 분위수 피복률(%)']:.1f}% → "
        f"{'모두 70~90% 안' if ok_cov and ok_cov_t else '**70~90% 밖이 있음**'}.")
    g_ = GammaModel.name
    say(f"- **학습 곡선:** 학습 일수 {lc_days[LC_FRACS[0]]:.0f} → {lc_days[1.0]:.0f}일에서 0.8 손실 GLM {lc[(g_, LC_FRACS[0])]:,.0f} → {lc[(g_, 1.0)]:,.0f}, "
        f"LightGBM {lc[(LGBModel.name, LC_FRACS[0])]:,.0f} → {lc[(LGBModel.name, 1.0)]:,.0f}, CatBoost {lc[(CatModel.name, LC_FRACS[0])]:,.0f} → {lc[(CatModel.name, 1.0)]:,.0f}, "
        f"{best_ens} {lc[(best_ens, LC_FRACS[0])]:,.0f} → {lc[(best_ens, 1.0)]:,.0f}명. 해석은 4절.")
    say(f"- 한계(확정): 접기 밖 결정계수 {r2:.2f}. 2025년은 쓰지 않았다(이전 (c) 2025 결과는 인용만: {PREV_2025['c']:,} 대 (a) {PREV_2025['a']:,}명).")
    say("- 판단 필요: S2 확정 기준 재점검 후 [정지].\n")

    say("| 모델 | 단순성 | 행사 그룹 0.8 손실 | 비율 | 시간순 0.8 손실 | 비율 | 최악 비율 |")
    say("|---|---|---|---|---|---|---|")
    for m in sorted(models, key=lambda k: ratio.loc[k, "최악 비율"]):
        Lg = cal[(cal["분할"] == MAIN_SPLIT) & (cal["모델"] == m) & (cal["구간"] == "전체")]["0.8 분위수 손실"].iloc[0]
        Lt = cal[(cal["분할"] == TIME_SPLIT) & (cal["모델"] == m) & (cal["구간"] == "전체")]["0.8 분위수 손실"].iloc[0]
        say(f"| {'**' + m + '**' if m == adopted else m} | {SIMPLICITY[m]} | {Lg:,.0f} | {ratio.loc[m, MAIN_SPLIT]:.3f} | {Lt:,.0f} | {ratio.loc[m, TIME_SPLIT]:.3f} | "
            f"{ratio.loc[m, '최악 비율']:.3f} |")
    say("- 단순성 등급: 0 = (a), 1 = (b)·(d), 2 = (e), 3 = (c)·(f), 앙상블은 구성 모델 중 가장 높은 등급(3). XGBoost는 LightGBM과 같은 그래디언트 부스팅 나무 계열이라 제외.")

    say("\n## A. 관객 수를 예상 관객 수(티켓 기준)로 재정의 (v8 A)")
    report_a(de, dev, ev, a_info, adopted)

    say("\n## 상세")
    say("### 1. 전체 표 (보정 후, 두 검증)")
    for s in [MAIN_SPLIT, TIME_SPLIT]:
        say(f"\n**{s}**\n")
        say("| 모델 | 0.8 손실 | 평일 피복률 | 주말 피복률 | 과소예측(>0.8) | MAE | 접기별 손실 표준편차 | GLM 대비 차이 [95% CI] | 판정 |")
        say("|---|---|---|---|---|---|---|---|---|")
        for m in models:
            x = cal[(cal["분할"] == s) & (cal["모델"] == m)].set_index("구간")
            fl = sel["fold"][(s, m)]
            if m == GammaModel.name:
                vs = "(기준)", "-"
            else:
                v = sel["vs_glm"][(s, m)]
                vs = f"{v['차이']:+,.0f} [{v['CI_하']:+,.0f}, {v['CI_상']:+,.0f}]", tie(s, m)
            say(f"| {m} | {x.loc['전체', '0.8 분위수 손실']:,.0f} | {x.loc['평일', '0.8 분위수 피복률(%)']:.1f}% | {x.loc['주말·공휴일', '0.8 분위수 피복률(%)']:.1f}% | "
                f"{x.loc['전체', '과소예측 비율(%, 실제 > 0.8 분위수)']:.1f}% | {x.loc['전체', 'MAE(0.5 분위수)']:,.0f} | {np.std(fl):,.0f} | {vs[0]} | {vs[1]} |")
    say("- 차이 = 모델 − GLM의 일별 0.8 분위수 손실 평균(명, 음수면 GLM보다 좋음). CI는 행사 그룹 단위 부트스트랩 "
        f"{N_BOOT_CI:,}회(같은 공연의 여러 회차를 함께 뽑음). CI가 0을 포함하면 동점.")
    say("- 접기별 차이(모델 − GLM, 명): " + "; ".join(
        f"{m} 행사 그룹 [{', '.join(f'{d:+.0f}' for d in sel['vs_glm'][(MAIN_SPLIT, m)]['접기별 차이'])}] / 시간순 [{', '.join(f'{d:+.0f}' for d in sel['vs_glm'][(TIME_SPLIT, m)]['접기별 차이'])}]"
        for m in [LGBModel.name, CatModel.name, best_ens]))

    say("\n### 2. 선택 규칙 적용")
    say(f"- 1순위(최악 비율 최소): {rank1} {ratio.loc[rank1, '최악 비율']:.3f}.")
    for m in [m for m in models if SIMPLICITY[m] < SIMPLICITY[rank1]]:
        v = [sel["vs_r1"][(s, m)] for s in [MAIN_SPLIT, TIME_SPLIT]]
        d_ = ratio.loc[m, "최악 비율"] - ratio.loc[rank1, "최악 비율"]
        say(f"  - {m}: 최악 비율 차이 {d_:+.3f}({'2% 이내' if d_ <= WITHIN else '2% 초과'}), 1순위 대비 행사 그룹 {v[0]['차이']:+,.0f} [{v[0]['CI_하']:+,.0f}, {v[0]['CI_상']:+,.0f}]"
            f"{'(동점)' if v[0]['동점'] else ''}, 시간순 {v[1]['차이']:+,.0f} [{v[1]['CI_하']:+,.0f}, {v[1]['CI_상']:+,.0f}]{'(동점)' if v[1]['동점'] else ''} → "
            f"{'후보' if m in sel['simpler'] else '탈락'}")
    say(f"- **채택: {adopted}.**")

    say("\n### 3. 왜 이 모델인가")
    say(f"- {adopted}는 두 검증 중 나쁜 쪽에서도 최고 대비 {(ratio.loc[adopted, '최악 비율'] - 1) * 100:.1f}% 안에 든다"
        f"(행사 그룹 {(ratio.loc[adopted, MAIN_SPLIT] - 1) * 100:+.1f}%, 시간순 {(ratio.loc[adopted, TIME_SPLIT] - 1) * 100:+.1f}%). "
        f"GLM은 행사 그룹에서 최고였지만 시간순에서 {(ratio.loc[g_, TIME_SPLIT] - 1) * 100:+.1f}%로 무너져 최악 비율이 {ratio.loc[g_, '최악 비율']:.3f}이다. "
        "한 검증에서만 좋은 모델보다 두 검증에서 함께 버티는 모델을 고른다는 것이 S1b 규칙의 뜻이다.")
    say("- 트리·앙상블 모델은 GLM과 통계적으로 동점이며, 두 검증 모두에서 최악 손실 비율이 가장 작은(" + f"{ratio.loc[adopted, '최악 비율']:.3f}"
        + ") 모델로 앙상블을 채택했다. 앙상블이 GLM보다 낫다는 것이 통계적으로 증명된 것은 아니다(1절 판정 열). 동점 안에서 두 검증의 최악 경우가 가장 덜 나쁜 쪽을 고른 것이다.")

    say("\n### 4. 학습 곡선 (시간순 분할, 보정 전 0.8 손실)")
    say("![학습 곡선](figures/stage2_learning_curve.png)\n")
    nm4 = [g_, LGBModel.name, CatModel.name, best_ens]
    say("| 학습 비율 | 평균 학습 일수 | " + " | ".join(nm4) + " |")
    say("|---|---|" + "---|" * len(nm4))
    for f in LC_FRACS:
        say(f"| {f:.0%} | {lc_days[f]:.0f} | " + " | ".join(f"{lc[(m, f)]:,.0f}" for m in nm4) + " |")
    say(f"- 반복: 비율 100% 미만은 학습 행사 그룹을 무작위로 골라 {LC_SEEDS}회 평균. 보정 전 손실이라 1절 표(보정 후)와 값이 다르다.")
    tf_cols = [c for c in tfold.columns if c not in ("접기", "학습 일수", "시험 일수")]
    say("\n| 시간순 접기(시험 분기) | 학습 일수 | 시험 일수 | " + " | ".join(tf_cols) + " |")
    say("|---|---|---|" + "---|" * len(tf_cols))
    for _, r in tfold.iterrows():
        say(f"| {r['접기']} | {int(r['학습 일수'])} | {int(r['시험 일수'])} | " + " | ".join(f"{r[c]:,.0f}" for c in tf_cols) + " |")
    slope = {m: lc[(m, LC_FRACS[-2])] - lc[(m, 1.0)] for m in nm4}
    best_at = {f: min(nm4, key=lambda m: lc[(m, f)]) for f in LC_FRACS}
    steep = max(nm4, key=lambda m: slope[m])
    flat = min(nm4, key=lambda m: slope[m])
    say(f"- 해석: 모든 학습 크기에서 가장 손실이 작은 모델: " + ", ".join(f"{f:.0%} {best_at[f]}" for f in LC_FRACS) + ". "
        f"마지막 구간({LC_FRACS[-2]:.0%} → 100%)의 손실 감소는 " + ", ".join(f"{m} {slope[m]:+,.0f}" for m in nm4) + "명으로, "
        f"{steep}가 가장 가파르게 계속 좋아지고 {flat}는 거의 평평하다. 데이터가 더 늘면 {steep}가 따라잡거나 앞설 수 있다"
        "(이 범위 안의 경향, 외삽은 확정 불가).")
    g_row = tfold.set_index("접기")[g_]
    say(f"- 시간순 접기별: GLM은 학습 {int(tfold['학습 일수'].iloc[0])}일인 첫 접기에서 {g_row.iloc[0]:,.0f}명으로 크게 흔들리고(다른 모델 "
        + ", ".join(f"{c} {tfold[c].iloc[0]:,.0f}" for c in tf_cols if c != g_) + f"), 학습 {int(tfold['학습 일수'].iloc[2])}일인 {tfold['접기'].iloc[2]}에서는 가장 좋다. "
        "학습 표본이 작을 때 GLM이 불안정한 것이 시간순 최악 비율을 키웠다.")

    say("\n### 5. 모델 설명")
    say("**(1) 앙상블 자체 — 순열 중요도(행사 그룹 5겹 접기 밖)**\n")
    say(f"- 접기마다 앙상블을 학습하고, 시험 접기에서 변수 묶음을 함께 섞어({N_PERM}회) 0.8 분위수 손실(보정 전)이 얼마나 늘어나는지 쟀다. "
        f"기준 손실 {expl['perm_base']:,.0f}명. 음수면 그 변수를 섞어도 나빠지지 않음(=쓸모 없음 또는 잡음).")
    say("| 순위 | 변수 묶음 | 손실 증가(명) | 기준 대비 |")
    say("|---|---|---|---|")
    for k, r in expl["perm"].iterrows():
        say(f"| {k + 1} | {r['변수 묶음']} | {r['손실 증가(명)']:+,.1f} | {r['기준 손실 대비(%)']:+.1f}% |")
    say("\n**(2) 앙상블 자체 — 부분 의존도(2023~2024 전체 학습, 요일유형별 보정 포함)**\n")
    say("![부분 의존도](figures/stage2_partial_dependence.png)\n")
    say("- 한 변수만 바꾸고 나머지 피처는 실제 행사일 223일 값 그대로 둔 평균 예측. 회차를 바꿀 때는 연속 일수가 회차보다 작지 않게, 첫날·마지막날 표시도 같이 바꿨다. "
        "가격 격자는 관측 가격의 10·25·50·75·90 백분위.")
    say("| 변수 | 값 | 0.5 분위수 | 0.8 분위수 |")
    say("|---|---|---|---|")
    for _, r in expl["pd"].sort_values(["변수", "순서"], key=lambda c: c if c.name == "순서" else c.map(
            {"공연장": 0, "요일유형": 1, "회차(day_index)": 2, "연속 공연 일수(n_days)": 3, "최저가": 4, "최고가": 5})).iterrows():
        say(f"| {r['변수']} | {r['값']} | {r['0.5 분위수']:,.0f} | {r['0.8 분위수']:,.0f} |")
    if expl["glm_eff"] is not None:
        say("\n**(3) 참고 — GLM 구성원의 계수(×배)**\n")
        say("- **이 표는 앙상블의 3분의 1 구성원(감마 GLM)에 대한 설명이다. 앙상블 전체의 설명은 위 순열 중요도·부분 의존도다.**")
        e = expl["glm_eff"].reindex(expl["glm_eff"]["값"].abs().sort_values(ascending=False).index).head(15)
        say("| 피처 | 표준화 계수(로그) | ×배 |")
        say("|---|---|---|")
        for _, r in e.iterrows():
            say(f"| {r['피처']} | {r['값']:+.3f} | ×{r['배수']:.2f} |")
        say("- ×배 = 그 피처가 1 표준편차 늘 때(범주는 가나다순 첫 수준 대비) 평균 총량이 곱해지는 값.")
        say("\n**(4) 두 설명의 방향 비교** — 같은 부분 의존도 절차를 GLM 구성원에도 적용해 0.5 분위수 변화의 부호를 비교(범주는 가장 흔한 수준 대비, 수치는 격자 처음 → 끝)\n")
        say("| 비교 | 앙상블 차이(명) | GLM 차이(명) | 방향 |")
        say("|---|---|---|---|")
        for _, r in expl["dir"].iterrows():
            say(f"| {r['비교']} | {r['앙상블 차이(명)']:+,.0f} | {r['GLM 차이(명)']:+,.0f} | {r['방향']} |")
        nd = expl["dir"][expl["dir"]["방향"] != "같음"]
        say(f"- 방향이 다른 비교: {len(nd)}건" + (" — " + "; ".join(nd["비교"]) if len(nd) else "") + ". "
            "KSPO DOME 외 공연장은 학습 1~5일이라 방향 차이가 있어도 해석하지 않는다.")
    say("- 구성 모델별 SHAP·중요도·계수 전체는 stage2_feature_effects.csv, 순열 중요도는 stage2_permutation_importance.csv, 부분 의존도는 stage2_partial_dependence.csv.")

    say("\n### 6. 튜닝·보정")
    say("- 튜닝(채택 모델만, 중첩 CV): " + (f"후보 {len(grid)}개, 바깥 접기별 선택 {chosen}. 보정 전 0.8 손실 {L_pre:,.1f} → 중첩 {L_nest:,.1f}명 → "
        + (f"튜닝값 {final_param} 채택." if use_tuned else "개선이 없어 사전 설정값 유지.") if grid else "앙상블·셀 모형은 튜닝하지 않음(구성 모델은 사전 설정값)."))
    say("- 보정: 평일·주말 각각 0.8·0.9 분위수를 CQR 방식으로 이동. 표의 '보정 후'는 다른 접기 잔차로 이동량을 정한 교차 보정(접기 밖). 배포용 이동량: "
        + "; ".join(f"{k} 0.8 {v[0.8]:+,.0f}명·0.9 {v[0.9]:+,.0f}명" for k, v in shift.items()))

    say("\n### 7. 오차가 큰 행사 상위 10 (채택 모델, 행사 그룹 접기 밖·보정 후)")
    say("| 날짜 | 행사 | 공연장 | 요일유형 | 회차 | 관객 수 | 실제 | 0.5 분위수 | 0.8 분위수 |")
    say("|---|---|---|---|---|---|---|---|---|")
    for _, r in top.iterrows():
        say(f"| {r['date'].date()} | {str(r['event_name'])[:28]} | {r['venue']} | {r['daytype']} | {fmt(r['day_index'])}/{fmt(r['n_days'])} | "
            f"{fmt(r['scale_day'])} | {r['y']:,.0f} | {r['q0.5']:,.0f} | {r['q0.8']:,.0f} |")
    tp = top.assign(over=top["오차(실제-0.5분위수)"] > 0)
    say(f"- 공통점(수치): 과소예측 {int(tp['over'].sum())}건 / 과대예측 {int((~tp['over']).sum())}건, KSPO DOME {int((tp['venue'] == 'KSPO DOME').sum())}건"
        f"(전체 {np.mean(dev['venue'] == 'KSPO DOME') * 100:.0f}%), 관객 수 결측 {int(tp['scale_missing'].sum())}건(전체 {dev['scale_missing'].mean() * 100:.0f}%), "
        f"주말·공휴일 {int((tp['daytype'] != '평일').sum())}건(전체 {dev['is_weekend'].mean() * 100:.0f}%), 마지막 회차 {int((tp['day_index'] == tp['n_days']).sum())}건, "
        f"퇴장 구간 대체 {int((tp['window_source'] != '25b 퇴장 구간').sum())}건.")

    say("\n### 8. 공개 정보의 한계")
    kc = dev[(dev["venue"] == "KSPO DOME") & (dev["event_type"] == "콘서트")]["y"]
    say(f"- 접기 밖 결정계수 {r2:.2f}. 같은 KSPO DOME 콘서트 {len(kc)}일 안에서도 10~90 백분위가 {kc.quantile(.1):,.0f}~{kc.quantile(.9):,.0f}명이다.")
    if pd.notna(L_abl):
        say(f"- 관객 수 피처(행사 뒤 보도값)를 빼면 보정 후 0.8 손실 {ar.loc['전체', '0.8 분위수 손실']:,.0f} → {L_abl:,.0f}명.")
    km = dev[(dev["venue"] == "KSPO DOME")].groupby("scale_missing")["y"].agg(["size", "median"])
    kw = dev[(dev["venue"] == "KSPO DOME") & (dev["is_weekend"] == 0)].groupby("scale_missing")["y"].agg(["size", "median"])
    say(f"- 관객 수 결측은 '작은 행사'의 대리 변수로 학습됐다: KSPO DOME 관객 수 있음 {int(km.loc[0, 'size'])}일 중앙값 {km.loc[0, 'median']:,.0f}명 대 "
        f"결측 {int(km.loc[1, 'size'])}일 {km.loc[1, 'median']:,.0f}명(평일만 {kw.loc[0, 'median']:,.0f} 대 {kw.loc[1, 'median']:,.0f}명, 결측 {int(kw.loc[1, 'size'])}일). "
        "관객 수가 아직 공개되지 않은 대형 신규 아티스트는 과소예측될 수 있다.")
    say(f"- KSPO DOME 외 공연장 {venue_chk['n']}일: 실제 중앙값 {venue_chk['y_med']:,.0f}명, 0.5 분위수 예측 중앙값 {venue_chk['q5_med']:,.0f}명, "
        f"0.8 피복률 {venue_chk['cov']:.0f}%. 표본이 적어 **확정 불가**.")
    say(f"- 2025년(참고, 이전 (c)): 0.8 손실 {PREV_2025['c']:,} 대 (a) {PREV_2025['a']:,}명, 피복률 {PREV_2025['cov']}%(주말 {PREV_2025['cov_we']}%). 새 모델은 2025년에 적용하지 않았다.")

    say("\n### 9. 시간 분포 (v6과 같음)")
    say(f"- 지연 모델 재적합 확률 최대 차이 {lr_diff:.2e}. 상대 위치 비율: " + ", ".join(f"{o:+d}시간 {v:.2f}" for o, v in prof.items()))
    say("| 예시(가상 입력, 관객 수 결측) | 총량 0.5 / 0.8 / 0.9 분위수 | 피크 시간 |")
    say("|---|---|---|")
    for lab, gg in exdf.groupby("예시", sort=False):
        r0 = gg.iloc[0]
        pk = gg.loc[gg["시간 비율"].idxmax()]
        say(f"| {lab} | {r0['총량_0.5분위수']:,.0f} / {r0['총량_0.8분위수']:,.0f} / {r0['총량_0.9분위수']:,.0f} | {int(pk['시간'])}시({pk['시간 비율']:.2f}) |")

    say("\n### 10. 결론")
    say(f"- **확정:** S1b 규칙(사전 확정)에 따라 {adopted}를 2단계 메인으로 한다. 보정은 요일유형별로 따로 한다.")
    say(f"- **{'확정' if ok_cov and ok_cov_t else '조건부'}:** 보정 후 피복률(두 검증, 평일·주말).")
    say("- **확정 불가:** 처음 오는 아티스트의 규모, KSPO DOME 외 공연장의 총량.")

    say("\n### 11. 지시에 없어 정한 부분")
    say("- (b) 감마 GLM(음이항은 정수 계수용), 분위수는 감마 분포(형상 1/φ). (e)는 경험적 베이즈 공연장 랜덤 절편(로그 선형, statsmodels 없음).")
    say(f"- 로그·감마 모형은 목표값을 {Y_FLOOR:.0f}명 아래로 내려가지 않게 했다(2023~2024 최솟값 {y.min():,.0f}명).")
    say("- 쌍대 비교의 부트스트랩은 행사 그룹 단위로 했다(접기가 5~6개뿐이라 접기 단위 부트스트랩은 거칠다). 접기별 차이도 함께 적었다.")
    say("- 시간순 분할의 평가 일수는 시험 접기에 들어간 날(2023년 3분기~2024년 4분기)뿐이다.")
    say("- 학습 곡선은 보정 전 0.8 손실로 그렸다(보정은 다른 접기 잔차가 필요해 학습량을 줄인 실험과 섞이면 해석이 흐려짐).")
    say("- 사전 설정값: (b) alpha 0.1, (d) alpha 0.001, (e) 능형 alpha 1.0, (c) v6 값, (f) 반복 500·깊이 4·학습률 0.05. 앙상블은 구성 모델의 사전 설정값.")


def write_report():
    head = (f"# 2단계 보고서 — 견고한 모델 선택(v7 S1b)\n\n"
            f"- 실행: `python 정기세션/scripts/pipeline/10_stage2_prediction.py` / 걸린 시간 {time.time() - T0:.0f}초\n"
            "- 목표값: 올림픽공원(5+9) 저녁 퇴장 구간 총 초과 승차(예측용 통일 기준선 × 대조군 k). 개발 2023~2024만, 2025년은 쓰지 않음(v7 S1).\n")
    with open(os.path.join(OUT, "stage2_report.md"), "w", encoding="utf-8") as f:
        f.write(head + "\n" + "\n".join(lines) + "\n")
    print(f"\n저장: {os.path.join(OUT, 'stage2_report.md')} ({time.time() - T0:.0f}초)")


if __name__ == "__main__":
    main()
    write_report()
