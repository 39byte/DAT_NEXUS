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
모델: (a) 공연장 × 유형 기준(셀 경험 분위수) (b) 포아송 회귀 + 배수 오차 분위수 (c) LightGBM 분위수 0.5·0.8·0.9
비교: 22번(13번 기반 시간대별 LightGBM, 누수 제거판)을 같은 목표값·같은 분할로 다시 계산.
검증: 2023~2024만. 행사 그룹 5겹(메인), 시간순 확장 창, 아티스트 그룹 5겹(민감도). 2025년은 채택 모델 하나에 한 번만.
  개발 중에는 NEXUS_STAGE2_LOCK=1 로 2025년 평가를 건너뛴다.
시간 분포: 03_exit_window(23b) 지연 모델(다항 로지스틱)을 같은 입력으로 다시 맞춰 피크 시간 확률을 내고, 학습 기간 퇴장 구간의
  피크 기준 시간대 비율과 합성해 총량을 시간대로 나눈다. 예정 종료 시각이 없으면 공연장·요일유형별 피크 시간 경험 분포를 쓴다.

실행 (프로젝트 루트):  python 정기세션/scripts/pipeline/10_stage2_prediction.py
입력: data/processed/panel_all_v2.parquet, events_all_v2.csv, excluded_dates.csv, calendar.csv, kopis_detail_cache.json,
      data/external/events_timing_filled.csv, ASOS 108 시간 자료, 원자료 sub_*.csv(대조군),
      outputs/25b_exit_windows_v3.csv, 23b_exit_windows_v2.csv, 23b_delay_model_probs.csv, hyperparameter_best_params.json(팀장 13번, 읽기만)
산출: outputs/stage2_report.md, stage2_model_comparison.csv, stage2_event_days.csv, stage2_oof_predictions.csv,
      stage2_feature_effects.csv, stage2_top_errors.csv, stage2_examples.csv, stage2_test2025.csv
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
from common.stage2 import (COVER_OK, DEV_YEARS, EVENING, GLM_GRID, HOURS, IMPROVE_RULE, LGB_BASE, LGB_GRID,  # noqa: E402
                           LOCK, NUM, NUM_NOSCALE, PSY, QS, SEED, TEST_YEAR, CAT, GLM_ALPHA, CellModel, GLMModel,
                           LGBModel, day_features, delay_lr, event_groups, fill_run_days, hour_profile, hour_split,
                           k_excess, metric_row, monotone, olympic_panel, pinball, run_cv, segments, splits_group,
                           splits_time, weather, window_sum)   # 모델·피처·분할·시간 분포 공통 코드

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
    # 팀장 13번 산출은 항상 정기세션/outputs/에 있다(NEXUS_OUT과 무관, 읽기만)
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

    # ---- 교차검증
    g_ev = dev["group"].to_numpy()
    actor_codes = dev["actor"].astype("category").cat.codes.to_numpy()
    schemes = {"행사 그룹 5겹(메인)": splits_group(g_ev), "시간순 확장 창(분기)": splits_time(dev["date"].to_numpy(), g_ev),
               "아티스트 그룹 5겹(민감도)": splits_group(actor_codes)}
    fns = {"(a) 공연장 × 유형 기준": CellModel, "(b) 포아송 회귀": GLMModel, "(c) LightGBM 분위수": LGBModel,
           "22번 시간대별 회귀(누수 제거판)": lambda: Hourly22(hh, params13)}
    print("[교차검증] ...", flush=True)
    oof, rows = {}, []
    for sname, folds in schemes.items():
        for mname, fn in fns.items():
            P = run_cv(fn, dev, folds)
            oof[(sname, mname)] = P
            for seg, sel in segments(dev).items():
                rows.append({"분할": sname, "모델": mname, "구간": seg, **metric_row(dev["y"], P, sel)})
    cmp = pd.DataFrame(rows)

    # ---- 판단 규칙
    main_s = "행사 그룹 5겹(메인)"
    g = cmp[(cmp["분할"] == main_s) & (cmp["구간"] == "전체")].set_index("모델")
    La, Lb, Lc = (g.loc[m, "0.8 분위수 손실"] for m in ["(a) 공연장 × 유형 기준", "(b) 포아송 회귀", "(c) LightGBM 분위수"])
    gain_c = (La - Lc) / La
    adopted = "(c) LightGBM 분위수" if gain_c >= IMPROVE_RULE else "(b) 포아송 회귀"

    # ---- 중첩 CV 튜닝 (채택 모델만, 한 번)
    print(f"[튜닝] {adopted} 중첩 CV ...", flush=True)
    grid = LGB_GRID if adopted.startswith("(c)") else GLM_GRID
    mk = (lambda p: (lambda: LGBModel(p))) if adopted.startswith("(c)") else (lambda a: (lambda: GLMModel(a)))

    def inner_best(sub):
        f_in = splits_group(sub["group"].to_numpy(), k=3, seed=SEED + 1)
        sc = [pinball(sub["y"], run_cv(mk(p), sub, f_in)[0.8], 0.8) for p in grid]
        return grid[int(np.argmin(sc))]
    P_nest = {q: np.full(len(dev), np.nan) for q in QS}
    chosen = []
    for tr, te in schemes[main_s]:
        best = inner_best(dev.iloc[tr].reset_index(drop=True))
        chosen.append(best)
        pr = mk(best)().fit(dev.iloc[tr]).predict(dev.iloc[te])
        for q in QS:
            P_nest[q][te] = pr[q]
    L_nest = pinball(dev["y"], P_nest[0.8], 0.8)
    L_pre = g.loc[adopted, "0.8 분위수 손실"]
    final_param = inner_best(dev)
    use_tuned = L_nest <= L_pre
    P_main = P_nest if use_tuned else oof[(main_s, adopted)]
    final_fn = mk(final_param) if use_tuned else fns[adopted]
    for seg, sel in segments(dev).items():
        rows.append({"분할": main_s, "모델": adopted + " — 중첩 CV 튜닝", "구간": seg, **metric_row(dev["y"], P_nest, sel)})

    # ---- 피복률 재보정 (CQR 방식: 접기 밖 잔차의 분위수만큼 이동)
    cov8 = np.mean(dev["y"] <= P_main[0.8])
    recal = not (COVER_OK[0] <= cov8 <= COVER_OK[1])
    shift = {q: (np.quantile(dev["y"] - P_main[q], q) if recal else 0.0) for q in (0.8, 0.9)}
    shift[0.5] = 0.0
    P_cal = monotone({q: P_main[q] + shift[q] for q in QS})
    if recal:
        for seg, sel in segments(dev).items():
            rows.append({"분할": main_s, "모델": adopted + " — 재보정 후(같은 접기 밖 예측, 표본 안 확인)", "구간": seg,
                         **metric_row(dev["y"], P_cal, sel)})
    cmp = pd.DataFrame(rows)
    cmp.to_csv(os.path.join(OUT, "stage2_model_comparison.csv"), index=False, encoding="utf-8-sig")

    # ---- 피처 기여: (b) 계수, (c) SHAP (2023~2024 전체 학습)
    import shap
    glm = GLMModel().fit(dev)
    lgbm = LGBModel().fit(dev)
    sv = shap.TreeExplainer(lgbm.m[0.8]).shap_values(lgbm.X(dev))
    eff = pd.concat([
        pd.DataFrame({"모델": "(b) 포아송 회귀", "피처": glm.cols, "값": glm.m.coef_, "설명": "표준화 계수(로그 배수). exp(값) = 1 표준편차(범주는 기준 대비) 증가 시 평균 배수"}),
        pd.DataFrame({"모델": "(c) LightGBM 0.8 분위수", "피처": lgbm.X(dev).columns, "값": np.abs(sv).mean(axis=0), "설명": "mean |SHAP| (명)"})])
    eff.to_csv(os.path.join(OUT, "stage2_feature_effects.csv"), index=False, encoding="utf-8-sig")

    # ---- 제거 실험: 관객 수 빼기 (공개 일정·공연장·가격만)
    abl_fn = (lambda: LGBModel(final_param if use_tuned else None, NUM_NOSCALE)) if adopted.startswith("(c)") else \
        (lambda: GLMModel(final_param if use_tuned else GLM_ALPHA, NUM_NOSCALE))
    P_abl = run_cv(abl_fn, dev, schemes[main_s])
    L_abl = pinball(dev["y"], P_abl[0.8], 0.8)

    # ---- KSPO DOME 외 공연장: 표본이 적어 공연장 효과를 못 배우는지 확인 (공연장 범주 대신 수용 인원을 쓴 경우와 비교)
    nk = (dev["venue"] != "KSPO DOME").to_numpy()
    P_cap = run_cv(lambda: LGBModel(final_param if use_tuned else None, NUM + ["capacity_sum"], [c for c in CAT if c != "venue"]),
                   dev, schemes[main_s])
    venue_chk = {"n": int(nk.sum()), "y_med": float(np.median(dev["y"][nk])), "q5_med": float(np.median(P_main[0.5][nk])),
                 "L_venue": pinball(dev["y"][nk], P_main[0.8][nk], 0.8), "L_cap": pinball(dev["y"][nk], P_cap[0.8][nk], 0.8),
                 "L_cap_all": pinball(dev["y"], P_cap[0.8], 0.8)}

    # ---- 오차 상위 10
    od = dev[["date", "event_name", "venue", "event_type", "daytype", "n_days", "day_index", "scale_day", "scale_missing", "price_max",
              "scheduled_end", "baseline_method", "window_source", "y"]].copy()
    for q in QS:
        od[f"q{q}"] = P_cal[q]
    od["오차(실제-0.5분위수)"] = od["y"] - od["q0.5"]
    od.to_csv(os.path.join(OUT, "stage2_oof_predictions.csv"), index=False, encoding="utf-8-sig")
    top = od.reindex(od["오차(실제-0.5분위수)"].abs().sort_values(ascending=False).index).head(10)
    top.to_csv(os.path.join(OUT, "stage2_top_errors.csv"), index=False, encoding="utf-8-sig")

    # ---- 시간 분포와 예시 3건
    lr, Xd, lr_diff = delay_lr()
    prof = hour_profile(ex_p, dev_sig[dev_sig["date"].isin(dev["date"])])
    pk = dev_sig.copy()
    peak_emp = {}
    for (vn, dt), gg in pk.groupby(["venue", "daytype"]):
        if len(gg) >= 5:
            peak_emp[(vn, dt)] = gg["exit_peak_hour"].value_counts(normalize=True).to_dict()
    for dt, gg in pk.groupby("daytype"):
        peak_emp[("*", dt)] = gg["exit_peak_hour"].value_counts(normalize=True).to_dict()
    final = final_fn().fit(dev)
    import joblib   # 27번 파이프라인(common/pipeline.py)이 불러 쓰는 총량 모델: 메인 (c)와 대안 (a)
    joblib.dump({"메인": {"이름": adopted, "모델": final, "이동": shift}, "대안": {"이름": "(a) 공연장 × 유형 기준", "모델": CellModel().fit(dev),
                 "이동": {q: 0.0 for q in QS}}, "학습": "2023~2024 전체", "피처": NUM + CAT,
                 "시간분포": {"지연모델": lr, "상대위치비율": prof, "피크경험분포": peak_emp}},
                os.path.join(OUT, "stage2_models.joblib"))
    med = dev[NUM].median()
    examples = [
        ("평일 KSPO DOME 콘서트", dict(venue="KSPO DOME", event_type="콘서트", daytype="평일", month=10, dow=4, n_days=3, day_index=1,
                                    price_max=154000, price_min=99000, scheduled_end=22.0, concurrent_count=1, holiday_eve=0,
                                    rain_evening=0, temp_evening=15.0)),
        ("주말 88잔디마당 페스티벌", dict(venue="88잔디마당", event_type="페스티벌", daytype="토", month=6, dow=5, n_days=2, day_index=1,
                                     price_max=165000, price_min=165000, scheduled_end=22.0, concurrent_count=1, holiday_eve=0,
                                     rain_evening=0, temp_evening=24.0)),
        ("평일 올림픽홀 공연", dict(venue="올림픽홀", event_type="콘서트", daytype="평일", month=11, dow=2, n_days=1, day_index=1,
                                price_max=110000, price_min=88000, scheduled_end=21.5, concurrent_count=1, holiday_eve=0,
                                rain_evening=0, temp_evening=8.0))]
    ex_rows = []
    for lab, inp in examples:
        r = {**inp, "is_first_day": int(inp["day_index"] == 1), "is_last_day": int(inp["day_index"] == inp["n_days"]),
             "is_weekend": int(inp["daytype"] != "평일"), "price_missing": 0, "scale_day": np.nan, "scale_missing": 1,
             "sched_end_missing": 0}
        r["season"] = "겨울" if r["month"] in (12, 1, 2) else "봄" if r["month"] in (3, 4, 5) else "여름" if r["month"] in (6, 7, 8) else "가을"
        x = pd.DataFrame([r])
        Q = final.predict(x)
        Q = monotone({q: Q[q] + shift[q] for q in QS})
        share, src, _ = hour_split(r["scheduled_end"], r["is_weekend"] == 1, int(r["venue"] == "KSPO DOME"), r["venue"], r["daytype"],
                                   lr, Xd, prof, peak_emp)
        for h in EVENING:
            ex_rows.append({"예시": lab, "입력": json.dumps(inp, ensure_ascii=False), "시간분포_출처": src, "시간": h, "시간 비율": share[h],
                            "총량_0.5분위수": Q[0.5][0], "총량_0.8분위수": Q[0.8][0], "총량_0.9분위수": Q[0.9][0],
                            "시간대_0.5분위수×비율": Q[0.5][0] * share[h], "시간대_0.8분위수×비율": Q[0.8][0] * share[h]})
    exdf = pd.DataFrame(ex_rows)
    exdf.to_csv(os.path.join(OUT, "stage2_examples.csv"), index=False, encoding="utf-8-sig")

    # ---- 2025 잠긴 테스트 (채택 모델 하나, 한 번)
    t_rows = []
    if not LOCK:
        Pt = final.predict(test)
        Pt = monotone({q: Pt[q] + shift[q] for q in QS})
        for seg, sel in segments(test).items():
            t_rows.append({"구간": seg, **metric_row(test["y"], Pt, sel)})
        tt = test[["date", "event_name", "venue", "event_type", "daytype", "baseline_method", "window_source", "y"]].copy()
        for q in QS:
            tt[f"q{q}"] = Pt[q]
        tt.to_csv(os.path.join(OUT, "stage2_test2025.csv"), index=False, encoding="utf-8-sig")
        ref = CellModel().fit(dev)
        Pa = ref.predict(test)
        ref_t = metric_row(test["y"], Pa, np.ones(len(test), bool))
    tdf = pd.DataFrame(t_rows)

    # =============================================================
    # 보고서
    # =============================================================
    report(de, use, dev, test, cmp, g, La, Lb, Lc, gain_c, adopted, L_nest, L_pre, chosen, final_param, use_tuned, cov8, recal, shift,
           P_cal, eff, L_abl, top, od, lr_diff, prof, exdf, tdf, None if LOCK else ref_t, meth_p, meth_p0, ex_p, venue_chk)


def _hh(s):
    if pd.isna(s) or str(s).strip() == "":
        return np.nan
    m = re.match(r"^(\d{1,2}):(\d{2})$", str(s).split("|")[-1].strip())
    return float(m.group(1)) + float(m.group(2)) / 60 if m else np.nan


def fmt(v, d=0):
    return "-" if pd.isna(v) else f"{v:,.{d}f}"


def report(de, use, dev, test, cmp, g, La, Lb, Lc, gain_c, adopted, L_nest, L_pre, chosen, final_param, use_tuned, cov8, recal, shift,
           P_cal, eff, L_abl, top, od, lr_diff, prof, exdf, tdf, ref_t, meth_p, meth_p0, ex_p, venue_chk):
    y = dev["y"].to_numpy()
    q5 = P_cal[0.5]
    r2 = 1 - np.sum((y - q5) ** 2) / np.sum((y - y.mean()) ** 2)
    main_s = "행사 그룹 5겹(메인)"
    c_all = cmp[(cmp["구간"] == "전체")]
    m22 = g.loc["22번 시간대별 회귀(누수 제거판)"]
    ev_days = de[~de["psy_excluded"]]
    fri = de[(de["dow"] == 4)]
    fri_gain = int((fri["y"].notna() & fri["y_widen_off"].isna()).sum())
    both = de.dropna(subset=["y", "y_symmetric"])
    corr = np.corrcoef(both["y"], both["y_symmetric"])[0, 1]

    say("## 한 페이지 요약")
    say(f"- **채택 모델: {adopted}.** 행사 그룹 5겹 교차검증(2023~2024, {len(dev)}일)에서 0.8 분위수 손실은 (a) 공연장 × 유형 기준 "
        f"{La:,.0f}, (b) 포아송 회귀 {Lb:,.0f}, (c) LightGBM {Lc:,.0f}명이다. (c)는 (a)보다 {gain_c * 100:+.1f}% "
        f"{'줄여 기준 5%를 넘었다' if gain_c >= IMPROVE_RULE else '줄이는 데 그쳐 기준 5%에 못 미쳤다'} → 판단 규칙대로 {adopted}를 메인으로 한다.")
    say(f"- 22번 시간대별 회귀(누수 제거판, 같은 목표값·같은 분할)는 0.8 분위수 손실 {m22['0.8 분위수 손실']:,.0f}명, MAE {m22['MAE(0.5 분위수)']:,.0f}명"
        f"(채택 모델 MAE {g.loc[adopted, 'MAE(0.5 분위수)']:,.0f}명). 점 예측이라 분위수를 낼 수 없다.")
    say(f"- 0.8 분위수 피복률(채택 모델{', 튜닝 후' if use_tuned else ''}, 접기 밖): {cov8 * 100:.2f}% → "
        + ("허용 범위(70~90%) 밖이라 재보정했다(0.8 분위수 " + f"{shift[0.8]:+,.0f}명, 0.9 분위수 {shift[0.9]:+,.0f}명 이동)." if recal else "허용 범위(70~90%) 안이라 재보정하지 않았다."))
    if ref_t is not None and len(tdf):
        t = tdf.set_index("구간").loc["전체"]
        say(f"- **2025년 잠긴 테스트(한 번, {int(t['평가일수'])}일):** 0.8 분위수 손실 {t['0.8 분위수 손실']:,.0f}명, 피복률 {t['0.8 분위수 피복률(%)']:.1f}%, "
            f"MAE {t['MAE(0.5 분위수)']:,.0f}명. 같은 날 (a) 기준은 0.8 분위수 손실 {ref_t['0.8 분위수 손실']:,.0f}명, 피복률 {ref_t['0.8 분위수 피복률(%)']:.1f}% "
            f"→ (c)의 개선은 {(ref_t['0.8 분위수 손실'] - t['0.8 분위수 손실']) / ref_t['0.8 분위수 손실'] * 100:+.1f}%로, 개발 CV의 {gain_c * 100:+.1f}%가 유지되지 않았다"
            "(시간순·아티스트 분할에서도 5% 미만, 3절).")
    else:
        say("- 2025년 잠긴 테스트: 개발 실행이라 건너뜀(NEXUS_STAGE2_LOCK=1).")
    say(f"- **한계(확정):** 행사 전 공개 정보로 설명되는 몫이 작다. 접기 밖 중앙값 예측의 결정계수 {r2:.2f}, 목표값 표준편차 {np.std(y):,.0f}명 대비 "
        f"MAE {np.mean(np.abs(y - q5)):,.0f}명. 관객 수 피처를 빼면 0.8 분위수 손실이 {L_pre if not use_tuned else L_nest:,.0f} → {L_abl:,.0f}명.")
    if ref_t is not None and len(tdf):
        say(f"- **팀 결정(2단계 확인 후):** 사전 규칙(개발 데이터 기준)대로 (c)를 메인으로 유지하고, 2025년 결과로 모델을 바꾸지 않는다. "
            f"단 (c)는 2025년에 (a)와 성능이 거의 같다(+{(ref_t['0.8 분위수 손실'] - tdf.set_index('구간').loc['전체', '0.8 분위수 손실']) / ref_t['0.8 분위수 손실'] * 100:.1f}%). "
            f"결정계수가 {r2:.2f}이라 행사 전 공개 정보로 설명되는 비율이 낮다. 27번 파이프라인은 총량 모델을 바꿔 끼울 수 있게 만들고 (a)를 대안으로 둔다.")
    say("- 판단 필요: 없음(판단 규칙대로 결정). 다음 단계 선택만 남음.\n")

    say("| 모델 (행사 그룹 5겹, 2023~2024) | 0.8 분위수 손실 | 0.8 분위수 피복률 | 과소예측(실제 > 0.8 분위수) | MAE |")
    say("|---|---|---|---|---|")
    for m, r in g.iterrows():
        say(f"| {m} | {r['0.8 분위수 손실']:,.0f} | {r['0.8 분위수 피복률(%)']:.1f}% | {r['과소예측 비율(%, 실제 > 0.8 분위수)']:.1f}% | {r['MAE(0.5 분위수)']:,.0f} |")

    say("\n## 상세")
    say("### 1. 목표값과 표본")
    say(f"- 행사일 {len(de)}일(2023~2025, events_all_v2). 싸이 심야 공연 3일 제외(퇴장이 관측 범위 밖, 25b와 같은 처리). "
        f"예측용 기준선이 없어 목표값을 못 만든 날 {int(ev_days['y'].isna().sum())}일"
        f"(연도별 " + ", ".join(f"{y_} {int(n)}" for y_, n in ev_days[ev_days['y'].isna()].groupby('year').size().items()) + "; "
        "과거 창만 쓰므로 자료가 시작되는 2023년 초에 몰림).")
    say(f"- 모델 표본: 2023~2024 {len(dev)}일(평일 {int((dev['is_weekend'] == 0).sum())}, 주말·공휴일 {int(dev['is_weekend'].sum())}), "
        f"2025 잠긴 테스트 {len(test)}일. 행사 그룹 {dev['group'].nunique()}개(같은 공연의 여러 회차·같은 날 여러 행사를 묶음).")
    say(f"- **금요일 기준선 창 확대(결정):** v2 1절의 '예측용은 금요일도 부족하면 과거 365일까지 확대 허용'에 따라 금요일에도 창 확대·대조군 보완을 "
        f"켰다. 그 결과 목표값이 생긴 금요일 행사일 {fri_gain}일(대부분 2025년 하반기). baseline_method는 피처로 쓰지 않았다.")
    mc = use.groupby(use["baseline_method"]).size()
    say("- 목표값의 기준선 방식: " + ", ".join(f"{k} {v}일" for k, v in mc.items()))
    ws = use["window_source"].value_counts()
    say("- 퇴장 구간 출처: " + ", ".join(f"{k} {v}일" for k, v in ws.items()))
    say(f"- 목표값 분포(2023~2024): 중앙값 {np.median(y):,.0f}명, IQR {np.percentile(y, 25):,.0f}~{np.percentile(y, 75):,.0f}명, "
        f"최대 {y.max():,.0f}명, 음수 {int((y < 0).sum())}일.")
    say(f"- 확인: 같은 퇴장 구간에서 분석용(대칭 창, 25b 정의) 목표값과의 상관 {corr:.3f}({len(both)}일). 예측용은 과거 창만 써서 서비스에서 실제로 "
        "알 수 있는 기준선과 같다.")

    say("\n### 2. 모델 비교 (평일·주말 나눔)")
    for sname in cmp["분할"].unique():
        say(f"\n**{sname}**\n")
        say("| 모델 | 구간 | 일수 | 0.8 손실 | 0.5 손실 | 0.9 손실 | 0.8 피복률 | 0.9 피복률 | 과소예측(>0.8) | 큰 과소예측(>0.9) | MAE |")
        say("|---|---|---|---|---|---|---|---|---|---|---|")
        for _, r in cmp[cmp["분할"] == sname].iterrows():
            say(f"| {r['모델']} | {r['구간']} | {r['평가일수']} | {r['0.8 분위수 손실']:,.0f} | {r['0.5 분위수 손실']:,.0f} | {r['0.9 분위수 손실']:,.0f} | "
                f"{r['0.8 분위수 피복률(%)']:.1f}% | {r['0.9 분위수 피복률(%)']:.1f}% | {r['과소예측 비율(%, 실제 > 0.8 분위수)']:.1f}% | "
                f"{r['큰 과소예측 비율(%, 실제 > 0.9 분위수)']:.1f}% | {r['MAE(0.5 분위수)']:,.0f} |")
    say("- 22번 모델은 점 예측이므로 세 분위수에 같은 값을 넣어 계산했다(분위수 손실·피복률은 참고용).")

    say("\n### 3. 판단 규칙 적용")
    say(f"- 규칙 1: (c)의 0.8 분위수 손실 개선 = ({La:,.1f} − {Lc:,.1f}) / {La:,.1f} = {gain_c * 100:+.1f}% "
        f"{'≥' if gain_c >= IMPROVE_RULE else '<'} 5% → **{adopted}** 메인.")
    for sname in ["시간순 확장 창(분기)", "아티스트 그룹 5겹(민감도)"]:
        gg = c_all[c_all["분할"] == sname].set_index("모델")
        ga = (gg.loc["(a) 공연장 × 유형 기준", "0.8 분위수 손실"] - gg.loc["(c) LightGBM 분위수", "0.8 분위수 손실"]) / gg.loc["(a) 공연장 × 유형 기준", "0.8 분위수 손실"]
        say(f"  - {sname}에서 같은 계산: {ga * 100:+.1f}% → {'같은 결론' if (ga >= IMPROVE_RULE) == (gain_c >= IMPROVE_RULE) else '결론이 다름(조건부)'}")
    say(f"- 규칙 3(튜닝, 중첩 CV 한 번): 바깥 5겹 × 안쪽 3겹, 후보 {len(LGB_GRID) if adopted.startswith('(c)') else len(GLM_GRID)}개, 안쪽 기준 0.8 분위수 손실. "
        f"바깥 접기별 선택: {chosen}. 튜닝 전 {L_pre:,.1f} → 중첩 CV {L_nest:,.1f}명 → "
        + (f"튜닝값 채택(전체 2023~2024 안쪽 CV로 고른 값: {final_param})." if use_tuned else "개선이 없어 사전에 정한 값 유지."))
    say(f"- 규칙 2(피복률): 0.8 분위수 피복률 {cov8 * 100:.2f}% → " + ("재보정(CQR 방식: 접기 밖 잔차 y − q의 τ 분위수만큼 이동). "
        f"이동량 0.8: {shift[0.8]:+,.0f}명, 0.9: {shift[0.9]:+,.0f}명. 재보정 후 값은 같은 접기 밖 예측으로 확인한 표본 안 값이라 2025년 결과로 다시 본다."
        if recal else "범위 안, 재보정 없음."))

    say("\n### 4. 피처 기여")
    b = eff[eff["모델"] == "(b) 포아송 회귀"].assign(a=lambda x: x["값"].abs()).sort_values("a", ascending=False).head(10)
    c = eff[eff["모델"] == "(c) LightGBM 0.8 분위수"].sort_values("값", ascending=False).head(10)
    say("| 순위 | (b) 포아송 회귀: 피처 | 표준화 계수 → 배수 | (c) LightGBM 0.8 분위수: 피처 | mean abs SHAP(명) |")
    say("|---|---|---|---|---|")
    for i in range(10):
        rb, rc = b.iloc[i], c.iloc[i]
        say(f"| {i + 1} | {rb['피처']} | {rb['값']:+.3f} → ×{np.exp(rb['값']):.2f} | {rc['피처']} | {rc['값']:,.0f} |")
    say("- 전체 값은 stage2_feature_effects.csv. 범주 계수는 첫 수준(가나다순) 대비이고, 수치형은 1 표준편차 증가 기준이다.")

    say("\n### 5. 오차가 큰 행사 상위 10 (채택 모델, 행사 그룹 접기 밖)")
    say("| 날짜 | 행사 | 공연장 | 요일유형 | 회차 | 관객 수 | 실제 | 0.5 분위수 | 0.8 분위수 |")
    say("|---|---|---|---|---|---|---|---|---|")
    for _, r in top.iterrows():
        say(f"| {r['date'].date()} | {str(r['event_name'])[:28]} | {r['venue']} | {r['daytype']} | {fmt(r['day_index'])}/{fmt(r['n_days'])} | "
            f"{fmt(r['scale_day'])} | {r['y']:,.0f} | {r['q0.5']:,.0f} | {r['q0.8']:,.0f} |")
    tp = top.assign(over=top["오차(실제-0.5분위수)"] > 0)
    say(f"- 공통점(수치): 과소예측 {int(tp['over'].sum())}건 / 과대예측 {int((~tp['over']).sum())}건, KSPO DOME {int((tp['venue'] == 'KSPO DOME').sum())}건"
        f"(전체 표본 {np.mean(dev['venue'] == 'KSPO DOME') * 100:.0f}%), 관객 수 결측 {int(tp['scale_missing'].sum())}건(전체 {dev['scale_missing'].mean() * 100:.0f}%), "
        f"주말·공휴일 {int((tp['daytype'] != '평일').sum())}건(전체 {dev['is_weekend'].mean() * 100:.0f}%), 첫날 {int((tp['day_index'] == 1).sum())}건, "
        f"퇴장 구간 대체 {int((tp['window_source'] != '25b 퇴장 구간').sum())}건.")

    say("\n### 6. 정직한 한계")
    kc = dev[(dev["venue"] == "KSPO DOME") & (dev["event_type"] == "콘서트")]["y"]
    say(f"- 같은 공연장·같은 유형 안에서도 규모 차이가 크다: KSPO DOME 콘서트 {len(kc)}일의 목표값 IQR {kc.quantile(.25):,.0f}~{kc.quantile(.75):,.0f}명, "
        f"10~90 백분위 {kc.quantile(.1):,.0f}~{kc.quantile(.9):,.0f}명. 아티스트 인기도를 대신할 공개 피처(가격·회차·연속 일수)로는 이 차이를 대부분 설명하지 못한다.")
    say(f"- 접기 밖 중앙값 예측의 결정계수 {r2:.2f}. 관객 수(행사 DB 웹 조사값, 결측 {dev['scale_missing'].mean() * 100:.0f}%)를 빼면 0.8 분위수 손실 "
        f"{(L_nest if use_tuned else L_pre):,.0f} → {L_abl:,.0f}명. 관객 수는 대개 행사 뒤 보도로 알려지므로, 서비스에서는 '예상 관객'(예매 정보 등)을 따로 구해야 같은 효과를 낸다.")
    say(f"- KOPIS 가격은 {100 - dev['price_missing'].mean() * 100:.0f}% 행사일에만 있다(KOPIS 매칭이 없는 행사·보정 추가 행사는 결측 + 플래그). "
        f"예정 종료 시각은 {100 - dev['sched_end_missing'].mean() * 100:.0f}% 행사일에 있다.")
    vc = venue_chk
    say(f"- **KSPO DOME 쏠림:** 2023~2024 표본 {len(dev)}일 중 KSPO DOME 외 공연장은 {vc['n']}일(공연장당 1~5일)뿐이라 공연장 효과를 배우지 못한다. "
        f"이 날들의 실제 중앙값 {vc['y_med']:,.0f}명, 0.5 분위수 예측 중앙값 {vc['q5_med']:,.0f}명(과대예측). 공연장 범주 대신 수용 인원(수치)을 써도 "
        f"이 날들의 0.8 분위수 손실은 {vc['L_venue']:,.0f} → {vc['L_cap']:,.0f}명(전체 {vc['L_cap_all']:,.0f}명)으로 나아지지 않아 지시대로 공연장을 유지했다. "
        "따라서 KSPO DOME 외 공연장 예측(예시의 88잔디마당·올림픽홀 포함)은 **확정 불가**다.")
    say("- 기상은 관측값(ASOS 108 서울, 17~23시 강수 유무, 18~22시 평균 기온)을 썼다. 서비스에서는 예보로 바꿔야 하며 예보 오차는 반영하지 않았다.")
    say("- 2023년 초는 과거 창 기준선이 없어 학습에서 빠졌다. 2025년 잠긴 테스트는 한 해, 한 번 결과라 연도 간 변동을 판단할 수 없다.")

    say("\n### 7. 시간 분포 (총량 → 시간대)")
    say(f"- 지연 모델: 03_exit_window(23b)와 같은 입력·같은 식으로 다시 맞췄다. 23b_delay_model_probs.csv와 확률 최대 차이 {lr_diff:.2e}.")
    say("- 시간대 비율 = Σ_피크시간 P(피크 = h) × (학습 기간 퇴장 구간에서 피크 기준 상대 위치별 평균 비율). 상대 위치 비율: "
        + ", ".join(f"{o:+d}시간 {v:.2f}" for o, v in prof.items()))
    say("- 예정 종료 시각이 없으면 2023~2024 신호일의 공연장×요일유형 피크 시간 경험 분포(5일 미만이면 요일유형 분포)를 쓰고 '시간분포_출처'에 표시한다.")
    say("- 예시 3건(가상 입력, 관객 수 결측으로 가정 = 처음 오는 아티스트). 88잔디마당·올림픽홀은 학습 표본이 5일 이하라 총량을 믿기 어렵다(6절); 시간 비율만 참고:")
    say("| 예시 | 총량 0.5 / 0.8 / 0.9 분위수 | 시간대 비율(18~24시) | 0.8 분위수 × 비율, 피크 시간 |")
    say("|---|---|---|---|")
    for lab, gg in exdf.groupby("예시", sort=False):
        r0 = gg.iloc[0]
        pk = gg.loc[gg["시간 비율"].idxmax()]
        say(f"| {lab} | {r0['총량_0.5분위수']:,.0f} / {r0['총량_0.8분위수']:,.0f} / {r0['총량_0.9분위수']:,.0f} | "
            + " ".join(f"{int(h)}시 {s:.2f}" for h, s in zip(gg["시간"], gg["시간 비율"]) if s >= 0.01)
            + f" | {int(pk['시간'])}시 {pk['시간대_0.8분위수×비율']:,.0f}명 |")
    say("- 시간대 값은 '총량 분위수 × 시간 비율'의 근사다. 총량과 시간 분포의 불확실성을 함께 뽑는 몬테카를로는 27번 파이프라인에서 한다.")

    if len(tdf):
        say("\n### 8. 2025년 잠긴 테스트 (채택 모델 하나, 한 번)")
        say("| 구간 | 일수 | 0.8 손실 | 0.8 피복률 | 0.9 피복률 | 과소예측(>0.8) | MAE |")
        say("|---|---|---|---|---|---|---|")
        for _, r in tdf.iterrows():
            say(f"| {r['구간']} | {r['평가일수']} | {r['0.8 분위수 손실']:,.0f} | {r['0.8 분위수 피복률(%)']:.1f}% | {r['0.9 분위수 피복률(%)']:.1f}% | "
                f"{r['과소예측 비율(%, 실제 > 0.8 분위수)']:.1f}% | {r['MAE(0.5 분위수)']:,.0f} |")

    say("\n### 9. 결론")
    say(f"- **확정:** 목표값(예측용 기준선 × k, 퇴장 구간 합)과 평가 틀(행사 그룹 분할, 분위수 지표)을 고정했다. 판단 규칙에 따라 {adopted}를 메인으로 한다.")
    say(f"- **확정:** 22번 시간대별 회귀는 같은 틀에서 MAE {m22['MAE(0.5 분위수)']:,.0f}명으로, 채택 모델({g.loc[adopted, 'MAE(0.5 분위수)']:,.0f}명)"
        f"{'보다 나쁘다' if m22['MAE(0.5 분위수)'] > g.loc[adopted, 'MAE(0.5 분위수)'] else '보다 낫거나 비슷하다'}. 분위수를 못 내므로 서비스 메인으로 쓰지 않는다.")
    if ref_t is not None and len(tdf):
        t = tdf.set_index("구간")
        say(f"- **조건부:** (c)의 우위. 판단 규칙(행사 그룹 CV)으로는 (c)지만, 2025년 잠긴 테스트에서 (a) 대비 개선은 "
            f"{(ref_t['0.8 분위수 손실'] - t.loc['전체', '0.8 분위수 손실']) / ref_t['0.8 분위수 손실'] * 100:+.1f}%뿐이다. 실질 성능은 공연장 × 유형 기준과 비슷하다고 보는 것이 맞다.")
        say(f"- **조건부:** 재보정 후 2025년 0.8 분위수 피복률 {t.loc['전체', '0.8 분위수 피복률(%)']:.1f}%(평일 {t.loc['평일', '0.8 분위수 피복률(%)']:.1f}%, "
            f"주말·공휴일 {t.loc['주말·공휴일', '0.8 분위수 피복률(%)']:.1f}%). 전체는 허용 범위 안이지만 주말이 70% 아래다.")
    else:
        say("- **조건부:** 분위수 피복률은 2023~2024 접기 밖 기준이다. 2025년 결과가 허용 범위를 벗어나면 재보정 폭을 다시 정해야 한다.")
    say("- **확정 불가:** 처음 오는 아티스트의 규모. 공개 피처만으로는 공연장·유형 평균 이상을 크게 맞히지 못한다(6절).")
    say("- **확정 불가:** KSPO DOME 외 공연장의 총량. 학습 표본이 공연장당 1~5일이라 KSPO DOME 수준으로 과대예측한다(6절).")

    say("\n### 10. 지시에 없어 정한 부분")
    say("- 퇴장 구간이 안 잡힌 날(신호 없음)은 2023~2024 같은 요일유형의 최빈 구간 합을 목표값으로 썼다(작은 행사를 빼면 예측이 위로 치우치므로).")
    say("- 피처에 예정 종료 시각(+결측 플래그)을 더했다. 행사 전 공지 정보이고, 낮 공연은 저녁 퇴장 구간 초과가 작아진다.")
    say("- 같은 날 행사가 여럿이면 수용 인원이 가장 큰 행사를 대표로 공연장·유형·회차·가격을 잡았다(23b primary_schedule과 같음). "
        "관객 수는 그날 행사 합(전부 결측이면 결측), 동시 행사 수는 피처로 넣었다. 수용 인원은 공연장과 중복이라 뺐다.")
    say("- 유형은 콘서트 / 페스티벌 / 팬미팅·팬콘서트·쇼케이스 / 스포츠·e스포츠 / 기타(오페라·이벤트·시상식·전당대회)로 묶었다.")
    say("- (a)는 셀 표본 5일 미만이면 공연장 → 전체 분포로 대체했다. (a)·(b)·(c) 모두 MAE는 0.5 분위수 예측으로 계산했다.")
    say("- (b) 포아송 회귀는 음수 목표값을 0으로 잘라 평균을 맞추고, 분위수는 학습 표본의 y/μ 비율 분위수를 μ에 곱했다. 결측 수치는 학습 중앙값으로 "
        "채우고 결측 플래그를 같이 넣었다. 가격·관객 수는 log1p 변환 후 표준화했다.")
    say(f"- (c) 사전 설정값: {LGB_BASE}. 튜닝 후보: num_leaves {{4, 7, 15}} × min_child_samples {{5, 10, 20}} × n_estimators {{150, 300, 600}}. "
        f"(b) 튜닝 후보 alpha {GLM_GRID}. 튜닝값은 중첩 CV 점수가 사전 설정값 이하일 때만 채택한다.")
    say("- 22번 비교 모델: 22번의 '(a)~(d) + 사전 예측' 피처(오후 하차 관측 없음)와 13번 튜닝값(L1)을 그대로 쓰고, 목표값만 이 단계의 시간대별 초과"
        "(예측용 기준선 × k)로 바꿨다. actor_freq는 각 학습 접기 안에서만 셌다. 그날 실제 퇴장 구간 시간대를 합해 비교했다(22번에 약간 유리).")
    say("- 시간순 분할은 2023년 3분기~2024년 4분기를 차례로 시험 접기로 하고, 시험 접기와 같은 행사 그룹은 학습에서 뺐다.")
    say("- 아티스트 그룹은 22번 parse_actor_13 규칙으로 행사명에서 뽑았다(민감도 전용).")


def write_report():
    head = (f"# 2단계 보고서 — 행사 전 총량 예측(분위수) × 시간 분포\n\n"
            f"- 실행: `python 정기세션/scripts/pipeline/10_stage2_prediction.py` / 걸린 시간 {time.time() - T0:.0f}초\n"
            "- 목표값: 올림픽공원(5+9) 저녁 퇴장 구간 총 초과 승차(예측용 통일 기준선 × 대조군 k). 개발 2023~2024, 2025년은 잠긴 테스트.\n")
    with open(os.path.join(OUT, "stage2_report.md"), "w", encoding="utf-8") as f:
        f.write(head + "\n" + "\n".join(lines) + "\n")
    print(f"\n저장: {os.path.join(OUT, 'stage2_report.md')} ({time.time() - T0:.0f}초)")


if __name__ == "__main__":
    main()
    write_report()
