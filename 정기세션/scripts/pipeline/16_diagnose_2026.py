# -*- coding: utf-8 -*-
"""
16 2026 과소예측 원인 진단 (v9 G1) — **사후 탐색. 이 결과로 모델·파이프라인을 바꾸지 않는다.**

14번 사후 탐색(36b_*)의 61일(메인)·99일(전체)을 2023~2024 접기 밖 참고값과 같은 단위(패널 17~24시)로 나눠 본다.
  1. 행사 구성  2. 관객 수 대체 영향(접기 안에서 2026과 같은 입력 조건을 재현)  3. 연도별 추세
  4. 기준선 방식별 오차  5. 단위 맞춤 점검  6. 오차 상위 10일  7. 결론(주원인 후보별 근거 수치)

2025는 진단(수준 비교)에만 쓴다. 모델 선택에는 쓰지 않는다.
실행 (프로젝트 루트):  .venv/bin/python 정기세션/scripts/pipeline/16_diagnose_2026.py
입력: 36b_holdout_days.csv, 30_event_od_excess.csv, stage2_event_days.csv, stage2_oof_predictions.csv, stage2_models.joblib,
      dong_mode_od(·2026), panel_all_v2, station_boardings_monthend, 원자료 2026 서울 총량
산출: outputs/g1_report.md, g1_composition.csv, g1_cells.csv, g1_imputation.csv, g1_trend.csv, g1_baseline_method.csv, g1_unit.csv, g1_top10.csv
"""
import importlib.util
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import paths  # noqa: E402
from common.baselines import METHOD_CONTROL, METHOD_DOW, METHOD_WIDE, holiday_eves  # noqa: E402
from common.pipeline import TotalModel  # noqa: E402
from common.stage2 import DEV_YEARS, QS, EnsGLC, ExpAtt, monotone, olympic_panel, pinball, run_cv, splits_group  # noqa: E402

warnings.filterwarnings("ignore")
T0 = time.time()
OUT, PROC = paths.OUT, paths.PROC
ODD = os.path.join(PROC, "od")
TARGET = {"오륜동", "방이2동"}
ORIGIN_OD = "올림픽공원(한국체대)"
lines = []
SUM = []


def say(s=""):
    print(s, flush=True)
    lines.append(s)


def load_14():
    """14번의 seoul_total_raw를 읽기 전용으로 재사용(파일 이름이 숫자로 시작해 importlib 사용)."""
    spec = importlib.util.spec_from_file_location("m14", os.path.join(os.path.dirname(os.path.abspath(__file__)), "14_final_holdout_2026.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def calendar():
    c = pd.concat([pd.read_csv(os.path.join(PROC, "calendar.csv"), parse_dates=["date"]),
                   pd.read_csv(os.path.join(PROC, "calendar_2026.csv"), parse_dates=["date"])[["date", "dow", "is_holiday", "daytype"]]])
    return c.drop_duplicates("date").sort_values("date").reset_index(drop=True)


def rr(obs, pred):
    """합계 비율(실제 합 / 예측 합). 음수 초과일이 있어 일별 비율 평균 대신 합계 비율을 쓴다."""
    o, p = np.asarray(obs, float), np.asarray(pred, float)
    ok = ~(np.isnan(o) | np.isnan(p))
    return float(o[ok].sum() / p[ok].sum()) if ok.any() and p[ok].sum() != 0 else np.nan


def stats(d, label, obs="obs"):
    if len(d) == 0:
        return {"집단": label, "일수": 0}
    return {"집단": label, "일수": len(d), "실제 평균": d[obs].mean(), "실제 중앙값": d[obs].median(), "0.5 예측 평균": d["q0.5"].mean(), "0.8 예측 평균": d["q0.8"].mean(),
            "실제/0.5 예측": rr(d[obs], d["q0.5"]), "실제/0.8 예측": rr(d[obs], d["q0.8"]), "0.8 피복률(%)": np.mean(d[obs] <= d["q0.8"]) * 100,
            "0.8 손실": pinball(d[obs], d["q0.8"], 0.8)}


def wk(s):
    return np.where(s == "평일", "평일", "주말")


def main():
    say("## 0. 전제")
    say("- **사후 탐색이다(사전 확인이 아니다).** 2026 결과를 이미 본 뒤의 원인 분석이고, 모델·파이프라인을 바꾸지 않는다. 개선 방향은 '향후 과제'로만 적는다.")
    say("- 2025는 수준 비교에만 쓴다(모델 선택에 쓰지 않는다).\n")
    model = TotalModel("메인")
    ens = model.m
    cal = calendar()
    ev = pd.read_csv(os.path.join(PROC, "events_all_v2.csv"), parse_dates=["date"])
    exc = pd.read_csv(os.path.join(PROC, "excluded_dates.csv"), parse_dates=["date"])
    e30 = pd.read_csv(os.path.join(OUT, "30_event_od_excess.csv"), parse_dates=["date"])
    de = pd.read_csv(os.path.join(OUT, "stage2_event_days.csv"), parse_dates=["date"])
    oof = pd.read_csv(os.path.join(OUT, "stage2_oof_predictions.csv"), parse_dates=["date"])
    h26 = pd.read_csv(os.path.join(OUT, "36b_holdout_days.csv"), parse_dates=["date"])

    # 단위 맞춤 계수: 14번과 같은 식
    m30 = e30[(e30["기준선방법"] == METHOD_DOW) & e30["date"].dt.year.isin(DEV_YEARS)].dropna(subset=["OD_초과_지하철", "패널_17_24시_초과승차"])
    r_od = float((m30["패널_17_24시_초과승차"] / m30["OD_초과_지하철"]).replace([np.inf, -np.inf], np.nan).median())
    dev = de[de["y"].notna() & ~de["psy_excluded"] & de["year"].isin(DEV_YEARS)].reset_index(drop=True)
    j = dev.merge(e30[["date", "패널_17_24시_초과승차"]], on="date", how="left")
    c_w = float((j["패널_17_24시_초과승차"] / j["y"]).replace([np.inf, -np.inf], np.nan).median())
    assert (oof["date"] == dev["date"]).all()

    # 2026 집단
    h26["obs"] = h26["관측(패널 17~24시 단위)"]
    h26["wk"] = wk(h26["daytype"])
    h26["main"] = h26["train_venue"] & (h26["기준선방법"] == METHOD_DOW)
    tf26 = ens.tf(h26.assign(scale_day=np.nan))          # 2026 입력은 관객 수 전부 결측: 14번과 같은 경로
    h26["expected_attendance"] = tf26["scale_day"].to_numpy()
    h26["attendance_imputed"] = tf26["scale_missing"].to_numpy()
    h26["capacity_rep"] = h26["venue"].map(ens.cap)
    m26 = h26[h26["main"]].copy()

    # 2023~2024 참고: 14번과 같은 비교
    r = oof.merge(e30[["date", "OD_초과_지하철", "기준선방법"]], on="date", how="left").merge(
        dev[["date", "is_weekend", "concurrent_count", "day_index", "price_max", "capacity_sum", "scale_known", "cap_unknown", "month"]], on="date", how="left", suffixes=("", "_d"))
    r["obs"] = r["OD_초과_지하철"] * r_od
    for q in QS:
        r[f"q{q}"] = r[f"q{q}"] * c_w
    r["wk"] = wk(r["daytype"])
    tfr = ens.tf(dev)
    r["expected_attendance"], r["attendance_imputed"] = tfr["scale_day"].to_numpy(), tfr["scale_missing"].to_numpy()
    r["occ"] = np.where((r["cap_unknown"] == 0) & (r["capacity_sum"] > 0) & (r["scale_known"] > 0), r["scale_known"] / r["capacity_sum"], np.nan)
    r["capacity_rep"] = r["venue"].map(ens.cap)
    r_all = r.copy()
    r = r[r["기준선방법"] == METHOD_DOW].copy()

    # ---------- 1. 행사 구성
    say("## 1. 행사 구성 (2026 메인 61일 vs 2023~2024 참고 196일)")
    say("- 두 집단 모두 요일별 기준선이 잡힌 날, 패널 17~24시 단위다.\n")
    comp = []
    for name, ref_col in [("venue", "공연장"), ("event_type", "유형"), ("wk", "평일·주말")]:
        a, b = r[name].value_counts(normalize=True), m26[name].value_counts(normalize=True)
        for k in a.index.union(b.index):
            comp.append({"구분": ref_col, "범주": k, "2023~24 비중(%)": a.get(k, 0) * 100, "2026 비중(%)": b.get(k, 0) * 100})
    cdf = pd.DataFrame(comp)
    say("| 구분 | 범주 | 2023~24 비중 | 2026 비중 |")
    say("|---|---|---|---|")
    for _, x in cdf.iterrows():
        say(f"| {x['구분']} | {x['범주']} | {x['2023~24 비중(%)']:.1f}% | {x['2026 비중(%)']:.1f}% |")
    nrow = []
    for lab, c in [("연속 공연 일수 n_days", "n_days"), ("최고가(원)", "price_max"), ("expected_attendance(명)", "expected_attendance"), ("수용 인원(대표 공연장)", "capacity_rep")]:
        nrow.append({"구분": "수치", "범주": lab, "2023~24 중앙값": r[c].median(), "2023~24 평균": r[c].mean(), "2023~24 p90": r[c].quantile(0.9),
                     "2026 중앙값": m26[c].median(), "2026 평균": m26[c].mean(), "2026 p90": m26[c].quantile(0.9)})
    ndf = pd.DataFrame(nrow)
    say("\n| 변수 | 2023~24 중앙값 / 평균 / p90 | 2026 중앙값 / 평균 / p90 |")
    say("|---|---|---|")
    for _, x in ndf.iterrows():
        say(f"| {x['범주']} | {x['2023~24 중앙값']:,.0f} / {x['2023~24 평균']:,.0f} / {x['2023~24 p90']:,.0f} | {x['2026 중앙값']:,.0f} / {x['2026 평균']:,.0f} / {x['2026 p90']:,.0f} |")
    pd.concat([cdf, ndf], ignore_index=True).to_csv(os.path.join(OUT, "g1_composition.csv"), index=False, encoding="utf-8-sig")
    so = r["occ"].dropna()
    say(f"\n- **매진 추정 비율:** 2023~24 관객 수를 아는 {len(so)}일 중 판매율 ≥ 0.95는 {(so >= 0.95).mean() * 100:.1f}%, 판매율 중앙값 {so.median():.2f}. "
        "2026은 관객 수 자료가 없어 **확정 불가**(아래 2절 대리 지표).")
    # 구성만으로 설명되는 몫: 2026 셀 구성 × 2023~24 셀 평균
    cell = ["venue", "wk"]
    cm = r.groupby(cell)["obs"].agg(["mean", "size"])
    allm = r.groupby("wk")["obs"].mean()
    exp_obs = np.array([cm["mean"].get((a, b), allm[b]) if cm["size"].get((a, b), 0) >= 3 else allm[b] for a, b in zip(m26["venue"], m26["wk"])])
    miss_cells = int(sum(cm["size"].get((a, b), 0) < 3 for a, b in zip(m26["venue"], m26["wk"])))
    say(f"- **구성만으로 예상되는 실제 평균:** 2026 공연장×평일·주말 구성에 2023~24 셀 평균을 입히면 {exp_obs.mean():,.0f}명(2023~24 실제 평균 {r['obs'].mean():,.0f}, 2026 실제 평균 {m26['obs'].mean():,.0f}). "
        f"(셀 표본 3일 미만이라 평일·주말 평균으로 대체한 날 {miss_cells}일.)")
    celltab = []
    for key, g26 in m26.groupby(cell):
        gr = r[(r["venue"] == key[0]) & (r["wk"] == key[1])]
        celltab.append({"공연장": key[0], "구분": key[1], "2026 일수": len(g26), "2026 실제 평균": g26["obs"].mean(), "2026 0.5 예측 평균": g26["q0.5"].mean(),
                        "2023~24 일수": len(gr), "2023~24 실제 평균": gr["obs"].mean() if len(gr) else np.nan, "2023~24 0.5 예측 평균": gr["q0.5"].mean() if len(gr) else np.nan})
    ct = pd.DataFrame(celltab)
    ct["2026/2023~24 실제 배수"] = ct["2026 실제 평균"] / ct["2023~24 실제 평균"]
    ct.to_csv(os.path.join(OUT, "g1_cells.csv"), index=False, encoding="utf-8-sig")
    say("\n| 공연장 | 구분 | 2026 일수 | 2026 실제 평균 | 2026 0.5 예측 평균 | 2023~24 일수 | 2023~24 실제 평균 | 2023~24 0.5 예측 평균 | 실제 배수 |")
    say("|---|---|---|---|---|---|---|---|---|")
    for _, x in ct.iterrows():
        say(f"| {x['공연장']} | {x['구분']} | {x['2026 일수']} | {x['2026 실제 평균']:,.0f} | {x['2026 0.5 예측 평균']:,.0f} | {x['2023~24 일수']} | " +
            (f"{x['2023~24 실제 평균']:,.0f} | {x['2023~24 0.5 예측 평균']:,.0f} | {x['2026/2023~24 실제 배수']:.2f} |" if x['2023~24 일수'] else "- | - | - |"))

    # ---------- 2. 관객 수 대체 영향
    say("\n## 2. 관객 수 대체 영향")
    say(f"- 2026 메인 61일의 attendance_imputed 비율: {m26['attendance_imputed'].mean() * 100:.0f}%(KOPIS에 관객 수가 없음). 대체값 ÷ 수용 인원: "
        f"{(m26['expected_attendance'] / m26['capacity_rep']).describe()[['min', '50%', 'max']].round(3).to_dict()}.")
    groups = [("2023~24 관객 수 앎", r[r["attendance_imputed"] == 0]), ("2023~24 대체", r[r["attendance_imputed"] == 1]),
              ("2023~24 매진 추정(판매율 ≥ 0.95)", r[r["occ"] >= 0.95]), ("2023~24 판매율 < 0.95", r[r["occ"] < 0.95]),
              ("2026 메인(전부 대체)", m26)]
    imp = pd.DataFrame([stats(g, l) for l, g in groups])
    say("\n| 집단 | 일수 | 실제 평균 | 0.5 예측 평균 | 실제/0.5 예측 | 0.8 피복률 |")
    say("|---|---|---|---|---|---|")
    for _, x in imp.iterrows():
        say(f"| {x['집단']} | {x['일수']} | {x['실제 평균']:,.0f} | {x['0.5 예측 평균']:,.0f} | {x['실제/0.5 예측']:.2f} | {x['0.8 피복률(%)']:.1f}% |")

    print("[2] 접기 밖 재현: 2026과 같은 입력 조건 ...", flush=True)
    g_ev, grp = dev["group"].to_numpy(), np.where(dev["is_weekend"] == 1, "주말", "평일")
    folds = splits_group(g_ev)
    Pstd, Pmask, Pmw = ({q: np.full(len(dev), np.nan) for q in QS} for _ in range(3))
    mask = lambda x: x.drop(columns=["scale_known", "cap_unknown"]).assign(scale_day=np.nan, scale_missing=1)
    for tr, te in folds:
        m = ExpAtt(EnsGLC).fit(dev.iloc[tr])
        ps, pm, pw = m.predict(dev.iloc[te]), m.predict(mask(dev.iloc[te])), m.predict(mask(dev.iloc[te]).assign(rain_evening=np.nan, temp_evening=np.nan))
        for q in QS:
            Pstd[q][te], Pmask[q][te], Pmw[q][te] = ps[q], pm[q], pw[q]

    def shifted(Pv):
        """배포와 같은 보정: 접기 k의 이동량 = 다른 접기의 표준 접기 밖 잔차 분위수(Pstd 기준)."""
        y, out = dev["y"].to_numpy(), {q: Pv[q].copy() for q in QS}
        for _, te in folds:
            ot = np.ones(len(dev), bool)
            ot[te] = False
            for g in np.unique(grp):
                st, so_ = te[grp[te] == g], ot & (grp == g)
                for q in (0.8, 0.9):
                    out[q][st] = Pv[q][st] + np.quantile(y[so_] - Pstd[q][so_], q)
        return monotone(out)
    Cstd, Cmask, Cmw = shifted(Pstd), shifted(Pmask), shifted(Pmw)
    chk = np.abs(Cstd[0.8] * c_w - r_all["q0.8"].to_numpy()).max()
    assert chk < 1.0, f"10번 접기 밖 재현 실패: {chk}"
    say(f"\n- 재현 점검: 다시 돌린 표준 접기 밖 0.8 분위수와 10번 산출의 최대 차이 {chk:.3f}명(패널 단위).")
    rows = []
    for lab, C in [("표준(관객 수 있는 그대로)", Cstd), ("관객 수 없음(2026 입력처럼 대체)", Cmask), ("관객 수·기상 없음(2026 입력과 동일)", Cmw)]:
        x = r_all.assign(**{f"q{q}": C[q] * c_w for q in QS})
        x = x[x["기준선방법"] == METHOD_DOW]
        for sub, sel in [("전체", np.ones(len(x), bool)), ("관객 수 알던 날", (x["attendance_imputed"] == 0).to_numpy()), ("매진 추정(≥ 0.95)", (x["occ"] >= 0.95).to_numpy())]:
            rows.append({"입력": lab, **stats(x[sel], sub)})
    mk = pd.DataFrame(rows)
    say("\n**접기 밖 재현 — 2023~24를 2026과 같은 입력 조건으로 예측(같은 접기, 같은 보정, 패널 17~24시 단위, 요일별 기준선 196일):**\n")
    say("| 입력 | 집단 | 일수 | 실제 평균 | 0.5 예측 평균 | 실제/0.5 예측 | 0.8 피복률 |")
    say("|---|---|---|---|---|---|---|")
    for _, x in mk.iterrows():
        say(f"| {x['입력']} | {x['집단']} | {x['일수']} | {x['실제 평균']:,.0f} | {x['0.5 예측 평균']:,.0f} | {x['실제/0.5 예측']:.2f} | {x['0.8 피복률(%)']:.1f}% |")
    # 2026 민감도: 모두 매진 가정
    so_in = h26.assign(scale_day=h26["venue"].map(ens.cap), scale_missing=0)
    so_in["scale_known"], so_in["cap_unknown"] = so_in["scale_day"], 0.0
    Qs = model.quantiles(so_in)
    h26["q0.5_soldout"], h26["q0.8_soldout"] = Qs[0.5] * c_w, Qs[0.8] * c_w
    ms = h26[h26["main"]]
    say(f"\n- **2026 민감도(모든 날 수용 인원 100% 판매 가정, 상한):** 메인 61일 0.5 예측 평균 {m26['q0.5'].mean():,.0f} → {ms['q0.5_soldout'].mean():,.0f}명, "
        f"0.8 피복률 {np.mean(m26['obs'] <= m26['q0.8']) * 100:.1f}% → {np.mean(ms['obs'] <= ms['q0.8_soldout']) * 100:.1f}%, 실제 평균 {m26['obs'].mean():,.0f}명.")
    imp2 = pd.concat([imp.assign(표="집단별"), mk.assign(표="접기 밖 재현")], ignore_index=True)
    imp2.to_csv(os.path.join(OUT, "g1_imputation.csv"), index=False, encoding="utf-8-sig")
    # 대리 지표: 관측 초과 ÷ 수용 인원
    rk = r[r["venue"] == "KSPO DOME"]
    th = rk.loc[rk["occ"] >= 0.95, "obs"]
    so_rate26 = (m26[m26["venue"] == "KSPO DOME"]["obs"] >= th.median()).mean() * 100 if len(th) else np.nan
    say(f"- **대리 지표(KSPO DOME):** 2023~24 매진 추정일({len(th)}일)의 실제 중앙값은 {th.median():,.0f}명이고, 2023~24 KSPO DOME 전체의 {(rk['obs'] >= th.median()).mean() * 100:.0f}%가 이 값 이상이었다. "
        f"2026 KSPO DOME 대표일은 {so_rate26:.0f}%가 이 값 이상이다(관측값 기준이라 판매율 자체는 아니다, 조건부).")

    # ---------- 3. 추세
    say("\n## 3. 연도별 추세 (비행사일·행사일 수준)")
    m14 = load_14()
    print("[3] 2026 서울 총량 읽기 ...", flush=True)
    ev26 = pd.read_csv(os.path.join(PROC, "events_2026_holdout.csv"), parse_dates=["date"])
    x26, _ = m14.db_like_days(ev26, ev)
    base_events = pd.DatetimeIndex(sorted(set(ev["date"]) | set(exc["date"]) | set(x26[x26["venue"].notna()]["date"])))
    dm = pd.concat([pd.read_parquet(os.path.join(ODD, "dong_mode_od.parquet")), pd.read_parquet(os.path.join(ODD, "dong_mode_od_2026_holdout.parquet"))])
    o = dm[(dm["출발_구"] == "송파구") & dm["출발_동"].isin(TARGET)].groupby("date")[["총_승객수", "지하철_승객수"]].sum()
    tot_old = pd.read_parquet(os.path.join(ODD, "seoul_od_daily_total.parquet")).set_index("date")["총_승객수"]
    tot = pd.concat([tot_old, m14.seoul_total_raw(2026)]).sort_index()
    heve = holiday_eves(cal)
    c = cal.set_index("date")
    frame = pd.DataFrame({"dong": o["지하철_승객수"], "seoul": tot}).dropna()
    frame["year"] = frame.index.year
    frame["wk"] = wk(c["daytype"].reindex(frame.index))
    frame["nonevent"] = ~frame.index.isin(base_events) & ~heve.reindex(frame.index).fillna(False).to_numpy(bool)
    frame["month"] = frame.index.month
    panel = olympic_panel()
    pe = panel[panel["kind"] == "승차"].groupby("date")["n"].sum().rename("panel_evening")
    frame = frame.join(pe)
    tr = []
    jan_sep = frame[frame["month"] <= 9]
    for (y, w), g in jan_sep.groupby(["year", "wk"]):
        ne = g[g["nonevent"]]
        ee = g[~g["nonevent"]]
        tr.append({"연도(1~9월)": y, "구분": w, "비행사일 수": len(ne), "행사일 등 제외일 수": len(ee), "오륜+방이2 지하철 비행사일 중앙값": ne["dong"].median(), "올림픽공원 17~24시 승차 비행사일 중앙값": ne["panel_evening"].median(),
                   "서울 총량 비행사일 중앙값": ne["seoul"].median()})
    trd = pd.DataFrame(tr)
    trd["동/서울 비율(×1000)"] = trd["오륜+방이2 지하철 비행사일 중앙값"] / trd["서울 총량 비행사일 중앙값"] * 1000
    say("| 연도(1~9월) | 구분 | 비행사일 | 오륜+방이2 지하철 중앙값 | 올림픽공원 17~24시 승차 중앙값 | 서울 총량 중앙값 | 동/서울(×1000) |")
    say("|---|---|---|---|---|---|---|")
    for _, x in trd.iterrows():
        pv = "-" if pd.isna(x['올림픽공원 17~24시 승차 비행사일 중앙값']) else f"{x['올림픽공원 17~24시 승차 비행사일 중앙값']:,.0f}"
        say(f"| {x['연도(1~9월)']} | {x['구분']} | {x['비행사일 수']} | {x['오륜+방이2 지하철 비행사일 중앙값']:,.0f} | {pv} | {x['서울 총량 비행사일 중앙값']:,.0f} | {x['동/서울 비율(×1000)']:.2f} |")
    # k: 행사일의 서울 총량 / 대칭 기준선
    from common.od import daily_excess  # noqa: E402
    ex_od, meth, kseries = daily_excess(pd.DataFrame({"지하철_승객수": o["지하철_승객수"]}), cal, base_events, tot)
    evd = e30.set_index("date")
    yrows = []
    for y in [2023, 2024, 2025, 2026]:
        ds = (h26[h26["main"]]["date"] if y == 2026 else evd.index[(evd.index.year == y) & (evd["기준선방법"] == METHOD_DOW)])
        ds = pd.DatetimeIndex(ds)
        ds_kspo_we = ds[[(h26.set_index("date").loc[d, "venue"] == "KSPO DOME" and h26.set_index("date").loc[d, "wk"] == "주말") if y == 2026 else (evd.loc[d, "공연장"] == "KSPO DOME" and evd.loc[d, "주중주말"] == "주말") for d in ds]]
        yrows.append({"연도": y, "k 중앙값(서울 총량/기준선)": kseries.reindex(ds).median(), "일 OD 지하철 초과 평균(원 단위)": ex_od["지하철_승객수"].reindex(ds).mean(),
                      "× r_OD": ex_od["지하철_승객수"].reindex(ds).mean() * r_od, "일수": len(ds),
                      "KSPO DOME 주말 평균(원 단위)": ex_od["지하철_승객수"].reindex(ds_kspo_we).mean(), "KSPO DOME 주말 일수": len(ds_kspo_we)})
    yr = pd.DataFrame(yrows)
    pd.concat([trd.assign(표="비행사일"), yr.assign(표="행사일")], ignore_index=True).to_csv(os.path.join(OUT, "g1_trend.csv"), index=False, encoding="utf-8-sig")
    say("\n| 연도 | 요일별 기준선 행사일 | k 중앙값 | OD 지하철 초과 평균 | × r_OD(패널 단위) | KSPO DOME 주말 평균(일수) |")
    say("|---|---|---|---|---|---|")
    for _, x in yr.iterrows():
        say(f"| {int(x['연도'])} | {int(x['일수'])} | {x['k 중앙값(서울 총량/기준선)']:.3f} | {x['일 OD 지하철 초과 평균(원 단위)']:,.0f} | {x['× r_OD']:,.0f} | {x['KSPO DOME 주말 평균(원 단위)']:,.0f} ({int(x['KSPO DOME 주말 일수'])}일) |")

    # ---------- 3b. 어디서 벌어졌나
    say("\n### 3b. 어디서 벌어졌나 (월별·수용 인원 초과·큰 날 단위·2025)")
    h26["capsum"] = [sum(ens.cap.get(v, 0) for v in str(s).split("|")) for s in h26["venues"]]
    m26 = h26[h26["main"]].copy()
    mon = pd.DataFrame([{"월": k, **stats(g, "")} for k, g in m26.groupby(m26["date"].dt.month)]).drop(columns=["집단"])
    say("\n| 2026 메인 월 | 일수 | 실제 평균 | 0.5 예측 평균 | 실제/0.5 예측 | 0.8 피복률 |")
    say("|---|---|---|---|---|---|")
    for _, x in mon.iterrows():
        say(f"| {int(x['월'])}월 | {int(x['일수'])} | {x['실제 평균']:,.0f} | {x['0.5 예측 평균']:,.0f} | {x['실제/0.5 예측']:.2f} | {x['0.8 피복률(%)']:.1f}% |")
    ee = e30.merge(de[["date", "capacity_sum", "year"]], on="date", how="left")
    ee = ee[ee["기준선방법"] == METHOD_DOW].copy()
    ee["obs"] = ee["OD_초과_지하철"] * r_od
    cap_tab = [{"기간": str(y), "일수": len(g), "실제 > 수용 인원 합(일)": int((g["obs"] > g["capacity_sum"]).sum()), "비율(%)": (g["obs"] > g["capacity_sum"]).mean() * 100} for y, g in ee.groupby("year")]
    for lab, g in [("2026 메인", m26), ("2026 전체 99일", h26)]:
        cap_tab.append({"기간": lab, "일수": len(g), "실제 > 수용 인원 합(일)": int((g["obs"] > g["capsum"]).sum()), "비율(%)": (g["obs"] > g["capsum"]).mean() * 100})
    say("\n| 기간 | 요일별 기준선 일수 | 실제 초과 > 그날 공연장 수용 인원 합 | 비율 |")
    say("|---|---|---|---|")
    for x in cap_tab:
        say(f"| {x['기간']} | {x['일수']} | {x['실제 > 수용 인원 합(일)']}일 | {x['비율(%)']:.1f}% |")
    say("- 실제 초과가 그날 공연장 수용 인원 합을 넘으면 그 행사만으로는 설명이 어렵다(예: 2026-08-15 올림픽홀 3,000석 날 27,634명). 후보는 KOPIS 목록에 없는 행사, 동 OD의 비공연 유입이다. 어느 쪽인지는 확인하지 않았다.")
    g = e30[(e30["기준선방법"] == METHOD_DOW) & e30["패널_17_24시_초과승차"].notna()].copy()
    BINS, LAB = [-1e9, 5000, 10000, 15000, 1e9], ["5천 미만", "5천~1만", "1만~1.5만", "1.5만 이상"]
    g["구간"] = pd.cut(g["OD_초과_지하철"], BINS, labels=LAB)
    bin_ratio = g.groupby("구간", observed=True).apply(lambda z: z["패널_17_24시_초과승차"].sum() / z["OD_초과_지하철"].sum(), include_groups=False)
    bin_n = g.groupby("구간", observed=True).size()
    say("\n| OD 지하철 초과(원 단위) | 2023~2025 일수 | 패널 17~24시 / OD 합계 비율 | 2026 메인 일수 |")
    say("|---|---|---|---|")
    n26 = pd.cut(m26["OD_초과_지하철"], BINS, labels=LAB).value_counts()
    for b in LAB:
        say(f"| {b} | {bin_n[b]} | {bin_ratio[b]:.3f} | {n26.get(b, 0)} |")
    say(f"- 큰 날일수록 패널/OD 비율이 낮다. 일정 계수 {r_od:.3f}는 2026 대형일의 관측을 약간 키운다(아래 시나리오에 반영).")
    # 2025 다리
    d25 = de[(de["year"] == 2025) & de["y"].notna() & ~de["psy_excluded"]].merge(e30[["date", "OD_초과_지하철", "패널_17_24시_초과승차", "기준선방법"]], on="date", how="left")
    d25 = d25[d25["기준선방법"] == METHOD_DOW].reset_index(drop=True)
    b_rows = []
    for lab, X in [("표준 입력", d25), ("2026과 같은 입력(관객 수·기상 없음)", mask(d25).assign(rain_evening=np.nan, temp_evening=np.nan))]:
        Q = model.quantiles(X)
        y = d25.assign(**{f"q{q}": Q[q] * c_w for q in QS}, obs=d25["OD_초과_지하철"] * r_od, wk=wk(d25["daytype"]))
        b_rows.append({"입력": lab, "기준": "OD × r_OD(2026과 같은 비교)", **stats(y, "2025")})
        b_rows.append({"입력": lab, "기준": "패널 17~24시 직접", **stats(y.assign(obs=y["패널_17_24시_초과승차"]), "2025")})
    bt = pd.DataFrame(b_rows).drop(columns=["집단"])
    say(f"\n**2025(요일별 기준선 {len(d25)}일) — 모델은 2023~24로만 학습, 수준 진단용:**\n")
    say("| 입력 | 관측 기준 | 실제 평균 | 0.5 예측 평균 | 실제/0.5 예측 | 0.8 피복률 |")
    say("|---|---|---|---|---|---|")
    for _, x in bt.iterrows():
        say(f"| {x['입력']} | {x['기준']} | {x['실제 평균']:,.0f} | {x['0.5 예측 평균']:,.0f} | {x['실제/0.5 예측']:.2f} | {x['0.8 피복률(%)']:.1f}% |")
    bt.to_csv(os.path.join(OUT, "g1_bridge_2025.csv"), index=False, encoding="utf-8-sig")
    kq = e30[(e30["기준선방법"] == METHOD_DOW) & (e30["공연장"] == "KSPO DOME") & (e30["주중주말"] == "주말")]
    kq_y = (kq.groupby(kq["date"].dt.year)["OD_초과_지하철"].median() * r_od).round(0).to_dict()
    kw26 = m26[(m26["venue"] == "KSPO DOME") & (m26["wk"] == "주말")]
    kw26_nocap = kw26[kw26["obs"] <= kw26["capsum"]]
    say(f"\n- KSPO DOME 주말 실제 중앙값(패널 단위, 평균보다 극단값에 강함): " + ", ".join(f"{y} {v:,.0f}" for y, v in kq_y.items()) + f", 2026 {kw26['obs'].median():,.0f}(수용 인원 초과일 뺀 {len(kw26_nocap)}일 {kw26_nocap['obs'].median():,.0f}).")

    # 시나리오
    Xc = h26.assign(scale_day=np.nan, scale_known=0.0, cap_unknown=h26["capsum"])
    Qc = model.quantiles(Xc)
    h26["q0.5_cs"], h26["q0.8_cs"] = Qc[0.5] * c_w, Qc[0.8] * c_w
    h26["obs_bin"] = h26["OD_초과_지하철"] * pd.cut(h26["OD_초과_지하철"], BINS, labels=LAB).astype(object).map(bin_ratio).astype(float)
    m26 = h26[h26["main"]].copy()
    up = mk[(mk["입력"].str.startswith("표준")) & (mk["집단"] == "전체")]["0.5 예측 평균"].iloc[0] / mk[(mk["입력"].str.startswith("관객 수·기상")) & (mk["집단"] == "전체")]["0.5 예측 평균"].iloc[0]
    nc = m26["obs"] <= m26["capsum"]
    sc = []
    add = lambda lab, d, ob, q5, q8: sc.append({"시나리오": lab, "일수": len(d), "실제 평균": ob.mean(), "0.5 예측 평균": q5.mean(), "실제/0.5 예측": rr(ob, q5), "0.8 피복률(%)": np.mean(ob <= q8) * 100})
    add("S0 그대로(36b)", m26, m26["obs"], m26["q0.5"], m26["q0.8"])
    add("S1 큰 날 단위 비율 반영(관측)", m26, m26["obs_bin"], m26["q0.5"], m26["q0.8"])
    add("S2 수용 인원 합 × 판매율로 대체(입력)", m26, m26["obs"], m26["q0.5_cs"], m26["q0.8_cs"])
    add("S3 관객 수를 안다고 치고 예측 상향(×%.3f)" % up, m26, m26["obs"], m26["q0.5"] * up, m26["q0.8"] * up)
    add("S4 수용 인원 초과일 제외(관측)", m26[nc], m26.loc[nc, "obs"], m26.loc[nc, "q0.5"], m26.loc[nc, "q0.8"])
    add("S5 S1+S2+S4", m26[nc], m26.loc[nc, "obs_bin"], m26.loc[nc, "q0.5_cs"], m26.loc[nc, "q0.8_cs"])
    add("S6 S1+S2+S3+S4", m26[nc], m26.loc[nc, "obs_bin"], m26.loc[nc, "q0.5_cs"] * up, m26.loc[nc, "q0.8_cs"] * up)
    scd = pd.DataFrame(sc)
    scd.to_csv(os.path.join(OUT, "g1_scenarios.csv"), index=False, encoding="utf-8-sig")
    say("\n**가정 시나리오(2026 메인, 사후 탐색 — 모델·파이프라인에 넣지 않음):**\n")
    say("| 시나리오 | 일수 | 실제 평균 | 0.5 예측 평균 | 실제/0.5 예측 | 0.8 피복률 |")
    say("|---|---|---|---|---|---|")
    for _, x in scd.iterrows():
        say(f"| {x['시나리오']} | {x['일수']} | {x['실제 평균']:,.0f} | {x['0.5 예측 평균']:,.0f} | {x['실제/0.5 예측']:.2f} | {x['0.8 피복률(%)']:.1f}% |")
    say("- S2: 14번은 관객 수 대체에 대표 공연장 1곳의 수용 인원만 썼다(`ExpAtt.tf`의 `scale_known` 없는 경로). 개발 자료는 그날 전체 행사의 수용 인원 합을 쓰므로 **입력 경로가 달랐다.**")

    # ---------- 4. 기준선 방식별
    say("\n## 4. 기준선 방식별 오차")
    bm = []
    for lab, df in [("2026(99일)", h26), ("2023~24(223일, 참고 비교 단위)", r_all)]:
        for mth in [METHOD_DOW, METHOD_WIDE, METHOD_CONTROL]:
            g = df[df["기준선방법"] == mth]
            for w in ["전체", "평일", "주말"]:
                gg = g if w == "전체" else g[g["wk"] == w]
                if len(gg):
                    bm.append({"기간": lab, "기준선 방식": mth, "구간": w, **stats(gg, "")})
    bdf = pd.DataFrame(bm).drop(columns=["집단"])
    bdf.to_csv(os.path.join(OUT, "g1_baseline_method.csv"), index=False, encoding="utf-8-sig")
    say("| 기간 | 기준선 방식 | 구간 | 일수 | 실제 평균 | 0.5 예측 평균 | 실제/0.5 예측 | 0.8 피복률 |")
    say("|---|---|---|---|---|---|---|---|")
    for _, x in bdf.iterrows():
        say(f"| {x['기간']} | {x['기준선 방식']} | {x['구간']} | {x['일수']} | {x['실제 평균']:,.0f} | {x['0.5 예측 평균']:,.0f} | {x['실제/0.5 예측']:.2f} | {x['0.8 피복률(%)']:.1f}% |")

    # ---------- 5. 단위 맞춤
    say("\n## 5. 단위 맞춤 점검")
    say(f"- **관측 × {r_od:.3f}(r_OD):** 오륜동+방이2동 출발 일 지하철 OD 초과(대칭 창 기준선 × k)를 패널 올림픽공원(5+9) 17~24시 초과 승차 단위로 옮기는 계수. 출처는 30번 산출(30_event_od_excess.csv) 2023~24 요일별 기준선 행사일의 "
        f"(패널 17~24시 초과 ÷ OD 지하철 초과) 중앙값이다.")
    say(f"- **예측 × {c_w:.3f}(c_w):** 모델 목표값 y(퇴장 구간 5+9 초과, 예측용 과거 창 기준선 × k)를 같은 패널 17~24시 단위로 옮기는 계수. 출처는 2023~24 행사일의 (패널 17~24시 초과 ÷ y) 중앙값이다.")
    say("- **2023~24 참고 비교에도 같은 값이 쓰였다:** 14번 코드(179~193행)가 두 계수를 한 번 계산해 참고값(`obs_r`, `Qr`)과 2026에 똑같이 곱한다. 재계산 값도 일치한다.")
    un = []
    for y in [2023, 2024, 2025]:
        g = e30[(e30["date"].dt.year == y) & (e30["기준선방법"] == METHOD_DOW)].dropna(subset=["OD_초과_지하철", "패널_17_24시_초과승차"])
        rt = (g["패널_17_24시_초과승차"] / g["OD_초과_지하철"]).replace([np.inf, -np.inf], np.nan).dropna()
        un.append({"연도": y, "일수": len(g), "r_OD 중앙값(패널/OD)": rt.median(), "r_OD 사분위 25": rt.quantile(.25), "r_OD 사분위 75": rt.quantile(.75), "합계 비율": g["패널_17_24시_초과승차"].sum() / g["OD_초과_지하철"].sum()})
    all_days = de[de["y"].notna() & ~de["psy_excluded"]].merge(e30[["date", "패널_17_24시_초과승차"]], on="date", how="left")
    for u in un:
        g = all_days[all_days["year"] == u["연도"]]
        cc = (g["패널_17_24시_초과승차"] / g["y"]).replace([np.inf, -np.inf], np.nan).dropna()
        u["c_w 중앙값(패널/y)"], u["c_w 합계 비율"] = cc.median(), g["패널_17_24시_초과승차"].sum() / g["y"].sum()
    # 역별 말일 2026: 올림픽공원역 승차(원자료 역 OD) vs 동 OD 지하철 — 동 OD 정의가 2026에 바뀌었는지 패널 없이 확인
    sb = pd.read_parquet(os.path.join(ODD, "station_boardings_monthend.parquet"))
    sb = sb[(sb["승차_역"] == ORIGIN_OD)].groupby("date")["총_승객수"].sum()
    me = pd.DataFrame({"역_승차": sb, "동_지하철": o["지하철_승객수"].reindex(sb.index)}).dropna()
    me["비율(역/동)"] = me["역_승차"] / me["동_지하철"]
    me["연도"] = me.index.year
    me["행사일"] = me.index.isin(base_events)
    mg = me[~me["행사일"]].groupby("연도")["비율(역/동)"].agg(["median", "size"])
    udf = pd.DataFrame(un)
    udf = udf.merge(mg.rename(columns={"median": "말일 역승차/동OD 중앙값(비행사)", "size": "말일 비행사 일수"}), left_on="연도", right_index=True, how="outer")
    udf.to_csv(os.path.join(OUT, "g1_unit.csv"), index=False, encoding="utf-8-sig")
    say("\n| 연도 | r_OD 중앙값 | r_OD 25~75% | c_w 중앙값 |")
    say("|---|---|---|---|")
    for u in un:
        say(f"| {u['연도']} | {u['r_OD 중앙값(패널/OD)']:.3f} | {u['r_OD 사분위 25']:.3f}~{u['r_OD 사분위 75']:.3f} | {u['c_w 중앙값(패널/y)']:.3f} |")
    say("\n- 2026은 패널이 없어(패널 끝 2025-12) r_OD·c_w를 직접 잴 수 없다. 대신 역별 OD 말일의 '올림픽공원 역 승차 ÷ 오륜+방이2 동 지하철 OD' 비행사일 중앙값을 연도별로 봤다(동 OD 정의가 2026에 바뀌었는지 확인): "
        + ", ".join(f"{y} {v['median']:.3f}({int(v['size'])}일)" for y, v in mg.iterrows()) + ".")
    need = m26["obs"].sum() / m26["q0.5"].sum()
    say(f"- 2026 합계 비율 실제/0.5 예측 = {need:.2f}. 단위 계수 오차로 이 차이를 만들려면 r_OD·c_w의 곱이 약 {1 / need:.2f}배로 달라져야 한다.")

    # ---------- 6. 상위 10일
    say("\n## 6. 오차 상위 10일 (|실제 − 0.5 예측|, 2026 전체 99일)")
    t = h26.assign(err=(h26["obs"] - h26["q0.5"]).abs()).sort_values("err", ascending=False).head(10)
    t10 = t[["date", "event_name", "venue", "obs", "q0.5", "q0.8", "attendance_imputed", "기준선방법"]].copy()
    t10.to_csv(os.path.join(OUT, "g1_top10.csv"), index=False, encoding="utf-8-sig")
    say("| 날짜 | 공연 | 공연장 | 실제 | 0.5 예측 | 0.8 예측 | 관객 수 대체 | 기준선 방식 |")
    say("|---|---|---|---|---|---|---|---|")
    for _, x in t10.iterrows():
        say(f"| {x['date'].date()} | {x['event_name']} | {x['venue']} | {x['obs']:,.0f} | {x['q0.5']:,.0f} | {x['q0.8']:,.0f} | {'예' if x['attendance_imputed'] else '아니오'} | {x['기준선방법']} |")


    # ---------- 7. 결론 (보고서 맨 앞에 요약으로 넣는다)
    S = scd.set_index("시나리오")
    v = lambda prefix, col: S.loc[[i for i in S.index if i.startswith(prefix)][0], col]
    std, msk = (mk[(mk["입력"].str.startswith(a)) & (mk["집단"] == "전체")].iloc[0] for a in ("표준", "관객 수·기상"))
    b0 = bdf[(bdf["기간"].str.startswith("2026")) & (bdf["구간"] == "주말")].set_index("기준선 방식")
    SUM.extend([
        "## 한 페이지 요약 (결론)",
        "- **성격:** 사후 탐색. 모델·파이프라인은 바꾸지 않았다. 아래 시나리오도 결과를 본 뒤 구성한 것이라 성능 근거로 쓰지 않는다.",
        f"- **크기:** 2026 메인 61일 실제/0.5 예측 {v('S0', '실제/0.5 예측'):.2f}(피복률 {v('S0', '0.8 피복률(%)'):.1f}%). 1월은 0.99로 정상이고 6월 2.49·7월 1.88에 몰려 있다.",
        "",
        "| 후보 | 판정 | 근거 수치 |",
        "|---|---|---|",
        f"| (가) 대형 공연 집중 | **주원인 아님(공연장·요일 구성 기준)** | 2026 구성에 2023~24 셀 평균을 입히면 {exp_obs.mean():,.0f}명으로 2023~24 실제 {r['obs'].mean():,.0f}명과 같다. KSPO DOME 비중은 오히려 91.8% → 82.0%. |",
        f"| (나) 관객 수 대체 과소 | **부분 원인(확정 가능한 몫)** | 2023~24를 2026 입력 조건으로 접기 밖 예측하면 0.5 예측 {std['0.5 예측 평균']:,.0f} → {msk['0.5 예측 평균']:,.0f}명, 피복률 {std['0.8 피복률(%)']:.1f}% → {msk['0.8 피복률(%)']:.1f}%. 2026 입력은 동시 공연이 있어도 대표 공연장 1곳만 대체해 개발 자료와 경로가 달랐다(수용 인원 합 사용 시 {v('S0', '실제/0.5 예측'):.2f} → {v('S2', '실제/0.5 예측'):.2f}). |",
        f"| (다) 전체 추세 | **일반 수요 추세는 아님 / 행사일 초과 수준 상승은 주요 잔존 후보(조건부)** | 비행사일 수준·k는 거의 평평(주말 오륜+방이2 13,744 → 13,706, k 1.02~1.05). 그러나 KSPO DOME 주말 초과 중앙값은 " + ", ".join(f"{y} {v_:,.0f}" for y, v_ in kq_y.items()) + f", 2026 {kw26['obs'].median():,.0f}명으로 해마다 올랐다. 2025까지는 실제/예측 {bt.iloc[0]['실제/0.5 예측']:.2f}로 완만했고 2026에 급등했다. 원인(공연 규모·관람 행태·포착 범위)은 미확인. |",
        f"| (라) 기준선 방식 | **주원인 아님** | 2026 주말 요일별 {b0.loc[METHOD_DOW, '실제/0.5 예측']:.2f}, 주말통합×k {b0.loc[METHOD_CONTROL, '실제/0.5 예측']:.2f}로 방식과 무관하게 과소다. |",
        f"| (마) 단위 맞춤 | **수준 오류 아님, 대형일에 작은 몫** | r_OD 2023 0.953·2024 0.948·2025 0.946으로 안정, 2026 동 OD 정의 변화 신호 없음(역/동 비율 0.549~0.581). 대형일 패널/OD 0.83을 반영해도 {v('S0', '실제/0.5 예측'):.2f} → {v('S1', '실제/0.5 예측'):.2f}. |",
        f"| (지시 외) 관측이 수용 인원을 넘는 날 | **상당한 몫, 원인 미확인** | 실제 초과 > 공연장 수용 인원 합인 날이 2023~25 1.8~5.1%에서 2026 메인 16.4%(10일)로 늘었다. 빼면 {v('S0', '실제/0.5 예측'):.2f} → {v('S4', '실제/0.5 예측'):.2f}. KOPIS 밖 행사나 비공연 유입 가능성이 있으나 확인하지 않았다. |",
        "",
        f"- **결론(조건부):** 주원인은 (나) 입력 경로·대체 과소와, 2023~24에 없던 수준의 행사일 초과(대부분 KSPO 주말·6~7월, 일부는 수용 인원을 넘는 관측)의 결합이다. 대형일 단위·입력 경로·수용 인원 초과일 제외를 합치면 {v('S5', '실제/0.5 예측'):.2f}, 피복률 {v('S5', '0.8 피복률(%)'):.1f}%까지 줄지만 관객 수 상향까지 얹은 S6({v('S6', '실제/0.5 예측'):.2f}, {v('S6', '0.8 피복률(%)'):.1f}%)은 S2와 겹쳐 이중 계산이 있다. 각 몫은 순서에 민감해 수치로 나눠 줄 수 없다.",
        f"- **확정:** (가)·(라)는 주원인이 아니다. r_OD·c_w는 2023~24 참고 비교와 2026에 같은 값이 쓰였다.",
        "- **확정 불가:** 2026 판매율·매진 비율(자료 없음), 수용 인원 초과일의 실제 원인, 2026 패널 기준 r_OD·c_w(패널 없음).",
        "- **향후 과제(이번에 하지 않음):** 수용 인원 합 기반 대체 경로 통일, 대형일 비선형 단위 계수, KOPIS 밖 행사 포착, 행사 규모 추세 입력(연도·아티스트 규모) 검토. 모두 깨끗한 새 시험지로 검증한 뒤에만 적용한다.",
        ""])


def write_report():
    with open(os.path.join(OUT, "g1_report.md"), "w", encoding="utf-8") as f:
        f.write(f"# G1 보고서 — 2026 과소예측 원인 진단 (사후 탐색)\n\n- 실행: `.venv/bin/python 정기세션/scripts/pipeline/16_diagnose_2026.py` / 걸린 시간 {time.time() - T0:.0f}초\n\n" + "\n".join(SUM + lines) + "\n")
    print(f"\n저장: {os.path.join(OUT, 'g1_report.md')} ({time.time() - T0:.0f}초)")


if __name__ == "__main__":
    main()
    write_report()
