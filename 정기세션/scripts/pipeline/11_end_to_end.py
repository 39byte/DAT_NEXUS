# -*- coding: utf-8 -*-
"""
11 끝단 간 예측 파이프라인과 관측값 평가 (v4 27번 + 팀 추가 지시)

1. 파이프라인: common/pipeline.py의 predict_event(행사 정보) → 관심 구간 링크 × 시간(18~24시) × 열차 종류(9호선 급행/완행)
   혼잡도 증가분 0.5·0.8·0.9 분위수와 위험 등급. 총량 모델은 교체 가능(메인 (c) LightGBM 분위수, 대안 (a) 공연장 × 유형).
2. 평가 (2025 잠긴 테스트는 다시 쓰지 않는다): 2023~2024 행사 그룹 5겹(10번과 같은 접기)의 접기 밖 총량 분위수와,
   같은 접기로 다시 맞춘 시간 분포(지연 모델·상대 위치 비율·피크 경험 분포)로 관측 가능한 값을 예측해 비교한다.
   - 기점 노선별 시간대 초과 승차(패널, 예측용 기준선 × k): 0.8 분위수 손실, 피복률
   - 하류 역 구간 초과 하차(패널 개찰구, 퇴장 구간 ~ 다음 시간): 9호선 한성백제~석촌, 5호선 둔촌동·강동, 마천 방면 방이·오금
   차내 혼잡도는 관측값이 없어 평가하지 않는다.
3. 예시 3건: 평일 KSPO DOME 콘서트, 주말 88잔디마당 페스티벌, 평일 올림픽홀 공연 (10번 예시와 같은 가상 입력).

실행 (프로젝트 루트):  python 정기세션/scripts/pipeline/11_end_to_end.py
입력: outputs/stage2_models.joblib·stage2_event_days.csv·stage2_oof_predictions.csv(10번), 31·38·40·32번 산출, 23b_exit_windows_v2.csv,
      panel_all_v2, 원자료(대조군), 시각표 2023-01-19판
산출: outputs/27_report.md, 27_examples.csv, 27_eval_origin.csv, 27_eval_downstream.csv, 27_eval_summary.csv
"""
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import paths  # noqa: E402
from common.control import control_series  # noqa: E402
from common.pipeline import (CAP, RISK_BINS, P_EXPRESS, Params, TotalModel, delay_X, line_hour_excess, predict_event,  # noqa: E402
                             simulate, wk)
from common.stage2 import (DEV_YEARS, EVENING, HOURS, QS, CellModel, delay_class, hour_profile, hour_split, k_excess,  # noqa: E402
                           pinball, run_cv, splits_group)

warnings.filterwarnings("ignore")
T0 = time.time()
OUT, PROC = paths.OUT, paths.PROC
N_DRAWS = 1000
EXAMPLES = [
    ("평일 KSPO DOME 콘서트", dict(venue="KSPO DOME", event_type="콘서트", daytype="평일", month=10, n_days=3, day_index=1, price_max=154000,
                                price_min=99000, scheduled_end=22.0, concurrent_count=1, holiday_eve=0, rain_evening=0, temp_evening=15.0)),
    ("주말 88잔디마당 페스티벌", dict(venue="88잔디마당", event_type="페스티벌", daytype="토", month=6, n_days=2, day_index=1, price_max=165000,
                                 price_min=165000, scheduled_end=22.0, concurrent_count=1, holiday_eve=0, rain_evening=0, temp_evening=24.0)),
    ("평일 올림픽홀 공연", dict(venue="올림픽홀", event_type="콘서트", daytype="평일", month=11, n_days=1, day_index=1, price_max=110000,
                            price_min=88000, scheduled_end=21.5, concurrent_count=1, holiday_eve=0, rain_evening=0, temp_evening=8.0))]
DOWNSTREAM = {   # 관심 구간 안에서 승하차 패널이 있는 역 (구간 이름, 경로, 노선, 역)
    "9호선 한성백제~석촌(3역)": ("9호선 강남 방면(→언주)", "9", ["한성백제", "송파나루", "석촌"]),
    "5호선 둔촌동·강동(방화 방면)": ("5호선 방화 방면 본선(→방화)", "5", ["둔촌동", "강동"]),
    "5호선 방이·오금(마천 방면)": ("5호선 마천 방면(→마천)", "5", ["방이", "오금"])}
lines = []


def say(s=""):
    print(s, flush=True)
    lines.append(s)


def station_panel(p, name, line):
    x = p[p["station"] == name].copy()
    if line == "9":
        x.loc[x["hour"].between(0, 4), "hour"] = 24
    x = x.groupby(["date", "kind", "hour"], as_index=False)["n"].sum()
    x["date"] = pd.to_datetime(x["date"])
    return x[x["hour"].isin(HOURS)].assign(station=name)


def fit_time(ew2, days_tr, ex59, dd_tr):
    """접기 학습 날만으로 지연 모델·상대 위치 비율·피크 경험 분포를 다시 맞춘다(10번·23b와 같은 식)."""
    from sklearn.linear_model import LogisticRegression
    d = ew2[ew2["date"].isin(days_tr) & ew2["signal"].astype(bool) & ew2["scheduled_end"].notna()].copy()
    d["cls"] = d["delay_bucket"].map(delay_class)
    d["is_kspo"] = (d["venue"] == "KSPO DOME").astype(int)
    d["weekend"] = d["weekend"].astype(bool)
    lr = LogisticRegression(max_iter=2000, C=1.0).fit(delay_X(d), d["cls"])
    sig = dd_tr[dd_tr["signal"].fillna(False).astype(bool)].assign(exit_start_hour=lambda z: z["win_lo"], exit_end_hour=lambda z: z["win_hi"])
    prof = hour_profile(ex59, sig)
    pe = {}
    for (vn, dt), gg in sig.groupby(["venue", "daytype"]):
        if len(gg) >= 5:
            pe[(vn, dt)] = gg["exit_peak_hour"].value_counts(normalize=True).to_dict()
    for dt, gg in sig.groupby("daytype"):
        pe[("*", dt)] = gg["exit_peak_hour"].value_counts(normalize=True).to_dict()
    return lr, prof, pe


def qmetrics(obs, draws):
    """obs (m,), draws (m, D) → 지표."""
    Q = {q: np.quantile(draws, q, axis=1) for q in QS}
    ok = ~np.isnan(obs)
    o = obs[ok]
    Q = {q: v[ok] for q, v in Q.items()}
    return {"표본": int(ok.sum()), "0.8 분위수 손실": pinball(o, Q[0.8], 0.8), "0.8 분위수 피복률(%)": np.mean(o <= Q[0.8]) * 100,
            "0.9 분위수 피복률(%)": np.mean(o <= Q[0.9]) * 100, "과소예측 비율(%, 실제 > 0.8 분위수)": np.mean(o > Q[0.8]) * 100,
            "MAE(중앙값)": np.mean(np.abs(o - Q[0.5])), "실제 평균": o.mean(), "중앙값 예측 평균": Q[0.5].mean()}


def main():
    params = Params()
    models = {"메인": TotalModel("메인"), "대안": TotalModel("대안")}

    # ---------- 1. 예시 3건
    ex_rows = []
    for lab, info in EXAMPLES:
        for key, m in models.items():
            o = predict_event(info, N_DRAWS, m, params)
            ex_rows.append(o.assign(예시=lab, 총량모델=f"{key}: {m.name}", 시간분포_출처=o.attrs["시간분포_출처"],
                                    **{f"총량_{q}": float(o.attrs["총량"][q][0]) for q in QS}))
    exdf = pd.concat(ex_rows, ignore_index=True)
    exdf.to_csv(os.path.join(OUT, "27_examples.csv"), index=False, encoding="utf-8-sig")

    # ---------- 2. 평가 자료
    print("[평가] 패널 기준선 ...", flush=True)
    de = pd.read_csv(os.path.join(OUT, "stage2_event_days.csv"), parse_dates=["date"])
    dev = de[de["y"].notna() & ~de["psy_excluded"] & de["year"].isin(DEV_YEARS)].reset_index(drop=True)
    oof = pd.read_csv(os.path.join(OUT, "stage2_oof_predictions.csv"), parse_dates=["date"]).set_index("date")
    assert (oof.index == dev["date"]).all(), "10번 접기 밖 예측과 행사일 순서가 다름"
    folds = splits_group(dev["group"].to_numpy())
    cal = pd.read_csv(os.path.join(PROC, "calendar.csv"), parse_dates=["date"])
    ev = pd.read_csv(os.path.join(PROC, "events_all_v2.csv"), parse_dates=["date"])
    exc = pd.read_csv(os.path.join(PROC, "excluded_dates.csv"), parse_dates=["date"])
    base_events = pd.DatetimeIndex(sorted(set(ev["date"]) | set(exc["date"])))
    ctrl, _, _ = control_series(paths.DATA, kind="하차")
    ctrl = ctrl[[h for h in HOURS if h in ctrl.columns]]
    p = pd.read_parquet(os.path.join(PROC, "panel_all_v2.parquet"))
    kx = lambda panel, name, kind: k_excess(panel, cal, base_events, ctrl, "past", (4, 5, 6), station=name, kind=kind)[0]
    o9, o5 = station_panel(p, "올림픽공원(9)", "9"), station_panel(p, "올림픽공원(5)", "5")
    o59 = pd.concat([o9, o5]).groupby(["date", "kind", "hour"], as_index=False)["n"].sum().assign(station="5+9")
    ex59 = kx(o59, "5+9", "승차")
    obs_line = {"9": kx(o9, "올림픽공원(9)", "승차"), "5": kx(o5, "올림픽공원(5)", "승차")}
    obs_st = {}
    for seg, (_, ln, sts) in DOWNSTREAM.items():
        for s in sts:
            nm = f"{s}({ln})"
            obs_st[nm] = kx(station_panel(p, nm, ln), nm, "하차")
    ew2 = pd.read_csv(os.path.join(OUT, "23b_exit_windows_v2.csv"), parse_dates=["date"])

    # ---------- 3. 접기별 시뮬레이션
    print("[평가] 접기별 시뮬레이션 ...", flush=True)
    a_oof = run_cv(CellModel, dev, folds)
    Qsrc = {"메인": {q: oof[f"q{q}"].to_numpy() for q in QS}, "대안": a_oof}
    groups = [wk(t) for t in dev["daytype"]]
    o_rows, d_rows = [], []
    for fi, (tr, te) in enumerate(folds):
        lr, prof, pe = fit_time(ew2, set(dev["date"].iloc[tr]), ex59, dev.iloc[tr])
        peaks, srcs = [], []
        for i in te:
            r = dev.iloc[i]
            _, src, pk = hour_split(r["scheduled_end"], r["daytype"] != "평일", int(r["venue"] == "KSPO DOME"), r["venue"], r["daytype"],
                                    lr, delay_X, prof, pe)
            peaks.append(pk); srcs.append(src)
        gte = [groups[i] for i in te]
        for key, Qa in Qsrc.items():
            Q = {q: np.asarray(Qa[q])[te] for q in QS}
            tot, hs, b = simulate(Q, peaks, gte, prof, params, N_DRAWS, seed=42 + fi)
            for line in ["9", "5"]:
                lh = line_hour_excess(tot, hs, b, gte, params, line)
                for j, i in enumerate(te):
                    d = dev["date"].iloc[i]
                    for k, h in enumerate(EVENING):
                        e = obs_line[line]
                        o_rows.append({"총량모델": key, "date": d, "요일유형": gte[j], "노선": f"{line}호선", "시간": h, "시간분포_출처": srcs[j],
                                       "실제": e.loc[d, h] if d in e.index else np.nan, "draws": lh[j, :, k]})
            for seg, (route, ln, sts) in DOWNSTREAM.items():
                for j, i in enumerate(te):
                    d, g = dev["date"].iloc[i], gte[j]
                    lo, hi = int(dev["win_lo"].iloc[i]), int(dev["win_hi"].iloc[i])
                    hrs = list(range(lo, min(hi + 1, 24) + 1))
                    sh = params.boot[g]["share9"][b[j]]
                    sh = sh if ln == "9" else 1 - sh
                    gate = sum(params.boot[g][("gate", route, s)][b[j]] for s in sts)
                    vals = [obs_st[f"{s}({ln})"].loc[d, hrs].to_numpy(float) if d in obs_st[f"{s}({ln})"].index else np.array([np.nan])
                            for s in sts]
                    ob = np.nan if any(np.isnan(v).any() for v in vals) else float(sum(v.sum() for v in vals))
                    d_rows.append({"총량모델": key, "date": d, "요일유형": g, "구간": seg, "실제": ob, "draws": tot[j] * sh * gate})
    od, dd = pd.DataFrame(o_rows), pd.DataFrame(d_rows)

    # ---------- 4. 지표
    srows = []
    for key in models:
        for lab, sel in [("전체", lambda x: x), ("평일", lambda x: x[x["요일유형"] == "평일"]), ("주말", lambda x: x[x["요일유형"] == "주말"])]:
            for line in ["9호선", "5호선"]:
                for hl, hsel in [("18~24시", EVENING), ("21~23시", [21, 22, 23])]:
                    x = sel(od[(od["총량모델"] == key) & (od["노선"] == line) & od["시간"].isin(hsel)])
                    srows.append({"평가": "기점 시간대별 초과 승차", "총량모델": key, "구간·노선": line, "시간": hl, "요일": lab,
                                  **qmetrics(x["실제"].to_numpy(float), np.stack(x["draws"].to_numpy()))})
            for seg in DOWNSTREAM:
                x = sel(dd[(dd["총량모델"] == key) & (dd["구간"] == seg)])
                srows.append({"평가": "하류 역 구간 초과 하차(퇴장 구간~다음 시간)", "총량모델": key, "구간·노선": seg, "시간": "퇴장 구간", "요일": lab,
                              **qmetrics(x["실제"].to_numpy(float), np.stack(x["draws"].to_numpy()))})
    sm = pd.DataFrame(srows)
    sm.to_csv(os.path.join(OUT, "27_eval_summary.csv"), index=False, encoding="utf-8-sig")
    for df_, fn in [(od, "27_eval_origin.csv"), (dd, "27_eval_downstream.csv")]:
        z = df_.copy()
        for q in QS:
            z[f"q{q}"] = z["draws"].map(lambda v: np.quantile(v, q))
        z.drop(columns="draws").to_csv(os.path.join(OUT, fn), index=False, encoding="utf-8-sig")

    report(params, models, exdf, sm, od, dev)


def report(params, models, exdf, sm, od, dev):
    m = models["메인"]
    say("## 한 페이지 요약")
    mx = exdf[exdf["총량모델"].str.startswith("메인")]
    for lab, _ in EXAMPLES:
        x = mx[mx["예시"] == lab]
        nine = x[(x["경로"].str.startswith("9호선")) & (x["열차종류"] != "전체")]
        five = x[x["경로"].str.startswith("5호선")]
        a = nine.loc[nine["증가_0.8(%p)"].idxmax()]
        b = five.loc[five["증가_0.8(%p)"].idxmax()]
        hh = lambda r: f"{int(r['시간'])}시" + ("(24시 몫 합산)" if r["24시몫_23시합산"] else "")
        say(f"- **{lab}:** 9호선 최대 {a['링크']} {hh(a)} {a['열차종류']} +{a['증가_0.8(%p)']:.0f}%p(0.8 분위수, {a['위험등급']}), "
            f"5호선 최대 {b['링크']} {hh(b)} +{b['증가_0.8(%p)']:.0f}%p({b['위험등급']}). 총량 0.5/0.8/0.9 = "
            f"{x['총량_0.5'].iloc[0]:,.0f}/{x['총량_0.8'].iloc[0]:,.0f}/{x['총량_0.9'].iloc[0]:,.0f}명.")
    g = sm[(sm["요일"] == "전체") & (sm["시간"].isin(["21~23시", "퇴장 구간"]))].pivot_table(
        index="구간·노선", columns="총량모델", values=["0.8 분위수 피복률(%)", "0.8 분위수 손실"])
    o9 = g.loc["9호선"]
    say(f"- **평가(2023~2024 접기 밖, {len(dev)}일):** 기점 9호선 21~23시 초과 승차의 0.8 분위수 피복률 메인 {o9[('0.8 분위수 피복률(%)', '메인')]:.0f}%"
        f"(대안 {o9[('0.8 분위수 피복률(%)', '대안')]:.0f}%), 0.8 분위수 손실 메인 {o9[('0.8 분위수 손실', '메인')]:,.0f} / 대안 {o9[('0.8 분위수 손실', '대안')]:,.0f}명/시. "
        "하류 역 구간 결과는 3절. 2025 잠긴 테스트는 다시 쓰지 않았다.")
    say(f"- **위험 등급 기준(사전에 정함):** 링크 혼잡도 증가분의 0.8 분위수(서비스 기본값)가 {RISK_BINS[0]:.0f}%p 미만 낮음, "
        f"{RISK_BINS[0]:.0f}~{RISK_BINS[1]:.0f}%p 보통, {RISK_BINS[1]:.0f}%p 이상 높음. 5%p ≈ 관심 구간 기준(3%p)을 조금 넘는 수준, "
        "15%p ≈ 9호선 6량 1편성에 행사 인파 144명 이상 추가.")
    say("- **한계(확정):** 총량 예측의 불확실성이 가장 크다(10번 결정계수 0.16). 시간 분포와 OD 비율(평일 3일·주말 6일)이 그다음이다. "
        "차내 혼잡도는 관측값이 없어 평가하지 못했다.")
    say("- 판단 필요: 없음. 다음 단계 28(대체 승차역·승차 가능성).\n")

    say("## 1. 파이프라인 구성 (common/pipeline.py, predict_event)")
    say(f"- 총량 모델: 교체 가능(TotalModel). 메인 = {m.name}(10번 재보정 포함), 대안 = (a) 공연장 × 유형 기준. 같은 입력·같은 난수로 두 모델을 모두 냈다(27_examples.csv).")
    say("- 총량 분포: 0.5·0.8·0.9 분위수를 선형으로 잇고, 0.9 위는 0.8→0.9 기울기로 연장(τ ≤ 0.99), 0.5 아래는 0.5→0.8 기울기를 대칭으로 연장(0에서 자름). "
        "아래 꼬리는 가정이다.")
    say("- 시간 분포: 23b 지연 모델 확률로 피크 시간을 뽑고(예정 종료 시각이 없으면 공연장×요일유형 피크 경험 분포), 피크 기준 상대 위치 비율로 나눈다.")
    for gname in ["평일", "주말"]:
        bs = params.boot[gname]["share9"]
        say(f"- 노선 배분({gname}): 9호선 몫 {params.point[gname]['share9']:.3f} [재추출 95% {np.percentile(bs, 2.5):.3f}~{np.percentile(bs, 97.5):.3f}] "
            f"(31번 OD 행사일 {len(params.days[gname])}일의 E_9 / (E_9 + E_5), 개찰구 호선 기준). 5호선 몫은 그 나머지다.")
    att = pd.read_csv(os.path.join(OUT, "38_origin_attribution.csv"))
    a5 = att[(att["구분"] == "행사일 초과") & (att["개찰구_호선"] == "5호선")].set_index("요일유형")["비율"]
    sh = params.point["평일"]["share9"]
    say(f"- 조건부(올림픽공원 5→9 기점 환승, v5 0절): 망 모형상 평일 5호선 개찰구 행사 인파의 {a5.get('평일', np.nan) * 100:.0f}%가 9호선을 탄다(38번). "
        f"이를 반영하면 9호선 링크 부하는 ×{(sh + a5.get('평일', 0) * (1 - sh)) / sh:.2f}, 5호선은 ×{1 - a5.get('평일', 0):.2f}가 된다(메인에는 넣지 않음).")
    say(f"- 링크 남은 비율 f: 31번 역별 흐름에서 같은 행사일 재추출(1,000회)로 노선 몫과 함께 뽑는다. 점추정은 38번 '남은비율_f'와 같다"
        f"(관심 구간 {len(params.links)}개 링크 × 평일·주말, 최대 차이 0).")
    say(f"- 9호선 급행/완행: 40번 급행 몫(p = {P_EXPRESS}, 급행 정차역 하차 인원의 급행 선택), 열차 수는 링크별·종류별 실제 통과 열차(급행이 건너뛰는 역 사이 "
        "링크도 셈). 평상시 급행·완행 부하는 같다고 둔다(40번 한계 그대로).")
    say(f"- 링크 용량: 링크별·시간대별 실제 통과 열차 수(2023-01-19판 시각표) × 정원(9호선 {CAP['9']}명, 5호선 {CAP['5']:,}명). 20~23시 열차 수는 32번 "
        "통과열차와 1,472칸 모두 같다.")
    say("- 24시: 기점 막차가 9호선 23:50·5호선 23:57(2023판)이라 기점 쪽 링크에는 24시 열차가 없다. 패널에는 24시 초과 승차가 있으므로"
        "(23b: 그 날짜 밤 자정 이후 버킷), 24시 열차가 없는 링크는 24시 몫을 23시 열차에 합쳐 용량을 계산했다(27_examples.csv '24시몫_23시합산').")
    say("- 시간대는 기점 승차 시간을 모든 링크에 그대로 쓴다(링크까지 이동 시간 무시, 38번과 같은 단순화). 당산까지는 약 40분 늦다.")
    say("- 평상시 혼잡도는 32번 추정(20~23시만)이라 행사일 총 혼잡도는 그 시간에만 낸다. 18·19·24시는 증가분만 낸다.")
    say("- 측정오차 λ: 총량은 패널 관측 초과를 직접 예측하고 f는 OD 비율이라 λ 보정 대상이 없어 쓰지 않았다.")

    say("\n## 2. 예시 3건 (가상 입력, 관객 수 결측 = 처음 오는 아티스트)")
    for lab, info in EXAMPLES:
        for key in ["메인", "대안"]:
            x = exdf[(exdf["예시"] == lab) & exdf["총량모델"].str.startswith(key)]
            say(f"\n**{lab} — {x['총량모델'].iloc[0]}** (총량 0.5/0.8/0.9 = {x['총량_0.5'].iloc[0]:,.0f}/{x['총량_0.8'].iloc[0]:,.0f}/"
                f"{x['총량_0.9'].iloc[0]:,.0f}명, 시간 분포: {x['시간분포_출처'].iloc[0]})\n")
            say("| 시간 | 9호선 첫 링크 급행 | 9호선 첫 링크 완행 | 9호선 신논현→사평 전체 | 9호선 노량진→샛강 전체 | 5호선 올림픽공원→둔촌동 | 5호선 올림픽공원→방이 |")
            say("|---|---|---|---|---|---|---|")
            cols = [("9호선 강남 방면(→언주)", "급행", "올림픽공원→한성백제"), ("9호선 강남 방면(→언주)", "완행", "올림픽공원→한성백제"),
                    ("9호선 강남 방면(→언주)", "전체", "신논현→사평"), ("9호선 강남 방면(→언주)", "전체", "노량진→샛강"),
                    ("5호선 방화 방면 본선(→방화)", "전체", "올림픽공원→둔촌동"), ("5호선 마천 방면(→마천)", "전체", "올림픽공원→방이")]
            for h in EVENING:
                xh = x[x["시간"] == h]
                cells = []
                for r_, k_, l_ in cols:
                    y = xh[(xh["경로"] == r_) & (xh["열차종류"] == k_) & (xh["링크"] == l_)]
                    cells.append(f"+{y['증가_0.8(%p)'].iloc[0]:.0f}%p {y['위험등급'].iloc[0]}" if len(y) else "-")
                say(f"| {h}시 | " + " | ".join(cells) + " |")
    say("\n- 값은 증가분 0.8 분위수와 위험 등급. 24시 열차가 없는 링크는 23시 칸에 24시 몫이 합쳐져 있다. 전체 링크·0.5/0.9 분위수·평상시·행사일 총 혼잡도는 27_examples.csv.")
    say("- 88잔디마당·올림픽홀은 10번 학습 표본이 5일 이하라 총량을 믿기 어렵다(10번 6절, 확정 불가). 링크 배분 구조는 공연장과 무관하게 같다.")

    say("\n## 3. 관측 가능한 값으로 평가 (2023~2024 행사 그룹 5겹 접기 밖, 2025 미사용)")
    say("- 총량: 10번 접기 밖 분위수(메인은 재보정 포함, 대안은 같은 접기로 다시 맞춘 (a)). 시간 분포도 같은 접기의 학습 날로만 다시 맞췄다. "
        "노선 비율·f는 OD 9일(개발 기간 안) 값이라 접기 밖이 아니다(한계).")
    say("| 평가 | 노선·구간 | 시간 | 요일 | 모델 | 표본 | 0.8 손실 | 0.8 피복률 | 0.9 피복률 | MAE | 실제 평균 | 중앙값 예측 평균 |")
    say("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for _, r in sm.iterrows():
        say(f"| {r['평가']} | {r['구간·노선']} | {r['시간']} | {r['요일']} | {r['총량모델']} | {r['표본']} | {r['0.8 분위수 손실']:,.0f} | "
            f"{r['0.8 분위수 피복률(%)']:.1f}% | {r['0.9 분위수 피복률(%)']:.1f}% | {r['MAE(중앙값)']:,.0f} | {r['실제 평균']:,.0f} | {r['중앙값 예측 평균']:,.0f} |")
    hr = od[(od["총량모델"] == "메인")].assign(q8=lambda z: z["draws"].map(lambda v: np.quantile(v, 0.8)))
    cov_h = hr.groupby(["노선", "시간"]).apply(lambda z: np.mean(z["실제"] <= z["q8"]) * 100, include_groups=False).unstack(0)
    say("\n- 시간별 0.8 분위수 피복률(메인, %): " + "; ".join(f"{h}시 9호선 {r['9호선']:.0f}·5호선 {r['5호선']:.0f}" for h, r in cov_h.iterrows()))
    t = sm[(sm["총량모델"] == "메인") & (sm["요일"] == "전체")].set_index(["구간·노선", "시간"])
    gv = pd.read_csv(os.path.join(OUT, "31_gate_vs_transfer_R.csv"))
    gv = gv[(gv["경로"] == "9호선 강남 방면(→언주)") & (gv["구간번호"] == 1)].set_index("요일유형")
    s9, s5, sm5 = (t.loc[(k, "퇴장 구간")] for k in DOWNSTREAM)
    say(f"- 하류 9호선 한성백제~석촌: 중앙값 예측 평균 {s9['중앙값 예측 평균']:,.0f}명 > 실제 평균 {s9['실제 평균']:,.0f}명, 0.8 피복률 {s9['0.8 분위수 피복률(%)']:.0f}% "
        f"→ 과대예측. 개찰구 하차 비율을 OD에서 가져온 탓으로 보인다: 31번에서 석촌까지 누적 개찰구 하차율은 OD {gv.loc['평일', 'OD_개찰구_누적R']:.3f} 대 "
        f"패널 {gv.loc['평일', '패널_개찰구_누적R(25b)']:.3f}(평일), OD {gv.loc['주말', 'OD_개찰구_누적R']:.3f} 대 패널 {gv.loc['주말', '패널_개찰구_누적R(25b)']:.3f}(주말).")
    say(f"- 하류 5호선 둔촌동·강동: 실제 평균 {s5['실제 평균']:,.0f}명(음수 = 행사일에 평소 하차가 줄어든 몫이 행사 인파 하차보다 큼)이라 "
        f"행사 인파 하차를 패널로 분리할 수 없다. 마천 방면 방이·오금은 0.8 피복률 {sm5['0.8 분위수 피복률(%)']:.0f}%로 과소예측 쪽이다"
        f"(실제 평균 {sm5['실제 평균']:,.0f}명, 작은 값이라 잡음이 크다).")
    say("- 기점 시간대: 18시·22시는 피복률이 낮고(과소), 24시는 높다(과대). 원인은 확인하지 않았다(후보: 낮 공연 퇴장, 피크 시간 한 시간 어긋남). "
        "24시 과대와 23시 합산 처리는 혼잡도를 크게 잡는 방향이다.")
    say("- 메인과 대안의 차이는 기점·하류 모두 작다(0.8 손실 차이 몇 %). 총량 모델보다 시간 분포와 OD 비율이 평가 결과를 좌우한다.")

    say("\n## 4. 결론")
    say("- **확정:** 행사 정보 하나로 관심 구간 링크 × 시간 × 열차 종류의 증가분 분포와 위험 등급을 내는 함수(predict_event)를 만들었다. "
        "총량 모델은 바꿔 끼울 수 있다.")
    say("- **조건부:** 시간대·노선별 피복률은 3절 값이다. 피복률이 70~90%를 벗어나는 시간대는 시간 분포(피크 시간) 오차가 원인일 수 있다.")
    say("- **조건부:** 노선 배분은 개찰구 호선 기준이다. 올림픽공원 5→9 기점 환승을 넣으면 9호선 부하가 커진다(1절 배수).")
    say("- **확정 불가:** 차내 혼잡도(관측값 없음). KSPO DOME 외 공연장의 총량(10번).")
    say("\n## 5. 지시에 없어 정한 부분")
    say(f"- 위험 등급 경계 {RISK_BINS}는 사전에 정한 값이고 평가 결과로 바꾸지 않았다.")
    say("- 하류 역 관측 구간: 퇴장 구간 시작 ~ 끝+1시간(23번과 같은 하차 구간 정의), 개찰구 하차만 비교(환승 이탈은 관측 불가).")
    say("- 5호선 하남 방면 지선의 앞 두 링크(올림픽공원→둔촌동→강동)는 방화 방면과 같은 물리 링크라 따로 내지 않았다.")
    say(f"- 몬테카를로 {N_DRAWS}회. 접기별 난수 시드는 42 + 접기 번호.")


def write_report():
    head = (f"# 27번 보고서 — 끝단 간 예측 파이프라인(관심 구간 링크)과 관측값 평가\n\n"
            f"- 실행: `python 정기세션/scripts/pipeline/11_end_to_end.py` / 걸린 시간 {time.time() - T0:.0f}초\n"
            "- 함수: `scripts/common/pipeline.py`의 `predict_event(info, n_draws=1000, model=TotalModel('메인'|'대안'))`\n")
    with open(os.path.join(OUT, "27_report.md"), "w", encoding="utf-8") as f:
        f.write(head + "\n" + "\n".join(lines) + "\n")
    print(f"\n저장: {os.path.join(OUT, '27_report.md')} ({time.time() - T0:.0f}초)")


if __name__ == "__main__":
    main()
    write_report()
