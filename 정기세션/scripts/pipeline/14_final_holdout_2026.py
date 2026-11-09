# -*- coding: utf-8 -*-
"""
14 2026 최종 확인 (v7 S7, 원래 36번) — **한 번만.** 결과와 상관없이 모델을 고치지 않는다.

사전 고정(2026 OD를 열기 전, 2026-11-08):
1. 평가 대상: 2026-01-01~09-30 중 KOPIS 목록(S6, events_2026_holdout.csv)에서 학습 자료에 있던 공연장
   (KSPO DOME·88잔디마당·SK핸드볼경기장·올림픽홀)에 공연이 있는 날 = 메인. 우리금융아트홀만 있는 날까지 넣은 전체는 민감도.
   그날 대표 행사 = 수용 인원이 가장 큰 공연장의 행사(10번과 같은 규칙). 기상(ASOS 2026)은 없어 결측으로 넣는다.
   동시 행사 수는 학습 공연장 4곳의 공연만 센다(KOPIS에는 우리금융아트홀 장기 뮤지컬이 거의 매일 있어 웹 조사 DB와 포착 범위가 다름).
2. 예측: 10번 채택 모델((i) 앙상블, 요일유형별 재보정)의 총량 분위수 y(퇴장 구간 5+9 초과 승차 단위).
3. 관측: 2026 동별 OD — 오륜동+방이2동 출발 일 지하철 초과(30번과 같은 기준선: 대칭 창 통일 기준선 × 서울 총량 k).
4. 단위 맞춤(30번 규칙): 관측을 패널 17~24시 단위로 = OD 지하철 초과 × r_OD(30번 패널/OD 비율 중앙값, 2023~2024 요일별 기준선 행사일),
   예측을 같은 단위로 = y 분위수 × c_w(2023~2024 행사일의 패널 17~24시 초과 / 퇴장 구간 초과 y 비율 중앙값).
   (v7 지시서는 r_OD = 0.93으로 적었지만 9호선 원자료 수정 뒤 30번 값이 바뀌어 현재 산출에서 다시 계산해 쓴다.)
5. 지표: 0.8 분위수 손실, 0.8·0.9 분위수 피복률, 과소예측 비율, MAE(중앙값). 평일·주말 따로.
   참고값: 같은 단위 맞춤·같은 지표를 2023~2024 접기 밖 예측(10번)에 적용한 값.
6. 역별 OD 말일(2026) 중 메인 평가 대상 행사일이 있으면, 31번 방식(시각표 망 배정, 승차 호선 고정)으로 9호선 강남 방면·5호선 방화 방면 관심 구간
   링크 남은 비율 f를 내고 31번(2023~2024) f와 비교한다. 기준(비행사 말일, 같은 요일유형, 2025-07~2026-09)이 3일 미만이면 확정 불가.
2026 파일은 환경변수 NEXUS_S7_OPEN=1 일 때만 읽는다(코드 점검은 2023~2024 참고값으로).

**사후 탐색 모드(v8 D, NEXUS_S7_POSTHOC=1, 사전 확인이 아님):** 위 결과를 본 뒤 평가 설계 오류만 고쳐 한 번 다시 돌린다. 이 결과로 모델·파이프라인을 바꾸지 않는다. 산출은 36b_*로 따로 낸다.
  (1) 2026 행사일을 기존 DB 기준으로 맞춘다: KSPO DOME·88잔디마당·평화의광장·올림픽공원 일대는 전부, 올림픽홀·SK핸드볼경기장·우리금융아트홀은 콘서트 유형이면서 연속 공연 일수가 DB의 그 공연장 최댓값 이하인 공연만.
      기준선에서 빼는 행사일도 이 날들로만 잡는다(소규모 KOPIS 공연일은 참조일로 남긴다). (2) 대표 공연장 순위의 수용 인원을 행사 DB 값으로 고친다(우리금융아트홀 1,184).
  모델은 그때의 메인(v8 A 이후 앙상블 A1)이다. 원래 사전 고정 결과(36_*)는 설계 오류까지 포함한 기록으로 그대로 둔다.

실행 (프로젝트 루트):  NEXUS_S7_OPEN=1 python 정기세션/scripts/pipeline/14_final_holdout_2026.py
산출: outputs/36_report.md, 36_holdout_days.csv, 36_summary.csv, 36_station_od_f.csv
"""
import os
import sys
import time
import warnings
from collections import defaultdict

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import paths  # noqa: E402
from common.baselines import METHOD_DOW, group_keys, holiday_eves  # noqa: E402
from common.network import Network, load_timetable  # noqa: E402
from common.od import daily_excess  # noqa: E402
from common.pipeline import DAYCODE, TT23, Params, TotalModel  # noqa: E402
from common.stage2 import DEV_YEARS, QS, parse_price, pinball  # noqa: E402

warnings.filterwarnings("ignore")
T0 = time.time()
OUT, PROC = paths.OUT, paths.PROC
ODD = os.path.join(PROC, "od")
OPEN = os.environ.get("NEXUS_S7_OPEN") == "1"
POSTHOC = os.environ.get("NEXUS_S7_POSTHOC") == "1"
TAG = "36b" if POSTHOC else "36"
TRAIN_VENUES = ["KSPO DOME", "88잔디마당", "SK핸드볼경기장", "올림픽홀"]
CAPACITY = {"KSPO DOME": 14600, "88잔디마당": 10000, "SK핸드볼경기장": 5000, "우리금융아트홀": 4000, "올림픽홀": 3000, "평화의광장": 2000}   # 순위용
TARGET = {"오륜동", "방이2동"}
ORIGIN_OD = "올림픽공원(한국체대)"
TT_LINE = {"9호선": "9", "5호선": "5"}
F_LINKS = {"9호선": [("석촌", "석촌고분"), ("종합운동장", "봉은사"), ("선정릉", "언주"), ("노량진", "샛강"), ("국회의사당", "당산")],
           "5호선": [("올림픽공원", "둔촌동"), ("천호", "광나루"), ("왕십리", "마장"), ("신금호", "청구")]}
lines = []


def say(s=""):
    print(s, flush=True)
    lines.append(s)


def calendar():
    c = pd.concat([pd.read_csv(os.path.join(PROC, "calendar.csv"), parse_dates=["date"]),
                   pd.read_csv(os.path.join(PROC, "calendar_2026.csv"), parse_dates=["date"])[["date", "dow", "is_holiday", "daytype"]]])
    return c.drop_duplicates("date").sort_values("date").reset_index(drop=True)


def db_like_days(ev26, ev):
    """사후 탐색: 2026 KOPIS 공연을 기존 DB와 같은 범위로 줄인다."""
    pmax = ev[ev["event_id"].astype(str).str.startswith("PAR")].groupby("venue")["n_days"].max().to_dict()
    pmax["우리금융아트홀"] = max(pmax.get("우리금융아트홀", 0) or 0, ev[ev["venue"] == "우리금융아트홀"]["n_days"].max() if (ev["venue"] == "우리금융아트홀").any() else 0)
    all_v = {"KSPO DOME", "88잔디마당", "평화의광장", "올림픽공원 일대"}
    limited = {"올림픽홀", "SK핸드볼경기장", "우리금융아트홀"}
    keep = ev26["venue"].isin(all_v) | (ev26["venue"].isin(limited) & (ev26["event_type"] == "콘서트") & (ev26["n_days"] <= ev26["venue"].map(pmax).fillna(0)))
    x = ev26.copy()
    x.loc[~keep, "venue"] = np.nan   # holdout_features는 venue가 있는 행만 쓴다
    return x, {"원래 공연장 행": int(ev26["venue"].notna().sum()), "남은 행": int(keep.sum()), "원래 행사일": int(ev26[ev26["venue"].notna()]["date"].nunique()),
               "남은 행사일": int(ev26[keep]["date"].nunique()), "연속 일수 상한": {k: float(pmax.get(k, 0) or 0) for k in limited}}


def holdout_features(ev26, cal):
    """2026 KOPIS 공연일 → 10번 피처(대표 행사 = 수용 인원 순위 1위 공연장)."""
    c = cal.set_index("date")
    heve = holiday_eves(cal)
    rows = []
    for d, g in ev26[ev26["venue"].notna()].groupby("date"):
        g = g.assign(cap=g["venue"].map(CAPACITY)).sort_values("cap", ascending=False)
        p = g.iloc[0]
        pmax, pmin = parse_price(p["pcseguidance"])
        m = d.month
        rows.append({"date": d, "venue": p["venue"], "event_name": p["event_name"], "event_type": p["event_type"], "daytype": c.loc[d, "daytype"],
                     "is_weekend": int(c.loc[d, "daytype"] != "평일"), "month": m, "n_days": p["n_days"], "day_index": p["day_index"],
                     "is_first_day": int(p["day_index"] == 1), "is_last_day": int(p["day_index"] == p["n_days"]),
                     "concurrent_count": max(int(g["venue"].isin(TRAIN_VENUES).sum()), 1),   # 사전 고정: 학습 공연장 공연만 셈
                     "holiday_eve": int(bool(heve.get(d, False))), "rain_evening": np.nan, "temp_evening": np.nan,
                     "price_max": pmax, "price_min": pmin, "price_missing": int(np.isnan(pmax)), "scale_day": np.nan, "scale_missing": 1,
                     "scheduled_end": p["scheduled_end"], "sched_end_missing": int(pd.isna(p["scheduled_end"])),
                     "season": "겨울" if m in (12, 1, 2) else "봄" if m in (3, 4, 5) else "여름" if m in (6, 7, 8) else "가을",
                     "train_venue": bool(g["venue"].isin(TRAIN_VENUES).any()), "venues": "|".join(sorted(set(g["venue"])))})
    return pd.DataFrame(rows)


def od_subway_excess(dm, cal, base_events, tot):
    o = dm[(dm["출발_구"] == "송파구") & dm["출발_동"].isin(TARGET)]
    mode = o.groupby("date")[["총_승객수", "지하철_승객수"]].sum()
    ex, meth, k = daily_excess(mode, cal, base_events, tot)
    return ex, meth


def metrics(obs, Q, sel):
    o = np.asarray(obs, float)[sel]
    q = {t: np.asarray(Q[t], float)[sel] for t in QS}
    ok = ~np.isnan(o)
    o, q = o[ok], {t: v[ok] for t, v in q.items()}
    if len(o) == 0:
        return {"평가일수": 0}
    return {"평가일수": len(o), "0.8 분위수 손실": pinball(o, q[0.8], 0.8), "0.8 분위수 피복률(%)": np.mean(o <= q[0.8]) * 100,
            "0.9 분위수 피복률(%)": np.mean(o <= q[0.9]) * 100, "과소예측 비율(%, 실제 > 0.8)": np.mean(o > q[0.8]) * 100,
            "MAE(중앙값)": np.mean(np.abs(o - q[0.5])), "실제 평균": o.mean(), "중앙값 예측 평균": q[0.5].mean()}


def station_od_f(sod, cal, base_events, eval_days):
    """2026 말일 행사일의 관심 구간 링크 f (31번 방식 단순판: 기준 = 같은 요일유형 비행사 말일 OD 중앙값 프로필 × 중앙값 총량)."""
    key, eve = group_keys(cal), holiday_eves(cal)
    wk = lambda d: "주말" if key.get(d, 0) >= 5 else "평일"
    days = sorted(sod["date"].unique())
    ev_me = [d for d in days if d in set(eval_days)]
    refs = [d for d in days if d not in set(base_events) and not bool(eve.get(d, False)) and d >= pd.Timestamp("2025-07-01")]
    o = sod[sod["승차_역"] == ORIGIN_OD]
    tt = load_timetable(TT23)
    rows = []
    for d in ev_me:
        g = wk(d)
        rs = [r for r in refs if wk(r) == g]
        if len(rs) < 3:
            rows.append({"date": d, "요일유형": g, "기준일수": len(rs), "판정": "확정 불가(기준 말일 3일 미만)"})
            continue
        net = Network(tt, DAYCODE[g], origin_no_transfer={"올림픽공원"})
        for L, tl in TT_LINE.items():
            x = o[o["승차_호선"] == L]
            ref = x[x["date"].isin(rs)].pivot_table(index=["하차_호선", "하차_역"], columns="date", values="총_승객수", aggfunc="sum").fillna(0)
            prof = ref.median(axis=1)
            B = float(prof.sum())
            act = x[x["date"] == d].groupby(["하차_호선", "하차_역"])["총_승객수"].sum()
            idx = act.index.union(prof.index)
            ex = act.reindex(idx, fill_value=0) - prof.reindex(idx, fill_value=0)
            E = float(ex.sum())
            sp = net.shortest((tl, "올림픽공원"))
            dem = defaultdict(float)
            for (dl, dn), v in ex.items():
                node = net.dest_node(dl, dn, sp[0])
                if node is not None and node != (tl, "올림픽공원"):
                    dem[node] += v
            links, _, _, _ = net.assign((tl, "올림픽공원"), dem, sp)
            for a, b in F_LINKS[L]:
                rows.append({"date": d, "요일유형": g, "기준일수": len(rs), "노선": L, "기점 초과 E": E, "기준 B": B, "링크": f"{a}→{b}",
                             "f_2026": links.get(((tl, a), (tl, b)), 0.0) / E if E > 0 else np.nan, "판정": "계산"})
    return pd.DataFrame(rows)


def main():
    cal = calendar()
    ev = pd.read_csv(os.path.join(PROC, "events_all_v2.csv"), parse_dates=["date"])
    exc = pd.read_csv(os.path.join(PROC, "excluded_dates.csv"), parse_dates=["date"])
    ev26 = pd.read_csv(os.path.join(PROC, "events_2026_holdout.csv"), parse_dates=["date"])
    ph_info = {}
    if POSTHOC:
        ev26, ph_info = db_like_days(ev26, ev)
        CAPACITY.update(ev.groupby("venue")["capacity"].median().to_dict())
    base_events = pd.DatetimeIndex(sorted(set(ev["date"]) | set(exc["date"]) | set(ev26[ev26["venue"].notna()]["date"] if POSTHOC else ev26["date"])))
    model = TotalModel("메인")

    # ---------- 단위 맞춤 계수 (2023~2024, 30번·10번 산출)
    e30 = pd.read_csv(os.path.join(OUT, "30_event_od_excess.csv"), parse_dates=["date"])
    m30 = e30[(e30["기준선방법"] == METHOD_DOW) & e30["date"].dt.year.isin(DEV_YEARS)].dropna(subset=["OD_초과_지하철", "패널_17_24시_초과승차"])
    r_od = float((m30["패널_17_24시_초과승차"] / m30["OD_초과_지하철"]).replace([np.inf, -np.inf], np.nan).median())
    de = pd.read_csv(os.path.join(OUT, "stage2_event_days.csv"), parse_dates=["date"])
    dev = de[de["y"].notna() & ~de["psy_excluded"] & de["year"].isin(DEV_YEARS)].reset_index(drop=True)
    j = dev.merge(e30[["date", "패널_17_24시_초과승차", "OD_초과_지하철", "기준선방법"]], on="date", how="left")
    c_w = float((j["패널_17_24시_초과승차"] / j["y"]).replace([np.inf, -np.inf], np.nan).median())

    # ---------- 참고값: 2023~2024 접기 밖 예측에 같은 비교
    oof = pd.read_csv(os.path.join(OUT, "stage2_oof_predictions.csv"), parse_dates=["date"])
    jr = oof.merge(e30[["date", "OD_초과_지하철", "기준선방법"]], on="date", how="left")
    jr = jr[jr["기준선방법"] == METHOD_DOW]
    Qr = {q: jr[f"q{q}"].to_numpy() * c_w for q in QS}
    obs_r = jr["OD_초과_지하철"].to_numpy() * r_od
    wk_r = np.where(jr["daytype"] == "평일", "평일", "주말")
    srows = [{"대상": "참고: 2023~2024 접기 밖(10번)", "구간": s, **metrics(obs_r, Qr, sel)}
             for s, sel in [("전체", np.ones(len(jr), bool)), ("평일", wk_r == "평일"), ("주말", wk_r == "주말")]]

    if not OPEN:
        say("- NEXUS_S7_OPEN=1 이 없어 2026 OD를 열지 않았다(코드 점검: 참고값만 계산).")
        pd.DataFrame(srows).to_csv(os.path.join(OUT, "36_summary.csv"), index=False, encoding="utf-8-sig")
        print(pd.DataFrame(srows).round(1).to_string())
        print(f"r_OD {r_od:.3f}, c_w {c_w:.3f}")
        return

    # ---------- 2026 (한 번만)
    print("[2026] 동별 OD 열기 ...", flush=True)
    feats = holdout_features(ev26, cal)
    dm = pd.concat([pd.read_parquet(os.path.join(ODD, "dong_mode_od.parquet")), pd.read_parquet(os.path.join(ODD, "dong_mode_od_2026_holdout.parquet"))])
    dm = dm[dm["date"] >= "2025-01-01"]
    tot_old = pd.read_parquet(os.path.join(ODD, "seoul_od_daily_total.parquet")).set_index("date")["총_승객수"]
    tot26 = seoul_total_raw(2026)   # 02번(29)과 같은 정의: 원자료 동별 수단OD 일 파일의 전체 행 합계
    tot = pd.concat([tot_old, tot26]).sort_index()
    chk = {"2026 일수": len(tot26), "2026 중앙값": float(tot26.median()), "2025 중앙값": float(tot_old[tot_old.index.year == 2025].median())}
    ex, meth = od_subway_excess(dm, cal[cal["date"] >= "2025-01-01"], base_events, tot)
    feats["OD_초과_지하철"] = feats["date"].map(ex["지하철_승객수"])
    feats["기준선방법"] = feats["date"].map(meth)
    Q = model.quantiles(feats)
    for q in QS:
        feats[f"q{q}_퇴장구간"] = Q[q]
        feats[f"q{q}"] = Q[q] * c_w
    feats["관측(패널 17~24시 단위)"] = feats["OD_초과_지하철"] * r_od
    feats.to_csv(os.path.join(OUT, f"{TAG}_holdout_days.csv"), index=False, encoding="utf-8-sig")
    Qd = {q: feats[f"q{q}"].to_numpy() for q in QS}
    obs = feats["관측(패널 17~24시 단위)"].to_numpy()
    wk = np.where(feats["daytype"] == "평일", "평일", "주말")
    main_sel = feats["train_venue"].to_numpy() & (feats["기준선방법"] == METHOD_DOW).to_numpy()
    for lab, base_sel in [("2026 메인(학습 공연장, 요일별 기준선)", main_sel), (("2026 전체(DB 기준 행사일, 모든 기준선 방식)" if POSTHOC else "2026 전체(우리금융아트홀만 있는 날 포함)"), np.ones(len(feats), bool))]:
        for s, sel in [("전체", base_sel), ("평일", base_sel & (wk == "평일")), ("주말", base_sel & (wk == "주말"))]:
            srows.append({"대상": lab, "구간": s, **metrics(obs, Qd, sel)})
    kspo = main_sel & (feats["venue"] == "KSPO DOME").to_numpy()
    srows.append({"대상": "2026 메인 중 KSPO DOME 대표일", "구간": "전체", **metrics(obs, Qd, kspo)})
    summ = pd.DataFrame(srows)
    summ.to_csv(os.path.join(OUT, f"{TAG}_summary.csv"), index=False, encoding="utf-8-sig")

    # ---------- 역별 OD 말일
    sod = pd.read_parquet(os.path.join(ODD, "station_od_monthend_all.parquet"))
    sod = sod[(sod["date"] >= "2025-07-01") & (sod["date"] <= "2026-09-30")]
    fdf = station_od_f(sod, cal, base_events, feats.loc[main_sel, "date"])
    if len(fdf) and "f_2026" in fdf:
        params = Params()
        f_old = []
        for _, r in fdf.iterrows():
            route = "9호선 강남 방면(→언주)" if r.get("노선") == "9호선" else "5호선 방화 방면 본선(→방화)"
            k_ = link_order(params, r) if pd.notna(r.get("링크")) else -1
            f_old.append(params.point.get(r["요일유형"], {}).get(("f", route, k_), np.nan))
        fdf["f_2023_2024(31번 점추정)"] = f_old
    fdf.to_csv(os.path.join(OUT, f"{TAG}_station_od_f.csv"), index=False, encoding="utf-8-sig")
    if POSTHOC:
        report_posthoc(feats, summ, fdf, main_sel, ph_info, r_od, c_w)
        return
    report(feats, summ, fdf, r_od, c_w, chk, main_sel)
    posthoc(feats, main_sel)


def seoul_total_raw(year):
    """원자료 동별 수단OD 일 파일의 총_승객수 합(02번 seoul_od_daily_total과 같은 정의, 2025-12 파일로 정확히 일치 확인)."""
    import unicodedata
    N = lambda x: unicodedata.normalize("NFC", x)
    out = {}
    for root, _, files in os.walk(os.path.join(paths.DATA, "external", "od")):
        if not N(root).endswith("동별/수단OD"):
            continue
        for f in files:
            if not f.lower().endswith(".csv"):
                continue
            dt = pd.Timestamp(N(f).rsplit("_", 1)[-1][:8])
            if dt.year != year:
                continue
            for enc in ("cp949", "utf-8-sig"):
                try:
                    d = pd.read_csv(os.path.join(root, f), encoding=enc, usecols=["총_승객수"])
                    break
                except UnicodeDecodeError:
                    continue
            out[dt] = float(d["총_승객수"].sum())
    return pd.Series(out).sort_index()


def link_order(params, r):
    route = "9호선 강남 방면(→언주)" if r["노선"] == "9호선" else "5호선 방화 방면 본선(→방화)"
    x = params.links[(params.links["경로"] == route) & (params.links["링크"] == r["링크"])]
    return int(x["순서"].iloc[0]) if len(x) else -1


def report(feats, summ, fdf, r_od, c_w, chk, main_sel):
    s = summ.set_index(["대상", "구간"])
    mm = s.loc[("2026 메인(학습 공연장, 요일별 기준선)", "전체")]
    rf = s.loc[("참고: 2023~2024 접기 밖(10번)", "전체")]
    say("## 한 페이지 요약")
    say(f"- **사전에 보지 않은 데이터(2026-01~09) 검증, 한 번:** 메인 평가 {int(mm['평가일수'])}일(학습 공연장 행사일, 요일별 기준선). "
        f"0.8 분위수 피복률 {mm['0.8 분위수 피복률(%)']:.1f}%, 0.9 분위수 {mm['0.9 분위수 피복률(%)']:.1f}%, 0.8 분위수 손실 {mm['0.8 분위수 손실']:,.0f}명, "
        f"MAE {mm['MAE(중앙값)']:,.0f}명(패널 17~24시 단위). 실제 평균 {mm['실제 평균']:,.0f} 대 중앙값 예측 평균 {mm['중앙값 예측 평균']:,.0f}명."
        + (f" **{int(mm['평가일수'])}일뿐이라 확정 불가**(평가 설계 문제, 5절)." if mm["평가일수"] < 20 else ""))
    say(f"- **참고(같은 비교, 2023~2024 접기 밖):** 피복률 {rf['0.8 분위수 피복률(%)']:.1f}%, 0.8 손실 {rf['0.8 분위수 손실']:,.0f}명, MAE {rf['MAE(중앙값)']:,.0f}명 "
        f"({int(rf['평가일수'])}일). 2026 값이 이 범위와 비슷하면 '처음 보는 해에도 같은 수준', 크게 나쁘면 '해가 바뀌며 성능 저하'로 읽는다.")
    say(f"- 단위 맞춤: 관측 = OD 지하철 초과 × {r_od:.3f}(30번 패널/OD 비율 중앙값, v7 지시서 0.93은 원자료 수정 전 값), 예측 = 퇴장 구간 분위수 × {c_w:.3f}"
        "(2023~2024 패널 17~24시 / 퇴장 구간 비율 중앙값).")
    say("- **결과와 상관없이 모델을 고치지 않는다.** 이 결과는 최종 보고서의 '사전에 보지 않은 데이터 검증'으로만 쓴다.")
    say("- 판단 필요: 없음. 다음 단계 S8(최종 정리) [정지].\n")
    say("## 1. 지표 (패널 17~24시 단위)")
    say("| 대상 | 구간 | 일수 | 0.8 손실 | 0.8 피복률 | 0.9 피복률 | 과소예측(>0.8) | MAE | 실제 평균 | 중앙값 예측 평균 |")
    say("|---|---|---|---|---|---|---|---|---|---|")
    for _, r in summ.iterrows():
        if r.get("평가일수", 0) == 0 or pd.isna(r.get("0.8 분위수 손실")):
            say(f"| {r['대상']} | {r['구간']} | 0 | - | - | - | - | - | - | - |")
            continue
        say(f"| {r['대상']} | {r['구간']} | {int(r['평가일수'])} | {r['0.8 분위수 손실']:,.0f} | {r['0.8 분위수 피복률(%)']:.1f}% | {r['0.9 분위수 피복률(%)']:.1f}% | "
            f"{r['과소예측 비율(%, 실제 > 0.8)']:.1f}% | {r['MAE(중앙값)']:,.0f} | {r['실제 평균']:,.0f} | {r['중앙값 예측 평균']:,.0f} |")
    say("\n## 2. 평가 대상")
    say(f"- 2026 KOPIS 공연일 중 DB 공연장 {len(feats)}일, 그중 학습 공연장 있는 날 {int(feats['train_venue'].sum())}일, 요일별 기준선까지 갖춘 메인 {int(main_sel.sum())}일.")
    say("- 대표 공연장별 메인 일수: " + ", ".join(f"{k} {v}일" for k, v in feats[main_sel]["venue"].value_counts().items()))
    say(f"- 서울 총량(k 보정)은 2026년 원자료 동별 수단OD 일 파일 합계로 만들었다(02번과 같은 정의, 2025-12 파일 두 개로 기존 값과 정확히 일치 확인). "
        f"2026 {chk['2026 일수']}일, 일 중앙값 {chk['2026 중앙값']:,.0f}(2025년 {chk['2025 중앙값']:,.0f}).")
    say("\n## 3. 역별 OD 말일(2026) 환승 이탈")
    if len(fdf) == 0:
        say("- 메인 평가 대상 행사일 중 2026 역별 OD 말일이 없다 → 비교할 수 없음.")
    else:
        for _, r in fdf.drop_duplicates("date").iterrows():
            say(f"- {pd.Timestamp(r['date']).date()}({r['요일유형']}): 기준 말일 {r['기준일수']}일 → {r['판정']}")
        x = fdf[fdf["판정"] == "계산"]
        if len(x):
            say("| 날짜 | 노선 | 링크 | 기점 초과 E | f 2026 | f 2023~2024(31번) |")
            say("|---|---|---|---|---|---|")
            for _, r in x.iterrows():
                say(f"| {pd.Timestamp(r['date']).date()} | {r['노선']} | {r['링크']} | {r['기점 초과 E']:,.0f} | {r['f_2026']:.3f} | "
                    f"{'-' if pd.isna(r['f_2023_2024(31번 점추정)']) else f'{r['f_2023_2024(31번 점추정)']:.3f}'} |")
            say("- 2026 f는 기준을 비행사 말일 OD 중앙값으로 잡은 단순판이다(31번은 패널 기준선 × 비율). 하루 값이라 31번 CI와 함께 본다.")
    say("\n## 4. 해석상 주의")
    say("- 2026 행사 목록은 KOPIS 등록 공연만이다. 스포츠·비공연 행사는 빠져 있어 그런 날은 기준선 참조일에 섞였을 수 있다(기준선 상향 → 관측 초과 과소).")
    say("- 관측은 오륜동+방이2동 출발 일 지하철 초과라 올림픽공원역 외 역·낮 시간 유입이 섞인다(30번 상관 0.91). 예측(퇴장 구간)과 단위 맞춤 계수 두 개를 거친다.")
    say("- 2026 기상(ASOS)은 없어 기상 피처는 결측으로 넣었다. 관객 수는 모두 결측(처음 보는 공연 가정과 같음).")
    say("- 동시 행사 수는 학습 공연장 4곳 공연만 셌다(사전 고정). 2026 목록은 KOPIS 장르로만 유형을 나눠 페스티벌·팬미팅이 콘서트로 들어간다.")
    say("- 공휴일은 data/processed/calendar_2026.csv(python holidays 패키지, 노동절·제헌절 포함)를 썼다.")
    say("- 실행 경위: 첫 실행은 2026 OD를 읽은 뒤 피처 열 누락(코드 편집 실수)으로 예측 전에 멈췄다. 2026 결과는 계산·출력되지 않았고, 열 누락만 고쳐 다시 실행했다(설계·모델 변경 없음).")


def report_posthoc(feats, summ, fdf, main_sel, ph, r_od, c_w):
    old = pd.read_csv(os.path.join(OUT, "36_summary.csv")).set_index(["대상", "구간"])
    s = summ.set_index(["대상", "구간"])
    say("## 한 페이지 요약")
    say("- **이 결과는 사후 탐색이다(사전 확인이 아니다).** 사전 고정 평가(36_report)의 결과를 본 뒤 평가 설계 오류만 고쳐 다시 돌렸다. 이 결과로 모델·파이프라인을 바꾸지 않는다.")
    say("- **2025·2026 모두 이미 관찰되어 깨끗한 최종 시험 데이터가 없다.** 2025는 v6 (c)에 한 번, 2026은 사전 고정 평가에 한 번 썼다.")
    mm = s.loc[("2026 메인(학습 공연장, 요일별 기준선)", "전체")]
    rf = s.loc[("참고: 2023~2024 접기 밖(10번)", "전체")]
    o = old.loc[("2026 메인(학습 공연장, 요일별 기준선)", "전체")]
    say(f"- 메인 평가 {int(mm['평가일수'])}일(사전 고정 때 {int(o['평가일수'])}일): 0.8 분위수 피복률 {mm['0.8 분위수 피복률(%)']:.1f}%, 0.9 분위수 {mm['0.9 분위수 피복률(%)']:.1f}%, "
        f"0.8 분위수 손실 {mm['0.8 분위수 손실']:,.0f}명, MAE {mm['MAE(중앙값)']:,.0f}명. 실제 평균 {mm['실제 평균']:,.0f} 대 중앙값 예측 평균 {mm['중앙값 예측 평균']:,.0f}명(패널 17~24시 단위).")
    say(f"- 참고(같은 비교, 2023~2024 접기 밖, A1): 피복률 {rf['0.8 분위수 피복률(%)']:.1f}%, 0.8 손실 {rf['0.8 분위수 손실']:,.0f}명, MAE {rf['MAE(중앙값)']:,.0f}명({int(rf['평가일수'])}일).")
    say("- 판단 필요: 없음.\n")
    say("## 1. 고친 것")
    say(f"- 2026 행사일을 DB 기준으로 맞췄다: 공연 행 {ph['원래 공연장 행']} → {ph['남은 행']}행, 행사일 {ph['원래 행사일']} → {ph['남은 행사일']}일. 올림픽홀·SK핸드볼경기장·우리금융아트홀은 콘서트이면서 연속 일수가 DB 최댓값 이하인 공연만 남겼다(상한: {ph['연속 일수 상한']}).")
    say("- 기준선에서 빼는 행사일도 이 날들로만 잡았다. 남은 소규모 KOPIS 공연일은 참조일로 쓰이므로 약간의 행사 효과가 기준선에 섞일 수 있다.")
    say("- 대표 공연장 순위의 수용 인원을 행사 DB 값으로 고쳤다(우리금융아트홀 1,184). 모델은 현재 메인(앙상블 A1)이고, 사전 고정 때는 A0이었다.")
    say(f"- 단위 맞춤은 사전 고정과 같은 방식(관측 × {r_od:.3f}, 예측 × {c_w:.3f}).")
    say("\n## 2. 지표 (패널 17~24시 단위)")
    say("| 대상 | 구간 | 일수 | 0.8 손실 | 0.8 피복률 | 0.9 피복률 | 과소예측(>0.8) | MAE | 실제 평균 | 중앙값 예측 평균 |")
    say("|---|---|---|---|---|---|---|---|---|---|")
    for _, r in summ.iterrows():
        if r.get("평가일수", 0) == 0 or pd.isna(r.get("0.8 분위수 손실")):
            say(f"| {r['대상']} | {r['구간']} | 0 | - | - | - | - | - | - | - |")
            continue
        say(f"| {r['대상']} | {r['구간']} | {int(r['평가일수'])} | {r['0.8 분위수 손실']:,.0f} | {r['0.8 분위수 피복률(%)']:.1f}% | {r['0.9 분위수 피복률(%)']:.1f}% | "
            f"{r['과소예측 비율(%, 실제 > 0.8)']:.1f}% | {r['MAE(중앙값)']:,.0f} | {r['실제 평균']:,.0f} | {r['중앙값 예측 평균']:,.0f} |")
    say("\n## 3. 평가 대상")
    ct = pd.crosstab(feats["train_venue"], feats["기준선방법"].fillna("기준선 없음"))
    say(f"- DB 기준 행사일 {len(feats)}일, 학습 공연장 있는 날 {int(feats['train_venue'].sum())}일, 메인(요일별 기준선) {int(main_sel.sum())}일. 학습 공연장 행사일의 기준선 방식: " + ", ".join(f"{k} {int(v)}일" for k, v in ct.loc[True].items()) + ".")
    say("- 대표 공연장별 메인 일수: " + ", ".join(f"{k} {v}일" for k, v in feats[main_sel]["venue"].value_counts().items()))
    say("\n## 4. 역별 OD 말일(2026)")
    if len(fdf) == 0:
        say("- 메인 평가 대상 행사일 중 2026 역별 OD 말일이 없다.")
    else:
        for _, r in fdf.drop_duplicates("date").iterrows():
            say(f"- {pd.Timestamp(r['date']).date()}({r['요일유형']}): 기준 말일 {r['기준일수']}일 → {r['판정']}")
        x = fdf[fdf["판정"] == "계산"]
        if len(x):
            say("| 날짜 | 노선 | 링크 | 기점 초과 E | f 2026 | f 2023~2024(31번) |")
            say("|---|---|---|---|---|---|")
            for _, r in x.iterrows():
                say(f"| {pd.Timestamp(r['date']).date()} | {r['노선']} | {r['링크']} | {r['기점 초과 E']:,.0f} | {r['f_2026']:.3f} | {'-' if pd.isna(r['f_2023_2024(31번 점추정)']) else format(r['f_2023_2024(31번 점추정)'], '.3f')} |")
    say("\n## 5. 해석상 주의")
    say("- 사후 탐색이므로 성능 주장의 근거로 쓰지 않는다. 고친 설계 자체도 결과를 본 뒤 정한 것이다.")
    say("- 과소예측이 크다(실제 평균이 예측의 약 1.5배, 주말이 특히). 원인은 확인하지 않았다. 후보: 관객 수가 모두 대체값(판매율 0.62)이라 2026 대형 공연 규모를 낮게 잡음, 요일별 기준선이 남은 날의 구성, OD 일 단위 관측과 패널 단위 맞춤 계수의 차이. 이 결과로 모델을 바꾸지 않는다.")
    say("- 2026 목록은 KOPIS 등록 공연만이라 스포츠·비공연 행사는 빠져 있다. 페스티벌·팬미팅이 콘서트로 들어간다. 관객 수는 모두 결측이라 A1의 대체값으로 들어갔다. 기상은 결측.")


def posthoc(feats, main_sel):
    """결과를 본 뒤 발견한 설계 문제(재분석하지 않음)."""
    ev = pd.read_csv(os.path.join(PROC, "events_all_v2.csv"))
    dbcap = ev.groupby("venue")["capacity"].median()
    ct = pd.crosstab(feats["train_venue"], feats["기준선방법"].fillna("기준선 없음"))
    say("\n## 5. 사후 점검 (결과를 본 뒤 발견, 재분석하지 않음)")
    say(f"- **메인 평가가 {int(main_sel.sum())}일뿐이라 2026 메인 결과는 확정 불가다.** 원인: 기준선에서 뺀 행사일을 KOPIS 공연일 전체(우리금융아트홀 장기 뮤지컬 등 "
        "거의 매일)로 잡아 같은 요일 비행사일이 거의 남지 않았다. 학습 공연장 행사일의 기준선 방식: "
        + ", ".join(f"{k} {int(v)}일" for k, v in ct.loc[True].items()) + ".")
    say("- **대표 공연장 순위용 수용 인원 오류:** 스크립트의 CAPACITY는 행사 DB 값이 아니었다(우리금융아트홀 4,000 대 DB "
        f"{dbcap.get('우리금융아트홀', np.nan):,.0f}, 평화의광장 2,000 대 DB {dbcap.get('평화의광장', np.nan):,.0f}). 그래서 올림픽홀과 우리금융아트홀이 같은 날이면 "
        "우리금융아트홀이 대표가 됐다(메인 중 " + str(int((feats[main_sel]["venue"] == "우리금융아트홀").sum())) + "일).")
    say("- 두 문제를 고쳐 다시 평가하는 것은 결과를 본 뒤의 재분석이라 하지 않았다(S7 '한 번만'). 고친 평가가 필요하면 별도의 사후 탐색으로 표시해야 한다.")
    say("- '2026 전체' 줄(창 확대·대조군 보완 기준선, 처음 보는 공연장 포함 120일)은 참고만 한다: 주말 0.8 피복률이 50.6%로 낮고 실제 평균이 예측보다 크다. "
        "기준선 방식이 메인과 달라 2023~2024 참고값과 직접 비교할 수 없다.")


def write_report():
    head = (f"# 36b 보고서 — 2026 사후 탐색 (v8 D, 사전 확인이 아님)\n\n- 실행: `NEXUS_S7_OPEN=1 NEXUS_S7_POSTHOC=1 python 정기세션/scripts/pipeline/14_final_holdout_2026.py` / 걸린 시간 {time.time() - T0:.0f}초\n" if POSTHOC else
            f"# 36번 보고서 — 2026 최종 확인 (v7 S7, 한 번만)\n\n- 실행: `NEXUS_S7_OPEN=1 python 정기세션/scripts/pipeline/14_final_holdout_2026.py` / 걸린 시간 {time.time() - T0:.0f}초\n"
            "- 사전 고정 내용은 스크립트 머리말(2026 OD를 열기 전 작성).\n")
    with open(os.path.join(OUT, f"{TAG}_report.md"), "w", encoding="utf-8") as f:
        f.write(head + "\n" + "\n".join(lines) + "\n")
    print(f"\n저장: {os.path.join(OUT, TAG + '_report.md')} ({time.time() - T0:.0f}초)")


if __name__ == "__main__":
    main()
    if OPEN:
        write_report()
