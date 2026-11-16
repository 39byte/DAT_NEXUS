# -*- coding: utf-8 -*-
"""
12 대체 승차역과 승차 가능성 (v7 S4, 원래 28번)

1. 대상 역: 올림픽공원(5·9), 한성백제(9), 둔촌오륜(9), 몽촌토성(8), 방이(5).
   - 행사일 퇴장 구간 초과 승차(2023~2024 행사일, 예측용 기준선 × 대조군 k, 10번과 같은 정의)와 평상시 대비 비율
   - 역별 OD(말일)상 이미 대체역을 쓰는 비율: 행사일 OD 초과(같은 유형 비행사 말일 중앙값 대비) 중 대체역 몫
2. 승차 가능성(S3 예시 3건, 각 예시의 피크 시간):
   - 수요 = S3 파이프라인의 그 시간 기점 첫 링크 부하 증가 0.8 분위수(노선·방향·열차 종류별)
   - 남은 수용력 = 그 역 정차 열차 수 × 편성 정원 × 혼잡 한계 150%(가정) − 도착 열차의 상류 평상시 부하(32번)
     (하류 역은 기점에서 탄 행사 인파 0.8 분위수도 뺀다)
   - 수요 > 남은 수용력이면 "열차를 보낼 가능성"(승차 대기 위험 높음). 0.8~1배 보통, 0.8배 미만 낮음(경계는 가정).
   - 대체역 수요 = 그 역의 행사일 같은 시간 초과 승차 0.8 분위수(2023~2024, 같은 요일유형, 방향 구분 없이 주 방향으로 모두 간다고 가정)
3. 도보 시간: 공연장 → 역 직선거리 × 1.3 ÷ 시속 4km(근사). 좌표는 위키백과(아래 COORDS, 2026-11-08 확인). 좌표를 찾지 못한 공연장은 확정 불가.

실행 (프로젝트 루트):  python 정기세션/scripts/pipeline/12_boarding_options.py
입력: panel_all_v2, events·calendar, 원자료(대조군), outputs/stage2_event_days.csv, 31_event_day_od_excess.csv, 32_normal_link_load.csv,
      stage2_models.joblib·27_hour_calibration.csv(11번), od/station_od_monthend_all.parquet, 시각표 2023-01-19판
산출: outputs/28_report.md, 28_station_excess.csv, 28_od_alt_share.csv, 28_boarding_capacity.csv, 28_options.csv
"""
import math
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import paths  # noqa: E402
from common.baselines import group_keys, holiday_eves  # noqa: E402
from common.control import control_series  # noqa: E402
from common.network import load_timetable  # noqa: E402
from common.pipeline import CAP, DAYCODE, TT23, Params, TotalModel, predict_event, wk  # noqa: E402
from common.stage2 import DEV_YEARS, HOURS, k_excess  # noqa: E402

warnings.filterwarnings("ignore")
T0 = time.time()
OUT, PROC = paths.OUT, paths.PROC
LIMIT = 1.5                    # 혼잡 한계 150%(가정)
CAP8 = 6 * 160                 # 8호선 6량 편성 가정(1량 160명, 9호선과 같은 정원 가정)
MIN_OD_REF = 3                 # OD 기준일(같은 요일유형 비행사 말일)이 이보다 적으면 확정 불가
BURST = 2.0                    # 민감도: 퇴장 인파가 30분 안에 몰리면 시간당 수요율이 2배(가정)
RISK_RATIO = (0.8, 1.0)        # 수요 / 남은 수용력: < 0.8 낮음, 0.8~1 보통, > 1 높음(열차를 보낼 가능성) — 가정
WALK_FACTOR, WALK_KMH = 1.3, 4.0
COORDS = {   # (위도, 경도, 출처) — 위키백과 문서의 좌표 표기, 2026-11-08 확인
    "KSPO DOME": (37.51916, 127.127514, "https://en.wikipedia.org/wiki/Olympic_Gymnastics_Arena"),
    "SK핸드볼경기장": (37.517345, 127.126313, "https://en.wikipedia.org/wiki/SK_Olympic_Handball_Gymnasium"),
    "올림픽공원역": (37.516143, 127.130871, "https://en.wikipedia.org/wiki/Olympic_Park_station_(Seoul)"),
    "한성백제역": (37.5166694, 127.1162111, "https://en.wikipedia.org/wiki/Hanseong_Baekje_station"),
    "둔촌오륜역": (37.5198, 127.1384, "https://en.wikipedia.org/wiki/Dunchon_Oryun_station"),
    "몽촌토성역": (37.51750, 127.11278, "https://en.wikipedia.org/wiki/Mongchontoseong_station"),
    "방이역": (37.50861, 127.12583, "https://en.wikipedia.org/wiki/Bangi_station")}
NO_COORDS = ["올림픽홀", "88잔디마당", "우리금융아트홀", "올림픽공원 일대", "평화의광장"]   # 위키백과(영문·한국어)에 좌표 없음
STATIONS = [("올림픽공원(5)", "5", "올림픽공원역", "올림픽공원(한국체대)", "5호선"), ("올림픽공원(9)", "9", "올림픽공원역", "올림픽공원(한국체대)", "9호선"),
            ("한성백제(9)", "9", "한성백제역", "한성백제", "9호선"), ("둔촌오륜(9)", "9", "둔촌오륜역", "둔촌오륜", "9호선"),
            ("몽촌토성(8)", "8", "몽촌토성역", "몽촌토성(평화의문)", "8호선"), ("방이(5)", "5", "방이역", "방이", "5호선")]
EXAMPLES = [   # 11번(S3)과 같은 가상 입력
    ("평일 KSPO DOME 콘서트", dict(venue="KSPO DOME", event_type="콘서트", daytype="평일", month=10, n_days=3, day_index=1, price_max=154000,
                                price_min=99000, scheduled_end=22.0, concurrent_count=1, holiday_eve=0, rain_evening=0, temp_evening=15.0)),
    ("주말 88잔디마당 페스티벌", dict(venue="88잔디마당", event_type="페스티벌", daytype="토", month=6, n_days=2, day_index=1, price_max=165000,
                                 price_min=165000, scheduled_end=22.0, concurrent_count=1, holiday_eve=0, rain_evening=0, temp_evening=24.0)),
    ("평일 올림픽홀 공연", dict(venue="올림픽홀", event_type="콘서트", daytype="평일", month=11, n_days=1, day_index=1, price_max=110000,
                            price_min=88000, scheduled_end=21.5, concurrent_count=1, holiday_eve=0, rain_evening=0, temp_evening=8.0))]
# 승차 선택지: (이름, 역 패널명, 호선, 시각표 방향, 열차 종류, 상류 링크(평상시 부하), 출발 링크, 기점 대비 위치)
OPTIONS = [
    ("올림픽공원 9호선 급행(강남 방면)", "올림픽공원(9)", "9", "DOWN", "급행", ("둔촌오륜", "올림픽공원"), ("올림픽공원", "한성백제"), "기점"),
    ("올림픽공원 9호선 완행(강남 방면)", "올림픽공원(9)", "9", "DOWN", "완행", ("둔촌오륜", "올림픽공원"), ("올림픽공원", "한성백제"), "기점"),
    ("올림픽공원 5호선 방화 방면", "올림픽공원(5)", "5", "UP", "전체", ("방이", "올림픽공원"), ("올림픽공원", "둔촌동"), "기점"),
    ("올림픽공원 5호선 마천 방면", "올림픽공원(5)", "5", "DOWN", "전체", ("둔촌동", "올림픽공원"), ("올림픽공원", "방이"), "기점"),
    ("둔촌오륜 9호선 급행(강남 방면)", "둔촌오륜(9)", "9", "DOWN", "급행", ("중앙보훈병원", "둔촌오륜"), ("둔촌오륜", "올림픽공원"), "상류"),
    ("둔촌오륜 9호선 완행(강남 방면)", "둔촌오륜(9)", "9", "DOWN", "완행", ("중앙보훈병원", "둔촌오륜"), ("둔촌오륜", "올림픽공원"), "상류"),
    ("한성백제 9호선 완행(강남 방면)", "한성백제(9)", "9", "DOWN", "완행", ("올림픽공원", "한성백제"), ("한성백제", "송파나루"), "하류"),
    ("방이 5호선 방화 방면", "방이(5)", "5", "UP", "전체", ("오금", "방이"), ("방이", "올림픽공원"), "상류"),
    ("몽촌토성 8호선 잠실 방면", "몽촌토성(8)", "8", "DOWN", "전체", None, None, "다른 노선"),
    ("몽촌토성 8호선 강동구청 방면", "몽촌토성(8)", "8", "UP", "전체", None, None, "다른 노선")]
lines = []


def say(s=""):
    print(s, flush=True)
    lines.append(s)


def walk_min(a, b):
    (la1, lo1, _), (la2, lo2, _) = COORDS[a], COORDS[b]
    p1, p2 = math.radians(la1), math.radians(la2)
    d = 2 * 6371 * math.asin(math.sqrt(math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lo2 - lo1) / 2) ** 2))
    return d * WALK_FACTOR / WALK_KMH * 60, d


def station_panel(p, name, line):
    x = p[p["station"] == name].copy()
    if line == "9":
        x.loc[x["hour"].between(0, 4), "hour"] = 24
    x = x.groupby(["date", "kind", "hour"], as_index=False)["n"].sum()
    x["date"] = pd.to_datetime(x["date"])
    return x[x["hour"].isin(HOURS)].assign(station=name)


def stop_counts(tt):
    """역·방향·열차 종류·시간별 정차 열차 수(시각표 행 = 정차). 시간 0은 24로."""
    x = tt[tt["호선"].isin(["5", "8", "9"]) & tt["t"].notna()].copy()
    x["h"] = (x["t"] // 3600).astype(int).replace({0: 24})
    x["종류"] = np.where(x["급행여부"] == "1", "급행", "완행")
    c = x.groupby(["주중주말", "호선", "역명", "방향", "종류", "h"]).size()
    return c


def main():
    # ---------- 1. 역별 행사일 퇴장 구간 초과 승차
    print("[1] 역별 초과 승차 ...", flush=True)
    cal = pd.read_csv(os.path.join(PROC, "calendar.csv"), parse_dates=["date"])
    ev = pd.read_csv(os.path.join(PROC, "events_all_v2.csv"), parse_dates=["date"])
    exc = pd.read_csv(os.path.join(PROC, "excluded_dates.csv"), parse_dates=["date"])
    base_events = pd.DatetimeIndex(sorted(set(ev["date"]) | set(exc["date"])))
    ctrl, _, _ = control_series(paths.DATA, kind="하차")
    ctrl = ctrl[[h for h in HOURS if h in ctrl.columns]]
    p = pd.read_parquet(os.path.join(PROC, "panel_all_v2.parquet"))
    de = pd.read_csv(os.path.join(OUT, "stage2_event_days.csv"), parse_dates=["date"])
    dev = de[de["y"].notna() & ~de["psy_excluded"] & de["year"].isin(DEV_YEARS)].reset_index(drop=True)
    st_rows, hourly = [], {}
    for name, ln, _, _, _ in STATIONS:
        ex, base, _ = k_excess(station_panel(p, name, ln), cal, base_events, ctrl, "past", (4, 5, 6), station=name, kind="승차")
        hourly[name] = ex
        for r in dev.itertuples():
            hrs = list(range(int(r.win_lo), int(r.win_hi) + 1))
            if r.date not in ex.index:
                continue
            e = ex.loc[r.date, hrs].to_numpy(float)
            b_ = base.loc[r.date, hrs].to_numpy(float)
            if np.isnan(e).any() or np.isnan(b_).any():
                continue
            st_rows.append({"역": name, "date": r.date, "요일유형": wk(r.daytype), "group": r.group, "초과": e.sum()})
    sx = pd.DataFrame(st_rows)
    # 평상시 대비 비율: 같은 창의 (실제 − 초과) = 기준선 × k
    ratio_rows = []
    for name, ln, _, _, _ in STATIONS:
        x = station_panel(p, name, ln)
        w = x[x["kind"] == "승차"].pivot_table(index="date", columns="hour", values="n", aggfunc="sum")
        ex = hourly[name]
        for r in dev.itertuples():
            hrs = list(range(int(r.win_lo), int(r.win_hi) + 1))
            if r.date in ex.index and r.date in w.index:
                e, a = ex.loc[r.date, hrs].to_numpy(float), w.loc[r.date, hrs].to_numpy(float)
                if not (np.isnan(e).any() or np.isnan(a).any()):
                    ratio_rows.append({"역": name, "date": r.date, "평상시": (a - e).sum()})
    sx = sx.merge(pd.DataFrame(ratio_rows), on=["역", "date"])
    sx["평상시 대비"] = sx["초과"] / sx["평상시"]
    sx.to_csv(os.path.join(OUT, "28_station_excess.csv"), index=False, encoding="utf-8-sig")
    rng = np.random.default_rng(42)

    def gci(z):
        g = z.groupby("group")["초과"].agg(["sum", "size"])
        pk = rng.integers(0, len(g), (2000, len(g)))
        bs = g["sum"].to_numpy()[pk].sum(1) / g["size"].to_numpy()[pk].sum(1)
        return np.percentile(bs, [2.5, 97.5])
    summ = []
    tot_by = sx.groupby(["요일유형", "date"])["초과"].sum()
    for (name, g_), z in sx.groupby(["역", "요일유형"]):
        lo, hi = gci(z)
        share = z.set_index("date")["초과"].sum() / tot_by.loc[g_].reindex(z["date"]).sum()
        summ.append({"역": name, "요일유형": g_, "행사일": len(z), "초과 평균": z["초과"].mean(), "초과 평균 95% CI": f"{lo:,.0f}~{hi:,.0f}",
                     "초과 중앙값": z["초과"].median(), "평상시 대비 중앙값": z["평상시 대비"].median(), "6개 역 초과 중 몫": share})
    summ = pd.DataFrame(summ)

    # ---------- 2. OD상 대체역 이용 비율
    print("[2] OD 대체역 몫 ...", flush=True)
    od = pd.read_parquet(os.path.join(PROC, "od", "station_od_monthend_all.parquet"))
    od = od[od["date"] <= "2024-12-31"]
    key, eve = group_keys(cal), holiday_eves(cal)
    evd = pd.read_csv(os.path.join(OUT, "31_event_day_od_excess.csv"), parse_dates=["date"])
    evd = evd[evd["용도"] == "구조"].drop_duplicates("date")[["date", "요일유형"]]
    days = sorted(od["date"].unique())
    refs = [d for d in days if d not in base_events and not bool(eve.get(d, False))]
    board = od.groupby(["date", "승차_역", "승차_호선"])["총_승객수"].sum()
    od_rows = []
    for _, r in evd.iterrows():
        rs = [d for d in refs if (key.get(d, 0) < 5) == (r["요일유형"] == "평일")]   # 같은 요일유형만(평일 통근이 큰 대체역 때문에 섞지 않음)
        for name, _, _, odn, odl in STATIONS:
            act = board.get((r["date"], odn, odl), np.nan)
            ref = np.nanmedian([board.get((d, odn, odl), np.nan) for d in rs])
            od_rows.append({"date": r["date"], "요일유형": r["요일유형"], "역": name, "OD 승차": act, "기준(비행사 말일 중앙값)": ref, "초과": act - ref,
                            "기준일수": len(rs)})
    odx = pd.DataFrame(od_rows)
    odx.to_csv(os.path.join(OUT, "28_od_alt_share.csv"), index=False, encoding="utf-8-sig")
    n_ref = odx.groupby("요일유형")["기준일수"].first()
    odx.loc[odx["요일유형"].map(n_ref) < MIN_OD_REF, "초과"] = np.nan   # 기준일 부족 → 확정 불가
    od_sum = odx.groupby(["요일유형", "역"])["초과"].sum(min_count=1).unstack(0)
    origin = od_sum.loc[["올림픽공원(5)", "올림픽공원(9)"]].sum(min_count=1)
    od_share = od_sum / origin   # 기점(올림픽공원 5+9) 초과 대비

    # ---------- 3. 승차 가능성
    print("[3] 승차 가능성 ...", flush=True)
    params = Params()
    model = TotalModel("메인")
    nl = pd.read_csv(os.path.join(OUT, "32_normal_link_load.csv"))
    nload = {(r["요일유형"], str(r["호선"]), r["출발역"], r["도착역"], int(r["시간"])): (r["시간_부하(명)"], r["통과열차"]) for _, r in nl.iterrows()}
    stops = stop_counts(load_timetable(TT23))
    cap_rows = []
    for lab, info in EXAMPLES:
        o = predict_event(info, model=model, params=params)
        g = o.attrs["요일유형"]
        nine1 = o[(o["경로"] == "9호선 강남 방면(→언주)") & (o["순서"] == 1)]
        h = int(nine1.groupby("시간")["부하증가_0.8(명/시)"].sum().idxmax())   # 9호선 첫 링크 부하가 가장 큰 시간
        h = min(h, 23)
        for name, st, ln, d_, kind, up, dep, pos in OPTIONS:
            stn = st.split("(")[0]
            n_stop = int(stops.get((DAYCODE[g], ln, stn, d_, "급행" if kind == "급행" else "완행", h), 0)) if kind != "전체" else \
                int(sum(stops.get((DAYCODE[g], ln, stn, d_, k_, h), 0) for k_ in ["급행", "완행"]))
            cap = (CAP8 if ln == "8" else CAP[ln]) * n_stop * LIMIT
            # 상류 평상시 부하(열차 종류별로는 열차 수 비례로 나눔)
            if up is not None and (g, ln, up[0], up[1], h) in nload:
                ul, ut = nload[(g, ln, up[0], up[1], h)]
                n_kind_up = params.n_trains(g, ln, up[0], up[1], h, kind if kind != "전체" else "전체")
                upn = ul * (n_kind_up / ut if ut else 0)
            else:
                upn = np.nan
            # 하류 역: 기점에서 탄 행사 인파(같은 열차 종류, 0.8 분위수)도 이미 타고 있음
            onboard = 0.0
            if pos == "하류":
                r_ = o[(o["링크"] == f"{up[0]}→{up[1]}") & (o["시간"] == h) & (o["열차종류"] == kind)]
                onboard = float(r_["부하증가_0.8(명/시)"].iloc[0]) if len(r_) else np.nan
            remain = cap - (upn if pd.notna(upn) else 0.0) - onboard
            # 수요: 기점은 S3 첫 링크 부하 증가 0.8, 대체역은 그 역 행사일 같은 시간 초과 0.8 분위수
            if pos == "기점":
                r_ = o[(o["링크"] == f"{dep[0]}→{dep[1]}") & (o["시간"] == h) & (o["열차종류"] == kind)]
                dem = float(r_["부하증가_0.8(명/시)"].iloc[0]) if len(r_) else np.nan
                dem_src = "S3 기점 첫 링크 부하 증가 0.8 분위수"
            else:
                hx = hourly[st]
                ds = dev[(dev["daytype"].map(wk) == g)]["date"]
                v = hx.reindex(ds)[h].dropna() if h in hx.columns else pd.Series(dtype=float)
                share_k = 1.0
                if kind != "전체":
                    nk = int(stops.get((DAYCODE[g], ln, stn, d_, kind, h), 0))
                    na = int(sum(stops.get((DAYCODE[g], ln, stn, d_, k_, h), 0) for k_ in ["급행", "완행"]))
                    share_k = nk / na if na else 0
                dem = float(np.quantile(v, 0.8)) * share_k if len(v) else np.nan
                dem_src = "그 역 행사일 같은 시간 초과 승차 0.8 분위수(2023~2024)" + (" × 열차 수 비율" if kind != "전체" else "")
            ratio = dem / remain if remain > 0 else np.inf
            rk = lambda v: "높음(열차를 보낼 가능성)" if v > RISK_RATIO[1] else ("보통" if v >= RISK_RATIO[0] else "낮음")
            risk = rk(ratio) if n_stop > 0 else "선택지 아님(그 시간 정차 열차 없음)"
            risk_b = rk(ratio * BURST) if n_stop > 0 else risk
            # 차내 혼잡(0.8): 출발 링크의 평상시 + 행사 증가. 상류 역은 같은 열차가 기점에서 행사 인파를 태운 뒤(기점 첫 링크)도 함께
            def link_cong(a, b, k_):
                r2 = o[(o["링크"] == f"{a}→{b}") & (o["시간"] == h) & (o["열차종류"] == k_)]
                return float(r2["행사일_혼잡도_0.8(%)"].iloc[0]) if len(r2) and pd.notna(r2["행사일_혼잡도_0.8(%)"].iloc[0]) else np.nan
            if dep is not None:
                c_dep = link_cong(dep[0], dep[1], kind)
                if pd.isna(c_dep) and (g, ln, dep[0], dep[1], h) in nload:   # 관심 구간 밖 링크(둔촌오륜→올림픽공원 등): 평상시 + 대체역 수요
                    l0, t0 = nload[(g, ln, dep[0], dep[1], h)]
                    c_dep = (l0 + (dem if pd.notna(dem) else 0)) / (t0 * CAP[ln]) * 100
            else:
                c_dep = np.nan
            c_after = link_cong("올림픽공원", "한성백제", kind) if (pos == "상류" and ln == "9") else (
                link_cong("올림픽공원", "둔촌동", "전체") if (pos == "상류" and ln == "5") else np.nan)
            cap_rows.append({"예시": lab, "요일유형": g, "시간": h, "선택지": name, "위치": pos, "정차 열차(대/시)": n_stop,
                             "수용 한계(명/시, 150%)": cap, "상류 평상시 부하(명/시)": upn, "기점 행사 인파 기탑승(명/시)": onboard,
                             "남은 수용력(명/시)": remain, "수요(명/시)": dem, "수요 출처": dem_src, "수요/남은 수용력": ratio, "승차 대기 위험": risk,
                             "승차 대기 위험(30분 집중 민감도)": risk_b,
                             "추가 수용 가능(명/시)": remain - (dem if pd.notna(dem) else 0), "차내 혼잡_출발 링크_0.8(%)": c_dep,
                             "차내 혼잡_올림픽공원 이후_0.8(%)": c_after})
    capdf = pd.DataFrame(cap_rows)
    capdf.to_csv(os.path.join(OUT, "28_boarding_capacity.csv"), index=False, encoding="utf-8-sig")

    # ---------- 4. 도보 시간과 비교표
    st_of = {n: s for n, s, *_ in OPTIONS}
    sta_coord = {"올림픽공원(5)": "올림픽공원역", "올림픽공원(9)": "올림픽공원역", "한성백제(9)": "한성백제역", "둔촌오륜(9)": "둔촌오륜역",
                 "몽촌토성(8)": "몽촌토성역", "방이(5)": "방이역"}
    opt_rows = []
    for _, r in capdf.iterrows():
        venue = dict(EXAMPLES)[r["예시"]]["venue"]
        if venue in COORDS:
            wm, dkm = walk_min(venue, sta_coord[st_of[r["선택지"]]])
            w0, _ = walk_min(venue, "올림픽공원역")
            walk, dwalk = f"{wm:.0f}분({dkm:.2f}km)", f"{wm - w0:+.0f}분"
        else:
            walk, dwalk = "확정 불가(좌표 미확인)", "확정 불가"
        opt_rows.append({**r.to_dict(), "도보(근사)": walk, "도보 증감(올림픽공원역 대비)": dwalk})
    opt = pd.DataFrame(opt_rows)
    opt.to_csv(os.path.join(OUT, "28_options.csv"), index=False, encoding="utf-8-sig")
    report(summ, od_share, odx, capdf, opt)


def fmt(v, d=0, pct=False):
    if pd.isna(v):
        return "-"
    if np.isinf(v):
        return "∞"
    return f"{v:,.{d}f}{'%' if pct else ''}"


def report(summ, od_share, odx, capdf, opt):
    k1 = capdf[(capdf["예시"] == EXAMPLES[0][0])].set_index("선택지")
    say("## 한 페이지 요약")
    hi = capdf[capdf["승차 대기 위험"].str.startswith("높음")]
    say(f"- **승차 가능성(예시 3건, 각 피크 시간):** '열차를 보낼 가능성'(수요 > 남은 수용력)인 선택지 {len(hi)}건 — "
        + ("; ".join(f"{r['예시']} {r['시간']}시 {r['선택지']}(수요 {r['수요(명/시)']:,.0f} / 남은 {r['남은 수용력(명/시)']:,.0f}명/시)" for _, r in hi.iterrows()) or "없음") + ".")
    alts = summ[~summ["역"].str.startswith("올림픽공원")]
    say(f"- **이미 대체역을 쓰는 비율:** 패널(퇴장 구간)에서 대체역 4곳 몫은 평일 {alts[alts['요일유형'] == '평일']['6개 역 초과 중 몫'].sum() * 100:.1f}%, "
        f"주말 {alts[alts['요일유형'] == '주말']['6개 역 초과 중 몫'].sum() * 100:.1f}%. OD(말일 행사일, 일 단위)에서 대체역 초과는 기점 초과의 평일 "
        f"{fmt(od_share.loc[[i for i in od_share.index if not i.startswith('올림픽공원')], '평일'].sum(min_count=1) * 100, 1, True)}, 주말 "
        f"{fmt(od_share.loc[[i for i in od_share.index if not i.startswith('올림픽공원')], '주말'].sum(min_count=1) * 100, 1, True)}"
        f"(주말 기준일 {int(odx[odx['요일유형'] == '주말']['기준일수'].iloc[0])}일{'로 부족해 확정 불가' if odx[odx['요일유형'] == '주말']['기준일수'].iloc[0] < MIN_OD_REF else ''}). "
        "인파는 사실상 올림픽공원역에 몰린다(1단계와 같음).")
    up = capdf[(capdf["위치"] == "상류") & (capdf["예시"] == EXAMPLES[0][0])]
    say(f"- **{EXAMPLES[0][0]} {int(k1['시간'].iloc[0])}시 상류 대체역:** " + "; ".join(
        f"{r['선택지']} 추가 수용 {r['추가 수용 가능(명/시)']:,.0f}명/시, 탑승 직후 혼잡 {fmt(r['차내 혼잡_출발 링크_0.8(%)'], 0, True)}, 올림픽공원 이후 "
        f"{fmt(r['차내 혼잡_올림픽공원 이후_0.8(%)'], 0, True)}" for _, r in up.iterrows())
        + ". 상류 역에서 타면 탈 자리는 확보되지만, 같은 열차가 올림픽공원에서 행사 인파를 태우므로 차내 혼잡은 줄지 않는다.")
    hb = capdf[capdf["승차 대기 위험(30분 집중 민감도)"].str.startswith("높음") & ~capdf["승차 대기 위험"].str.startswith("높음")]
    say(f"- **30분 집중 민감도(수요율 ×{BURST:.0f}, 가정):** 새로 '열차를 보낼 가능성'이 되는 선택지 {len(hb)}건"
        + (" — " + "; ".join(f"{r['예시']} {r['선택지']}(×{BURST:.0f} 비율 {r['수요/남은 수용력'] * BURST:.2f})" for _, r in hb.iterrows()) if len(hb) else "")
        + ". 시간 평균 수요로는 대부분 '낮음'이지만, 퇴장 인파가 몇십 분에 몰리는 정도에 따라 결론이 바뀔 수 있다(10분 단위 자료 없음, 확정 불가).")
    say("- **한계:** 혼잡 한계 150%·8호선 6량·위험 경계(0.8·1배)는 가정이다. 8호선은 평상시 부하 자료가 없어 남은 수용력이 상한이다. "
        "도보 시간은 직선거리 × 1.3 ÷ 4km/h 근사이고, 올림픽홀·88잔디마당 등은 좌표를 확인하지 못해 확정 불가다.")
    say("- 판단 필요: 없음. 다음 단계 S5(쾌적 경로 추천).\n")

    say("## 1. 역별 행사일 퇴장 구간 초과 승차 (2023~2024, 예측용 기준선 × k)")
    say("| 역 | 요일유형 | 행사일 | 초과 평균 [95% CI] | 초과 중앙값 | 평상시 대비 중앙값 | 6개 역 초과 중 몫 |")
    say("|---|---|---|---|---|---|---|")
    for _, r in summ.sort_values(["요일유형", "초과 평균"], ascending=[True, False]).iterrows():
        say(f"| {r['역']} | {r['요일유형']} | {r['행사일']} | {r['초과 평균']:,.0f} [{r['초과 평균 95% CI']}] | {r['초과 중앙값']:,.0f} | "
            f"{r['평상시 대비 중앙값'] * 100:+.0f}% | {r['6개 역 초과 중 몫'] * 100:.1f}% |")
    say("- CI는 행사 그룹 단위 부트스트랩. 퇴장 구간은 10번과 같다(25b 구간, 없으면 요일유형 최빈 구간).")

    say("\n## 2. 역별 OD상 대체역 이용 비율 (행사일 말일, 일 단위)")
    say(f"- 2023~2024 구조 추정 행사일 {odx['date'].nunique()}일(31번과 같은 날). 초과 = 그날 OD 승차 − 같은 요일유형 비행사 말일 중앙값. "
        f"주말 기준일 {int(odx[odx['요일유형'] == '주말']['기준일수'].iloc[0])}일, 평일 {int(odx[odx['요일유형'] == '평일']['기준일수'].iloc[0])}일"
        f"({MIN_OD_REF}일 미만이면 확정 불가). 31번은 주말 기준일 부족으로 평일까지 합쳤지만, 대체역은 평일 통근 승차가 커서 그렇게 하면 주말 초과가 크게 음수가 되어 쓰지 않았다.")
    say("| 역 | 평일: 기점 초과 대비 | 주말: 기점 초과 대비 |")
    say("|---|---|---|")
    for st, r in od_share.iterrows():
        say(f"| {st} | {fmt(r.get('평일', np.nan) * 100, 1, True)} | {fmt(r.get('주말', np.nan) * 100, 1, True)} |")
    say("- 일 단위라 퇴장 구간 밖(입장 시간대·평상시 변동)이 섞인다. 패널(1절)과 같이 본다.")

    say("\n## 3. 승차 가능성 (S3 예시, 각 예시의 9호선 첫 링크 부하가 가장 큰 시간)")
    for lab, _ in EXAMPLES:
        x = capdf[capdf["예시"] == lab]
        say(f"\n**{lab} — {x['요일유형'].iloc[0]} {int(x['시간'].iloc[0])}시**\n")
        say("| 선택지 | 위치 | 정차 열차 | 수용 한계(150%) | 상류 평상시 | 기탑승 행사 인파 | 남은 수용력 | 수요(0.8) | 수요/남은 | 승차 대기 위험 | 30분 집중 시 | 출발 링크 혼잡(0.8) | 올림픽공원 이후 혼잡(0.8) |")
        say("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for _, r in x.iterrows():
            say(f"| {r['선택지']} | {r['위치']} | {r['정차 열차(대/시)']} | {fmt(r['수용 한계(명/시, 150%)'])} | {fmt(r['상류 평상시 부하(명/시)'])} | "
                f"{fmt(r['기점 행사 인파 기탑승(명/시)'])} | {fmt(r['남은 수용력(명/시)'])} | {fmt(r['수요(명/시)'])} | {fmt(r['수요/남은 수용력'], 2)} | {r['승차 대기 위험']} | "
                f"{r['승차 대기 위험(30분 집중 민감도)']} | "
                f"{fmt(r['차내 혼잡_출발 링크_0.8(%)'], 0, True)} | {fmt(r['차내 혼잡_올림픽공원 이후_0.8(%)'], 0, True)} |")
    say("- 기점 수요는 S3 파이프라인의 0.8 분위수(시간대 보정 포함). 대체역 수요는 그 역의 행사일 초과 0.8 분위수(이미 그 역을 쓰는 인파)라, "
        "'추가 수용 가능'이 올림픽공원에서 옮겨 올 수 있는 인원의 상한이다.")
    say("- 남은 수용력에서 그 역의 평상시 승차 인원은 빼지 않았다(지시: 상류 평상시 부하만). 8호선은 평상시 부하 자료가 없어 빼지 못했다(상한).")

    say("\n## 4. 공연장별 비교표")
    for lab, info in EXAMPLES:
        x = opt[opt["예시"] == lab]
        say(f"\n**{lab}({info['venue']}) — {int(x['시간'].iloc[0])}시**\n")
        say("| 선택지 | 도보(근사) | 도보 증감 | 승차 대기 위험 | 차내 혼잡(출발 링크, 0.8) | 올림픽공원 이후 혼잡(0.8) | 추가 수용 가능(명/시) |")
        say("|---|---|---|---|---|---|---|")
        for _, r in x.iterrows():
            say(f"| {r['선택지']} | {r['도보(근사)']} | {r['도보 증감(올림픽공원역 대비)']} | {r['승차 대기 위험']} | {fmt(r['차내 혼잡_출발 링크_0.8(%)'], 0, True)} | "
                f"{fmt(r['차내 혼잡_올림픽공원 이후_0.8(%)'], 0, True)} | {fmt(r['추가 수용 가능(명/시)'])} |")
    say("- 문구 예: \"○○역 이용: 도보 +○분, 승차 대기 위험 ○, 차내 혼잡 ○%\"는 위 표 한 행이다. 차내 혼잡은 평상시(32번) + 행사 증가(0.8 분위수)이며 "
        "평상시 자료가 있는 20~23시만 낸다.")

    say("\n## 5. 결론")
    say("- **확정:** 행사 인파는 대부분 올림픽공원역에서 탄다(1·2절). 대체역은 지금은 거의 쓰이지 않는다.")
    say("- **조건부:** 승차 대기 위험은 혼잡 한계 150%·위험 경계 가정에 달려 있다. 5호선 방화 방면처럼 시간당 열차가 적은 선택지가 먼저 한계에 닿는다(3절).")
    say("- **조건부:** 상류 역(둔촌오륜·방이)은 탈 자리를 확보하는 선택지이지 차내 혼잡을 줄이는 선택지가 아니다(같은 열차가 기점에서 행사 인파를 태움). "
        "하류 역(한성백제)은 이미 기점 인파가 탄 열차를 받는다.")
    say("- **확정 불가:** 8호선 몽촌토성의 실제 남은 수용력(평상시 부하 자료 없음), 좌표를 확인하지 못한 공연장의 도보 시간.")
    say("\n## 6. 지시에 없어 정한 부분")
    say(f"- 위험 경계: 수요/남은 수용력 < {RISK_RATIO[0]} 낮음, {RISK_RATIO[0]}~{RISK_RATIO[1]} 보통, > {RISK_RATIO[1]} 높음(가정). 8호선 편성 {CAP8}명(6량 × 160명, 가정).")
    say("- 열차 종류별 상류 평상시 부하는 그 링크 열차 수 비율로 나눴다(급행·완행 평상시 혼잡이 같다는 40번 가정).")
    say("- 정차 열차 수는 그 역 시각표 행(정차)으로 셌다(급행이 건너뛰는 역은 급행 0대). 24시 피크는 23시로 본다(기점 막차 이후).")
    say("- 대체역 수요는 방향을 나누지 않고 그 선택지 방향으로 모두 간다고 봤다(보수적).")
    say("- 좌표 출처: " + "; ".join(f"{k} {v[2]}" for k, v in COORDS.items()) + ". 올림픽공원역은 5·9호선 같은 좌표(승강장 위치 차이 무시).")


def write_report():
    head = (f"# 28번 보고서 — 대체 승차역과 승차 가능성 (v7 S4)\n\n- 실행: `python 정기세션/scripts/pipeline/12_boarding_options.py` / 걸린 시간 {time.time() - T0:.0f}초\n")
    with open(os.path.join(OUT, "28_report.md"), "w", encoding="utf-8") as f:
        f.write(head + "\n" + "\n".join(lines) + "\n")
    print(f"\n저장: {os.path.join(OUT, '28_report.md')} ({time.time() - T0:.0f}초)")


if __name__ == "__main__":
    main()
    write_report()
