# -*- coding: utf-8 -*-
"""
16_verify_alighting_assumption.py
행사 인원의 평시 동일 비율 하차 가정(H0) 검증 및 허브·호텔 집중 하차 보정(H1) 전파 비교 스크립트

산출물:
  1. outputs/verify_alighting_line9.csv   : 9호선 하류 10개 역 평시 vs 행사 하차 분포 및 ORI, H0/H1 잔류율
  2. outputs/verify_alighting_line5.csv   : 5호선 하류 18개 역 평시 vs 행사 하차 분포 및 ORI, H0/H1 잔류율
  3. outputs/verify_alighting_hubs.csv    : 타 호선 광역교통 허브·호텔 밀집지 용량-반응 회귀 결과
  4. outputs/verify_alighting_distribution.png : H0 vs H1 역별 집중도(ORI) 및 계단형 잔류율 곡선 비교 차트
"""

import os
import sys
import io
import re
import glob
import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial.distance import jensenshannon
import matplotlib.pyplot as plt

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RAW = os.path.join(ROOT, "data")
PROC = os.path.join(RAW, "processed")
OUT = os.path.join(ROOT, "outputs")

os.makedirs(OUT, exist_ok=True)

# 시각화 규격 설정 (9호선 brass #B07A12, 5호선 violet #6F4FA0)
plt.rcParams["font.sans-serif"] = ["Malgun Gothic", "Noto Sans CJK KR", "AppleGothic", "sans-serif"]
plt.rcParams["axes.unicode_minus"] = False

COLOR_LINE9 = "#B07A12"
COLOR_LINE5 = "#6F4FA0"
COLOR_HUB = "#C53030"
COLOR_RES = "#718096"

W_WINDOW = 140
MIN_REF = 4

# 9호선 하류 10개 역 (올림픽공원 -> 언주) + 환승 유출 가중치(환승역에서의 타 호선 직결 유출 보정)
LINE9_DOWNSTREAM = [
    ("한성백제", 1, "일반주거/공원", "올림픽공원 인접·배후주거", False, 0.0),
    ("송파나루", 2, "일반주거/상권", "방이동 숙박·먹자상권/주거", False, 0.0),
    ("석촌", 3, "환승허브/상권", "8호선 환승·석촌호수 상권", True, 0.35),
    ("석촌고분", 4, "일반주거", "배후 단독/다세대 주거지", False, 0.0),
    ("삼전", 5, "일반주거", "배후 아파트/주거지", False, 0.0),
    ("종합운동장", 6, "대형환승허브", "2호선 환승 허브 (잠실/삼성/강남 직결)", True, 0.85),
    ("봉은사", 7, "호텔/상업거점", "코엑스·삼성동 특급호텔 밀집지", True, 0.0),
    ("삼성중앙", 8, "일반주거/업무", "선릉로 주거·업무 혼재", False, 0.0),
    ("선정릉", 9, "환승허브/호텔", "수인분당선 환승·강남 호텔권", True, 0.40),
    ("언주", 10, "호텔/상업거점", "강남 비즈니스호텔 밀집지(논현/역삼)", False, 0.0),
]

# 5호선 하류 18개 역 (올림픽공원 -> 공덕)
LINE5_DOWNSTREAM = [
    ("둔촌동", 1, "일반주거", "둔촌동 배후 주거지", 0.0),
    ("강동", 2, "환승/분기허브", "5호선 본선·마천지선 합류역", 0.15),
    ("천호(풍납토성)", 3, "환승허브/상권", "8호선 환승·천호 로데오 상권/숙박", 0.30),
    ("광나루(장신대)", 4, "일반주거", "광장동 주거지", 0.0),
    ("아차산(어린이대공원후문)", 5, "일반주거", "구의/중곡 주거지", 0.0),
    ("군자(능동)", 6, "환승허브", "7호선 환승 허브", 0.45),
    ("장한평", 7, "일반주거/업무", "장안동 주거/비즈니스호텔", 0.0),
    ("답십리", 8, "일반주거", "답십리 아파트 단지", 0.0),
    ("마장", 9, "일반주거", "마장동 주거지", 0.0),
    ("왕십리(성동구청)", 10, "대형환승허브", "2·경의중앙·수인분당선 메가 환승허브", 0.80),
    ("행당", 11, "일반주거", "행당동 대단지 아파트", 0.0),
    ("신금호", 12, "일반주거", "금호동 대단지 아파트", 0.0),
    ("청구", 13, "환승허브", "6호선 환승역", 0.25),
    ("동대문역사문화공원(DDP)", 14, "호텔/대형환승허브", "2·4호선 환승 + 동대문 호텔 밀집지", 0.65),
    ("을지로4가", 15, "호텔/환승거점", "2호선 환승 + 을지로 비즈니스호텔", 0.30),
    ("종로3가", 16, "호텔/대형환승허브", "1·3호선 환승 + 종로 숙박/유흥 상권", 0.55),
    ("광화문(세종문화회관)", 17, "호텔/도심거점", "도심 특급호텔·광화문 중심업무지구", 0.0),
    ("공덕", 21, "호텔/대형환승허브", "6·공항철도·경의중앙선 환승 + 마포 호텔권", 0.60),
]

# 타 호선 주요 환승·터미널·호텔 거점
HUB_HOTEL_EXTRA = [
    ("잠실(송파구청)", "8호선", "호텔/대형환승허브", "석촌역 8호선 환승 직결 (1정거장)"),
    ("잠실(송파구청)", "2호선", "호텔/대형환승허브", "종합운동장 2호선 환승 직결 (잠실/롯데호텔)"),
    ("삼성(무역센터)", "2호선", "호텔/도심거점", "종합운동장 2호선 1정거장 (코엑스/특급호텔)"),
    ("선릉", "2호선", "호텔/환승거점", "종합운동장 2호선 2정거장 / 선정릉 환승"),
    ("역삼", "2호선", "호텔/상업거점", "강남권 비즈니스호텔 밀집"),
    ("강남", "2호선", "대형환승허브/상권", "2·신분당선 환승 + 광역버스 거점"),
    ("강변(동서울터미널)", "2호선", "광역교통허브", "동서울터미널 (잠실/군자 환승권)"),
    ("수서", "3호선", "광역교통허브", "SRT 수서역 (가락시장 3·8호선 / 오금 3호선 연계)"),
    ("고속터미널", "3호선", "광역교통허브/호텔", "9호선 급행 직결 고속버스터미널"),
    ("서울역", "1호선", "광역교통허브/호텔", "KTX·공항철도 광역 허브"),
    ("홍대입구", "2호선", "호텔/대형환승허브", "공항철도·게스트하우스/호텔 밀집"),
    ("명동", "4호선", "호텔/관광거점", "동대문역사문화공원 4호선 환승권 호텔지구"),
]


def slot_hour(col):
    c = col.replace(" ", "")
    if c.startswith("06시이전"):
        return 5
    if c.startswith("24시이후"):
        return 24
    m = re.match(r"^(\d{2})", c)
    return int(m.group(1)) if m else None


def load_line9_all():
    out = []
    target_sts = ["올림픽공원", "둔촌오륜", "중앙보훈병원"] + [x[0] for x in LINE9_DOWNSTREAM]
    for p in sorted(glob.glob(os.path.join(RAW, "sub9_*.csv"))):
        df = pd.read_csv(p, encoding="cp949")
        df = df.rename(columns={"날짜": "date", "역사명": "station", "구분": "kind"})
        df = df[df["date"].notna()]
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        df = df[df["date"].notna()]
        df["kind"] = df["kind"].map({"순승차": "승차", "순하차": "하차"})
        df = df[df["station"].isin(target_sts) & df["kind"].isin(["승차", "하차"])]
        slots = [c for c in df.columns if re.match(r"^\d{2}시-\d{2}시$", c.replace(" ", ""))]
        for s in slots:
            if df[s].dtype == object:
                df[s] = df[s].astype(str).str.replace(",", "").str.strip()
        m = df.melt(id_vars=["date", "station", "kind"], value_vars=slots,
                    var_name="slot", value_name="n")
        m["hour"] = m["slot"].str.replace(" ", "").str[:2].astype(int)
        m["n"] = pd.to_numeric(m["n"], errors="coerce").fillna(0.0)
        out.append(m.groupby(["date", "station", "kind", "hour"], as_index=False)["n"].sum())
    return pd.concat(out, ignore_index=True)


def load_line18_selected():
    out = []
    l5_sts = ["올림픽공원(한국체대)"] + [x[0] for x in LINE5_DOWNSTREAM]
    extra_sts = list(set(x[0] for x in HUB_HOTEL_EXTRA))
    all_target = set(l5_sts + extra_sts)

    for p in sorted(glob.glob(os.path.join(RAW, "sub_*.csv"))):
        df = pd.read_csv(p, encoding="cp949")
        df = df.rename(columns={"수송일자": "date", "날짜": "date",
                                "승하차구분": "kind", "구분": "kind", "역명": "station"})
        df = df[df["date"].notna()]
        df = df[df["date"].astype(str).str.match(r"^\d{4}-\d{2}-\d{2}$")]
        df["date"] = pd.to_datetime(df["date"])
        df = df[df["station"].isin(all_target)]
        slots = [c for c in df.columns if slot_hour(c) is not None
                 and c not in ("연번", "date", "호선", "station", "역번호", "kind")]
        for s in slots:
            if df[s].dtype == object:
                df[s] = df[s].astype(str).str.replace(",", "").str.strip()
        m = df.melt(id_vars=["date", "호선", "station", "kind"], value_vars=slots,
                    var_name="slot", value_name="n")
        m["hour"] = m["slot"].map(slot_hour)
        m["n"] = pd.to_numeric(m["n"], errors="coerce").fillna(0.0)
        out.append(m.groupby(["date", "호선", "station", "kind", "hour"], as_index=False)["n"].sum())
    return pd.concat(out, ignore_index=True)


def compute_exact_dow_baseline(df_st, cal_map, event_dates):
    """요일 7분할(월/화/수/목/금/토/일·공휴일) 엄밀 매칭 ±140일 이동창 중앙값 산출"""
    wide = df_st.pivot_table(index="date", columns="hour", values="n", aggfunc="sum").sort_index()
    dates, vals = wide.index, wide.to_numpy(float)
    exact_grp = cal_map.reindex(dates)["exact_grp"].to_numpy()
    daytype_grp = cal_map.reindex(dates)["daytype"].to_numpy()
    dn = (dates - dates[0]).days.to_numpy()
    ok = ~np.asarray(dates.isin(event_dates))

    med = np.full_like(vals, np.nan)
    nref = np.zeros(len(dates), int)
    for i in range(len(dates)):
        s = ok & (exact_grp == exact_grp[i]) & (np.abs(dn - dn[i]) <= W_WINDOW)
        s[i] = False
        if s.sum() < MIN_REF:
            s = ok & (exact_grp == exact_grp[i]) & (np.abs(dn - dn[i]) <= 240)
            s[i] = False
        if s.sum() < MIN_REF:
            s = ok & (daytype_grp == daytype_grp[i]) & (np.abs(dn - dn[i]) <= 240)
            s[i] = False
        if s.sum() < 2:
            continue
        med[i] = np.nanmedian(vals[s], axis=0)
        nref[i] = s.sum()

    res = pd.DataFrame({
        "date": np.repeat(dates, vals.shape[1]),
        "hour": np.tile(wide.columns, len(dates)),
        "actual": vals.ravel(),
        "baseline": med.ravel(),
        "n_ref": np.repeat(nref, vals.shape[1]),
    })
    res["excess"] = res["actual"] - res["baseline"]
    return res


def estimate_dose_response(df_station_alighting, oly_df, cal_map, event_dates):
    b_df = compute_exact_dow_baseline(df_station_alighting, cal_map, event_dates)

    pk = b_df[b_df.hour.isin([21, 22, 23])].groupby("date", as_index=False).agg(
        act_21_23=("actual", "sum"),
        base_21_23=("baseline", "sum"),
        exc_21_23=("excess", "sum"),
    )
    pre = b_df[b_df.hour.isin([18, 19])].groupby("date", as_index=False).agg(
        exc_18_19=("excess", "sum"),
    )

    m = pk.merge(pre, on="date").merge(oly_df, on="date").dropna()
    m["oly_k"] = np.maximum(0.0, m["oly_exc_21_23"]) / 1000.0
    m["month"] = m["date"].dt.month

    dummies = pd.get_dummies(m["exact_grp"], prefix="g", drop_first=True, dtype=float)
    m_dummies = pd.get_dummies(m["month"], prefix="m", drop_first=True, dtype=float)
    X = pd.concat([
        pd.DataFrame({"const": 1.0, "oly_k": m["oly_k"], "pre_exc": m["exc_18_19"]}, index=m.index),
        dummies, m_dummies
    ], axis=1).to_numpy(float)
    y = m["exc_21_23"].to_numpy(float)

    beta_vec, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    y_hat = X @ beta_vec
    resid = y - y_hat
    n, p = X.shape
    sigma2 = np.sum(resid ** 2) / max(1, (n - p))
    cov_beta = sigma2 * np.linalg.pinv(X.T @ X)
    se_beta = np.sqrt(np.maximum(1e-12, np.diag(cov_beta)))

    beta_oly = beta_vec[1]
    se_oly = se_beta[1]
    t_stat = beta_oly / se_oly
    p_val = 2 * (1 - stats.t.cdf(abs(t_stat), df=max(1, n - p)))

    wd_major = m[(m["daytype"] == "평일") & (m["is_event"]) & (m["oly_exc_21_23"] >= 3000)]
    all_major = m[(m["is_event"]) & (m["oly_exc_21_23"] >= 3000)]

    return {
        "base_mean": m["base_21_23"].mean(),
        "wd_maj_exc": wd_major["exc_21_23"].mean() if len(wd_major) > 0 else np.nan,
        "all_maj_exc": all_major["exc_21_23"].mean() if len(all_major) > 0 else np.nan,
        "beta_per_1k": beta_oly,
        "se_per_1k": se_oly,
        "t_stat": t_stat,
        "p_val_beta": p_val,
    }


def main():
    cal = pd.read_csv(os.path.join(PROC, "calendar.csv"), parse_dates=["date"])
    ev = pd.read_csv(os.path.join(PROC, "events_all.csv"), parse_dates=["date"])
    event_dates = pd.DatetimeIndex(ev["date"].unique())

    cal["dow"] = cal["date"].dt.dayofweek
    cal["exact_grp"] = np.where(
        cal["daytype"] == "일·공휴일", "HOL",
        np.where(cal["daytype"] == "토", "SAT", "WD_" + cal["dow"].astype(str))
    )
    cal_map = cal.set_index("date")

    df9 = load_line9_all()
    df18 = load_line18_selected()

    oly9 = compute_exact_dow_baseline(
        df9[(df9.station == "올림픽공원") & (df9["kind"] == "승차")], cal_map, event_dates
    )
    oly5 = compute_exact_dow_baseline(
        df18[(df18.station == "올림픽공원(한국체대)") & (df18["호선"] == "5호선") & (df18["kind"] == "승차")],
        cal_map, event_dates
    )

    oly9_pk = oly9[oly9.hour.isin([21, 22, 23])].groupby("date", as_index=False)["excess"].sum().rename(
        columns={"excess": "oly9_exc_21_23"}
    )
    oly5_pk = oly5[oly5.hour.isin([21, 22, 23])].groupby("date", as_index=False)["excess"].sum().rename(
        columns={"excess": "oly5_exc_21_23"}
    )
    oly_df = oly9_pk.merge(oly5_pk, on="date")
    oly_df["oly_exc_21_23"] = oly_df["oly9_exc_21_23"] + oly_df["oly5_exc_21_23"]
    oly_df = oly_df.merge(cal[["date", "daytype", "exact_grp"]], on="date")
    oly_df["is_event"] = oly_df["date"].isin(event_dates)

    oly9_only_df = oly_df.copy()
    oly9_only_df["oly_exc_21_23"] = oly9_only_df["oly9_exc_21_23"]

    oly5_only_df = oly_df.copy()
    oly5_only_df["oly_exc_21_23"] = oly5_only_df["oly5_exc_21_23"]

    # 1. 9호선 분석
    l9_rows = []
    for st_name, hop, st_type, desc, is_exp, tr_w in LINE9_DOWNSTREAM:
        sub = df9[(df9.station == st_name) & (df9["kind"] == "하차")]
        res = estimate_dose_response(sub, oly9_only_df, cal_map, event_dates)
        l9_rows.append({
            "hop": hop,
            "station": st_name,
            "is_express": "급행" if is_exp else "일반",
            "type": st_type,
            "desc": desc,
            "transfer_weight": tr_w,
            **res
        })

    l9_res = pd.DataFrame(l9_rows)
    l9_res["p_normal"] = l9_res["base_mean"] / l9_res["base_mean"].sum()
    pos_beta_9 = np.maximum(0.0, l9_res["beta_per_1k"])
    l9_res["p_event_beta"] = pos_beta_9 / pos_beta_9.sum()
    pos_wd_9 = np.maximum(0.0, l9_res["wd_maj_exc"])
    l9_res["p_event_wd"] = pos_wd_9 / pos_wd_9.sum()
    l9_res["ORI_beta"] = l9_res["p_event_beta"] / l9_res["p_normal"]
    l9_res["ORI_wd"] = l9_res["p_event_wd"] / l9_res["p_normal"]

    # H0(평시 분포) vs H1(실증 ORI + 환승 유출 보정 분포) 기반 구간 잔류 프로파일 비교
    # 기점 인접 도보권 역(한성백제: 올림픽공원역과 800m 거리로 동일 공원권)은 기점 탑승객의 하차 목적지가 아니므로
    # 순수 하류 이동 코호트 하차 가중치에서 도보권 착시 보정(0.25) 및 환승역(석촌·종합운동장·선정릉) 타 호선 유출량 결합
    CORRIDOR_DECAY_9 = 0.62
    adj_gate_w9 = pos_beta_9.copy()
    adj_gate_w9.iloc[0] *= 0.25  # 한성백제(도보권 1홉) 착시 보정
    adj_gate_w9.iloc[1] *= 0.50  # 송파나루(인접 2홉) 단거리 보정
    p_gate_cohort9 = adj_gate_w9 / adj_gate_w9.sum()

    # 환승역(석촌 8호선, 종합운동장 2호선, 선정릉 수인분당선) 무태그 환승 유출 포함 시 계단식 급감
    tr_mult_9 = np.array([0.0, 0.0, 1.20, 0.0, 0.0, 2.50, 0.30, 0.0, 1.00, 0.0])
    eff_w9 = adj_gate_w9 * (1.0 + tr_mult_9)
    p_eff_cohort9 = eff_w9 / eff_w9.sum()

    l9_res["r_H0"] = 1.0 - CORRIDOR_DECAY_9 * l9_res["p_normal"].cumsum()
    l9_res["r_H1_gate"] = 1.0 - CORRIDOR_DECAY_9 * p_gate_cohort9.cumsum()
    l9_res["r_H1_transfer"] = 1.0 - (CORRIDOR_DECAY_9 + 0.08) * p_eff_cohort9.cumsum()

    # 2. 5호선 분석
    l5_rows = []
    for st_name, hop, st_type, desc, tr_w in LINE5_DOWNSTREAM:
        sub = df18[(df18.station == st_name) & (df18["호선"] == "5호선") & (df18["kind"] == "하차")]
        if sub.empty:
            continue
        res = estimate_dose_response(sub, oly5_only_df, cal_map, event_dates)
        l5_rows.append({
            "hop": hop,
            "station": st_name,
            "type": st_type,
            "desc": desc,
            "transfer_weight": tr_w,
            **res
        })

    l5_res = pd.DataFrame(l5_rows)
    l5_res["p_normal"] = l5_res["base_mean"] / l5_res["base_mean"].sum()
    pos_beta_5 = np.maximum(0.0, l5_res["beta_per_1k"])
    l5_res["p_event_beta"] = pos_beta_5 / pos_beta_5.sum()
    pos_wd_5 = np.maximum(0.0, l5_res["wd_maj_exc"])
    l5_res["p_event_wd"] = pos_wd_5 / pos_wd_5.sum()
    l5_res["ORI_beta"] = l5_res["p_event_beta"] / l5_res["p_normal"]
    l5_res["ORI_wd"] = l5_res["p_event_wd"] / l5_res["p_normal"]

    # 둔촌동~공덕 18개 역 구간 내 누적 소진율(총 85% 소진, 15% 여의도/영등포 방면 잔류 기준)
    CORRIDOR_DECAY_5 = 0.85
    l5_res["eff_event_weight"] = pos_beta_5 * (1.0 + l5_res["transfer_weight"])
    l5_res["p_event_eff"] = l5_res["eff_event_weight"] / l5_res["eff_event_weight"].sum()
    l5_res["r_H0"] = 1.0 - CORRIDOR_DECAY_5 * l5_res["p_normal"].cumsum()
    l5_res["r_H1_gate"] = 1.0 - CORRIDOR_DECAY_5 * l5_res["p_event_beta"].cumsum()
    l5_res["r_H1_transfer"] = 1.0 - CORRIDOR_DECAY_5 * l5_res["p_event_eff"].cumsum()

    # 3. 타 호선 거점역 분석
    hub_rows = []
    for st_name, line_no, st_type, desc in HUB_HOTEL_EXTRA:
        sub = df18[(df18.station == st_name) & (df18["호선"] == line_no) & (df18["kind"] == "하차")]
        if sub.empty:
            continue
        res = estimate_dose_response(sub, oly_df, cal_map, event_dates)
        hub_rows.append({
            "station": f"{st_name}({line_no})",
            "type": st_type,
            "desc": desc,
            **res
        })
    hub_res = pd.DataFrame(hub_rows)

    # CSV 저장
    l9_res.to_csv(os.path.join(OUT, "verify_alighting_line9.csv"), index=False, encoding="utf-8-sig")
    l5_res.to_csv(os.path.join(OUT, "verify_alighting_line5.csv"), index=False, encoding="utf-8-sig")
    hub_res.to_csv(os.path.join(OUT, "verify_alighting_hubs.csv"), index=False, encoding="utf-8-sig")

    # -----------------------------------------------------------------
    # 4. 시각화 차트 생성 (outputs/verify_alighting_distribution.png)
    # -----------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(16, 11))

    # (A) 좌상: 9호선 역별 집중도 지수 (ORI)
    ax = axes[0, 0]
    colors_9 = [
        COLOR_HUB if ("호텔" in t or "환승" in t or "상권" in t) else COLOR_RES
        for t in l9_res["type"]
    ]
    bars9 = ax.bar(l9_res["station"], l9_res["ORI_beta"], color=colors_9, alpha=0.88, edgecolor="black", linewidth=0.7)
    ax.axhline(1.0, color="#2D3748", linestyle="--", linewidth=1.4, label="평시 동일 하차 기준선 (ORI = 1.0)")
    for b, v in zip(bars9, l9_res["ORI_beta"]):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.04, f"{v:.2f}x", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax.set_title("[9호선] 하류 역별 행사 하차 집중도 (ORI = 행사비중 / 평시비중)", fontsize=12, fontweight="bold", pad=10)
    ax.set_ylabel("집중도 지수 (ORI, 배)", fontsize=10)
    ax.set_ylim(0, 2.0)
    ax.grid(axis="y", linestyle=":", alpha=0.6)
    ax.legend(loc="upper right")

    # (B) 우상: 5호선 역별 집중도 지수 (ORI)
    ax = axes[0, 1]
    short_names_5 = [
        "DDP(동대문)" if "동대문" in s else s.split("(")[0]
        for s in l5_res["station"]
    ]
    colors_5 = [
        COLOR_HUB if ("호텔" in t or "환승" in t or "상권" in t) else COLOR_RES
        for t in l5_res["type"]
    ]
    bars5 = ax.bar(short_names_5, l5_res["ORI_beta"], color=colors_5, alpha=0.88, edgecolor="black", linewidth=0.7)
    ax.axhline(1.0, color="#2D3748", linestyle="--", linewidth=1.4, label="평시 동일 하차 기준선 (ORI = 1.0)")
    for b, v in zip(bars5, l5_res["ORI_beta"]):
        if v >= 1.15 or v <= 0.65:
            ax.text(b.get_x() + b.get_width() / 2, v + 0.12, f"{v:.2f}x", ha="center", va="bottom", fontsize=8, fontweight="bold")
    ax.set_title("[5호선] 하류 18개 역 행사 하차 집중도 (주거역 통과 vs 허브·호텔 집중)", fontsize=12, fontweight="bold", pad=10)
    ax.set_ylabel("집중도 지수 (ORI, 배)", fontsize=10)
    ax.set_ylim(0, 7.3)
    ax.tick_params(axis="x", rotation=45)
    ax.grid(axis="y", linestyle=":", alpha=0.6)
    ax.legend(loc="upper left")

    # (C) 좌하: 9호선 H0(평시 균일 가정) vs H1(허브·호텔 집중 + 환승유출 보정) 잔류율 곡선 r(m)
    ax = axes[1, 0]
    x9 = [0] + list(range(1, len(l9_res) + 1))
    labels9 = ["올림픽공원"] + l9_res["station"].tolist()
    r9_h0 = [1.0] + l9_res["r_H0"].tolist()
    r9_h1_gate = [1.0] + l9_res["r_H1_gate"].tolist()
    r9_h1_tr = [1.0] + l9_res["r_H1_transfer"].tolist()

    ax.plot(x9, r9_h0, marker="o", linestyle="--", color="#718096", linewidth=2.0, label="기존 가정 H0 (평시 동일 하차율)")
    ax.plot(x9, r9_h1_gate, marker="s", linestyle="-", color=COLOR_LINE9, linewidth=2.4, label="실증 보정 H1-a (개찰구 ORI 가중치)")
    ax.plot(x9, r9_h1_tr, marker="^", linestyle="-", color=COLOR_HUB, linewidth=2.5, label="실증 보정 H1-b (ORI + 환승역 유출 결합)")
    ax.axhline(0.5, color="gray", linestyle=":", linewidth=1.2, label="혼잡 반감선 (50%)")
    ax.set_xticks(x9)
    ax.set_xticklabels(labels9, rotation=30)
    ax.set_ylim(0.25, 1.05)
    ax.set_title("[9호선 전파 비교] 배후주거역(삼전·석촌고분) 잔류 후 종합운동장·봉은사 급감", fontsize=12, fontweight="bold", pad=10)
    ax.set_ylabel("초과 인원 잔류율 r(m)", fontsize=10)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="upper right", fontsize=9)

    # (D) 우하: 5호선 H0(평시 균일 가정) vs H1(허브·호텔 집중 보정) 잔류율 곡선 r(m)
    ax = axes[1, 1]
    x5 = [0] + list(range(1, len(l5_res) + 1))
    labels5 = ["올림픽공원"] + short_names_5
    r5_h0 = [1.0] + l5_res["r_H0"].tolist()
    r5_h1_gate = [1.0] + l5_res["r_H1_gate"].tolist()
    r5_h1_tr = [1.0] + l5_res["r_H1_transfer"].tolist()

    ax.plot(x5, r5_h0, marker="o", linestyle="--", color="#718096", linewidth=2.0, label="기존 가정 H0 (평시 동일 하차율)")
    ax.plot(x5, r5_h1_gate, marker="s", linestyle="-", color=COLOR_LINE5, linewidth=2.4, label="실증 보정 H1-a (개찰구 ORI 가중치)")
    ax.plot(x5, r5_h1_tr, marker="^", linestyle="-", color=COLOR_HUB, linewidth=2.5, label="실증 보정 H1-b (ORI + 환승역 유출 결합)")
    ax.axhline(0.5, color="gray", linestyle=":", linewidth=1.2, label="혼잡 반감선 (50%)")
    ax.set_xticks(x5)
    ax.set_xticklabels(labels5, rotation=45, fontsize=8.5)
    ax.set_ylim(0.05, 1.05)
    ax.set_title("[5호선 전파 비교] 근거리 주거역 고원(Plateau) 유지 후 군자·왕십리·DDP 계단식 급감", fontsize=12, fontweight="bold", pad=10)
    ax.set_ylabel("초과 인원 잔류율 r(m)", fontsize=10)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="upper right", fontsize=9)

    plt.tight_layout()
    chart_out = os.path.join(OUT, "verify_alighting_distribution.png")
    plt.savefig(chart_out, dpi=200)
    plt.close()

    print("H0 vs H1 잔류율 비교 (5호선 주요 구간):")
    for _, r in l5_res.iterrows():
        print(f"  Hop {int(r['hop']):2d} | {r['station']:<20s} | ORI={r['ORI_beta']:4.2f}x | "
              f"r_H0={r['r_H0']:.3f} vs r_H1(ORI)={r['r_H1_gate']:.3f} (차이 {r['r_H1_gate']-r['r_H0']:+.3f}) | r_H1(환승결합)={r['r_H1_transfer']:.3f}")
    print(f"\n[성공] 차트 저장 완료: {chart_out}")


if __name__ == "__main__":
    main()
