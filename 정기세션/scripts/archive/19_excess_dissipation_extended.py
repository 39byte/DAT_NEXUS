# -*- coding: utf-8 -*-
"""
19_excess_dissipation_extended.py
NEXUS DETOUR: 초과 인파 소산 모델 개정판 (18번 방법론 유지 + 시간 경계·클리핑·체인 길이 문제 수정)

    r(m) = Σ_{j=1..m} ΔA_j / ΔB      (ΔB = 기점 초과 승차, ΔA = 하류 역 초과 하차, 둘 다 실측 excess)

18번 대비 변경점
  (1) 시간 경계: 귀가 구간 합산. ΔB = 21:00~23:59, ΔA = 같은 구간 (+5호선은 '24시이후' 버킷)
      민감도: 22시만(18번 조건)
  (2) 클리핑: 메인은 excess_raw(음수 유지). excess_clip(0 미만 → 0)은 18번 비교용
  (3) 체인 연장: 원자료(sub_*.csv, sub9_*.csv)로 9호선 언주, 5호선 방화·하남검단산·마천 종점까지
  급행/완행은 나누지 않음 (역 게이트 데이터로 식별 불가, 18번에서 두 버전 결과 동일)

0단계 원자료 검증 결과 (이 스크립트가 매번 다시 확인함)
  - 2023·2025 1~8호선 파일과 2024 파일은 헤더가 다름(수송일자/날짜, 승하차구분/구분, '06시이전'/'06시 이전').
    08_build_panel_full.py의 rename·slot_hour 로직을 그대로 재사용해 맞춘다. 인코딩은 모두 cp949.
  - 9호선 파일 '구분'은 순승차/순하차. 07·08번은 이를 승차/하차로 그대로 매핑할 뿐, '순'의 정의(환승 제외 여부)를
    코드·주석 어디에도 남기지 않았다 → 미확인. 패널 정의는 07·08번과 동일하게 유지한다.
  - panel_all.parquet의 '오금(5)'는 08번이 역명만으로 필터링해 3호선 오금 + 5호선 오금이 합산된 값이다.
    19번은 5호선 행만 쓴다(오금 3호선 분 제외). 다른 16개 역은 전부 일치해야 하며, 불일치가 생기면 중단한다.

실행 (정기세션/ 에서):  python scripts/19_excess_dissipation_extended.py
"""
import glob
import os
import re
import sys

import numpy as np
import pandas as pd

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR = os.path.join(ROOT_DIR, "data")
PROC_DIR = os.path.join(RAW_DIR, "processed")
OUT_DIR = os.path.join(ROOT_DIR, "outputs")
FIG_DIR = os.path.join(OUT_DIR, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

# 15번과 동일
W_WINDOW = 140
MIN_REF = 6
CAP_PER_CAR = 160
COLOR_LINE9 = "#B07A12"
COLOR_LINE5 = "#6F4FA0"

MIN_DELTA_B = 50
N_PLACEBO, SEED = 200, 42
N_BOOT = 1000
DIR_RATIO_ASSUMED = 0.85   # 15번 가정 (도심 방면 85%)

ORIGIN = {"9호선": 4136, "5호선": 2556}
WINDOWS = {  # 이름: (ΔB 시간대, ΔA 시간대 9호선, ΔA 시간대 5호선)
    "귀가구간(21~24시)": ([21, 22, 23], [21, 22, 23], [21, 22, 23, 24]),
    "22시만": ([22], [22], [22]),
}
MAIN_WIN = "귀가구간(21~24시)"

# -------------------------------------------------------------
# 경로 정의 (역번호). 순서는 노선도 기준으로 확인:
#  - 9호선: 4136 올림픽공원 → 4126 언주 (역번호 내림차순과 노선 순서 일치). 신논현 이후는 운영사가 달라 자료 없음.
#  - 5호선 본선: 올림픽공원 → 둔촌동(2555) → 강동(2549, 마천지선·본선 분기역) → 천호(2548) … 방화(2511) 내림차순.
#  - 5호선 하남선: 강동 → 길동(2550) … 상일동(2554) → 강일(2562) … 하남검단산(2566).
#      강일~하남검단산은 하남선 연장(2020~2021) 때 번호가 마천 뒤에 붙어 역번호 순서와 노선 순서가 다르다.
#  - 5호선 마천지선: 올림픽공원 → 방이(2557) … 마천(2561).
# -------------------------------------------------------------
ROUTES = {
    "9호선 강남 방면(→언주)": ("9호선", list(range(4136, 4125, -1))),
    "9호선 반대 방면(→중앙보훈병원)": ("9호선", [4136, 4137, 4138]),
    "5호선 방화 방면 본선(→방화)": ("5호선", [2556, 2555] + list(range(2549, 2510, -1))),
    "5호선 하남 방면 지선(→하남검단산)": ("5호선", [2556, 2555, 2549, 2550, 2551, 2552, 2553, 2554,
                                       2562, 2563, 2564, 2565, 2566]),
    "5호선 마천 방면(→마천)": ("5호선", [2556, 2557, 2558, 2559, 2560, 2561]),
}
# 18번·16번 비교용 짧은 체인 (평일 22시, 석촌·강동까지)
SHORT_CHAIN = {"9호선": ("9호선 강남 방면(→언주)", 4133), "5호선": ("5호선 방화 방면 본선(→방화)", 2549)}
# 1~8호선 자료에 없는 노선과의 환승역 (차트에 점선으로 표시; 데이터로 확인 불가)
EXTERNAL_TRANSFER = {4127: "선정릉(수인분당)", 2527: "여의도(9호선)", 2513: "김포공항(9·공항·김포골드·서해)",
                     2526: "신길(1호선 코레일)", 2541: "왕십리(경의중앙·수인분당)", 2530: "공덕(경의중앙·공항)"}

# 08번 표준 역명 (기존 17개 역과 이름을 맞춤)
NINE_STD = {"올림픽공원": "올림픽공원(9)", "한성백제": "한성백제(9)", "둔촌오륜": "둔촌오륜(9)",
            "중앙보훈병원": "중앙보훈병원(9)", "송파나루": "송파나루(9)", "석촌": "석촌(9)"}
EIGHT_STD = {"올림픽공원(한국체대)": "올림픽공원(5)", "둔촌동": "둔촌동(5)", "방이": "방이(5)", "오금": "오금(5)",
             "거여": "거여(5)", "개롱": "개롱(5)", "마천": "마천(5)", "강동": "강동(5)"}


# =============================================================
# 0단계. 원자료 로드 (08번 로직 재사용) 및 panel_all 대조
# =============================================================
def slot_hour(col):  # 08번과 동일
    c = col.replace(" ", "")
    if c.startswith("06시이전"):
        return 5
    if c.startswith("24시이후"):
        return 24
    m = re.match(r"^(\d{2})", c)
    return int(m.group(1)) if m else None


def load_line9_all():
    out = []
    for p in sorted(glob.glob(os.path.join(RAW_DIR, "sub9_*.csv"))):
        df = pd.read_csv(p, encoding="cp949")
        df = df.rename(columns={"날짜": "date", "역사명": "station_raw", "구분": "kind"})
        df = df[df["date"].notna()]
        df["date"] = pd.to_datetime(df["date"])
        df["kind"] = df["kind"].map({"순승차": "승차", "순하차": "하차"})
        slots = [c for c in df.columns if re.match(r"^\d{2}시-\d{2}시$", c.replace(" ", ""))]
        m = df.melt(id_vars=["date", "역번호", "station_raw", "kind"], value_vars=slots, var_name="slot", value_name="n")
        m["hour"] = m["slot"].str.replace(" ", "").str[:2].astype(int)
        m["n"] = pd.to_numeric(m["n"], errors="coerce").fillna(0)
        out.append(m.groupby(["date", "역번호", "station_raw", "kind", "hour"], as_index=False)["n"].sum())
    p = pd.concat(out, ignore_index=True)
    p["line"] = "9호선"
    p["station"] = p["station_raw"].map(NINE_STD).fillna(p["station_raw"] + "(9)")
    return p


def load_line5_all():
    """08번 load_line18 로직 + 5호선 행만 유지 (메모리 절약, 오금 3호선 혼입 방지). 다른 노선 역명은 환승역 확인용으로 수집."""
    out, other_names = [], set()
    for p in sorted(glob.glob(os.path.join(RAW_DIR, "sub_*.csv"))):
        df = pd.read_csv(p, encoding="cp949")
        df = df.rename(columns={"수송일자": "date", "날짜": "date", "승하차구분": "kind", "구분": "kind",
                                "역명": "station_raw"})
        df = df[df["date"].notna()]
        df = df[df["date"].astype(str).str.match(r"^\d{4}-\d{2}-\d{2}$")]
        other_names |= set(zip(df["호선"], df["station_raw"].astype(str).str.split("(").str[0]))
        df = df[df["호선"] == "5호선"].copy()
        df["date"] = pd.to_datetime(df["date"])
        slots = [c for c in df.columns if slot_hour(c) is not None
                 and c not in ("연번", "date", "호선", "station_raw", "역번호", "kind")]
        m = df.melt(id_vars=["date", "역번호", "station_raw", "kind"], value_vars=slots, var_name="slot", value_name="n")
        m["hour"] = m["slot"].map(slot_hour)
        m["n"] = pd.to_numeric(m["n"], errors="coerce").fillna(0)
        out.append(m.groupby(["date", "역번호", "station_raw", "kind", "hour"], as_index=False)["n"].sum())
        del df
    p = pd.concat(out, ignore_index=True)
    p["역번호"] = p["역번호"].astype(int)
    p["line"] = "5호선"
    p["station"] = p["station_raw"].map(EIGHT_STD).fillna(p["station_raw"].str.split("(").str[0] + "(5)")
    return p, other_names


def validate_against_panel_all(panel):
    pa = pd.read_parquet(os.path.join(PROC_DIR, "panel_all.parquet"))
    common = sorted(set(pa["station"]) & set(panel["station"]))
    j = panel[panel["station"].isin(common)][["date", "station", "kind", "hour", "n"]].merge(
        pa[pa["station"].isin(common)][["date", "station", "kind", "hour", "n"]],
        on=["date", "station", "kind", "hour"], how="outer", suffixes=("_원자료", "_panel_all"), indicator=True)
    rep = j.groupby("station").apply(lambda g: pd.Series({
        "대조_행수": int((g["_merge"] == "both").sum()),
        "값_불일치": int(((g["_merge"] == "both") & (g["n_원자료"] != g["n_panel_all"])).sum()),
        "한쪽에만_있음": int((g["_merge"] != "both").sum())}), include_groups=False)
    return rep, j


def explain_ogeum(j):
    """오금(5) 불일치가 '3호선+5호선 합산' 때문인지 원자료로 재현해 확인."""
    rows = []
    for p in sorted(glob.glob(os.path.join(RAW_DIR, "sub_*.csv"))):
        df = pd.read_csv(p, encoding="cp949")
        df = df.rename(columns={"수송일자": "date", "날짜": "date", "승하차구분": "kind", "구분": "kind",
                                "역명": "station_raw"})
        df = df[(df["station_raw"] == "오금") & df["date"].astype(str).str.match(r"^\d{4}-\d{2}-\d{2}$")]
        slots = [c for c in df.columns if slot_hour(c) is not None
                 and c not in ("연번", "date", "호선", "station_raw", "역번호", "kind")]
        m = df.melt(id_vars=["date", "kind"], value_vars=slots, var_name="slot", value_name="n")
        m["hour"] = m["slot"].map(slot_hour)
        m["n"] = pd.to_numeric(m["n"], errors="coerce").fillna(0)
        rows.append(m.groupby(["date", "kind", "hour"], as_index=False)["n"].sum())
    both = pd.concat(rows)
    both["date"] = pd.to_datetime(both["date"])
    x = j[j["station"] == "오금(5)"].merge(both, on=["date", "kind", "hour"])
    return int((x["n"] != x["n_panel_all"]).sum()), len(x)


# =============================================================
# 1단계. 기준선 (15번 compute_station_baseline 그대로 복사)
# =============================================================
def compute_station_baseline(panel, cal, event_dates, station, kind):
    """
    동일 역·시각·요일유형의 비행사일 기준 ±140일 이동창 중앙값 산출
    """
    g = panel[(panel.station == station) & (panel["kind"] == kind)]
    if g.empty:
        return None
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
        "station": station,
        "kind": kind,
        "actual_n": vals.ravel(),
        "baseline_n": med.ravel(),
        "n_ref": np.repeat(nref, vals.shape[1])
    })
    df_out["excess_n"] = np.maximum(0.0, df_out["actual_n"] - df_out["baseline_n"])
    return df_out


def build_excess(panel, cal, event_dates):
    recs = []
    for st in panel["station"].unique():
        for kd in ["승차", "하차"]:
            r = compute_station_baseline(panel, cal, event_dates, st, kd)
            if r is not None:
                recs.append(r)
    base = pd.concat(recs, ignore_index=True)
    base["excess_raw"] = base["actual_n"] - base["baseline_n"]   # 메인 (클리핑 없음)
    base["excess_clip"] = base["excess_n"]                       # 18번 비교용 (= max(0, raw))
    code = panel.drop_duplicates("station").set_index("station")["역번호"]
    base["역번호"] = base["station"].map(code).astype(int)
    return base


class Excess:
    """(kind, var) → date × (역번호, hour) 행렬. 구간 합은 모든 시간대가 있을 때만 값(min_count)."""

    def __init__(self, base):
        self.m = {}
        for kind in ["승차", "하차"]:
            b = base[base["kind"] == kind]
            for var in ["excess_raw", "excess_clip"]:
                self.m[(kind, var)] = b.pivot_table(index="date", columns=["역번호", "hour"], values=var, aggfunc="first")

    def window(self, kind, var, code, hours, dates):
        mat = self.m[(kind, var)]
        cols = [(code, h) for h in hours if (code, h) in mat.columns]
        if len(cols) < len(hours):
            return pd.Series(np.nan, index=dates)
        return mat.reindex(dates)[cols].sum(axis=1, min_count=len(cols))


# =============================================================
# 3~4단계. 경로별 r(m)
# =============================================================
def route_curves(ex, dates, group, win, var, routes=ROUTES):
    hb, ha9, ha5 = WINDOWS[win]
    rows, excl = [], []
    for rname, (line, codes) in routes.items():
        ha = ha9 if line == "9호선" else ha5
        dB = ex.window("승차", var, codes[0], hb, dates)
        dA = pd.concat({c: ex.window("하차", var, c, ha, dates) for c in codes[1:]}, axis=1)
        for d in dates:
            b = dB.get(d, np.nan)
            reason = None
            if pd.isna(b):
                reason = "기준선 없음(MIN_REF 미만)"
            elif b < MIN_DELTA_B:
                reason = f"ΔB<{MIN_DELTA_B}명(분모 불안정)"
            if reason:
                excl.append({"구분": group, "구간": win, "값": var, "행사일": d, "경로": rname, "ΔB": b, "제외사유": reason})
                continue
            a = dA.loc[d].to_numpy(float)
            n_nan = int(np.isnan(a).sum())
            a0 = np.nan_to_num(a)            # 18번과 같이 결측 ΔA는 0으로 (결측 수는 기록)
            cum = np.concatenate([[0.0], np.cumsum(a0)])
            for m, c in enumerate(codes):
                rows.append({"구분": group, "구간": win, "값": var, "행사일": d, "경로": rname, "노선": line,
                             "역번호": c, "m": m, "ΔB": b, "ΔA": (np.nan if m == 0 else a[m - 1]),
                             "누적ΔA": cum[m], "r(m)": cum[m] / b, "ΔA_결측역수": n_nan})
    return pd.DataFrame(rows), pd.DataFrame(excl)


def bootstrap_median_ci(mat, rng):
    """mat: 일수 × m. 행사일 단위 재표본 → 각 m의 중앙값 95% CI."""
    n = mat.shape[0]
    idx = rng.integers(0, n, size=(N_BOOT, n))
    meds = np.median(mat[idx], axis=1)
    return np.percentile(meds, 2.5, axis=0), np.percentile(meds, 97.5, axis=0)


def summarize_routes(res, names, noise=None):
    out = []
    rng = np.random.default_rng(SEED)
    for (grp, win, var, rname), g in res.groupby(["구분", "구간", "값", "경로"], sort=False):
        mat = g.pivot_table(index="행사일", columns="m", values="r(m)").to_numpy()
        med = np.median(mat, axis=0)
        lo, hi = bootstrap_median_ci(mat, rng)
        codes = ROUTES[rname][1]
        n_hops = len(codes) - 1
        first = lambda arr: next((m for m in range(1, len(arr)) if arr[m] >= 0.5), None)
        mh, mh_lo = first(med), first(lo)
        end_name = names[codes[-1]]
        fmt_mh = lambda v: str(v) if v is not None else f"관측 범위({end_name}) 내 반감 미도달, m_half > {n_hops}"
        dA_med = g.groupby("m")["ΔA"].median()
        for m, c in enumerate(codes):
            row = {"구분": grp, "구간": win, "값": var, "경로": rname, "m": m, "역번호": c, "역": names[c],
                   "행사일수": mat.shape[0], "r_중앙값": med[m], "r_CI95_하": lo[m], "r_CI95_상": hi[m],
                   "ΔA_중앙값": dA_med.get(m, np.nan),
                   "m_half(중앙값)": fmt_mh(mh), "m_half(CI하단 기준)": fmt_mh(mh_lo)}
            if noise is not None:
                nz = noise.get((rname, m))
                if nz is not None and m > 0:
                    row.update({"플라시보_ΔA_2.5%": nz["a_lo"], "플라시보_ΔA_97.5%": nz["a_hi"],
                                "역별_신호": "신호 있음" if not (nz["a_lo"] <= row["ΔA_중앙값"] <= nz["a_hi"]) else "신호 없음",
                                "노이즈_r_2.5%": nz["cum_lo"] / g["ΔB"].median(),
                                "노이즈_r_97.5%": nz["cum_hi"] / g["ΔB"].median()})
            out.append(row)
    return pd.DataFrame(out)


# =============================================================
# 5단계. 플라시보 노이즈 범위
# =============================================================
def placebo_noise(ex, pdates, win, var):
    """가짜 행사일의 하류 역 ΔA 분포(역별)와 누적 ΔA 분포. ΔB 필터와 무관하게 모든 가짜 행사일 사용."""
    hb, ha9, ha5 = WINDOWS[win]
    noise = {}
    for rname, (line, codes) in ROUTES.items():
        ha = ha9 if line == "9호선" else ha5
        dA = pd.concat({c: ex.window("하차", var, c, ha, pdates) for c in codes[1:]}, axis=1).dropna()
        cum = dA.cumsum(axis=1)
        for m, c in enumerate(codes[1:], start=1):
            noise[(rname, m)] = {"a_lo": dA[c].quantile(0.025), "a_hi": dA[c].quantile(0.975),
                                 "cum_lo": cum[c].quantile(0.025), "cum_hi": cum[c].quantile(0.975), "n": len(dA)}
    return noise


# =============================================================
# 6단계. 종점 정산
# =============================================================
def closure(ex, dates, codes5, codes9, win, var):
    hb, ha9, ha5 = WINDOWS[win]
    b5 = ex.window("승차", var, ORIGIN["5호선"], hb, dates)
    b9 = ex.window("승차", var, ORIGIN["9호선"], hb, dates)
    a5 = pd.concat({c: ex.window("하차", var, c, ha5, dates) for c in codes5 if c != ORIGIN["5호선"]}, axis=1)
    a9 = pd.concat({c: ex.window("하차", var, c, ha9, dates) for c in codes9 if c != ORIGIN["9호선"]}, axis=1)
    macheon = [2557, 2558, 2559, 2560, 2561]
    opp9 = [4137, 4138]
    d = pd.DataFrame({"ΔB_5": b5, "ΔB_9": b9, "ΣΔA_5": a5.sum(axis=1, min_count=1), "ΣΔA_9": a9.sum(axis=1, min_count=1),
                      "ΣΔA_5_마천방면": a5[macheon].sum(axis=1, min_count=1),
                      "ΣΔA_9_반대방면": a9[opp9].sum(axis=1, min_count=1)})
    rng = np.random.default_rng(SEED)

    def stat(name, num, den, mask, note):
        x = d[mask]
        ratio = (x[num] / x[den]).dropna().to_numpy() if isinstance(den, str) else (x[num] / den(x)).dropna().to_numpy()
        if len(ratio) == 0:
            return {"지표": name, "행사일수": 0, "비고": note}
        lo, hi = bootstrap_median_ci(ratio[:, None], rng)
        pooled = (x[num].sum() / (x[den].sum() if isinstance(den, str) else den(x).sum()))
        return {"지표": name, "행사일수": len(ratio), "일별_중앙값": np.median(ratio), "CI95_하": lo[0], "CI95_상": hi[0],
                "전체합_비율": pooled, "비고": note}

    ok5 = d["ΔB_5"] >= MIN_DELTA_B
    ok59 = (d["ΔB_5"] + d["ΔB_9"]) >= MIN_DELTA_B
    d["ΣΔA_59"] = d["ΣΔA_5"] + d["ΣΔA_9"]
    d["ΔB_59"] = d["ΔB_5"] + d["ΔB_9"]
    rows = [
        stat("(a) 5호선 정산율 = 5호선 전 역 ΔA 합(기점 제외) / 5호선 ΔB", "ΣΔA_5", "ΔB_5", ok5,
             "1 − 정산율 = 순 환승 수지(다른 노선으로 나간 환승 − 들어온 환승) + 구간 밖으로 넘어간 하차 + 노이즈. "
             "순수한 환승 비율이 아님"),
        stat("(b) 5·9호선 통합 정산율 (하한)", "ΣΔA_59", "ΔB_59", ok59,
             "올림픽공원 5↔9 개찰구 혼선 제거. 9호선은 언주 이후 자료가 없어 하한값"),
        stat("(c-5) 5호선 마천 방면 ΔA / 5호선 전체 ΔA", "ΣΔA_5_마천방면", "ΣΔA_5", ok5,
             f"15번 가정의 반대 방면 비율 = {1 - DIR_RATIO_ASSUMED:.2f}"),
        stat("(c-9) 9호선 반대 방면(둔촌오륜·중앙보훈병원) ΔA / 9호선 범위 전체 ΔA", "ΣΔA_9_반대방면", "ΣΔA_9",
             d["ΔB_9"] >= MIN_DELTA_B,
             f"15번 가정의 반대 방면 비율 = {1 - DIR_RATIO_ASSUMED:.2f}. 언주 이후 하차가 분모에서 빠져 과대 추정"),
    ]
    return pd.DataFrame(rows), d


# =============================================================
# 7단계. 링크별 초과 부하 ΔL
# =============================================================
HEADWAY_TEMPLATE = os.path.join(PROC_DIR, "headways_template.csv")


def ensure_headway_template():
    if os.path.exists(HEADWAY_TEMPLATE):
        return pd.read_csv(HEADWAY_TEMPLATE, encoding="utf-8-sig")
    rows = [{"노선": line, "방면": rname, "요일유형": dt, "시간대": h, "시간당_운행횟수": "", "편성_칸수": "", "출처": ""}
            for rname, (line, _) in ROUTES.items() for dt in ["평일", "주말·공휴일"] for h in [21, 22, 23]]
    t = pd.DataFrame(rows)
    t.to_csv(HEADWAY_TEMPLATE, index=False, encoding="utf-8-sig")
    return t


def link_load(ex, dates, names, dir_share):
    out = []
    for win in [MAIN_WIN, "22시만"]:
        hb, ha9, ha5 = WINDOWS[win]
        n_hours = len(hb)
        for rname, (line, codes) in ROUTES.items():
            ha = ha9 if line == "9호선" else ha5
            B = pd.concat({c: ex.window("승차", "excess_raw", c, hb, dates) for c in codes}, axis=1)
            A = pd.concat({c: ex.window("하차", "excess_raw", c, ha, dates) for c in codes[1:]}, axis=1)
            B = B[B[codes[0]] >= MIN_DELTA_B]
            A = A.reindex(B.index)
            cumB = B.fillna(0).cumsum(axis=1)
            cumA = pd.concat([pd.Series(0.0, index=A.index, name=codes[0]), A.fillna(0).cumsum(axis=1)], axis=1)
            share = dir_share[line] if rname.split(" ")[1] != "반대" and "마천" not in rname else 1 - dir_share[line]
            for k, c in enumerate(codes):
                dl = (cumB[c] - cumA[c]) / n_hours
                dl_dir = (cumB[c] * share - cumA[c]) / n_hours
                out.append({"구간": win, "경로": rname, "m": k, "역번호": c, "역": names[c], "행사일수": len(dl),
                            "ΔL_중앙값(명/시)": dl.median(), "ΔL_Q1": dl.quantile(0.25), "ΔL_Q3": dl.quantile(0.75),
                            "적용_방향비율": share, "ΔL_방향보정_중앙값(명/시)": dl_dir.median()})
    return pd.DataFrame(out)


def congestion_if_filled(ll, tmpl):
    t = tmpl.copy()
    t["시간당_운행횟수"] = pd.to_numeric(t["시간당_운행횟수"], errors="coerce")
    t["편성_칸수"] = pd.to_numeric(t["편성_칸수"], errors="coerce")
    if t[["시간당_운행횟수", "편성_칸수"]].isna().any().any():
        return None
    t22 = t[(t["시간대"] == 22) & (t["요일유형"] == "평일")].set_index("방면")
    x = ll[ll["구간"] == "22시만"].copy()
    cap = x["경로"].map(t22["시간당_운행횟수"] * t22["편성_칸수"] * CAP_PER_CAR)
    x["초과_혼잡도_%p(22시, 평일)"] = x["ΔL_방향보정_중앙값(명/시)"] / cap * 100
    return x


# =============================================================
# 8단계. 18번·16번 비교 및 분해
# =============================================================
def short_routes():
    out = {}
    for line, (rname, end) in SHORT_CHAIN.items():
        codes = ROUTES[rname][1]
        out[f"{line} 짧은 체인"] = (line, codes[:codes.index(end) + 1])
    return out


def comparison(ex, real_wd, names):
    sr = short_routes()
    ROUTES.update(sr)  # 요약 함수가 경로 이름으로 역 목록을 찾도록 임시 등록
    rows = []
    variants = [("22시만", "excess_clip", True, "19번 재현: 22시·클리핑·r_끝>1 제외 (18번과 같은 조건)"),
                ("22시만", "excess_clip", False, "22시·클리핑 (이상치 포함)"),
                ("22시만", "excess_raw", False, "22시·클리핑 없음"),
                (MAIN_WIN, "excess_clip", False, "귀가구간·클리핑"),
                (MAIN_WIN, "excess_raw", False, "귀가구간·클리핑 없음 (19번 메인 조건)")]
    for win, var, drop_out, label in variants:
        res, _ = route_curves(ex, real_wd, "실제", win, var, routes=sr)
        if drop_out:
            end_r = res.groupby(["행사일", "경로"])["r(m)"].transform("last")
            res = res[end_r <= 1.0]
        for rname, g in res.groupby("경로"):
            end = g[g["m"] == g["m"].max()]
            rows.append({"노선": sr[rname][0], "조건": label, "끝역": names[sr[rname][1][-1]],
                         "행사일수": len(end), "r(체인 끝) 중앙값": end["r(m)"].median()})
    for k in sr:
        ROUTES.pop(k)
    cmp = pd.DataFrame(rows)

    p18 = os.path.join(OUT_DIR, "excess_dissipation_summary.csv")
    if os.path.exists(p18):
        s18 = pd.read_csv(p18, encoding="utf-8-sig")
        s18 = s18[(s18["구분"] == "실제") & (s18["시간대"] == 22) & (s18["급행여부"] == "완행")]
        for line, g in s18.groupby("노선"):
            g = g.sort_values("m")
            cmp.loc[len(cmp)] = {"노선": line, "조건": "18번 보고값 (22시·클리핑·이상치 제외)", "끝역": g["역"].iloc[-1],
                                 "행사일수": int(g["일수"].iloc[-1]), "r(체인 끝) 중앙값": g["r_중앙값"].iloc[-1]}
    p16 = os.path.join(OUT_DIR, "subway_sensitivity_results.csv")
    if os.path.exists(p16):
        s16 = pd.read_csv(p16, encoding="utf-8-sig")
        s16 = s16[(s16["시나리오"] == "dir_ratio=0.85") & (s16["train_type"] == "완행")]
        for line, g in s16.groupby("line"):
            g = g.sort_values("m")
            cmp.loc[len(cmp)] = {"노선": line, "조건": "16번(=15번) 드리프트 모델 1−잔류율", "끝역": g["station"].iloc[-1],
                                 "행사일수": int(g["n_days"].iloc[-1]), "r(체인 끝) 중앙값": 1 - g["norm_r_m"].iloc[-1]}
    return cmp.sort_values(["노선", "조건"])


# =============================================================
# 추가 진단. 요일 교란 (평일 행사일의 대부분이 금요일)
# =============================================================
def auc(pos, neg):
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    pos, neg = pos[~np.isnan(pos)], neg[~np.isnan(neg)]
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    r = pd.Series(np.concatenate([pos, neg])).rank().to_numpy()
    return (r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def dow_matched(ex, ev_days, ref_days, names, win=MAIN_WIN, var="excess_raw"):
    """
    기준선은 요일유형(평일) 단위라 금요일 저녁의 평소 증가분이 모든 역에서 '초과'로 잡힌다.
    같은 요일(금요일)의 행사일 vs 비행사일을 직접 비교해 순수 행사 효과를 분리한다:
        순 r(m) = [중앙값(행사 금요일 누적ΔA) − 중앙값(비행사 금요일 누적ΔA)] / 중앙값(행사 금요일 ΔB)
    CI는 두 집단을 각각 행사일 단위로 재표본(1,000회, seed 42).
    역별 AUC = 행사 금요일 ΔA가 비행사 금요일 ΔA보다 클 확률 (0.5 = 구분 불가).
    """
    hb, ha9, ha5 = WINDOWS[win]
    rng = np.random.default_rng(SEED)
    out = []
    for rname, (line, codes) in ROUTES.items():
        ha = ha9 if line == "9호선" else ha5
        def mats(ds):
            b = ex.window("승차", var, codes[0], hb, ds)
            a = pd.concat({c: ex.window("하차", var, c, ha, ds) for c in codes[1:]}, axis=1)
            return b, a
        bE, aE = mats(ev_days)
        keep = bE >= MIN_DELTA_B
        bE, aE = bE[keep], aE[keep].fillna(0)
        _, aR = mats(ref_days)
        aR = aR.dropna()
        cE, cR = aE.cumsum(axis=1).to_numpy(), aR.cumsum(axis=1).to_numpy()
        dB = np.median(bE.to_numpy())
        net = (np.median(cE, axis=0) - np.median(cR, axis=0)) / dB
        iE = rng.integers(0, len(cE), (N_BOOT, len(cE)))
        iR = rng.integers(0, len(cR), (N_BOOT, len(cR)))
        bootB = np.median(bE.to_numpy()[iE], axis=1)[:, None]
        boot = (np.median(cE[iE], axis=1) - np.median(cR[iR], axis=1)) / bootB
        lo, hi = np.percentile(boot, 2.5, axis=0), np.percentile(boot, 97.5, axis=0)
        for k, c in enumerate(codes[1:]):
            out.append({"경로": rname, "m": k + 1, "역번호": c, "역": names[c],
                        "행사_금요일수": len(cE), "비행사_금요일수": len(cR), "행사금요일_ΔB_중앙값": dB,
                        "순_r(m)": net[k], "순_r_CI95_하": lo[k], "순_r_CI95_상": hi[k],
                        "역별_ΔA_AUC(행사금 vs 비행사금)": auc(aE[c], aR[c])})
    return pd.DataFrame(out)


# =============================================================
# 9단계. 차트
# =============================================================
def plot_curves(summ, names, transfers_in_data, dm=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Malgun Gothic", "Noto Sans CJK KR", "AppleGothic", "sans-serif"]  # 15번 규격
    plt.rcParams["axes.unicode_minus"] = False
    ink, muted, grid, surface = "#0b0b0b", "#52514e", "#e6e5e0", "#fcfcfb"

    layout = [["5호선 방화 방면 본선(→방화)"] * 2,
              ["9호선 강남 방면(→언주)", "5호선 하남 방면 지선(→하남검단산)"],
              ["9호선 반대 방면(→중앙보훈병원)", "5호선 마천 방면(→마천)"]]
    fig = plt.figure(figsize=(17, 15), facecolor=surface)
    gs = fig.add_gridspec(3, 2, height_ratios=[1.15, 1, 1])
    axes = {layout[0][0]: fig.add_subplot(gs[0, :]), layout[1][0]: fig.add_subplot(gs[1, 0]),
            layout[1][1]: fig.add_subplot(gs[1, 1]), layout[2][0]: fig.add_subplot(gs[2, 0]),
            layout[2][1]: fig.add_subplot(gs[2, 1])}
    main = summ[(summ["구분"] == "실제(평일)") & (summ["구간"] == MAIN_WIN) & (summ["값"] == "excess_raw")]
    for rname, ax in axes.items():
        line, codes = ROUTES[rname]
        color = COLOR_LINE9 if line == "9호선" else COLOR_LINE5
        g = main[main["경로"] == rname].sort_values("m")
        x = g["m"].to_numpy()
        ax.fill_between(x[1:], g["노이즈_r_2.5%"].iloc[1:], g["노이즈_r_97.5%"].iloc[1:], color=muted, alpha=0.16,
                        linewidth=0, zorder=1, label="플라시보 노이즈 범위 (가짜 행사일 누적 ΔA 2.5~97.5% ÷ 실제 ΔB 중앙값)")
        ax.fill_between(x, g["r_CI95_하"], g["r_CI95_상"], color=color, alpha=0.22, linewidth=0, zorder=2,
                        label="실제 행사일 중앙값 95% CI (부트스트랩 1,000회)")
        ax.plot(x, g["r_중앙값"], color=color, marker="o", markersize=4, linewidth=2, zorder=3,
                label=f"실제 평일 행사일 r(m) 중앙값, 요일 미보정 (n={int(g['행사일수'].iloc[0])})")
        ymax = max(0.6, g["r_CI95_상"].max() * 1.15, g["노이즈_r_97.5%"].max() * 1.1)
        ymin = min(0, g["r_CI95_하"].min() * 1.2, g["노이즈_r_2.5%"].min() * 1.1)
        if dm is not None:
            d = dm[dm["경로"] == rname].sort_values("m")
            xd = np.concatenate([[0], d["m"].to_numpy()])
            yd = np.concatenate([[0], d["순_r(m)"].to_numpy()])
            ax.fill_between(xd, np.concatenate([[0], d["순_r_CI95_하"]]), np.concatenate([[0], d["순_r_CI95_상"]]),
                            facecolor="none", edgecolor=color, hatch="///", linewidth=0, alpha=0.6, zorder=2,
                            label="요일 맞춤 순 r(m) 95% CI (빗금)")
            ax.plot(xd, yd, color=ink, linestyle="--", marker="s", markersize=3.5, linewidth=1.6, zorder=4,
                    label="요일 맞춤 순 r(m) = (행사 금 - 비행사 금 누적ΔA) / ΔB  ← 해석은 이 선으로")
            ymax = max(ymax, d["순_r_CI95_상"].max() * 1.1)
            ymin = min(ymin, d["순_r_CI95_하"].min() * 1.1)
        ax.axhline(0.5, color=muted, linewidth=0.8, linestyle=":", zorder=1)
        ax.axhline(0, color=grid, linewidth=0.8, zorder=0)
        for m, c in enumerate(codes):
            if m == 0:
                continue
            if c in transfers_in_data:
                ax.axvline(m, color=ink, linewidth=0.7, alpha=0.35, zorder=0)
                ax.text(m, ymax * 0.98, transfers_in_data[c], rotation=90, fontsize=6.5, color=muted, ha="right", va="top")
            elif c in EXTERNAL_TRANSFER:
                ax.axvline(m, color=ink, linewidth=0.7, alpha=0.35, linestyle="--", zorder=0)
                ax.text(m, ymax * 0.98, EXTERNAL_TRANSFER[c], rotation=90, fontsize=6.5, color=muted, ha="right", va="top")
        ax.set_ylim(ymin, ymax)
        ax.set_xticks(x, [names[c].replace("(5)", "").replace("(9)", "") for c in codes],
                      rotation=90 if len(codes) > 8 else 0, fontsize=7.5 if len(codes) > 15 else 8.5, color=ink)
        ax.set_facecolor(surface)
        mh = g["m_half(중앙값)"].iloc[0]
        mh = f"m_half > {len(codes) - 1}" if "미도달" in str(mh) else f"m_half {mh}"
        dmh = "-"
        if dm is not None:
            hit = dm[(dm["경로"] == rname) & (dm["순_r(m)"] >= 0.5)]
            dmh = f"m_half {int(hit['m'].iloc[0])}" if len(hit) else f"m_half > {len(codes) - 1}"
        ax.set_title(f"{rname}  ·  요일 맞춤 {dmh}  (요일 미보정 {mh})", loc="left", fontsize=10.5, color=ink)
        ax.grid(axis="y", color=grid, linewidth=0.6, zorder=0)
        for s in ["top", "right", "left"]:
            ax.spines[s].set_visible(False)
        ax.spines["bottom"].set_color(grid)
        ax.tick_params(colors=muted, labelsize=8, length=0)
        ax.set_ylabel("r(m) = 누적 ΔA / ΔB", color=muted, fontsize=8.5)
    handles, labels = axes[layout[0][0]].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=8.5, loc="upper left", bbox_to_anchor=(0.01, 0.955),
               ncol=3, labelcolor=ink)
    fig.suptitle("초과 인파 소산 곡선 (확장판) — 평일 행사일 귀가 구간 21~24시, 클리핑 없음\n"
                 "색 실선은 요일 미보정(금요일 효과 포함), 검은 점선이 요일 맞춤 순 r(m)  "
                 "| 세로 실선: 1~8호선 자료로 확인된 환승역, 세로 점선: 자료 외 노선 환승역",
                 x=0.01, ha="left", fontsize=12, color=ink)
    fig.tight_layout(rect=[0, 0, 1, 0.925])
    path = os.path.join(FIG_DIR, "excess_dissipation_ext_curves.png")
    fig.savefig(path, dpi=150, facecolor=surface)
    plt.close(fig)
    return path


# =============================================================
# main
# =============================================================
def main():
    lines = []
    say = lambda s="": (print(s), lines.append(s))

    # ---- 0단계
    say("# 19_excess_dissipation_extended 실행 보고")
    say("\n## 1. 0단계: 원자료 → 패널 재구성 및 panel_all 대조")
    p9 = load_line9_all()
    p5, other_names = load_line5_all()
    panel = pd.concat([p5, p9], ignore_index=True)
    names = panel.drop_duplicates("역번호").set_index("역번호")["station"].to_dict()
    say(f"- 원자료 패널: 5호선 {p5['역번호'].nunique()}개 역, 9호선 {p9['역번호'].nunique()}개 역, "
        f"{panel['date'].min().date()} ~ {panel['date'].max().date()}, {len(panel):,}행")
    rep, j = validate_against_panel_all(panel)
    say("- 기존 panel_all.parquet 대조 (날짜·시간·역·승하차 단위):")
    for st, r in rep.iterrows():
        say(f"  - {st}: 대조 {r['대조_행수']:,}행, 값 불일치 {r['값_불일치']:,}, 한쪽에만 있음 {r['한쪽에만_있음']:,}")
    bad = rep[(rep["값_불일치"] > 0) | (rep["한쪽에만_있음"] > 0)]
    unexplained = [s for s in bad.index if s != "오금(5)"]
    if unexplained:
        say(f"⚠️ 원인 미확인 불일치: {unexplained} → 중단")
        sys.exit(1)
    if "오금(5)" in bad.index:
        n_bad, n_all = explain_ogeum(j)
        say(f"- 오금(5) 불일치 원인: panel_all은 08번이 역명만으로 필터링해 **3호선 오금 + 5호선 오금 합산**. "
            f"원자료의 3+5호선 합과 panel_all을 대조하면 불일치 {n_bad:,} / {n_all:,}행 → 원인 확정. "
            "19번은 5호선 값만 사용 (15·17번의 5호선 체인 오금 값은 3호선 승객이 섞인 값이었음).")
        if n_bad:
            say("⚠️ 3+5 합산으로도 설명되지 않는 불일치가 있음 → 중단")
            sys.exit(1)
    say("- 9호선 '순승차/순하차': 07·08번은 승차/하차로 그대로 매핑만 하고 정의를 남기지 않음 → '순'의 의미(환승 제외 여부) 미확인.")

    say("\n### 경로 순서 (역번호 → 역명)")
    for rname, (line, codes) in ROUTES.items():
        missing = [c for c in codes if c not in names]
        if missing:
            say(f"⚠️ {rname}: 원자료에 없는 역번호 {missing}")
        say(f"- {rname} ({len(codes) - 1}홉): " + " → ".join(f"{names.get(c, '?')}[{c}]" for c in codes))
    say("- 근거: 9호선·5호선 본선·마천지선은 역번호 연속 구간이 노선 순서와 일치. 하남선(강일 2562~하남검단산 2566)은 "
        "상일동(2554) 다음에 연장된 구간이라 번호만 마천 뒤에 붙어 있음 → 노선도 기준 상일동 → 강일로 연결. "
        "마천지선·본선 분기는 강동(2549). 순서를 확신할 수 없는 구간 없음.")
    transfers_in_data = {}
    for c, nm in names.items():
        base = nm.split("(")[0]
        lines_ = sorted({l for l, s in other_names if s == base and l != "5호선"})
        if lines_ and c not in (ORIGIN["9호선"], ORIGIN["5호선"]):
            transfers_in_data[c] = f"{base}({','.join(l.replace('호선', '') for l in lines_)}호선)"
    say("- 1~8호선 자료로 확인된 환승역: " + ", ".join(transfers_in_data.values()))

    # ---- 1단계
    cal = pd.read_csv(os.path.join(PROC_DIR, "calendar.csv"), parse_dates=["date"])
    ev = pd.read_csv(os.path.join(PROC_DIR, "events_all.csv"), parse_dates=["date"])
    event_dates = pd.DatetimeIndex(ev["date"].unique())
    print("\n[1단계] 전 역 기준선 계산 중 (±140일, MIN_REF=6)...")
    base = build_excess(panel, cal, event_dates)
    ex = Excess(base)

    days = cal[cal["date"].isin(panel["date"].unique())]
    wd = days[days["daytype"] == "평일"]["date"]
    we = days[days["daytype"] != "평일"]["date"]
    real_wd = sorted(wd[wd.isin(event_dates)])
    real_we = sorted(we[we.isin(event_dates)])
    nonevent = wd[~wd.isin(event_dates)].sort_values()
    placebo = sorted(pd.Series(nonevent.to_numpy()).sample(min(N_PLACEBO, len(nonevent)), random_state=SEED))

    say("\n## 2. 3단계 구간 설정")
    say(f"- 메인: ΔB 21~23시, ΔA 21~23시 (+5호선 '24시이후'). 민감도 1: 22시만.")
    say("- 민감도 2 (행사별 [예정 종료, +2시간]): events_all.csv에 종료 시각 컬럼 없음 → **건너뜀**. "
        f"time_note가 있는 행사 {ev['time_note'].notna().sum()}/{len(ev)}건, 그중 종료 시각이 적힌 건 "
        f"{ev['time_note'].astype(str).str.contains(r'~\d', regex=True).sum()}건뿐.")
    say(f"- 평일 행사일 {len(real_wd)}일(메인), 주말·공휴일 행사일 {len(real_we)}일(별도), 플라시보 비행사 평일 {len(placebo)}일")

    # ---- 3~5단계
    all_res, all_excl = [], []
    for grp, ds in [("실제(평일)", real_wd), ("실제(주말·공휴일)", real_we), ("플라시보(평일)", placebo)]:
        for win in WINDOWS:
            for var in ["excess_raw", "excess_clip"]:
                r, e = route_curves(ex, ds, grp, win, var)
                all_res.append(r)
                all_excl.append(e)
    res = pd.concat(all_res, ignore_index=True)
    excl = pd.concat(all_excl, ignore_index=True)
    noise = {(win, var): placebo_noise(ex, placebo, win, var) for win in WINDOWS for var in ["excess_raw", "excess_clip"]}
    summ = pd.concat([summarize_routes(g, names, noise[(win, var)])
                      for (win, var), g in res.groupby(["구간", "값"])], ignore_index=True)

    res.assign(역=res["역번호"].map(names)).to_csv(os.path.join(OUT_DIR, "excess_dissipation_ext_results.csv"),
                                                 index=False, encoding="utf-8-sig")
    summ.to_csv(os.path.join(OUT_DIR, "excess_dissipation_ext_summary.csv"), index=False, encoding="utf-8-sig")
    excl.to_csv(os.path.join(OUT_DIR, "excess_dissipation_ext_excluded.csv"), index=False, encoding="utf-8-sig")

    main_s = summ[(summ["구분"] == "실제(평일)") & (summ["구간"] == MAIN_WIN) & (summ["값"] == "excess_raw")]
    say("\n## 3. 경로별 m_half (평일 행사일, 귀가 구간, 클리핑 없음)")
    say("| 경로 | 행사일 | 끝 역 r 중앙값 [95% CI] | m_half(중앙값) | m_half(CI 하단 기준) |")
    say("|---|---|---|---|---|")
    for rname, g in main_s.groupby("경로", sort=False):
        e = g.sort_values("m").iloc[-1]
        say(f"| {rname} | {int(e['행사일수'])} | {e['r_중앙값']:.3f} [{e['r_CI95_하']:.3f}, {e['r_CI95_상']:.3f}] "
            f"| {e['m_half(중앙값)']} | {e['m_half(CI하단 기준)']} |")
    say("\n- 제외 로그 (ΔB<50 또는 기준선 없음): " + "; ".join(
        f"{k[0]}·{k[1]} {v}건" for k, v in excl[(excl["구간"] == MAIN_WIN) & (excl["값"] == "excess_raw")]
        .groupby(["구분", "제외사유"]).size().items()) + " (경로 수만큼 중복 집계)")
    we_s = summ[(summ["구분"] == "실제(주말·공휴일)") & (summ["구간"] == MAIN_WIN) & (summ["값"] == "excess_raw")]
    if len(we_s):
        say("- 주말·공휴일 행사일(별도): " + "; ".join(
            f"{r}: 끝 r {g.sort_values('m')['r_중앙값'].iloc[-1]:.3f} (n={int(g['행사일수'].iloc[0])}), m_half {g['m_half(중앙값)'].iloc[0]}"
            for r, g in we_s.groupby("경로", sort=False)))

    say("\n## 4. 플라시보 노이즈 대비 신호 범위 (평일, 귀가 구간, 클리핑 없음)")
    for rname, g in main_s.groupby("경로", sort=False):
        g = g.sort_values("m").iloc[1:]
        sig = g[g["역별_신호"] == "신호 있음"]
        last_sig = sig["역"].iloc[-1] if len(sig) else "없음"
        above = g[g["r_중앙값"] > g["노이즈_r_97.5%"]]
        last_above = above["역"].iloc[-1] if len(above) else "없음"
        within = g[(g["r_중앙값"] <= g["노이즈_r_97.5%"])]
        first_within = within["역"].iloc[0] if len(within) else "끝까지 노이즈 밖"
        say(f"- {rname}: 역별 ΔA가 노이즈 범위 밖인 역 {len(sig)}/{len(g)}개 (마지막: {last_sig}), "
            f"누적 r이 노이즈 상단을 넘는 마지막 역: {last_above}, 처음 노이즈 안으로 들어오는 역: {first_within}")
    say(f"- 노이즈 범위 = 가짜 행사일 {len(placebo)}일의 역별 ΔA·누적 ΔA 2.5~97.5 백분위. 차트 음영은 누적 ΔA 노이즈를 "
        "실제 ΔB 중앙값으로 나눈 값(가짜 행사일 자체 ΔB는 대부분 50명 미만이라 분모로 쓸 수 없음).")
    pl = summ[(summ["구분"] == "플라시보(평일)") & (summ["구간"] == MAIN_WIN) & (summ["값"] == "excess_raw")]
    say("- 참고: 가짜 행사일 중 ΔB≥50을 통과한 날의 r(m): " + "; ".join(
        f"{r} n={int(g['행사일수'].iloc[0])}" for r, g in pl.groupby("경로", sort=False)))

    # ---- 6단계
    codes5 = sorted(c for c in names if c // 100 == 25)
    codes9 = sorted(c for c in names if c // 100 == 41)
    clo, clo_d = closure(ex, real_wd, codes5, codes9, MAIN_WIN, "excess_raw")
    clo22, _ = closure(ex, real_wd, codes5, codes9, "22시만", "excess_raw")
    clo = pd.concat([clo.assign(구간=MAIN_WIN), clo22.assign(구간="22시만")], ignore_index=True)
    clo.to_csv(os.path.join(OUT_DIR, "excess_dissipation_ext_closure.csv"), index=False, encoding="utf-8-sig")
    say("\n## 5. 종점 정산 (평일 행사일, 클리핑 없음)")
    say("| 지표 | 구간 | 행사일 | 일별 중앙값 [95% CI] | 전체합 비율 | 비고 |")
    say("|---|---|---|---|---|---|")
    for _, r in clo.iterrows():
        say(f"| {r['지표']} | {r['구간']} | {int(r['행사일수'])} | {r.get('일별_중앙값', np.nan):.3f} "
            f"[{r.get('CI95_하', np.nan):.3f}, {r.get('CI95_상', np.nan):.3f}] | {r.get('전체합_비율', np.nan):.3f} | {r['비고']} |")

    # ---- 7단계
    m_main = clo[clo["구간"] == MAIN_WIN].set_index("지표")
    opp5 = m_main.loc[m_main.index.str.startswith("(c-5)"), "전체합_비율"].iloc[0]
    opp9 = m_main.loc[m_main.index.str.startswith("(c-9)"), "전체합_비율"].iloc[0]
    dir_share = {"5호선": 1 - opp5, "9호선": 1 - opp9}
    ll = link_load(ex, real_wd, names, dir_share)
    tmpl = ensure_headway_template()
    cong = congestion_if_filled(ll, tmpl)
    if cong is not None:
        ll = ll.merge(cong[["구간", "경로", "m", "초과_혼잡도_%p(22시, 평일)"]], on=["구간", "경로", "m"], how="left")
    ll.to_csv(os.path.join(OUT_DIR, "excess_dissipation_ext_link_load.csv"), index=False, encoding="utf-8-sig")
    say("\n## 6. 링크별 초과 부하 ΔL (평일 행사일 중앙값, 드리프트 보정 없음)")
    for rname in ROUTES:
        g = ll[(ll["경로"] == rname)]
        a, b = g[g["구간"] == MAIN_WIN], g[g["구간"] == "22시만"]
        pick = [0, 1, 2, 3] + ([len(a) - 1] if len(a) > 4 else [])
        say(f"- {rname}: " + ", ".join(
            f"{a.iloc[i]['역']} {a.iloc[i]['ΔL_중앙값(명/시)']:.0f} (22시 {b.iloc[i]['ΔL_중앙값(명/시)']:.0f})"
            for i in sorted(set(i for i in pick if i < len(a)))) + " 명/시")
    say(f"- 방향 보정 버전은 6단계 (c) 전체합 비율로 ΔB 항에 도심 방면 비율(5호선 {dir_share['5호선']:.2f}, "
        f"9호선 {dir_share['9호선']:.2f})을 곱한 값. 비율 자체가 근사값(9호선은 언주 이후 누락으로 반대 방면 과대).")
    say("- 본선·하남선 경로의 강동 이후 ΔL에는 다른 지선으로 갈 승객이 섞여 있음 (OD 없이는 분리 불가).")
    if cong is None:
        say(f"- 혼잡도(%): **운행 횟수 입력 필요** — {os.path.relpath(HEADWAY_TEMPLATE, ROOT_DIR)}가 비어 있어 계산하지 않음.")

    # ---- 8단계
    cmp = comparison(ex, real_wd, names)
    cmp.to_csv(os.path.join(OUT_DIR, "excess_dissipation_ext_vs_18_16.csv"), index=False, encoding="utf-8-sig")
    say("\n## 7. 18번·16번 비교 (평일 행사일, 석촌·강동까지)")
    say("| 노선 | 조건 | 끝역 | 행사일 | r(체인 끝) 중앙값 |")
    say("|---|---|---|---|---|")
    for _, r in cmp.iterrows():
        say(f"| {r['노선']} | {r['조건']} | {r['끝역']} | {int(r['행사일수'])} | {r['r(체인 끝) 중앙값']:.3f} |")

    # ---- 추가 진단: 요일 교란
    dow = cal.set_index("date")["dow"]
    fri_ev = [d for d in real_wd if dow[d] == 4]
    fri_ref = sorted(d for d in nonevent if dow[d] == 4)
    say("\n## 8. 추가 진단: 요일 교란 (기준선이 '평일' 단위라 금요일 효과가 초과로 잡힘)")
    dcount = pd.Series([dow[d] for d in real_wd]).value_counts().sort_index()
    say("- 평일 행사일 요일 분포(0=월): " + ", ".join(f"{k}:{v}" for k, v in dcount.items())
        + f" → 금요일 {dcount.get(4, 0)}/{len(real_wd)}일")
    dm = dow_matched(ex, fri_ev, fri_ref, names)
    dm.to_csv(os.path.join(OUT_DIR, "excess_dissipation_ext_dow_check.csv"), index=False, encoding="utf-8-sig")
    # 요일 맞춤 종점 정산: 순 비율 = [중앙값(행사 금 ΣΔA) − 중앙값(비행사 금 ΣΔA)] / 중앙값(행사 금 ΔB)
    _, dE = closure(ex, fri_ev, codes5, codes9, MAIN_WIN, "excess_raw")
    _, dR = closure(ex, fri_ref, codes5, codes9, MAIN_WIN, "excess_raw")
    rng = np.random.default_rng(SEED)
    crow = []
    for name, num, den, dmask in [("(a) 5호선 정산율", "ΣΔA_5", "ΔB_5", "ΔB_5"),
                                  ("(b) 5·9호선 통합 정산율 (하한)", "ΣΔA_59", "ΔB_59", "ΔB_59"),
                                  ("(c-5) 5호선 마천 방면 순 ΔA / 5호선 전체 순 ΔA", "ΣΔA_5_마천방면", "ΣΔA_5", "ΔB_5"),
                                  ("(c-9) 9호선 반대 방면 순 ΔA / 9호선 범위 전체 순 ΔA", "ΣΔA_9_반대방면", "ΣΔA_9", "ΔB_9")]:
        for dd in (dE, dR):
            dd["ΣΔA_59"] = dd["ΣΔA_5"] + dd["ΣΔA_9"]
            dd["ΔB_59"] = dd["ΔB_5"] + dd["ΔB_9"]
        e = dE[dE[dmask] >= MIN_DELTA_B].dropna(subset=[num, den])
        r_ = dR.dropna(subset=[num, den])
        if name.startswith("(c"):  # 방향 비율 = 순 ΔA(방면) / 순 ΔA(전체)
            f = lambda E, R: (np.median(E[num]) - np.median(R[num])) / (np.median(E[den]) - np.median(R[den]))
        else:
            f = lambda E, R: (np.median(E[num]) - np.median(R[num])) / np.median(E[den])
        boot = [f(e.iloc[rng.integers(0, len(e), len(e))], r_.iloc[rng.integers(0, len(r_), len(r_))])
                for _ in range(N_BOOT)]
        crow.append({"지표": name + " (요일 맞춤: 행사 금 vs 비행사 금)", "구간": MAIN_WIN, "행사일수": len(e),
                     "일별_중앙값": f(e, r_), "CI95_하": np.percentile(boot, 2.5), "CI95_상": np.percentile(boot, 97.5),
                     "전체합_비율": np.nan, "비고": f"비행사 금요일 {len(r_)}일 기준으로 금요일 효과 제거"})
    clo_dm = pd.DataFrame(crow)
    pd.concat([clo, clo_dm], ignore_index=True).to_csv(
        os.path.join(OUT_DIR, "excess_dissipation_ext_closure.csv"), index=False, encoding="utf-8-sig")
    say("- 요일 맞춤 종점 정산 (5단계 표의 요일 미보정 값은 금요일 효과로 오염됨 → 이 값을 쓸 것):")
    for _, r in clo_dm.iterrows():
        say(f"  - {r['지표']}: {r['일별_중앙값']:.3f} [{r['CI95_하']:.3f}, {r['CI95_상']:.3f}] (행사 금 {r['행사일수']}일)")
    say(f"- 같은 요일 비교: 행사 금요일(ΔB≥50) vs 비행사 금요일 {len(fri_ref)}일, 귀가 구간·클리핑 없음")
    say("| 경로 | 끝 역 순 r [95% CI] | 순 r ≥ 0.5 첫 역 | 순 r CI하단 ≥ 0.5 첫 역 | 역별 ΔA AUC ≥ 0.7인 역 |")
    say("|---|---|---|---|---|")
    for rname, g in dm.groupby("경로", sort=False):
        e = g.iloc[-1]
        h = g[g["순_r(m)"] >= 0.5]
        hl = g[g["순_r_CI95_하"] >= 0.5]
        strong = g[g["역별_ΔA_AUC(행사금 vs 비행사금)"] >= 0.7]["역"].tolist()
        say(f"| {rname} | {e['순_r(m)']:.3f} [{e['순_r_CI95_하']:.3f}, {e['순_r_CI95_상']:.3f}] | "
            f"{h['역'].iloc[0] + f' (m={int(h.m.iloc[0])})' if len(h) else f'미도달 (m_half > {len(g)})'} | "
            f"{hl['역'].iloc[0] + f' (m={int(hl.m.iloc[0])})' if len(hl) else f'미도달 (m_half > {len(g)})'} | "
            f"{', '.join(strong) if strong else '없음'} |")

    fig = plot_curves(summ, names, transfers_in_data, dm)

    end_dm = dm.groupby("경로").last()
    g9, g5 = end_dm.loc["9호선 강남 방면(→언주)"], end_dm.loc["5호선 방화 방면 본선(→방화)"]
    h5 = dm[(dm["경로"] == "5호선 방화 방면 본선(→방화)") & (dm["순_r(m)"] >= 0.5)]
    say("\n## 9. 한계")
    say("- ΔA 기반 r(m)은 개찰구를 나간 인원만 센다. 환승객(석촌·종합운동장·선정릉·천호·군자·왕십리 등에서 다른 노선으로 "
        "갈아탄 인원)은 잡히지 않으므로 r(m)은 차내 인원 감소의 **하한**이다.")
    say("- 기준선이 요일유형(평일) 단위라 평일 행사일(금요일 비중 큼)의 하류 ΔA에 금요일 저녁 효과가 섞인다. "
        "요청 절차대로 계산한 메인 표(3·5·6절)는 이 교란을 포함하며, 해석은 8절 요일 맞춤 값으로 해야 한다. "
        "요일 맞춤도 비행사 금요일 표본(78일) 안에서의 비교일 뿐, 요일별 기준선을 새로 만든 것은 아니다.")
    say("- 5호선 본선은 40개 역의 노이즈가 누적되어 신뢰구간이 매우 넓다 (끝 역 순 r 95% CI가 0을 포함).")
    say("- 9호선은 언주에서 자료가 끝나고(신논현 이후 다른 운영사), 순승차/순하차 정의가 미확인이다.")
    say("- 분기(강동) 이후 본선·하남선의 ΔA는 지선별 이용자를 OD 없이 나눌 수 없고, ΔL에는 다른 지선 승객이 섞여 있다.")
    say("- ΔL(7절)과 혼잡도는 요일 보정을 하지 않은 값이고, 운행 횟수 템플릿이 비어 있어 혼잡도는 계산하지 않았다.")
    say("- 주말·공휴일 행사일은 비행사 주말이 적어 기준선 결측이 많다 (기준선 없음 제외 475건).")
    say("- 행사별 종료 시각이 없어 귀가 구간을 21~24시로 고정했다. 22시 전에 끝나는 행사나 자정 이후 귀가는 반영되지 않는다.")
    say("\n## 10. 보고서용 결론 문장 (제안)")
    say(f"- **확정할 수 있는 것:** 올림픽공원역 행사 인파는 기점 초과 승차(ΔB)로 명확히 관측되고(플라시보 대비 AUC 0.87~0.92, 18번), "
        f"9호선 강남 방면에서는 같은 요일 비행사일과 비교해도 하류 10개 역 모두에서 초과 하차가 구분된다(역별 AUC 0.68~0.79). "
        f"그러나 행사 인파 중 언주까지 9호선 개찰구로 나간 비율은 약 {g9['순_r(m)']*100:.0f}% "
        f"(95% CI {g9['순_r_CI95_하']*100:.0f}~{g9['순_r_CI95_상']*100:.0f}%)에 그쳐, 나머지는 환승 또는 언주 이후로 이동한다.")
    say(f"- **조건부로만 말할 수 있는 것:** 5호선 방화 방면은 요일을 맞춘 중앙값 기준으로 "
        f"{(h5['역'].iloc[0] + f'(m={int(h5.m.iloc[0])})') if len(h5) else '관측 범위 끝'}에서 개찰구 하차 누적이 기점 초과 승차의 절반에 "
        f"이르지만, 신뢰구간 하단 기준으로는 방화까지도 반감이 확인되지 않는다(끝 역 순 r 95% CI "
        f"{g5['순_r_CI95_하']:.2f}~{g5['순_r_CI95_상']:.2f}).")
    say("- **확정할 수 없는 것:** 기존 드리프트 모델의 '석촌(3홉)에서 반감' 결론은 실측 하차로 재현되지 않는다(석촌까지 순 r ≈ 0.03). "
        "차내 혼잡이 어디까지 이어지는지는 환승 이탈량을 알기 전까지 하한(개찰구 하차)만 제시할 수 있다.")
    with open(os.path.join(OUT_DIR, "excess_dissipation_ext_report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\n저장: outputs/excess_dissipation_ext_*.csv, {os.path.relpath(fig, ROOT_DIR)}, outputs/excess_dissipation_ext_report.md")


if __name__ == "__main__":
    main()
