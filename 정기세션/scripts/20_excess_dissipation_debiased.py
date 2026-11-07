# -*- coding: utf-8 -*-
"""
20_excess_dissipation_debiased.py
NEXUS DETOUR: 초과 인파 소산 모델 — 요일 교란을 기준선 단계에서 제거한 개정판

19번에서 확인된 문제: 평일 행사일 93일 중 71일이 금요일인데 기준선은 daytype('평일')으로 월~금을 묶어,
금요일 저녁의 서울 전역 하차 증가가 하류 ΔA에 양(+)의 편향으로 들어갔다.

기준선 조합 (모든 계산을 네 조합으로 반복)
  ① 19번 기준선  : 같은 daytype, 비행사일, ±140일, 중앙값, MIN_REF=6
  ② 요일별       : 비교 집단을 같은 요일(calendar.dow)로. 공휴일 전날은 그 요일 집단에 포함 (1단계 (a))
  ③ 요일별 + 대조군 보정 : ② × 서울 전체 보정계수 k(날짜, 시간)
                    k = 대조군(1·2·3·4·6·7호선, 5·8·9호선 환승역 제외) 하차 합계 실제 / 같은 방식의 요일별 기준선
  ④ ③ + 공휴일 전날 처리 (b) : 공휴일 전날을 기준선 참조 집단과 플라시보 후보에서 뺌

추정
  - 구간 s, 평일 행사일 d:  ΔA(s,d) = α_s + β_s·ΔB(d) + ε   (Huber 강건회귀가 메인, OLS 병기)
    β_s = 행사 인파 중 그 구간에서 개찰구로 나간 비율, α_s = 행사 규모와 무관한 고정 편향
  - 누적 R(m) = 경로를 따라 β_s 누적. CI는 행사일 단위 부트스트랩(1,000회, seed 42), 구간 공동 재표본
  - 요일 맞춤 플라시보: 요일 d별로 실제 행사일 vs 같은 요일 비행사일을 비교해 실제 행사일 요일 비중으로 가중합

재사용: 19번 스크립트의 원자료 패널 구성·역명 정규화·경로 정의를 import 해서 그대로 쓴다.

실행 (정기세션/ 에서):  python scripts/20_excess_dissipation_debiased.py
"""
import glob
import importlib.util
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

_spec = importlib.util.spec_from_file_location("s19", os.path.join(ROOT_DIR, "scripts", "19_excess_dissipation_extended.py"))
s19 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(s19)

MIN_REF = 6
W_MAIN, W_ALT = 140, 182
CAP_PER_CAR = 160
COLOR_LINE9, COLOR_LINE5 = "#B07A12", "#6F4FA0"
SEED, N_BOOT, N_SPLIT = 42, 1000, 200
MIN_DELTA_B = 50
HOURS_NEEDED = [19, 20, 21, 22, 23, 24]          # 기준선 계산 시간대 (09번 19~23시, 귀가 구간 21~24시)
HB, HA9, HA5 = [21, 22, 23], [21, 22, 23], [21, 22, 23, 24]
COMBOS = ["① daytype", "② 요일별", "③ 요일별+대조군", "④ ③+공휴일전날(b)", "⑤ 민감도: ④의 k를 대조군 승차로"]
MAIN_CANDIDATES = COMBOS[:4]  # ⑤는 지시 외 민감도 → 메인 후보에서 제외
DOW_KR = {0: "월", 1: "화", 2: "수", 3: "목", 4: "금", 5: "토", 6: "일"}

ROUTES = s19.ROUTES
ORIGIN = s19.ORIGIN

# 5단계 구간 정의 (결과를 보기 전에 고정. 이름 → 노선 접미사 붙여 역번호로 변환)
SEGMENTS = {
    "9호선 강남 방면(→언주)": [["한성백제", "송파나루", "석촌"], ["석촌고분", "삼전", "종합운동장"],
                          ["봉은사", "삼성중앙", "선정릉", "언주"]],
    "9호선 반대 방면(→중앙보훈병원)": [["둔촌오륜", "중앙보훈병원"]],
    "5호선 방화 방면 본선(→방화)": [["둔촌동", "강동"], ["천호", "광나루", "아차산", "군자"],
                              ["장한평", "답십리", "마장", "왕십리"], ["행당", "신금호", "청구", "동대문역사문화공원"],
                              ["을지로4가", "종로3가", "광화문", "서대문"], ["충정로", "애오개", "공덕", "마포"],
                              ["여의나루", "여의도", "신길", "영등포시장", "영등포구청"], "양평~방화"],
    "5호선 하남 방면 지선(→하남검단산)": [["둔촌동", "강동"], ["길동", "굽은다리", "명일", "고덕", "상일동"], "강일~하남검단산"],
    "5호선 마천 방면(→마천)": [["방이", "오금", "개롱", "거여", "마천"]],
}
# 9호선 전 노선 역명 (대조군에서 9호선 환승역 제외용; 1~8호선 자료에 9호선 역이 없으므로 노선도 기준으로 명시)
LINE9_ALL = ["개화", "김포공항", "공항시장", "신방화", "마곡나루", "양천향교", "가양", "증미", "등촌", "염창", "신목동",
             "선유도", "당산", "국회의사당", "여의도", "샛강", "노량진", "노들", "흑석", "동작", "구반포", "신반포",
             "고속터미널", "사평", "신논현", "언주", "선정릉", "삼성중앙", "봉은사", "종합운동장", "삼전", "석촌고분",
             "석촌", "송파나루", "한성백제", "올림픽공원", "둔촌오륜", "중앙보훈병원"]
# 19번 직접 비교(행사 금 vs 비행사 금) 끝 역 순 r CI
D19_END_CI = {"9호선 강남 방면(→언주)": (0.069, 0.142), "9호선 반대 방면(→중앙보훈병원)": (-0.003, 0.017),
              "5호선 방화 방면 본선(→방화)": (-0.000, 1.520), "5호선 하남 방면 지선(→하남검단산)": (-0.072, 0.360),
              "5호선 마천 방면(→마천)": (0.011, 0.172)}


# =============================================================
# 0단계. 패널·달력·행사일
# =============================================================
def segment_codes(names):
    code_of = {v: k for k, v in names.items()}
    segs = {}
    for rname, sl in SEGMENTS.items():
        line, codes = ROUTES[rname]
        suf = "(9)" if line == "9호선" else "(5)"
        out = []
        for s in sl:
            if isinstance(s, str):  # "A~B" = 경로상 A부터 B까지
                a, b = s.split("~")
                i, j = codes.index(code_of[a + suf]), codes.index(code_of[b + suf])
                out.append(codes[i:j + 1])
            else:
                out.append([code_of[n + suf] for n in s])
        flat = [c for seg in out for c in seg]
        assert flat == codes[1:], f"{rname}: 구간이 경로와 일치하지 않음"
        segs[rname] = out
    return segs


def seg_label(names, seg):
    nm = [names[c].replace("(5)", "").replace("(9)", "") for c in seg]
    return nm[0] if len(nm) == 1 else (f"{nm[0]}~{nm[-1]}({len(nm)}역)")


def load_control(other_excl, kind="하차"):
    """대조군: 1·2·3·4·6·7호선 역 중 5·8·9호선 환승역 제외, 하차(또는 승차) 합계 (date × hour)."""
    out, kept, dropped = [], set(), set()
    for p in sorted(glob.glob(os.path.join(RAW_DIR, "sub_*.csv"))):
        df = pd.read_csv(p, encoding="cp949")
        df = df.rename(columns={"수송일자": "date", "날짜": "date", "승하차구분": "kind", "구분": "kind", "역명": "station_raw"})
        df = df[df["date"].astype(str).str.match(r"^\d{4}-\d{2}-\d{2}$")]
        df = df[df["호선"].isin(["1호선", "2호선", "3호선", "4호선", "6호선", "7호선"]) & (df["kind"] == kind)].copy()
        df["base"] = df["station_raw"].astype(str).str.split("(").str[0]
        drop = df["base"].isin(other_excl)
        dropped |= set(zip(df.loc[drop, "호선"], df.loc[drop, "base"]))
        df = df[~drop]
        kept |= set(zip(df["호선"], df["base"]))
        slots = [c for c in df.columns if s19.slot_hour(c) is not None
                 and c not in ("연번", "date", "호선", "station_raw", "역번호", "kind", "base")]
        m = df.melt(id_vars=["date"], value_vars=slots, var_name="slot", value_name="n")
        m["hour"] = m["slot"].map(s19.slot_hour)
        m["n"] = pd.to_numeric(m["n"], errors="coerce").fillna(0)
        out.append(m.groupby(["date", "hour"], as_index=False)["n"].sum())
    c = pd.concat(out)
    c["date"] = pd.to_datetime(c["date"])
    return c.pivot_table(index="date", columns="hour", values="n", aggfunc="sum"), kept, dropped


# =============================================================
# 1단계. 기준선 (15번 compute_station_baseline 일반화: 비교 집단 키·참조 제외일을 인자로)
# =============================================================
def baseline_matrix(wide, group_key, ref_ok, W):
    """wide: date × hour. group_key: 날짜별 비교 집단(daytype 또는 dow). ref_ok: 참조로 쓸 수 있는 날(비행사일 등)."""
    dates, vals = wide.index, wide.to_numpy(float)
    key = group_key.reindex(dates).to_numpy()
    ok = ref_ok.reindex(dates).fillna(False).to_numpy(bool)
    dn = (dates - dates[0]).days.to_numpy()
    med = np.full_like(vals, np.nan)
    nref = np.zeros(len(dates), int)
    for i in range(len(dates)):
        s = ok & (key == key[i]) & (np.abs(dn - dn[i]) <= W)
        s[i] = False
        if s.sum() < MIN_REF:
            continue
        med[i] = np.nanmedian(vals[s], axis=0)
        nref[i] = s.sum()
    return pd.DataFrame(med, index=dates, columns=wide.columns), pd.Series(nref, index=dates)


def station_wides(panel):
    p = panel[panel["hour"].isin(HOURS_NEEDED)]
    out = {}
    for (code, kind), g in p.groupby(["역번호", "kind"]):
        out[(code, kind)] = g.pivot_table(index="date", columns="hour", values="n", aggfunc="sum").sort_index()
    # 09번 검증용 올림픽공원 5+9 합산 역 (합산 시계열에 직접 기준선)
    out[("5+9", "승차")] = out[(ORIGIN["5호선"], "승차")].add(out[(ORIGIN["9호선"], "승차")], fill_value=0)
    return out


class Combo:
    """한 기준선 조합의 초과량: excess(code, kind) = actual − baseline × k."""

    def __init__(self, name, wides, base, k=None):
        self.name, self.ex = name, {}
        for key, w in wides.items():
            b = base[key]
            if k is not None:
                b = b * k.reindex(index=b.index, columns=b.columns)
            self.ex[key] = w - b

    def window(self, code, kind, hours, dates):
        e = self.ex.get((code, kind))
        if e is None or any(h not in e.columns for h in hours):
            return pd.Series(np.nan, index=dates)
        return e.reindex(dates)[hours].sum(axis=1, min_count=len(hours))


# =============================================================
# 회귀·부트스트랩 도구
# =============================================================
def ols(x, y):
    X = np.column_stack([np.ones_like(x), x])
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    return coef  # (α, β)


def huber(x, y, c=1.345, iters=50):
    a, b = ols(x, y)
    for _ in range(iters):
        r = y - a - b * x
        s = np.median(np.abs(r - np.median(r))) / 0.6745
        if s <= 0:
            break
        w = np.minimum(1.0, c / np.maximum(np.abs(r / s), 1e-12))
        W = np.sqrt(w)
        X = np.column_stack([W, W * x])
        (a2, b2), *_ = np.linalg.lstsq(X, W * y, rcond=None)
        if abs(a2 - a) < 1e-8 and abs(b2 - b) < 1e-10:
            a, b = a2, b2
            break
        a, b = a2, b2
    return np.array([a, b])


def boot_p(samples, null=0.0):
    samples = np.asarray(samples)
    return min(1.0, 2 * min((samples <= null).mean(), (samples >= null).mean()))


def holm(pvals):
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        adj[i] = running
    return adj


def auc(pos, neg):
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    pos, neg = pos[~np.isnan(pos)], neg[~np.isnan(neg)]
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    r = pd.Series(np.concatenate([pos, neg])).rank().to_numpy()
    return (r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


# =============================================================
# main
# =============================================================
def main():
    lines = []
    say = lambda s="": (print(s), lines.append(s))
    differs = []  # 요청과 다르게 처리한 부분
    say("# 20_excess_dissipation_debiased 실행 보고")

    # ---------------- 0단계
    p9 = s19.load_line9_all()
    p5, other_names = s19.load_line5_all()
    panel = pd.concat([p5, p9], ignore_index=True)
    names = panel.drop_duplicates("역번호").set_index("역번호")["station"].to_dict()
    segs = segment_codes(names)
    cal = pd.read_csv(os.path.join(PROC_DIR, "calendar.csv"), parse_dates=["date"]).set_index("date")
    ev_all = pd.read_csv(os.path.join(PROC_DIR, "events_all.csv"), parse_dates=["date"])
    ev_park = pd.read_csv(os.path.join(PROC_DIR, "events_park.csv"), parse_dates=["date"])
    A, P = set(ev_all["date"]), set(ev_park["date"])
    event_dates = pd.DatetimeIndex(sorted(A | P))
    is_event = pd.Series(cal.index.isin(event_dates), index=cal.index)
    hol = cal["is_holiday"].astype(bool)
    hol_eve = (~hol) & (cal["daytype"] == "평일") & hol.shift(-1, fill_value=False)
    weekday = cal["daytype"] == "평일"

    say("\n## 1. 요일 편중과 기준선 표본")
    say(f"- 행사일: events_all {len(A)}일, events_park {len(P)}일, 교집합 {len(A & P)}일, park에만 {len(P - A)}일 "
        f"→ 합집합 {len(event_dates)}일 (events_park는 events_all에 모두 포함)")
    wd_all = cal[weekday]
    wd_ev = cal[weekday & is_event]
    dist = pd.DataFrame({"평일 행사일": wd_ev["dow"].value_counts(), "전체 평일": wd_all["dow"].value_counts()}).fillna(0)
    dist["행사일 비중(%)"] = dist["평일 행사일"] / dist["평일 행사일"].sum() * 100
    dist["전체 평일 비중(%)"] = dist["전체 평일"] / dist["전체 평일"].sum() * 100
    say("| 요일 | 평일 행사일 | 비중 | 전체 평일 | 비중 |")
    say("|---|---|---|---|---|")
    for d, r in dist.sort_index().iterrows():
        say(f"| {DOW_KR[d]} | {int(r['평일 행사일'])} | {r['행사일 비중(%)']:.1f}% | {int(r['전체 평일'])} | {r['전체 평일 비중(%)']:.1f}% |")
    say(f"- 공휴일 전날(다음 날이 공휴일인 평일): {int(hol_eve.sum())}일, 그중 행사일 {int((hol_eve & is_event).sum())}일")

    # ---------------- 1·2단계: 기준선
    wides = station_wides(panel)
    excl5 = {s for l, s in other_names if l in ("5호선", "8호선")}
    ctrl_w, ctrl_kept, ctrl_dropped = load_control(excl5 | set(LINE9_ALL))
    ctrl_w = ctrl_w[[h for h in HOURS_NEEDED if h in ctrl_w.columns]]
    ctrl_wb, _, _ = load_control(excl5 | set(LINE9_ALL), kind="승차")
    ctrl_wb = ctrl_wb[[h for h in HOURS_NEEDED if h in ctrl_wb.columns]]

    ref_a = ~is_event                       # (a) 공휴일 전날 포함
    ref_b = (~is_event) & (~hol_eve)        # (b) 공휴일 전날 제외
    dt_key, dow_key = cal["daytype"], cal["dow"]

    def build(key, ref, W):
        base, nref = {}, {}
        for k_, w in wides.items():
            base[k_], nref[k_] = baseline_matrix(w, key, ref, W)
        return base, nref

    print("[1단계] 기준선 계산 중 (daytype / 요일별 (a) / 요일별 (b))...")
    base_dt, _ = build(dt_key, ref_a, W_MAIN)
    base_da, nref_da = build(dow_key, ref_a, W_MAIN)
    base_dbb, _ = build(dow_key, ref_b, W_MAIN)

    # 표본 부족 현황: 평일 행사일 저녁(21~24시) 역·시간 셀 중 기준선 결측 비율
    def nan_share(base, dates):
        tot = miss = 0
        for (code, kind), b in base.items():
            if code == "5+9":
                continue
            hh = [h for h in (HA5 if code // 100 == 25 else HA9) if h in b.columns]
            x = b.reindex(dates)[hh]
            tot += x.size
            miss += int(x.isna().sum().sum())
        return miss, tot
    ev_wd_dates = pd.DatetimeIndex(sorted(wd_ev.index[wd_ev.index.isin(panel["date"].unique())]))
    m_dt, t_dt = nan_share(base_dt, ev_wd_dates)
    m_da, t_da = nan_share(base_da, ev_wd_dates)
    m_db, t_db = nan_share(base_dbb, ev_wd_dates)
    say(f"- 기준선 결측(MIN_REF 미만) — 평일 행사일 × 역 × 귀가 구간 시간 셀: daytype {m_dt}/{t_dt}, "
        f"요일별(a) {m_da}/{t_da} ({m_da/t_da*100:.2f}%), 요일별(b) {m_db}/{t_db} ({m_db/t_db*100:.2f}%)")
    W_USED = W_MAIN
    if max(m_da, m_db) / t_da > 0.01:
        W_USED = W_ALT
        say(f"- 결측이 1%를 넘어 요일별 기준선 창을 ±{W_ALT}일로 넓혀 다시 계산함")
        base_da, nref_da = build(dow_key, ref_a, W_ALT)
        base_dbb, _ = build(dow_key, ref_b, W_ALT)
    else:
        say(f"- 결측이 1% 이하라 창은 ±{W_MAIN}일 유지 (±{W_ALT}일 대안 불필요)")
    nref_fri = pd.concat([v.reindex(ev_wd_dates) for k_, v in nref_da.items() if k_[0] != "5+9"], axis=1).min(axis=1)
    say(f"- 요일별(a) 참조일 수(평일 행사일, 역 중 최소): 중앙값 {nref_fri.median():.0f}일, 최소 {nref_fri.min():.0f}일")

    # 대조군 보정계수
    say("\n### 대조군 (서울 전체 변동)")
    say(f"- 대조군 역: 1·2·3·4·6·7호선 중 {len(ctrl_kept)}개 (호선×역). 5·8·9호선 환승역으로 제외한 {len(ctrl_dropped)}개: "
        + ", ".join(f"{b}({l.replace('호선', '')})" for l, b in sorted(ctrl_dropped)))
    cb_a, _ = baseline_matrix(ctrl_w, dow_key, ref_a, W_USED)
    cb_b, _ = baseline_matrix(ctrl_w, dow_key, ref_b, W_USED)
    k_a, k_b = ctrl_w / cb_a, ctrl_w / cb_b
    cbb_b, _ = baseline_matrix(ctrl_wb, dow_key, ref_b, W_USED)
    k_board_b = ctrl_wb / cbb_b
    kk = k_a[[21, 22, 23, 24]].mean(axis=1)
    fri = cal["dow"] == 4
    kev = kk[kk.index.isin(ev_wd_dates)]
    knon = kk[kk.index.isin(cal[weekday & ~is_event].index)]
    kev_f, knon_f = kev[fri.reindex(kev.index)], knon[fri.reindex(knon.index)]
    say(f"- 보정계수 k (21~24시 평균): 평일 행사일 중앙값 {kev.median():.4f} (금 {kev_f.median():.4f}), "
        f"행사 없는 평일 {knon.median():.4f} (금 {knon_f.median():.4f}). 행사일−비행사일 차이(금요일끼리) "
        f"{(kev_f.median() - knon_f.median()) * 100:+.2f}%p")
    ex_al = (ctrl_w - cb_b)[[21, 22, 23, 24]].sum(axis=1)
    ex_bo = (ctrl_wb - cbb_b)[[21, 22, 23, 24]].sum(axis=1)
    evf = ev_wd_dates[fri.reindex(ev_wd_dates).to_numpy(bool)]
    nonf = cal[weekday & ~is_event & fri].index
    say(f"- 이 차이가 행사 인파인지 확인: 대조군 21~24시 초과량(요일별 기준선), 행사 금요일 vs 행사 없는 금요일 중앙값 — "
        f"하차 {ex_al.reindex(evf).median():+,.0f} vs {ex_al.reindex(nonf).median():+,.0f}명, "
        f"승차 {ex_bo.reindex(evf).median():+,.0f} vs {ex_bo.reindex(nonf).median():+,.0f}명 "
        f"(대조군 하차 총량 금요일 중앙값 {ctrl_w.reindex(nonf)[[21, 22, 23, 24]].sum(axis=1).median():,.0f}명)")
    say("  → 행사 인파는 환승 시 개찰구를 지나지 않아 대조군 **승차**를 늘릴 수 없는데도 승차 초과가 하차 초과와 비슷하다. "
        "즉 k 상승의 대부분은 행사가 있는 금요일에 서울 전체 이동량이 실제로 많았던 것(보정 대상이 맞음)이고, "
        "하차−승차 차이만큼만 행사 인파가 대조군 역에서 내린 몫(과보정 가능분)으로 볼 수 있다. "
        "이 과보정 크기를 재기 위해 k를 대조군 승차로 만든 조합 ⑤를 민감도로 추가했다.")

    combos = {
        COMBOS[0]: Combo(COMBOS[0], wides, base_dt),
        COMBOS[1]: Combo(COMBOS[1], wides, base_da),
        COMBOS[2]: Combo(COMBOS[2], wides, base_da, k_a),
        COMBOS[3]: Combo(COMBOS[3], wides, base_dbb, k_b),
        COMBOS[4]: Combo(COMBOS[4], wides, base_dbb, k_board_b),
    }
    ref_of = {COMBOS[0]: ref_a, COMBOS[1]: ref_a, COMBOS[2]: ref_a, COMBOS[3]: ref_b, COMBOS[4]: ref_b}

    # ---------------- 3단계: 기점 ΔB
    say("\n## 2. 기점 ΔB 재검증 (평일 행사일, 21~23시 합계, 클리핑 없음)")
    real_wd = ev_wd_dates
    dB = {c: {l: combos[c].window(ORIGIN[l], "승차", HB, real_wd) for l in ORIGIN} for c in COMBOS}
    dB_all = dB
    rows_bc = []
    for c in COMBOS:
        for l in ORIGIN:
            s = dB[c][l]
            fr = s[fri.reindex(s.index)]
            rows_bc.append({"조합": c, "항목": f"기점 ΔB {l}", "평일행사일_중앙값": s.median(), "금요일_중앙값": fr.median(),
                            "①대비_중앙값차": s.median() - dB[COMBOS[0]][l].median(), "행사일수": int(s.notna().sum())})
    # 09번 지표: 5+9 합산 역, 19~23시
    for c in COMBOS:
        e = combos[c].window("5+9", "승차", [19, 20, 21, 22, 23], real_wd)
        rows_bc.append({"조합": c, "항목": "09번 지표: 5+9 저녁(19~23시) 초과 승차", "평일행사일_중앙값": e.median(),
                        "금요일_중앙값": e[fri.reindex(e.index)].median(),
                        "①대비_중앙값차": np.nan, "행사일수": int(e.notna().sum())})
    bc = pd.DataFrame(rows_bc)
    for _, r in bc.iterrows():
        say(f"- {r['조합']} · {r['항목']}: 중앙값 {r['평일행사일_중앙값']:+,.0f}명 (금요일 {r['금요일_중앙값']:+,.0f}) "
            + ("" if pd.isna(r["①대비_중앙값차"]) else f"①대비 {r['①대비_중앙값차']:+,.0f}명") + f", n={r['행사일수']}")
    v09 = bc[(bc["조합"] == COMBOS[0]) & bc["항목"].str.startswith("09번")]["평일행사일_중앙값"].iloc[0]
    say(f"- 재현 확인: 조합 ①의 09번 지표 {v09:+,.0f}명 (README·09번 보고값 +5,930명)")

    # scale_total
    sc = ev_all.groupby("date")["scale_total"].agg(lambda s: s.sum(min_count=1))
    sc_partial = ev_all.groupby("date")["scale_total"].apply(lambda s: s.isna().any() and s.notna().any())
    main_c = COMBOS[3]
    dB59 = dB[main_c]["5호선"] + dB[main_c]["9호선"]
    sdf = pd.DataFrame({"ΔB_5+9": dB59, "scale_total": sc.reindex(dB59.index), "일부결측": sc_partial.reindex(dB59.index)})
    sv = sdf.dropna(subset=["ΔB_5+9", "scale_total"])
    say("\n## 3. ΔB와 scale_total (평일 행사일, 조합 ④, ΔB = 5·9호선 기점 합)")
    say(f"- scale_total 결측: 행사 {ev_all['scale_total'].isna().sum()}/{len(ev_all)}건 → 평일 행사일 중 관객 수가 있는 날 "
        f"{len(sv)}/{len(dB59.dropna())}일 (같은 날 여러 행사는 합산, 일부 행사만 값이 있는 날 {int(sv['일부결측'].sum())}일)")
    say(f"- 상관: Pearson {sv['ΔB_5+9'].corr(sv['scale_total']):.3f}, Spearman "
        f"{sv['ΔB_5+9'].rank().corr(sv['scale_total'].rank()):.3f}")
    ratio = sv["ΔB_5+9"] / sv["scale_total"]
    say(f"- ΔB / scale_total: 중앙값 {ratio.median():.3f}, IQR [{ratio.quantile(.25):.3f}, {ratio.quantile(.75):.3f}], "
        f"최소 {ratio.min():.3f}, 최대 {ratio.max():.3f}")
    over = sv[sv["ΔB_5+9"] > sv["scale_total"]]
    names_ev = ev_all.groupby("date")["event_name"].apply(lambda s: " / ".join(s.unique())[:40])
    say(f"- ΔB > scale_total인 날 {len(over)}일" + (": " + "; ".join(
        f"{d.date()} ΔB {r['ΔB_5+9']:,.0f} > 관객 {r['scale_total']:,.0f} ({names_ev.get(d, '')})" for d, r in over.iterrows())
        if len(over) else ""))

    # ---------------- 4~6단계 계산 함수
    dow = cal["dow"]
    w_real = dist["평일 행사일"] / dist["평일 행사일"].sum()

    def seg_values(combo, rname, dates):
        line, _ = ROUTES[rname]
        ha = HA9 if line == "9호선" else HA5
        b = combo.window(ORIGIN[line], "승차", HB, dates)
        segA = pd.concat({i: pd.concat([combo.window(c, "하차", ha, dates) for c in seg], axis=1).sum(axis=1, min_count=len(seg))
                          for i, seg in enumerate(segs[rname])}, axis=1)
        segB = pd.concat({i: pd.concat([combo.window(c, "승차", HB, dates) for c in seg], axis=1).sum(axis=1, min_count=len(seg))
                          for i, seg in enumerate(segs[rname])}, axis=1)
        return b, segA, segB

    def station_values(combo, rname, dates):
        line, codes = ROUTES[rname]
        ha = HA9 if line == "9호선" else HA5
        return pd.concat({c: combo.window(c, "하차", ha, dates) for c in codes[1:]}, axis=1)

    def placebo_pool(c, exclude_adjacent=False):
        ref = ref_of[c]
        cand = cal[weekday & ref].index
        if exclude_adjacent:
            adj = set(event_dates + pd.Timedelta(days=1)) | set(event_dates - pd.Timedelta(days=1))
            cand = cand[~cand.isin(adj)]
        return pd.DatetimeIndex(sorted(cand[cand.isin(panel["date"].unique())]))

    def weighted_stats(real_vals, plac_vals, real_dates, plac_dates, rng):
        """요일별 (실제 평균 − 플라시보 평균)을 실제 행사일 요일 비중으로 가중합. 부트스트랩은 요일 안에서 재표본."""
        rd, pdw = dow.reindex(real_dates).to_numpy(), dow.reindex(plac_dates).to_numpy()
        diff_pt = pm_pt = 0.0
        diffs_b = np.zeros(N_BOOT)
        pm_b = np.zeros(N_BOOT)
        aucs, wsum = 0.0, 0.0
        for d in range(5):
            wd_ = w_real.get(d, 0)
            r_ = real_vals[rd == d]
            p_ = plac_vals[pdw == d]
            r_, p_ = r_[~np.isnan(r_)], p_[~np.isnan(p_)]
            if wd_ == 0 or len(r_) == 0 or len(p_) == 0:
                continue
            diff_pt += wd_ * (r_.mean() - p_.mean())
            pm_pt += wd_ * p_.mean()
            ir = rng.integers(0, len(r_), (N_BOOT, len(r_)))
            ip = rng.integers(0, len(p_), (N_BOOT, len(p_)))
            diffs_b += wd_ * (r_[ir].mean(axis=1) - p_[ip].mean(axis=1))
            pm_b += wd_ * p_[ip].mean(axis=1)
            aucs += wd_ * auc(r_, p_)
            wsum += wd_
        return {"diff": diff_pt, "diff_lo": np.percentile(diffs_b, 2.5), "diff_hi": np.percentile(diffs_b, 97.5),
                "diff_p": boot_p(diffs_b), "plac_mean": pm_pt, "plac_lo": np.percentile(pm_b, 2.5),
                "plac_hi": np.percentile(pm_b, 97.5), "auc": aucs / wsum if wsum else np.nan}

    # ---------------- 4·6·7단계: 조합별 계산
    reg_rows, plac_rows, acc_rows, cumR_store, boot_store = [], [], [], {}, {}
    plac_tbl_rows = []
    for c in COMBOS:
        rng = np.random.default_rng(SEED)
        combo = combos[c]
        pool = placebo_pool(c)
        pool_noadj = placebo_pool(c, exclude_adjacent=True)
        real_c = real_wd
        if c in (COMBOS[3], COMBOS[4]):  # (b): 공휴일 전날 행사일도 분석에서 제외 (기준선 비교 집단과 일관)
            real_c = real_c[~hol_eve.reindex(real_c).to_numpy(bool)]
        # 요일별 표본 수
        for d in range(5):
            nr = int((dow.reindex(real_c) == d).sum())
            plac_tbl_rows.append({"조합": c, "요일": DOW_KR[d], "실제_행사일수": nr,
                                  "플라시보_후보수": int((dow.reindex(pool) == d).sum()),
                                  "플라시보_후보수(행사 전후일 제외)": int((dow.reindex(pool_noadj) == d).sum()),
                                  "행사일<5": nr < 5})
        for rname in ROUTES:
            b, A_, B_ = seg_values(combo, rname, real_c)
            _, Ap, _ = seg_values(combo, rname, pool)
            _, Apn, _ = seg_values(combo, rname, pool_noadj)
            stA = station_values(combo, rname, real_c)
            stP = station_values(combo, rname, pool)
            ok = b.notna() & A_.notna().all(axis=1)
            x, Y = b[ok].to_numpy(), A_[ok].to_numpy()
            n = len(x)
            # 회귀 (공동 부트스트랩)
            coef_h = np.array([huber(x, Y[:, i]) for i in range(Y.shape[1])])
            coef_o = np.array([ols(x, Y[:, i]) for i in range(Y.shape[1])])
            idx = rng.integers(0, n, (N_BOOT, n))
            bh = np.array([[huber(x[ii], Y[ii, i]) for i in range(Y.shape[1])] for ii in idx])  # boot × seg × 2
            bo = np.array([[ols(x[ii], Y[ii, i]) for i in range(Y.shape[1])] for ii in idx])
            boot_store[(c, rname)] = (bh, coef_h, x, Y, b[ok].index)
            cum_h = np.cumsum(bh[:, :, 1], axis=1)
            cum_pt = np.cumsum(coef_h[:, 1])
            cum_lo, cum_hi = np.percentile(cum_h, 2.5, axis=0), np.percentile(cum_h, 97.5, axis=0)
            # 19번 방식 비율 r 중앙값 (새 기준선)
            okr = ok & (b >= MIN_DELTA_B)
            r_med = (A_[okr].cumsum(axis=1).div(b[okr], axis=0)).median().to_numpy()
            # 대형 행사 / IV
            scd = sc.reindex(b[ok].index).to_numpy()
            has = ~np.isnan(scd)
            big = has & (scd >= np.nanmedian(scd)) if has.sum() else has
            fs = None
            if has.sum() >= 10:
                xs, ss = x[has], scd[has]
                Xs = np.column_stack([np.ones_like(ss), ss])
                g1, *_ = np.linalg.lstsq(Xs, xs, rcond=None)
                resid = xs - Xs @ g1
                se = np.sqrt(resid @ resid / (len(xs) - 2) / ((ss - ss.mean()) ** 2).sum())
                fs = (g1[1] / se) ** 2
            for i, seg in enumerate(segs[rname]):
                sv_ = Y[:, i]
                ws = weighted_stats(A_[i].to_numpy(), Ap[i].to_numpy(), real_c, pool, rng)
                wsn = weighted_stats(A_[i].to_numpy(), Apn[i].to_numpy(), real_c, pool_noadj, rng)
                iv = np.nan
                if fs is not None:
                    ys = sv_[has]
                    iv = np.cov(ys, scd[has])[0, 1] / np.cov(x[has], scd[has])[0, 1]
                big_b = huber(x[big], sv_[big])[1] if big.sum() >= 8 else np.nan
                reg_rows.append({
                    "조합": c, "경로": rname, "구간번호": i + 1, "구간": seg_label(names, seg), "행사일수": n,
                    "β_Huber": coef_h[i, 1], "β_CI95_하": np.percentile(bh[:, i, 1], 2.5), "β_CI95_상": np.percentile(bh[:, i, 1], 97.5),
                    "β_p": boot_p(bh[:, i, 1]),
                    "α_Huber": coef_h[i, 0], "α_CI95_하": np.percentile(bh[:, i, 0], 2.5), "α_CI95_상": np.percentile(bh[:, i, 0], 97.5),
                    "β_OLS": coef_o[i, 1], "β_OLS_CI95_하": np.percentile(bo[:, i, 1], 2.5), "β_OLS_CI95_상": np.percentile(bo[:, i, 1], 97.5),
                    "α_OLS": coef_o[i, 0],
                    "누적R": cum_pt[i], "누적R_CI95_하": cum_lo[i], "누적R_CI95_상": cum_hi[i],
                    "19번방식_r중앙값(새기준선)": r_med[i],
                    "β_대형행사(scale 상위절반)": big_b, "β_IV(scale_total)": iv, "IV_1단계F": fs,
                    "플라시보차_가중": ws["diff"], "플라시보차_CI95_하": ws["diff_lo"], "플라시보차_CI95_상": ws["diff_hi"],
                    "플라시보차_p": ws["diff_p"], "AUC_구간(요일맞춤)": ws["auc"],
                    "플라시보차_행사전후일제외": wsn["diff"],
                    "실제_ΔA평균": np.nanmean(sv_)})
                plac_rows.append({"조합": c, "경로": rname, "구간": seg_label(names, seg),
                                  "플라시보_ΔA평균(요일가중)": ws["plac_mean"], "CI95_하": ws["plac_lo"], "CI95_상": ws["plac_hi"],
                                  "플라시보_ΔA평균(행사전후일 제외)": wsn["plac_mean"],
                                  "플라시보_ΔA_2.5%": np.nanpercentile(Ap[i], 2.5), "플라시보_ΔA_97.5%": np.nanpercentile(Ap[i], 97.5),
                                  "실제_ΔA평균": np.nanmean(sv_)})
            # 역 단위 AUC (보조)
            for cc in stA.columns:
                ws = weighted_stats(stA[cc].to_numpy(), stP[cc].to_numpy(), real_c, pool, rng)
                acc_rows.append({"조합": c, "경로": rname, "역": names[cc], "AUC_역(요일맞춤)": ws["auc"],
                                 "플라시보차_가중": ws["diff"], "CI95_하": ws["diff_lo"], "CI95_상": ws["diff_hi"]})
    reg = pd.DataFrame(reg_rows)
    plac = pd.DataFrame(plac_rows)
    st_auc = pd.DataFrame(acc_rows)
    ptbl = pd.DataFrame(plac_tbl_rows)

    # 19번 방식 무작위 평일 플라시보 (조합 ①) — 비교
    nonev_wd = cal[weekday & ~is_event].index
    nonev_wd = nonev_wd[nonev_wd.isin(panel["date"].unique())]
    rand200 = pd.DatetimeIndex(sorted(pd.Series(nonev_wd.to_numpy()).sample(200, random_state=SEED)))
    r19 = []
    for rname in ROUTES:
        _, Ar, _ = seg_values(combos[COMBOS[0]], rname, rand200)
        for i, seg in enumerate(segs[rname]):
            r19.append({"조합": "19번 방식(① 기준선, 평일 무작위 200일)", "경로": rname, "구간": seg_label(names, seg),
                        "플라시보_ΔA평균(요일가중)": Ar[i].mean(), "CI95_하": np.nan, "CI95_상": np.nan,
                        "플라시보_ΔA_2.5%": Ar[i].quantile(.025), "플라시보_ΔA_97.5%": Ar[i].quantile(.975)})
    plac = pd.concat([plac, pd.DataFrame(r19)], ignore_index=True)

    # Holm 보정 + 신호 판정 (조합별, 모든 경로·구간 동시)
    reg["β_p_Holm"] = np.nan
    reg["플라시보차_p_Holm"] = np.nan
    for c in COMBOS:
        m = reg["조합"] == c
        reg.loc[m, "β_p_Holm"] = holm(reg.loc[m, "β_p"].to_numpy())
        reg.loc[m, "플라시보차_p_Holm"] = holm(reg.loc[m, "플라시보차_p"].to_numpy())
    a_ = (reg["β_CI95_하"] > 0) | (reg["β_CI95_상"] < 0)
    b_ = (reg["플라시보차_CI95_하"] > 0) | (reg["플라시보차_CI95_상"] < 0)
    reg["신호판정"] = np.where(a_ & b_, "신호 있음", np.where(a_ | b_, "약한 신호", "신호 없음"))
    ah, bh_ = reg["β_p_Holm"] < 0.05, reg["플라시보차_p_Holm"] < 0.05
    reg["신호판정_Holm"] = np.where(ah & bh_, "신호 있음", np.where(ah | bh_, "약한 신호", "신호 없음"))
    pl = plac[plac["조합"].isin(COMBOS)]
    reg = reg.merge(pl[["조합", "경로", "구간", "플라시보_ΔA_2.5%", "플라시보_ΔA_97.5%"]], on=["조합", "경로", "구간"], how="left")
    reg["참고_플라시보범위밖"] = (reg["실제_ΔA평균"] < reg["플라시보_ΔA_2.5%"]) | (reg["실제_ΔA평균"] > reg["플라시보_ΔA_97.5%"])

    # ---------------- 7단계 판정
    checks = []
    for c in COMBOS:
        g = reg[reg["조합"] == c]
        pg = plac[plac["조합"] == c]
        n_bias_p = int(((pg["CI95_하"] <= 0) & (pg["CI95_상"] >= 0)).sum())
        n_bias_a = int(((g["α_CI95_하"] <= 0) & (g["α_CI95_상"] >= 0)).sum())
        checks.append({"조합": c, "판정항목": "(1) 편향: 플라시보 ΔA 평균 CI가 0 포함", "결과": f"{n_bias_p}/{len(pg)} 구간",
                       "통과": n_bias_p == len(pg)})
        checks.append({"조합": c, "판정항목": "(1) 편향: 회귀 α CI가 0 포함", "결과": f"{n_bias_a}/{len(g)} 구간",
                       "통과": n_bias_a == len(g)})
        # (2) 물리적 정합성: 노선별 β 합 (공통 구간 한 번)
        for line, parts in [("9호선", [("9호선 강남 방면(→언주)", None), ("9호선 반대 방면(→중앙보훈병원)", None)]),
                            ("5호선", [("5호선 방화 방면 본선(→방화)", None), ("5호선 하남 방면 지선(→하남검단산)", 1),
                                       ("5호선 마천 방면(→마천)", None)])]:
            # 노선 공통 행사일로 다시 공동 부트스트랩
            dates_l = None
            for rname, _ in parts:
                d_ = boot_store[(c, rname)][4]
                dates_l = d_ if dates_l is None else dates_l.intersection(d_)
            rng = np.random.default_rng(SEED)
            xs, cols = None, []
            for rname, skip in parts:
                _, _, x_, Y_, d_ = boot_store[(c, rname)]
                sel = np.isin(d_, dates_l)
                xs = x_[sel]
                Ysel = Y_[sel][:, (skip or 0):]
                cols.append(Ysel)
            Yl = np.column_stack(cols)
            pt = sum(huber(xs, Yl[:, i])[1] for i in range(Yl.shape[1]))
            idx = rng.integers(0, len(xs), (N_BOOT, len(xs)))
            bs = np.array([sum(huber(xs[ii], Yl[ii, i])[1] for i in range(Yl.shape[1])) for ii in idx])
            lo, hi = np.percentile(bs, [2.5, 97.5])
            checks.append({"조합": c, "판정항목": f"(2) 물리적 정합성: {line} 하류 전체 β 합의 CI 하단 ≤ 1",
                           "결과": f"{pt:.3f} [{lo:.3f}, {hi:.3f}] (n={len(xs)})", "통과": lo <= 1})
        # (3) 신호
        for rname in ROUTES:
            gg = g[g["경로"] == rname]
            sig = gg[gg["신호판정"] == "신호 있음"]
            sigh = gg[gg["신호판정_Holm"] == "신호 있음"]
            checks.append({"조합": c, "판정항목": f"(3) 신호: {rname} 신호 있는 마지막 구간 (보정 전 / Holm)",
                           "결과": f"{sig['구간'].iloc[-1] if len(sig) else '없음'} / {sigh['구간'].iloc[-1] if len(sigh) else '없음'}"
                                   f" ({len(sig)}/{len(gg)} 구간, Holm {len(sigh)}/{len(gg)})", "통과": np.nan})
        # (4) 재현성: 반분 200회
        rng = np.random.default_rng(SEED)
        cors = []
        for _ in range(N_SPLIT):
            h1, h2 = [], []
            for rname in ROUTES:
                _, _, x_, Y_, _ = boot_store[(c, rname)]
                perm = rng.permutation(len(x_))
                a1, a2 = perm[:len(x_) // 2], perm[len(x_) // 2:]
                h1 += [huber(x_[a1], Y_[a1, i])[1] for i in range(Y_.shape[1])]
                h2 += [huber(x_[a2], Y_[a2, i])[1] for i in range(Y_.shape[1])]
            cors.append(np.corrcoef(h1, h2)[0, 1])
        checks.append({"조합": c, "판정항목": "(4) 재현성: 반분 200회 구간별 β 상관 평균", "결과": f"{np.mean(cors):.3f}",
                       "통과": np.mean(cors) >= 0.5})
        yb = {}
        for yr in [2023, 2024, 2025]:
            v = []
            for rname in ROUTES:
                _, _, x_, Y_, d_ = boot_store[(c, rname)]
                s_ = d_.year == yr
                v += [huber(x_[s_], Y_[s_, i])[1] if s_.sum() >= 8 else np.nan for i in range(Y_.shape[1])]
            yb[yr] = np.array(v)
        yc = [np.corrcoef(yb[a], yb[b])[0, 1] for a, b in [(2023, 2024), (2023, 2025), (2024, 2025)]
              if np.isfinite(yb[a]).all() and np.isfinite(yb[b]).all()]
        checks.append({"조합": c, "판정항목": "(4) 재현성: 연도별 구간 β 상관 (23-24, 23-25, 24-25)",
                       "결과": ", ".join(f"{v:.2f}" for v in yc) if yc else "표본 부족", "통과": (min(yc) >= 0.5) if yc else np.nan})
        # (5) 정밀도
        for rname in ROUTES:
            e = g[g["경로"] == rname].iloc[-1]
            w_new = e["누적R_CI95_상"] - e["누적R_CI95_하"]
            lo19, hi19 = D19_END_CI[rname]
            checks.append({"조합": c, "판정항목": f"(5) 정밀도: {rname} 끝 누적 R CI 폭 (19번 직접 비교 대비)",
                           "결과": f"{e['누적R']:.3f} [{e['누적R_CI95_하']:.3f}, {e['누적R_CI95_상']:.3f}], 폭 {w_new:.3f} "
                                   f"vs 19번 {hi19 - lo19:.3f} ({(w_new / (hi19 - lo19) - 1) * 100:+.0f}%)",
                           "통과": w_new < (hi19 - lo19)})
    acc = pd.DataFrame(checks)

    # (6) 19번 직접 비교와 일치 (금요일 행사일)
    d19 = pd.read_csv(os.path.join(OUT_DIR, "excess_dissipation_ext_dow_check.csv"), encoding="utf-8-sig")
    fri_ev = pd.DatetimeIndex([d for d in real_wd if dow[d] == 4])
    agree = []
    for c in COMBOS:
        for rname in ROUTES:
            b, A_, _ = seg_values(combos[c], rname, fri_ev)
            ok = (b >= MIN_DELTA_B) & A_.notna().all(axis=1)
            cumA = A_[ok].cumsum(axis=1).median()
            for i, seg in enumerate(segs[rname]):
                end_name = names[seg[-1]]
                v19 = d19[(d19["경로"] == rname) & (d19["역"] == end_name)]
                rnew = cumA.iloc[i] / b[ok].median()
                agree.append({"조합": c, "경로": rname, "구간": seg_label(names, seg), "끝역": end_name,
                              "금요일_누적r(중앙값 누적ΔA/중앙값 ΔB)": rnew,
                              "19번_직접비교_순r": v19["순_r(m)"].iloc[0] if len(v19) else np.nan,
                              "19번_CI95_하": v19["순_r_CI95_하"].iloc[0] if len(v19) else np.nan,
                              "19번_CI95_상": v19["순_r_CI95_상"].iloc[0] if len(v19) else np.nan})
    agree = pd.DataFrame(agree)
    agree["19번 CI 안"] = (agree.iloc[:, 4] >= agree["19번_CI95_하"]) & (agree.iloc[:, 4] <= agree["19번_CI95_상"])
    for c in COMBOS:
        g = agree[agree["조합"] == c]
        acc.loc[len(acc)] = {"조합": c, "판정항목": "(6) 19번 직접 비교와 일치: 금요일 누적 r이 19번 CI 안인 구간",
                             "결과": f"{int(g['19번 CI 안'].sum())}/{len(g)}", "통과": g["19번 CI 안"].mean() >= 0.8}
    fri_ref19 = set(d for d in cal[weekday & ~cal.index.isin(pd.DatetimeIndex(ev_all["date"].unique()))].index if dow[d] == 4)
    fri_ref19 &= set(panel["date"].unique())
    fri_pool4 = set(d for d in placebo_pool(COMBOS[3]) if dow[d] == 4)
    overlap_note = (f"19번 직접 비교 비행사 금요일 {len(fri_ref19)}일 vs 이번 플라시보 금요일(조합 ④) {len(fri_pool4)}일, "
                    f"겹침 {len(fri_ref19 & fri_pool4)}일")

    # 메인 조합 선택: 통과 항목 수 → 동률이면 ④ 우선
    score = acc.dropna(subset=["통과"]).groupby("조합")["통과"].sum()
    main_combo = max(MAIN_CANDIDATES, key=lambda c: (score.get(c, 0), COMBOS.index(c)))
    d34 = reg[reg["조합"].isin([COMBOS[2], COMBOS[3]])].pivot_table(index=["경로", "구간번호"], columns="조합", values="β_Huber")
    d34_max = (d34[COMBOS[2]] - d34[COMBOS[3]]).abs().max()

    # ---------------- 저장 (1)
    bseg = reg.groupby(["조합", "경로", "구간"], sort=False)["실제_ΔA평균"].first().reset_index()
    bseg["항목"] = "구간 ΔA 평균: " + bseg["경로"] + " " + bseg["구간"]
    pd.concat([bc, bseg.rename(columns={"실제_ΔA평균": "평일행사일_평균"})[["조합", "항목", "평일행사일_평균"]]],
              ignore_index=True).to_csv(os.path.join(OUT_DIR, "debiased_baseline_comparison.csv"), index=False, encoding="utf-8-sig")
    reg.to_csv(os.path.join(OUT_DIR, "debiased_regression.csv"), index=False, encoding="utf-8-sig")
    with open(os.path.join(OUT_DIR, "debiased_placebo.csv"), "w", encoding="utf-8-sig", newline="") as f:
        f.write("# [A] 요일별 실제 행사일·플라시보 표본 수\n")
        ptbl.to_csv(f, index=False)
        f.write("\n# [B] 구간별 플라시보 ΔA 분포 (요일 맞춤 가중 평균, 19번 무작위 방식 비교 포함)\n")
        plac.to_csv(f, index=False)
        f.write("\n# [C] 역 단위 요일 맞춤 AUC·플라시보 차\n")
        st_auc.to_csv(f, index=False)
    acc.to_csv(os.path.join(OUT_DIR, "debiased_accuracy_checks.csv"), index=False, encoding="utf-8-sig")
    agree.to_csv(os.path.join(OUT_DIR, "debiased_vs_19_direct.csv"), index=False, encoding="utf-8-sig")

    # ---------------- 보고 (4~6)
    say("\n## 4. 요일 맞춤 플라시보 표본 (요일별)")
    say("| 조합 | 요일 | 실제 행사일 | 플라시보 후보 | 후보(행사 전후일 제외) |")
    say("|---|---|---|---|---|")
    for _, r in ptbl.iterrows():
        say(f"| {r['조합']} | {r['요일']}{' ⚠️<5' if r['행사일<5'] else ''} | {r['실제_행사일수']} | {r['플라시보_후보수']} | "
            f"{r['플라시보_후보수(행사 전후일 제외)']} |")
    say("- 플라시보 구간별 ΔA 평균 (0 근처여야 함) — 조합별 절대값 중앙값: " + "; ".join(
        f"{c} {plac[plac['조합'] == c]['플라시보_ΔA평균(요일가중)'].abs().median():.1f}명"
        for c in list(COMBOS) + ["19번 방식(① 기준선, 평일 무작위 200일)"]))

    say("\n## 5. 정확도 판정표 (7단계)")
    say("| 조합 | 항목 | 결과 | 통과 |")
    say("|---|---|---|---|")
    for _, r in acc.iterrows():
        mark = "—" if pd.isna(r["통과"]) else ("통과" if r["통과"] else "**미통과**")
        say(f"| {r['조합']} | {r['판정항목']} | {r['결과']} | {mark} |")
    say(f"- (6) 금요일 목록 겹침: {overlap_note}")
    say(f"- 공휴일 전날 처리: ③(a) vs ④(b) 구간 β 최대 차이 {d34_max:.4f}")
    say(f"- **메인 조합: {main_combo}** — 판정 통과 수 " + ", ".join(f"{c} {int(score.get(c, 0))}" for c in COMBOS)
        + ". 동률이면 요일·대조군·공휴일 전날을 모두 처리한 ④를 우선. (⑤는 지시 외 민감도라 후보에서 제외)")
    # 편향의 실제 크기 (R 단위 환산)
    say("- 편향의 실제 크기 (R 단위 환산: 값 ÷ 해당 노선 기점 ΔB 중앙값):")
    for c in COMBOS:
        g = reg[reg["조합"] == c]
        pg = plac[plac["조합"] == c]
        dBm = {l: dB_all[c][l].median() for l in ORIGIN}
        lab = lambda r: "9호선" if r.startswith("9") else "5호선"
        pr = (pg["플라시보_ΔA평균(요일가중)"] / pg["경로"].map(lambda r: dBm[lab(r)])).abs()
        ar = g.groupby("경로").apply(lambda x: x["α_Huber"].sum() / dBm[lab(x.name)], include_groups=False)
        say(f"  - {c}: 플라시보 구간 ΔA 평균 |R 환산| 최대 {pr.max():.4f}, 중앙값 {pr.median():.4f}; 경로별 α 합 R 환산 "
            + ", ".join(f"{r.split(' ')[0]} {r.split(' ')[1]} {v:+.3f}" for r, v in ar.items()))

    m = reg[reg["조합"] == main_combo]
    say(f"\n## 6. 메인 조합({main_combo}) 경로별 누적 R (Huber, 평일 행사일)")
    say("| 경로 | 구간 | β [95% CI] | α [95% CI] | 누적 R [95% CI] | 신호 (Holm) | 19번 방식 r 중앙값 |")
    say("|---|---|---|---|---|---|---|")
    for _, r in m.iterrows():
        say(f"| {r['경로']} | {r['구간']} | {r['β_Huber']:.3f} [{r['β_CI95_하']:.3f}, {r['β_CI95_상']:.3f}] | "
            f"{r['α_Huber']:+.0f} [{r['α_CI95_하']:+.0f}, {r['α_CI95_상']:+.0f}] | {r['누적R']:.3f} [{r['누적R_CI95_하']:.3f}, "
            f"{r['누적R_CI95_상']:.3f}] | {r['신호판정']} ({r['신호판정_Holm']}) | {r['19번방식_r중앙값(새기준선)']:.3f} |")
    say("")
    for rname, g in m.groupby("경로", sort=False):
        nseg = len(g)
        hit = g[g["누적R"] >= 0.5]
        hitl = g[g["누적R_CI95_하"] >= 0.5]
        fmt = lambda h: f"{h['구간'].iloc[0]} (구간 {int(h['구간번호'].iloc[0])})" if len(h) else f"관측 범위 내 반감 미도달 (> {nseg}구간)"
        sig = g[g["신호판정_Holm"] == "신호 있음"]
        say(f"- {rname}: m_half(점추정) {fmt(hit)} / m_half(CI 하단) {fmt(hitl)} / 신호(Holm) 마지막 구간: "
            f"{sig['구간'].iloc[-1] if len(sig) else '없음'}")
    say("\n### 민감도 (메인 조합)")
    for rname, g in m.groupby("경로", sort=False):
        say(f"- {rname}: β 합 Huber {g['β_Huber'].sum():.3f} / OLS {g['β_OLS'].sum():.3f} / 대형 행사 {g['β_대형행사(scale 상위절반)'].sum():.3f} / "
            f"IV {g['β_IV(scale_total)'].sum():.3f} (1단계 F={g['IV_1단계F'].iloc[0]:.1f}"
            f"{' ← F<10, IV 신뢰 어려움' if g['IV_1단계F'].iloc[0] < 10 else ''}) / 행사 전후일 제외 플라시보 차 합 "
            f"{g['플라시보차_행사전후일제외'].sum():,.0f}명 (메인 {g['플라시보차_가중'].sum():,.0f}명)")

    # ---------------- 8단계 ΔL
    ll_rows = []
    for rname in ROUTES:
        for lab, hb_, ha_div in [("귀가구간(시간당 평균)", HB, 3), ("22시", [22], 1)]:
            line, _ = ROUTES[rname]
            ha = ([22] if lab == "22시" else (HA9 if line == "9호선" else HA5))
            b = combos[main_combo].window(ORIGIN[line], "승차", hb_, real_wd)
            Bs = pd.concat({i: pd.concat([combos[main_combo].window(c, "승차", hb_, real_wd) for c in seg], axis=1).sum(axis=1)
                            for i, seg in enumerate(segs[rname])}, axis=1)
            As = pd.concat({i: pd.concat([combos[main_combo].window(c, "하차", ha, real_wd) for c in seg], axis=1).sum(axis=1)
                            for i, seg in enumerate(segs[rname])}, axis=1)
            ok = b >= MIN_DELTA_B
            L = (b[ok].to_numpy()[:, None] + Bs[ok].cumsum(axis=1).to_numpy() - As[ok].cumsum(axis=1).to_numpy()) / ha_div
            ll_rows.append({"경로": rname, "구간": "기점", "구분": lab, "ΔL_중앙값(명/시)": np.median(b[ok]) / ha_div})
            for i, seg in enumerate(segs[rname]):
                ll_rows.append({"경로": rname, "구간": seg_label(names, seg), "구간끝역": names[seg[-1]], "구분": lab,
                                "ΔL_중앙값(명/시)": np.median(L[:, i]), "ΔL_Q1": np.percentile(L[:, i], 25),
                                "ΔL_Q3": np.percentile(L[:, i], 75), "행사일수": int(ok.sum())})
    ll = pd.DataFrame(ll_rows)
    l19 = pd.read_csv(os.path.join(OUT_DIR, "excess_dissipation_ext_link_load.csv"), encoding="utf-8-sig")
    l19 = l19.assign(구분=l19["구간"].map({"귀가구간(21~24시)": "귀가구간(시간당 평균)", "22시만": "22시"}))
    ll = ll.merge(l19[["경로", "역", "구분", "ΔL_중앙값(명/시)"]].rename(columns={"역": "구간끝역", "ΔL_중앙값(명/시)": "19번_ΔL_중앙값"}),
                  on=["경로", "구간끝역", "구분"], how="left")
    tmpl = s19.ensure_headway_template()
    filled = not pd.DataFrame(tmpl)[["시간당_운행횟수", "편성_칸수"]].apply(pd.to_numeric, errors="coerce").isna().any().any()
    ll.to_csv(os.path.join(OUT_DIR, "debiased_link_load.csv"), index=False, encoding="utf-8-sig")
    say(f"\n## 7. 링크별 초과 부하 ΔL (메인 조합, 평일 행사일 중앙값, 드리프트 보정 없음)")
    for rname, g in ll[ll["구분"] == "귀가구간(시간당 평균)"].groupby("경로", sort=False):
        say(f"- {rname}: " + ", ".join(f"{r['구간']} {r['ΔL_중앙값(명/시)']:.0f}"
                                       + (f"(19번 {r['19번_ΔL_중앙값']:.0f})" if pd.notna(r.get('19번_ΔL_중앙값')) else "")
                                       for _, r in g.iterrows()) + " 명/시")
    say("- ΔL에는 반대 방향으로 탄 인원이 섞여 있다 (ΔB가 양방향 승차). 강동 이후 본선·하남선에는 다른 지선 승객도 섞여 있다.")
    say("- 혼잡도(%): " + ("템플릿이 채워져 있음 — 별도 계산 필요" if filled else "**운행 횟수 입력 필요** (headways_template.csv 비어 있음)"))

    # ---------------- 차트
    plot_cumR(reg, main_combo, segs, names, d19)
    plot_bias(dist, reg, plac)

    # ---------------- 보고 (6~9)
    e = lambda rname: m[m["경로"] == rname].iloc[-1]
    g9, g5 = e("9호선 강남 방면(→언주)"), e("5호선 방화 방면 본선(→방화)")
    say("\n## 8. 19번 대비 바뀐 것과 유지된 것")
    say(f"- 9호선 강남 방면 언주까지: 19번 직접 비교 0.113 [0.069, 0.142] → 이번 {g9['누적R']:.3f} "
        f"[{g9['누적R_CI95_하']:.3f}, {g9['누적R_CI95_상']:.3f}]")
    say(f"- 5호선 방화 방면 방화까지: 19번 0.719 [0.000, 1.520] → 이번 {g5['누적R']:.3f} "
        f"[{g5['누적R_CI95_하']:.3f}, {g5['누적R_CI95_상']:.3f}] (CI 폭 1.520 → {g5['누적R_CI95_상'] - g5['누적R_CI95_하']:.3f})")
    say("\n## 9. 남은 한계")
    say("- r·R은 개찰구를 나간 인원만 센다. 환승으로 다른 노선에 옮겨 탄 인원은 잡히지 않으므로 차내 인원 감소의 **하한**이다. "
        "환승 분석은 이번 범위 밖(다른 팀원 담당)이다.")
    say("- ΔB는 양방향 승차다. 방면별 β는 '행사 인파 전체 중 그 구간에서 나간 비율'이지, 그 방면 열차 승객 중 비율이 아니다.")
    m5 = reg[reg["조합"] == COMBOS[4]]
    say("- 대조군 보정계수 k는 하차 합계로 만들어 승차·하차 기준선에 같이 곱했다. 행사 인파 일부가 대조군 역에서 내리면 k가 "
        "커져 ΔA가 작아진다(보수적). 승차 기준 k(⑤)로 바꾸면 경로 끝 누적 R: " + ", ".join(
        f"{r.split(' ')[0]} {r.split(' ')[1]} {g['누적R'].iloc[-1]:.3f}" for r, g in m5.groupby("경로", sort=False))
        + " → 메인 대비 차이가 과보정 크기의 추정치.")
    say("- 평일 행사일의 월·화·수는 각 5일 미만이라 요일 맞춤 가중에서 사실상 금·목요일이 결과를 결정한다.")
    say("- scale_total은 행사의 절반 이상이 결측이라 IV·대형 행사 민감도는 표본이 작다.")
    say("- 9호선은 언주 이후 자료가 없고, 순승차/순하차 정의는 여전히 미확인이다.")
    say("\n## 10. 요청과 다르게 처리한 부분")
    differs += [
        "회귀 메인은 Huber(누적 R·m_half·신호 판정 기준), OLS는 병기. 지시에 메인 지정이 없어 이상치에 강한 쪽을 택함.",
        "대조군 보정계수(하차 합계 기준)를 승차 기준선(ΔB)에도 같이 곱함. 지시의 '1단계 기준선 × 보정계수'를 승하차 모두에 적용한 것.",
        "조합 ④에서는 공휴일 전날 행사일도 분석 대상에서 뺌 (기준선 비교 집단에서 빠진 날을 실제 행사일로만 남기면 비교 기준이 달라짐).",
        "회귀는 ΔB<50인 행사일도 포함 (나눗셈이 없어 분모 불안정 문제가 없음). 19번 방식 비율 r 비교에서만 ΔB≥50 적용.",
        "(6) 단순 추정치 비교값은 19번과 같은 정의(중앙값 누적 ΔA / 중앙값 ΔB, 금요일 행사일)로 계산. 19번 값은 "
        "비행사 금요일 대비 차이이고 이번 값은 기준선 대비라 정의가 완전히 같지는 않음.",
        "판정 통과 기준 중 지시에 수치가 없는 항목은 이렇게 정함: (4) 반분·연도 상관 ≥ 0.5, (6) 19번 CI 안 구간 비율 ≥ 80%.",
        "9호선 환승역 제외 목록은 1~8호선 자료에 9호선이 없어서 노선도 기준 역명 목록(LINE9_ALL)으로 지정함.",
        "조합 ⑤(④에서 대조군 k를 승차 합계로 계산)를 민감도로 추가함. 지시된 ①~④는 그대로 두고 메인 선택 후보에서도 뺐음. "
        "이유: 하차 기준 k가 행사 인파(환승 후 대조군 역 하차)를 일부 흡수해 β를 깎을 수 있어, 그 크기를 재기 위함.",
        "(4) 재현성 판정은 참고 지표로 해석함: ①처럼 체계적 편향이 있으면 두 절반에 같은 편향이 들어가 상관이 높게 나올 수 있어, "
        "재현성 통과가 정확성을 뜻하지 않음.",
    ]
    for d_ in differs:
        say(f"- {d_}")
    say("\n## 11. 보고서용 결론 문장 (제안)")
    sig9 = m[(m["경로"] == "9호선 강남 방면(→언주)") & (m["신호판정_Holm"] == "신호 있음")]
    say(f"- **확정할 수 있는 것:** 요일별 기준선과 서울 전체 대조군 보정을 적용해도 9호선 강남 방면 행사 인파 중 언주까지 "
        f"개찰구로 나간 비율은 {g9['누적R']*100:.0f}% (95% CI {g9['누적R_CI95_하']*100:.0f}~{g9['누적R_CI95_상']*100:.0f}%)이며, "
        f"신호는 {sig9['구간'].iloc[-1] if len(sig9) else '어느 구간에서도'}까지 다중검정 보정 후에도 유지된다. "
        "석촌(3홉)에서 반감한다는 기존 결론은 성립하지 않는다.")
    endR = lambda c, r: reg[(reg["조합"] == c) & (reg["경로"] == r)]["누적R"].iloc[-1]
    r5 = {c: endR(c, "5호선 방화 방면 본선(→방화)") for c in COMBOS[1:]}
    r9 = {c: endR(c, "9호선 강남 방면(→언주)") for c in COMBOS[1:]}
    say(f"- 9호선 강남 방면 언주까지 누적 R은 요일 보정 조합 사이에서 {min(r9.values()):.3f}~{max(r9.values()):.3f} "
        f"(②만 서울 전체 변동 미보정이라 높음: {r9[COMBOS[1]]:.3f}); 대조군 보정 ③④⑤에서는 "
        f"{min(r9[c] for c in COMBOS[2:]):.3f}~{max(r9[c] for c in COMBOS[2:]):.3f}로 거의 같다.")
    say(f"- **조건부로만 말할 수 있는 것:** 5호선 방화 방면의 방화까지 누적 비율은 메인 {g5['누적R']:.2f} "
        f"[{g5['누적R_CI95_하']:.2f}, {g5['누적R_CI95_상']:.2f}]이지만, 대조군 보정 방식에 따라 "
        f"{min(r5.values()):.2f}(④)~{max(r5.values()):.2f}(②)로 크게 달라진다(⑤ 승차 기준 k {r5[COMBOS[4]]:.2f}). "
        "CI 하단 기준으로는 어느 조합에서도 방화까지 반감이 확인되지 않지만(②는 점추정이 0.5를 넘지만 CI가 0을 포함), 5호선의 크기 자체는 보정 방식에 대한 가정 없이는 특정할 수 없다.")
    say("- **확정할 수 없는 것:** 차내 혼잡이 실제로 어디까지 이어지는지는 환승 이탈량을 반영해야 하며, 여기 값은 개찰구 기준 하한이다.")

    with open(os.path.join(OUT_DIR, "debiased_report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n저장: outputs/debiased_*.csv, outputs/figures/debiased_*.png, outputs/debiased_report.md")


# =============================================================
# 차트
# =============================================================
def _mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Malgun Gothic", "Noto Sans CJK KR", "AppleGothic", "sans-serif"]  # 15번 규격
    plt.rcParams["axes.unicode_minus"] = False
    return plt


INK, MUTED, GRID, SURF = "#0b0b0b", "#52514e", "#e6e5e0", "#fcfcfb"


def _style(ax, title):
    ax.set_facecolor(SURF)
    ax.set_title(title, loc="left", fontsize=10.5, color=INK)
    ax.grid(axis="y", color=GRID, linewidth=0.6, zorder=0)
    for s in ["top", "right", "left"]:
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=8, length=0)


def plot_cumR(reg, main_combo, segs, names, d19):
    plt = _mpl()
    fig, axes = plt.subplots(2, 3, figsize=(18, 10), facecolor=SURF)
    axes = axes.ravel()
    m = reg[reg["조합"] == main_combo]
    for ax, rname in zip(axes, ROUTES):
        line = ROUTES[rname][0]
        color = COLOR_LINE9 if line == "9호선" else COLOR_LINE5
        g = m[m["경로"] == rname]
        x = np.arange(len(g) + 1)
        R = np.concatenate([[0], g["누적R"]])
        lo = np.concatenate([[0], g["누적R_CI95_하"]])
        hi = np.concatenate([[0], g["누적R_CI95_상"]])
        ax.fill_between(x, lo, hi, color=color, alpha=0.22, linewidth=0, zorder=1, label="이번 누적 R 95% CI (부트스트랩)")
        ax.plot(x, R, color=color, marker="o", markersize=5, linewidth=2.2, zorder=3, label=f"이번 누적 R ({main_combo}, Huber)")
        ends = [names[seg[-1]] for seg in segs[rname]]
        d = d19[d19["경로"] == rname].set_index("역")
        y19 = [0] + [d.loc[e, "순_r(m)"] if e in d.index else np.nan for e in ends]
        ax.plot(x, y19, color=INK, linestyle="--", marker="s", markersize=4, linewidth=1.4, zorder=4,
                label="19번 직접 비교 (행사 금 vs 비행사 금)")
        ax.axhline(0.5, color=MUTED, linewidth=0.8, linestyle=":")
        ax.axhline(0, color=GRID, linewidth=0.8)
        ax.set_xticks(x, ["기점"] + [seg_label(names, s) for s in segs[rname]], rotation=35, ha="right", fontsize=7.5, color=INK)
        _style(ax, rname)
        ax.set_ylabel("누적 R = Σβ", color=MUTED, fontsize=8.5)
    axes[0].legend(frameon=False, fontsize=8, loc="upper left", labelcolor=INK)
    axes[-1].axis("off")
    fig.suptitle("경로별 누적 R (구간 β 누적, 평일 행사일 귀가 구간) — 요일별 기준선 + 대조군 보정", x=0.01, ha="left",
                 fontsize=13, color=INK)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(os.path.join(FIG_DIR, "debiased_cumulative_R.png"), dpi=150, facecolor=SURF)
    plt.close(fig)


def plot_bias(dist, reg, plac):
    plt = _mpl()
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.2), facecolor=SURF)
    ax = axes[0]
    d = dist.sort_index()
    xx = np.arange(len(d))
    ax.bar(xx - 0.2, d["행사일 비중(%)"], width=0.38, color=COLOR_LINE5, label="평일 행사일", zorder=2)
    ax.bar(xx + 0.2, d["전체 평일 비중(%)"], width=0.38, color=MUTED, alpha=0.55, label="전체 평일", zorder=2)
    for i, v in enumerate(d["행사일 비중(%)"]):
        ax.text(i - 0.2, v + 1, f"{v:.0f}%", ha="center", fontsize=8, color=MUTED)
    ax.set_xticks(xx, [DOW_KR[i] for i in d.index], color=INK)
    ax.set_ylabel("비중 (%)", color=MUTED, fontsize=9)
    _style(ax, "요일 분포: 평일 행사일 vs 전체 평일")
    ax.legend(frameon=False, fontsize=8.5, labelcolor=INK)

    shades = {COMBOS[0]: "#c9c7c0", COMBOS[1]: "#9a978d", COMBOS[2]: "#6b6960", COMBOS[3]: INK, COMBOS[4]: COLOR_LINE5}
    for ax, col, lo, hi, title, src in [
        (axes[1], "α_Huber", "α_CI95_하", "α_CI95_상", "회귀 절편 α (고정 편향, 명) — 0이어야 함", reg),
        (axes[2], "플라시보_ΔA평균(요일가중)", "CI95_하", "CI95_상", "요일 맞춤 플라시보 구간 ΔA 평균 (명) — 0이어야 함",
         plac[plac["조합"].isin(COMBOS)])]:
        keys = src.drop_duplicates(["경로", "구간"])[["경로", "구간"]].reset_index(drop=True)
        for j, c in enumerate(COMBOS):
            s = src[src["조합"] == c].reset_index(drop=True)
            y = np.arange(len(s)) + (j - 2) * 0.16
            ax.errorbar(s[col], y, xerr=[s[col] - s[lo], s[hi] - s[col]], fmt="o", markersize=3.5, color=shades[c],
                        ecolor=shades[c], elinewidth=1, capsize=0, label=c, zorder=3)
        ax.axvline(0, color=MUTED, linewidth=0.9, linestyle=":")
        ax.set_yticks(np.arange(len(keys)), [f"{r.경로.split(' ')[0]} {r.구간}" for r in keys.itertuples()], fontsize=6.8, color=INK)
        ax.invert_yaxis()
        _style(ax, title)
        ax.grid(axis="x", color=GRID, linewidth=0.6)
    axes[2].legend(frameon=False, fontsize=8, loc="lower right", labelcolor=INK)
    fig.suptitle("편향 진단 — 기준선 조합별", x=0.01, ha="left", fontsize=13, color=INK)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(os.path.join(FIG_DIR, "debiased_bias_diagnostics.png"), dpi=150, facecolor=SURF)
    plt.close(fig)


if __name__ == "__main__":
    main()
