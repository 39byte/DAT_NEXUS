# -*- coding: utf-8 -*-
"""
기준선 계산 공통 함수.

- symmetric: 13·15번과 같은 ±W일 대칭 창 (분석용. 미래 비행사일을 참조하므로 예측에는 쓰면 안 됨)
- past:      예측용. 그날 이전 W일(당일 제외)만 참조. 같은 요일유형(daytype)·비행사일·중앙값·MIN_REF는 동일
"""
import warnings

import numpy as np
import pandas as pd

W_WINDOW = 140
MIN_REF = 6


def baseline_and_excess(panel, cal, event_dates, station, kind="승차", mode="symmetric", W=W_WINDOW, min_ref=MIN_REF):
    g = panel[(panel.station == station) & (panel["kind"] == kind)]
    wide = g.pivot_table(index="date", columns="hour", values="n", aggfunc="sum").sort_index()
    dates, vals = wide.index, wide.to_numpy(float)
    dt = cal.set_index("date").loc[dates, "daytype"].to_numpy()
    dn = (dates - dates[0]).days.to_numpy()
    ok = ~np.asarray(dates.isin(event_dates))
    med = np.full_like(vals, np.nan)
    nref = np.zeros(len(dates), int)
    for i in range(len(dates)):
        if mode == "symmetric":
            win = np.abs(dn - dn[i]) <= W
        elif mode == "past":
            win = (dn < dn[i]) & (dn >= dn[i] - W)
        else:
            raise ValueError(mode)
        s = ok & (dt == dt[i]) & win
        s[i] = False
        if s.sum() < min_ref:
            continue
        med[i] = np.nanmedian(vals[s], axis=0)
        nref[i] = s.sum()
    out = pd.DataFrame({"date": np.repeat(dates, vals.shape[1]), "hour": np.tile(wide.columns, len(dates)),
                        "actual_n": vals.ravel(), "baseline_n": med.ravel(), "n_ref": np.repeat(nref, vals.shape[1])})
    out["excess"] = out["actual_n"] - out["baseline_n"]
    return out


# =============================================================
# 통일 기준선 (22b 이후 모든 스크립트가 쓰는 기준선)
# =============================================================
METHOD_DOW = "요일별"
METHOD_WIDE = "요일별(창 365일 확대)"
METHOD_CONTROL = "주말통합×대조군k"
METHOD_NONE = "기준선 없음"
W_WIDE = 365


def group_keys(cal, holidays_as_sunday=True):
    """비교 집단 키: 요일(0=월..6=일). holidays_as_sunday면 평일 공휴일을 일요일 집단(6)으로 묶는다."""
    c = cal.set_index("date")
    key = c["dow"].astype(int).copy()
    if holidays_as_sunday:
        key[(c["is_holiday"].astype(bool)) & (key < 5)] = 6
    return key


def holiday_eves(cal):
    c = cal.set_index("date")
    hol = c["is_holiday"].astype(bool)
    return (~hol) & (c["dow"].astype(int) < 5) & hol.shift(-1, fill_value=False)


def unified_baseline(panel, cal, event_dates, station, kind="승차", mode="past", control=None,
                     holidays_as_sunday=True, exclude_holiday_eve=True, W=W_WINDOW, W_wide=W_WIDE, min_ref=MIN_REF,
                     force_control=False, widen_groups=(5, 6), force_wide=False):
    """
    1) 같은 비교 집단(요일)의 비행사일, 과거 W일(mode='past', 예측용) 또는 ±W일(mode='symmetric', 분석용) 중앙값
    2) 주말 집단(토·일·공휴일)에서 참조일이 min_ref 미만이면 창을 W_wide일(과거 / ±)로 넓힘
    3) 그래도 부족하면: 같은 넓은 창의 주말 집단 전체(토+일+공휴일; 주말이 아닌 집단은 같은 요일) 비행사일 중앙값 × 대조군 보정계수 k
       k(날짜, 시간) = 대조군 당일 실적 / 같은 참조일들의 대조군 중앙값   (20번의 '기준선 × k' 형태)
    force_control=True면 주말에 1)·2)를 건너뛰고 3)만 쓴다 (보완 방식 검증용).
    force_wide=True면 확대 대상 집단에서 1)을 건너뛰고 2)만 쓴다 (창 확대 방식 검증용).
    widen_groups: 2)·3)을 적용할 비교 집단 (기본 토·일·공휴일). 금요일까지 넓히려면 (4, 5, 6).
    반환 컬럼: date, hour, actual_n, baseline_n, n_ref, baseline_method, excess
    """
    g = panel[(panel.station == station) & (panel["kind"] == kind)]
    wide = g.pivot_table(index="date", columns="hour", values="n", aggfunc="sum").sort_index()
    dates, vals = wide.index, wide.to_numpy(float)
    key = group_keys(cal, holidays_as_sunday).reindex(dates).to_numpy()
    ok = ~np.asarray(dates.isin(event_dates))
    if exclude_holiday_eve:
        ok &= ~holiday_eves(cal).reindex(dates).fillna(False).to_numpy(bool)
    dn = (dates - dates[0]).days.to_numpy()
    weekend = np.isin(key, widen_groups)
    ctrl = control.reindex(index=dates, columns=wide.columns).to_numpy(float) if control is not None else None

    def window(i, w):
        return ((dn < dn[i]) & (dn >= dn[i] - w)) if mode == "past" else (np.abs(dn - dn[i]) <= w)

    med = np.full_like(vals, np.nan)
    nref = np.zeros(len(dates), int)
    method = np.array([METHOD_NONE] * len(dates), dtype=object)
    for i in range(len(dates)):
        if force_wide and weekend[i]:
            s = ok & (key == key[i]) & window(i, W_wide)
            s[i] = False
            if s.sum() >= min_ref:
                med[i], nref[i], method[i] = np.nanmedian(vals[s], axis=0), s.sum(), METHOD_WIDE
            continue
        if not (force_control and weekend[i]):
            s = ok & (key == key[i]) & window(i, W)
            s[i] = False
            if s.sum() >= min_ref:
                med[i], nref[i], method[i] = np.nanmedian(vals[s], axis=0), s.sum(), METHOD_DOW
                continue
            if not weekend[i]:
                continue
            s = ok & (key == key[i]) & window(i, W_wide)
            s[i] = False
            if s.sum() >= min_ref:
                med[i], nref[i], method[i] = np.nanmedian(vals[s], axis=0), s.sum(), METHOD_WIDE
                continue
        if ctrl is None:
            continue
        pool = (key >= 5) if key[i] >= 5 else (key == key[i])   # 주말이면 토·일·공휴일 통합, 그 밖에는 같은 요일
        s = ok & pool & window(i, W_wide)
        s[i] = False
        if s.sum() >= min_ref:
            with warnings.catch_warnings():  # 대조군 자료가 없는 새벽 시간대는 NaN (의도된 결측)
                warnings.simplefilter("ignore", RuntimeWarning)
                k = ctrl[i] / np.nanmedian(ctrl[s], axis=0)
            med[i], nref[i], method[i] = np.nanmedian(vals[s], axis=0) * k, s.sum(), METHOD_CONTROL
    out = pd.DataFrame({"date": np.repeat(dates, vals.shape[1]), "hour": np.tile(wide.columns, len(dates)),
                        "actual_n": vals.ravel(), "baseline_n": med.ravel(), "n_ref": np.repeat(nref, vals.shape[1]),
                        "baseline_method": np.repeat(method, vals.shape[1])})
    out["excess"] = out["actual_n"] - out["baseline_n"]
    return out
