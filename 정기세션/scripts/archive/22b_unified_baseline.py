# -*- coding: utf-8 -*-
"""
22b_unified_baseline.py — 기준선 통일 (23번 이후 모든 스크립트가 common/baselines.unified_baseline 사용)

규칙
  1) 같은 요일 비행사일 중앙값. 예측용 = 과거 140일, 분석용 = ±140일. MIN_REF = 6
  2) 주말(토·일·공휴일)에서 참조일이 6일 미만이면 창을 과거 365일(분석용 ±365일)로 넓힘
  3) 그래도 부족하면 넓은 창의 주말 전체 비행사일 중앙값 × 대조군 보정계수 k (20번 방식)
  어떤 방식으로 만들었는지 baseline_method 컬럼에 남긴다.

검증
  - 공휴일 처리·공휴일 전날 제외를 끄면 평일 행사일 기점 ΔB가 20번 조합 ② 값과 같은지
  - 보완 방식 3)을, 요일별 기준선이 있는 주말 행사일에 강제로 적용해 두 기준선의 저녁 합계 차이를 잼

실행 (프로젝트 루트에서):  python 정기세션/scripts/22b_unified_baseline.py
산출물: outputs/22b_report.md, outputs/22b_baseline_coverage.csv
"""
import os
import sys
import time

import numpy as np
import pandas as pd

T0 = time.time()
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from common.baselines import (METHOD_CONTROL, METHOD_DOW, METHOD_NONE, METHOD_WIDE,  # noqa: E402
                              baseline_and_excess, unified_baseline)
from common.control import control_series  # noqa: E402

RAW = os.path.join(ROOT, "data")
PROC = os.path.join(RAW, "processed")
OUT = os.path.join(ROOT, "outputs")
STATION = "올림픽공원(5+9)"
EVENING = [18, 19, 20, 21, 22, 23]       # '기준선이 정의된 행사일' = 18~23시가 모두 정의된 날
METHODS = [METHOD_DOW, METHOD_WIDE, METHOD_CONTROL, METHOD_NONE]
REF20_COMBO2 = {"올림픽공원(9)": 3994, "올림픽공원(5)": 1639}   # 20번 조합 ② 평일 행사일 기점 ΔB(21~23시) 중앙값


def defined_days(b, dates):
    x = b[b["date"].isin(dates) & b["hour"].isin(EVENING)]
    return x.groupby("date")["baseline_n"].apply(lambda s: s.notna().all())


def main():
    lines = []
    say = lambda s="": (print(s), lines.append(s))
    panel = pd.read_parquet(os.path.join(PROC, "panel_all_v2.parquet"))
    cal = pd.read_csv(os.path.join(PROC, "calendar.csv"), parse_dates=["date"])
    ev_all = pd.read_csv(os.path.join(PROC, "events_all.csv"), parse_dates=["date"])
    ev_park = pd.read_csv(os.path.join(PROC, "events_park.csv"), parse_dates=["date"])
    event_dates = pd.DatetimeIndex(sorted(set(ev_all["date"]) | set(ev_park["date"])))
    ctrl, kept, dropped = control_series(RAW, kind="하차")
    c = cal.set_index("date")
    ev_days = pd.DatetimeIndex([d for d in event_dates if d in c.index])
    group = c.loc[ev_days, "daytype"]

    # ---- 검증 1: 20번 조합 ② 재현
    say("## 1. 검증: 20번 조합 ② 재현 (공휴일 일요일 묶기·공휴일 전날 제외를 끈 분석용 대칭 창)")
    wd_ev = ev_days[(c.loc[ev_days, "daytype"] == "평일").to_numpy()]
    for st, ref in REF20_COMBO2.items():
        b = unified_baseline(panel, cal, event_dates, st, "승차", mode="symmetric", control=ctrl,
                             holidays_as_sunday=False, exclude_holiday_eve=False)
        dB = b[b["date"].isin(wd_ev) & b["hour"].isin([21, 22, 23])].groupby("date")["excess"].sum(min_count=3)
        say(f"- {st}: 평일 행사일 기점 ΔB 중앙값 {dB.median():+,.0f}명 (20번 조합 ② {ref:+,}명) → "
            + ("일치" if round(dB.median()) == ref else "**불일치**"))

    # ---- 통일 기준선 (기본 설정) 커버리지
    rows = []
    say("\n## 2. 기준선 커버리지 — 올림픽공원(5+9) 승차, 18~23시가 모두 정의된 행사일")
    say(f"- 대조군: 1·2·3·4·6·7호선 {len(kept)}개 (호선×역), 5·8·9호선 환승역 {len(dropped)}개 제외 (20번과 같은 정의), 하차 합계")
    say("| 용도 | 요일유형 | 행사일 | 기존(daytype, 140일) | 통일: 요일별 | +창 365일 | +대조군 k | 여전히 없음 |")
    say("|---|---|---|---|---|---|---|---|")
    for mode, lab in [("past", "예측용(과거 창)"), ("symmetric", "분석용(대칭 창)")]:
        old = baseline_and_excess(panel, cal, event_dates, STATION, "승차", mode=mode)
        new = unified_baseline(panel, cal, event_dates, STATION, "승차", mode=mode, control=ctrl)
        od = defined_days(old, ev_days)
        nd = defined_days(new, ev_days)
        meth = new.drop_duplicates("date").set_index("date")["baseline_method"].reindex(ev_days)
        meth = meth.where(nd.reindex(ev_days).fillna(False), METHOD_NONE)
        for d in ev_days:
            rows.append({"용도": lab, "date": d.date(), "요일유형": group[d], "요일": int(c.loc[d, "dow"]),
                         "공휴일": bool(c.loc[d, "is_holiday"]), "기존_daytype_140일_정의": bool(od.get(d, False)),
                         "baseline_method": meth[d]})
        for gname in ["평일", "토", "일·공휴일", "전체"]:
            sel = ev_days if gname == "전체" else ev_days[(group == gname).to_numpy()]
            mm = meth[sel].value_counts()
            say(f"| {lab} | {gname} | {len(sel)} | {int(od.reindex(sel).fillna(False).sum())} | "
                + " | ".join(str(int(mm.get(m, 0))) for m in METHODS) + " |")
    cov = pd.DataFrame(rows)
    cov.to_csv(os.path.join(OUT, "22b_baseline_coverage.csv"), index=False, encoding="utf-8-sig")
    for lab in ["예측용(과거 창)", "분석용(대칭 창)"]:
        x = cov[cov["용도"] == lab]
        rec = int((~x["기존_daytype_140일_정의"] & (x["baseline_method"] != METHOD_NONE)).sum())
        lost = int((x["기존_daytype_140일_정의"] & (x["baseline_method"] == METHOD_NONE)).sum())
        say(f"- {lab}: 기존 기준선이 없던 행사일 중 **{rec}일 복구**, 기존에는 있었는데 통일 기준선에서 없어진 날 {lost}일")

    # ---- 검증 2: 대조군 k 보완 방식의 오차
    say("\n## 3. 검증: 대조군 k 보완 방식의 정확도 (요일별 기준선이 있는 주말 행사일에 강제로 적용해 비교)")
    for mode, lab in [("past", "예측용"), ("symmetric", "분석용")]:
        new = unified_baseline(panel, cal, event_dates, STATION, "승차", mode=mode, control=ctrl)
        forced = unified_baseline(panel, cal, event_dates, STATION, "승차", mode=mode, control=ctrl, force_control=True)
        we = ev_days[(c.loc[ev_days, "dow"] >= 5).to_numpy() | c.loc[ev_days, "is_holiday"].astype(bool).to_numpy()]
        a = new[new["date"].isin(we) & new["hour"].isin(EVENING) & new["baseline_method"].isin([METHOD_DOW, METHOD_WIDE])]
        f = forced[forced["date"].isin(we) & forced["hour"].isin(EVENING)]
        j = (a.groupby("date")["baseline_n"].sum(min_count=6).rename("요일별")
             .to_frame().join(f.groupby("date")["baseline_n"].sum(min_count=6).rename("대조군k")).dropna())
        rel = (j["대조군k"] - j["요일별"]) / j["요일별"] * 100
        say(f"- {lab}: 비교 가능한 주말 행사일 {len(j)}일, 저녁(18~23시) 기준선 합계 차이 중앙값 {rel.median():+.1f}%, "
            f"절대 차이 중앙값 {rel.abs().median():.1f}% (IQR {rel.quantile(.25):+.1f}~{rel.quantile(.75):+.1f}%), "
            f"절대 차이 중앙값 {(j['대조군k'] - j['요일별']).abs().median():,.0f}명")
    say("- 해석: 보완 방식은 토·일·공휴일을 한 집단으로 묶으므로 요일별 기준선보다 거칠다. 위 차이가 보완 기준선의 대략적인 오차 크기다.")

    say("\n## 4. 확인 필요: 2025년 하반기 금요일 (예측용)")
    lost = cov[(cov["용도"] == "예측용(과거 창)") & cov["기존_daytype_140일_정의"] & (cov["baseline_method"] == METHOD_NONE)]
    fr = lost[lost["요일"] == 4]
    say(f"- 예측용 통일 기준선에서 새로 없어진 {len(lost)}일 중 {len(fr)}일이 금요일(" + ", ".join(str(d) for d in fr["date"]) + "). "
        "2025년 8~12월은 금요일 행사가 몰려 과거 140일 안의 비행사 금요일이 6일 미만이다. 지시대로 창 확대는 주말에만 적용했다.")
    alt = unified_baseline(panel, cal, event_dates, STATION, "승차", mode="past", control=ctrl, widen_groups=(4, 5, 6))
    fri_days = ev_days[(c.loc[ev_days, "dow"] == 4).to_numpy()]
    ad = defined_days(alt, fri_days)
    am = alt.drop_duplicates("date").set_index("date")["baseline_method"].reindex(fri_days)[ad.reindex(fri_days).fillna(False).to_numpy()]
    say(f"- 선택지: 금요일에도 2)·3)을 허용하면(widen_groups=(4, 5, 6)) 금요일 행사일 {len(fri_days)}일 중 {int(ad.sum())}일이 정의됨 ("
        + ", ".join(f"{k} {v}" for k, v in am.value_counts().items()) + "). 23번은 지시대로 기본값(주말만)으로 진행하고, "
        "이 선택지는 결정을 받은 뒤 적용한다.")

    say("\n## 5. 지시에 없어 정한 부분")
    say("- 평일 공휴일은 일요일 집단으로 묶었다(요일만으로 묶으면 평일 공휴일 행사가 평소 평일과 비교되어 초과량이 크게 음수가 됨). "
        "검증 1은 이 처리를 끄고 20번 조합 ②와 맞춘 것이다.")
    say("- 공휴일 전날(다음 날이 공휴일인 평일)은 20번 조합 ④처럼 참조일에서 뺐다.")
    say("- 보완 3)의 참조 집단은 '넓은 창(365일)의 토·일·공휴일 비행사일 전체'이고, k는 대조군 하차 합계로 만든다(20번과 같은 정의). "
        "20번 조합 ④는 모든 날에 k를 곱했지만, 통일 기준선은 요일별 참조가 부족한 주말에만 k를 쓴다.")
    say("- '기준선이 정의된 행사일'은 18~23시가 모두 정의된 날로 셌다.")

    say("\n## 6. 남은 한계")
    say("- 보완 방식(대조군 k)은 요일 차이를 무시하므로, 그 날의 초과량은 요일별 기준선보다 오차가 크다(3절). "
        "23번 이후 결과는 baseline_method별로 나눠 보거나, 보완 방식 날을 뺀 민감도를 같이 낸다.")
    say("- 대조군 하차에는 행사 인파가 대조군 역에서 내린 몫이 조금 섞여 있다(20번 진단). k가 행사일에 약간 커져 기준선이 높아지는 "
        "보수적 방향이다.")

    say("\n## 7. Phase B 이후 2단계 모델 개선 항목 (기록만, 지금 실행하지 않음)")
    say("- actor_freq를 빼고, 처음 보는 아티스트에도 쓸 수 있는 인기도 대리 지표로 바꾼다: 공연장 수용 인원, 연속 공연 일수(n_days), "
        "회차(day_index), 동시 행사 수, 관객 수 결측 여부.")
    say("- 23번에서 나온 '예정 종료 → 실제 퇴장 지연'을 피처로 넣는다.")
    say("- 과소예측이 더 위험하므로 평균 예측 외에 분위수 회귀(예: 70%, 90%)로 범위를 함께 낸다.")
    say("- 평가는 전체 시간대보다 저녁(18시~막차) 중심으로, 평일/주말을 나눠 보고한다.")
    say("- 하이퍼파라미터 재튜닝은 피처를 확정한 뒤 마지막에 중첩 교차검증으로 한 번만 한다.")
    say("- README의 2단계 수치(270.34명, Test 142일)는 Phase B가 끝난 뒤 22번 결과 기준으로 한꺼번에 고친다.")

    head = (f"# 22b 보고서 — 기준선 통일\n\n- 실행: `python 정기세션/scripts/22b_unified_baseline.py`\n"
            f"- 걸린 시간: {time.time() - T0:.0f}초\n- 공통 함수: `scripts/common/baselines.py`의 `unified_baseline`, "
            "`scripts/common/control.py`의 `control_series`\n")
    with open(os.path.join(OUT, "22b_report.md"), "w", encoding="utf-8") as f:
        f.write(head + "\n" + "\n".join(lines) + "\n")
    print(f"\n저장: outputs/22b_report.md, outputs/22b_baseline_coverage.csv ({time.time() - T0:.0f}초)")


if __name__ == "__main__":
    main()
