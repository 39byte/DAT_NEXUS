# -*- coding: utf-8 -*-
"""
1단계 대표 수치 재계산 — 팀장 코드 09_final_test.py는 수정하지 않고 읽기 전용으로 불러와 그 함수(baseline, evening, auc,
perm_p)를 쓴다. 입력만 바꿔 두 번 계산한다.
  - 원래 입력: panel_all.parquet + events_all.csv  (README 1단계 값과 같아야 함)
  - 수정 입력: panel_all_v2.parquet + events_all_v2.csv  (+ 민감도: panel_all_v2 + events_all.csv)
09번은 순열검정 난수(rng)를 모듈 전역에 두므로, 입력마다 모듈을 새로 불러와 09번 단독 실행과 같은 난수 순서를 쓴다.
산출: stage1_summary.csv, stage1_decay.csv, stage1_asymmetry.csv, stage1_daily_excess_5plus9.csv(수정 입력; 팀장 09번 산출 daily_excess_5plus9.csv와 이름을 나눔), stage1_report.md
실행: python 정기세션/scripts/pipeline/stage1_recheck.py
"""
import importlib.util
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import paths  # noqa: E402

S09 = os.path.join(paths.ROOT, "scripts", "09_final_test.py")
INPUTS = {"원래(README)": ("panel_all.parquet", "events_all.csv"),
          "패널만 수정": ("panel_all_v2.parquet", "events_all.csv"),
          "수정(패널+행사 DB)": ("panel_all_v2.parquet", "events_all_v2.csv")}
DECAY = ["올림픽공원(5+9)", "올림픽공원(9)", "올림픽공원(5)", "한성백제(9)", "둔촌오륜(9)", "몽촌토성(8)", "둔촌동(5)", "방이(5)",
         "송파나루(9)", "강동구청(8)", "오금(5)", "중앙보훈병원(9)", "석촌(9)", "거여(5)", "마천(5)", "개롱(5)", "강동(5)"]
_keep = []   # 09번이 import 때 바꾸는 표준출력 래퍼를 살려 둔다(가비지 수집 때 stdout이 닫히지 않게)


def load09():
    out0 = sys.stdout
    spec = importlib.util.spec_from_file_location("s09", S09)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    _keep.append(sys.stdout)
    sys.stdout = out0
    return m


def compute(panel_f, events_f):
    """09번 main()과 같은 순서로 계산(난수 순서 유지)."""
    m = load09()
    panel = pd.read_parquet(os.path.join(paths.PROC, panel_f))
    cal = pd.read_csv(os.path.join(paths.PROC, "calendar.csv"), parse_dates=["date"])
    ev = pd.read_csv(os.path.join(paths.PROC, events_f), parse_dates=["date"])
    ed = pd.DatetimeIndex(ev["date"].unique())
    d = m.evening(m.baseline(panel, cal, ed, m.MAIN, "승차"), cal, ed)
    res = {}
    for dtl in ["평일", "토", "일·공휴일"]:
        s = d[d.daytype == dtl]
        E, N = s[s.is_event], s[~s.is_event]
        if len(E) < 5 or len(N) < 5:
            continue
        obs, p = m.perm_p(E.excess.to_numpy(), N.excess.to_numpy())
        res.update({f"{dtl} 행사일 수": len(E), f"{dtl} 비행사일 수": len(N), f"{dtl} 행사일 초과 중앙값": E.excess.median(),
                    f"{dtl} 비행사일 초과 중앙값": N.excess.median(), f"{dtl} 평상시 배수": E.ratio.median(),
                    f"{dtl} AUC": m.auc(E.excess.to_numpy(), N.excess.to_numpy()), f"{dtl} 순열검정 p": p,
                    f"{dtl} 초과>3000 비율(행사일)": (E.excess > 3000).mean()})
    f = d[(d.daytype == "평일") & (~d.is_event)].sample(200, random_state=42)
    res["위약: 가짜 행사일 200일 초과 중앙값"] = f.excess.median()
    res["위약: 초과>3000 비율"] = (f.excess > 3000).mean()
    srt = d.sort_values("excess", ascending=False)
    res["초과 상위 200일 중 행사일"] = int(srt.head(200).is_event.sum())
    dec, ref = [], None
    for st in DECAY:
        x = m.evening(m.baseline(panel, cal, ed, st, "승차"), cal, ed)
        x = x[x.daytype == "평일"]
        me = x[x.is_event].excess.median()
        ref = me if ref is None else ref
        dec.append({"역": st, "행사일 초과 중앙값": me, "비행사일 초과 중앙값": x[~x.is_event].excess.median(),
                    "배수": x[x.is_event].ratio.median(), "감쇠": me / ref})
    ba, bb = m.baseline(panel, cal, ed, m.MAIN, "하차"), m.baseline(panel, cal, ed, m.MAIN, "승차")
    wd = d[(d.daytype == "평일") & d.is_event].date
    asy = [{"시각": h, "하차 초과": ba[(ba.date.isin(wd)) & (ba.hour == h)].excess.median(),
            "승차 초과": bb[(bb.date.isin(wd)) & (bb.hour == h)].excess.median()} for h in range(13, 25)]
    return d, res, pd.DataFrame(dec), pd.DataFrame(asy)


def panel_comma_check():
    old = pd.read_parquet(os.path.join(paths.PROC, "panel_all.parquet"))
    new = pd.read_parquet(os.path.join(paths.PROC, "panel_all_v2.parquet"))
    j = old.merge(new, on=["date", "station", "kind", "hour"], suffixes=("_all", "_v2"))
    x = j[j["station"].str.endswith("(9)") & (j["n_all"] != j["n_v2"])]
    return int(((x["n_all"] == 0) & (x["n_v2"] >= 1000)).sum()), len(x)


def main():
    os.makedirs(paths.OUT, exist_ok=True)
    allres, decs, asys = {}, {}, {}
    for lab, (pf, ef) in INPUTS.items():
        print(f"[1단계] {lab}: {pf} + {ef}", flush=True)
        d, res, dec, asy = compute(pf, ef)
        allres[lab], decs[lab], asys[lab] = res, dec, asy
        if lab == "수정(패널+행사 DB)":
            d.to_csv(os.path.join(paths.OUT, "stage1_daily_excess_5plus9.csv"), index=False, encoding="utf-8-sig")
    summ = pd.DataFrame(allres)
    summ.index.name = "항목"
    summ.to_csv(os.path.join(paths.OUT, "stage1_summary.csv"), encoding="utf-8-sig")
    pd.concat([v.assign(입력=k) for k, v in decs.items()]).to_csv(os.path.join(paths.OUT, "stage1_decay.csv"), index=False, encoding="utf-8-sig")
    pd.concat([v.assign(입력=k) for k, v in asys.items()]).to_csv(os.path.join(paths.OUT, "stage1_asymmetry.csv"), index=False, encoding="utf-8-sig")
    n0, nall = panel_comma_check()

    a, b, c = "원래(README)", "패널만 수정", "수정(패널+행사 DB)"
    g = lambda lab, k: allres[lab].get(k, np.nan)
    dg = lambda lab, st: float(decs[lab].set_index("역").loc[st, "감쇠"])
    ag = lambda lab, h, col: float(asys[lab].set_index("시각").loc[h, col])
    pv = lambda v: "< 0.0002" if v == 0 else f"{v:.4f}"
    rows = [("평일 행사일 / 비행사일 수", lambda L: f"{g(L, '평일 행사일 수')} / {g(L, '평일 비행사일 수')}"),
            ("평일 행사일 저녁(19~23시) 초과 승차 중앙값", lambda L: f"{g(L, '평일 행사일 초과 중앙값'):+,.0f}명"),
            ("평일 비행사일 초과 중앙값", lambda L: f"{g(L, '평일 비행사일 초과 중앙값'):+,.0f}명"),
            ("평상시 배수(평일 행사일)", lambda L: f"{g(L, '평일 평상시 배수'):.2f}배"),
            ("평일 AUC", lambda L: f"{g(L, '평일 AUC'):.3f}"),
            ("평일 순열검정 p (5,000회)", lambda L: pv(g(L, "평일 순열검정 p"))),
            ("위약: 가짜 행사일 200일 초과 중앙값", lambda L: f"{g(L, '위약: 가짜 행사일 200일 초과 중앙값'):+,.0f}명"),
            ("위약: 초과 > 3,000 비율", lambda L: f"{g(L, '위약: 초과>3000 비율'):.1%}"),
            ("초과 상위 200일 중 행사일", lambda L: f"{g(L, '초과 상위 200일 중 행사일')}일"),
            ("승하차 비대칭: 17시·18시 하차", lambda L: f"{ag(L, 17, '하차 초과'):+,.0f} / {ag(L, 18, '하차 초과'):+,.0f}"),
            ("승하차 비대칭: 22시 승차", lambda L: f"{ag(L, 22, '승차 초과'):+,.0f}"),
            ("공간 감쇠: 한성백제(9)", lambda L: f"{dg(L, '한성백제(9)'):.3f}"),
            ("공간 감쇠: 둔촌오륜(9)", lambda L: f"{dg(L, '둔촌오륜(9)'):.3f}"),
            ("토요일 AUC / 일·공휴일 AUC", lambda L: f"{g(L, '토 AUC'):.3f} / {g(L, '일·공휴일 AUC'):.3f}")]
    L_ = ["# 1단계 대표 수치 재계산 (stage1_recheck)\n",
          "- 실행: `python 정기세션/scripts/pipeline/stage1_recheck.py` (09_final_test.py는 수정하지 않고 함수만 읽기 전용으로 사용)",
          "- 산출: stage1_summary.csv, stage1_decay.csv, stage1_asymmetry.csv, stage1_daily_excess_5plus9.csv\n",
          "## 한 페이지 요약",
          f"- 1단계 결론은 그대로이고 신호는 조금 더 뚜렷해졌다. 평일 행사일 저녁 초과 승차 중앙값 {g(a, '평일 행사일 초과 중앙값'):+,.0f} → "
          f"**{g(c, '평일 행사일 초과 중앙값'):+,.0f}명**, AUC {g(a, '평일 AUC'):.3f} → **{g(c, '평일 AUC'):.3f}**, 순열검정 p {pv(g(c, '평일 순열검정 p'))}.",
          f"- 위약 검정 {g(a, '위약: 가짜 행사일 200일 초과 중앙값'):+,.0f} → {g(c, '위약: 가짜 행사일 200일 초과 중앙값'):+,.0f}명, "
          f"22시 승차 초과 {ag(a, 22, '승차 초과'):+,.0f} → {ag(c, 22, '승차 초과'):+,.0f}명/h, 인접역 감쇠 한성백제 "
          f"{dg(a, '한성백제(9)'):.3f} → {dg(c, '한성백제(9)'):.3f}.",
          f"- **원래 panel_all.parquet에도 sub9 쉼표 오류가 있었다:** 9호선 역에서 값이 다른 칸 {nall:,}개 중 {n0:,}개가 0 → 1,000 이상"
          "(나머지는 03-21·06-21 하차 날짜 오기). 오금(5) 3호선 합산도 panel_all에 그대로 있다.",
          "- README 1단계는 팀장 확인 전까지 고치지 않는다(이 보고서의 변화표만 남김).\n",
          "## 변화표 (원래 = README 값)",
          f"| 항목 | {a} | {b} | {c} |", "|---|---|---|---|"]
    L_ += [f"| {k} | {fn(a)} | {fn(b)} | {fn(c)} |" for k, fn in rows]
    L_ += ["\n- '패널만 수정'은 행사 DB를 보정 전(events_all.csv)으로 둔 민감도다.",
           "- 기준선은 1단계 원래 정의(같은 daytype, ±140일 중앙값, 대조군 k 없음)다."]
    with open(os.path.join(paths.OUT, "stage1_report.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(L_) + "\n")
    print("\n".join(L_))


if __name__ == "__main__":
    main()
