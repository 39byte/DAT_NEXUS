# -*- coding: utf-8 -*-
"""
행사의 반복 구조 분석 — 같은 종류·같은 규모의 행사가 얼마나 되풀이되는가.

왜 보는가
  같은 행사가 반복되고 그때마다 비슷한 초과가 나온다면, 그 현상은 **재현된다**는 뜻이다.
  재현성은 예측 가능성의 직접 증거이며, 다음 단계(예측 모델)의 성립 근거가 된다.

세 층위로 나눠 센다.
  (1) 회차 반복  — 하나의 공연이 여러 날 연속 (금·토·일 3일 공연)
  (2) 시리즈 반복 — 같은 투어가 여러 주에 걸쳐 (1주차/2주차, 앵콜)
  (3) 주체 반복  — 같은 아티스트·주최가 다른 투어로 재방문, 연례 페스티벌
그리고 (4) 서로 다른 행사지만 종류·규모가 같은 묶음.
"""
import sys, io, os, re
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
import pandas as pd
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PROC = os.path.join(ROOT, "data", "processed")
OUT = os.path.join(ROOT, "outputs")

# ── 주체(아티스트·주최) 식별 패턴 ────────────────────────────────────────
# 앞에서부터 먼저 걸리는 것을 채택한다.
ACTOR = [
    (r"성시경", "성시경"), (r"임영웅", "임영웅"), (r"김동률", "김동률"),
    (r"조용필", "조용필"), (r"영탁", "영탁"), (r"윤하", "윤하"),
    (r"이찬원", "이찬원"), (r"인피니트", "인피니트"), (r"크러쉬", "크러쉬"),
    (r"태연", "태연"), (r"백현", "백현"), (r"SG워너비", "SG워너비"),
    (r"더보이즈|The Boyz", "더보이즈"), (r"투모로우바이투게더", "투모로우바이투게더"),
    (r"엔하이픈", "엔하이픈"), (r"TREASURE", "TREASURE"), (r"SHINee", "SHINee"),
    (r"Stray Kids", "Stray Kids"), (r"ZEROBASEONE", "ZEROBASEONE"),
    (r"RIIZE", "RIIZE"), (r"IVE", "IVE"), (r"aespa", "aespa"),
    (r"Highlight", "Highlight"), (r"NCT 127", "NCT 127"), (r"god", "god"),
    (r"DAY6", "DAY6"), (r"아이유|IU ", "아이유"), (r"세븐틴", "세븐틴"),
    (r"슈가", "슈가"), (r"제이홉", "제이홉"), (r"현역가왕", "현역가왕"),
    (r"Super Junior", "Super Junior"), (r"다비치", "다비치"), (r"나훈아", "나훈아"),
    (r"BABYMONSTER", "BABYMONSTER"), (r"황영웅", "황영웅"), (r"태민", "태민"),
    (r"ATEEZ", "ATEEZ"), (r"2NE1", "2NE1"), (r"Monsta X", "Monsta X"),
    (r"PLAVE", "PLAVE"), (r"BoyNextDoor", "BoyNextDoor"), (r"박창근", "박창근"),
    (r"오페라 투란도트", "오페라 투란도트"),
    # 연례 페스티벌
    (r"그랜드 민트", "그랜드 민트 페스티벌"), (r"서울재즈페스티벌", "서울재즈페스티벌"),
    (r"뷰티풀 민트 라이프", "뷰티풀 민트 라이프"), (r"파크 ?뮤직", "서울 파크 뮤직 페스티벌"),
    (r"아트 포레스트", "아트 포레스트 페스티벌"), (r"코리아 메모리얼", "코리아 메모리얼 페스타"),
    (r"슬로우 라이프", "슬로우 라이프 슬로우 라이브"),
]

# ── 시리즈(같은 투어) 정규화 — 주차·앵콜 표기 제거 ──────────────────────
STRIP = re.compile(
    r"\s*\(?\s*\d+주차\s*\)?|앵콜|앙콜|ENCORE|Encore|엔코어|"
    r"\s*\d+~\d+회차|\s*\d+회차|파이널|FINAL|Final|피날레|"
    r"\s*\(돔 스테이지\)|\s*IN SEOUL|\s*in SEOUL|\s*서울$|\s*20\d\d", re.I)


def actor_of(name):
    """라틴 문자 패턴은 대소문자를 구분하고 단어 경계를 강제한다.
    (그러지 않으면 'IVE'가 'LiVE is Smile Always'에 붙는다.)"""
    for pat, canon in ACTOR:
        if pat.isascii():
            if re.search(r"(?<![A-Za-z0-9])(?:" + pat + r")(?![A-Za-z0-9])", name):
                return canon
        elif re.search(pat, name, re.I):
            return canon
    return None


def series_of(name):
    s = STRIP.sub("", str(name)).strip()
    return re.sub(r"\s+", " ", s)


def main():
    ev = pd.read_csv(os.path.join(PROC, "events_all.csv"), parse_dates=["date"])
    cal = pd.read_csv(os.path.join(PROC, "calendar.csv"), parse_dates=["date"])
    exc = pd.read_csv(os.path.join(OUT, "daily_excess_5plus9.csv"), parse_dates=["date"])

    ev["actor"] = ev["event_name"].map(actor_of)
    ev["series"] = ev["event_name"].map(series_of)

    # 행사 건(event_id) 단위 요약
    runs = (ev.groupby("event_id")
              .agg(name=("event_name", "first"), venue=("venue", "first"),
                   etype=("event_type", "first"), actor=("actor", "first"),
                   series=("series", "first"), scale=("scale", "max"),
                   start=("date", "min"), end=("date", "max"), n_days=("date", "nunique"))
              .reset_index())

    print("=" * 78)
    print("0. 전체 규모")
    print(f"  행사 건수 {len(runs)}건 · 개최일 {ev['date'].nunique()}일 / 1,096일")

    # ── (1) 회차 반복 ───────────────────────────────────────────────────
    print("\n" + "=" * 78)
    print("1. 회차 반복 — 하나의 공연이 여러 날 연속으로 열리는 경우")
    md = runs[runs.n_days >= 2]
    print(f"  다일 개최 {len(md)}건 / {len(runs)}건 ({len(md)/len(runs)*100:.0f}%)")
    print(f"  이 {len(md)}건이 만드는 개최일 = {int(md.n_days.sum())}일 "
          f"(전체 개최일의 {md.n_days.sum()/ev['date'].nunique()*100:.0f}%)")
    print("\n  일수별 분포")
    print("   " + runs.n_days.value_counts().sort_index()
          .rename_axis("연속일수").to_frame("건수").to_string().replace("\n", "\n   "))

    # ── (2) 시리즈 반복 ─────────────────────────────────────────────────
    print("\n" + "=" * 78)
    print("2. 시리즈 반복 — 같은 투어가 여러 주에 나뉘어 열리는 경우 (1주차/2주차·앵콜)")
    sr = runs.groupby("series").agg(n=("event_id", "count"), days=("n_days", "sum"),
                                    actor=("actor", "first")).reset_index()
    rep_s = sr[sr.n >= 2].sort_values("days", ascending=False)
    print(f"  2회 이상 반복된 시리즈 {len(rep_s)}개 → 행사 {int(rep_s.n.sum())}건, "
          f"개최일 {int(rep_s.days.sum())}일")
    for _, r in rep_s.iterrows():
        print(f"    {r.series[:44]:46s} {int(r.n)}회 · {int(r.days)}일")

    # ── (3) 주체 반복 ───────────────────────────────────────────────────
    print("\n" + "=" * 78)
    print("3. 주체 반복 — 같은 아티스트·주최가 되풀이 방문")
    ac = (runs.dropna(subset=["actor"]).groupby("actor")
          .agg(n=("event_id", "count"), days=("n_days", "sum")).reset_index())
    rep_a = ac[ac.n >= 2].sort_values(["n", "days"], ascending=False)
    once = ac[ac.n == 1]
    print(f"  식별된 주체 {len(ac)}개 중 2회 이상 재방문 {len(rep_a)}개 "
          f"→ 행사 {int(rep_a.n.sum())}건, 개최일 {int(rep_a.days.sum())}일")
    print(f"  (1회뿐 {len(once)}개 · 주체 미식별 {int(runs.actor.isna().sum())}건)")
    print(f"\n  {'주체':22s} {'횟수':>4s} {'개최일':>5s}")
    for _, r in rep_a.head(24).iterrows():
        print(f"  {r.actor:22s} {int(r.n):4d} {int(r.days):5d}")

    # ── (4) 재현성 — 반복군 안에서 초과가 얼마나 일정한가 ────────────────
    print("\n" + "=" * 78)
    print("4. 재현성 — 같은 주체가 반복해서 만든 초과 승객은 얼마나 일정한가")
    print("   (요일 효과를 통제하기 위해 요일유형별로 나눠 본다)")
    d = ev.merge(exc[["date", "excess", "ratio", "daytype"]], on="date", how="inner")
    d = d.drop_duplicates(subset=["date"])          # 병행 개최일 중복 제거
    solo = d[~d.date.isin(d[d.duplicated("date", keep=False)].date)]

    rows = []
    for actor, g in d.dropna(subset=["actor"]).groupby("actor"):
        for dtl, gg in g.groupby("daytype"):
            if len(gg) >= 3:
                rows.append({"주체": actor, "요일유형": dtl, "n": len(gg),
                             "초과 중앙값": gg.excess.median(),
                             "IQR": gg.excess.quantile(.75) - gg.excess.quantile(.25),
                             "변동계수": gg.excess.std() / gg.excess.mean()
                             if gg.excess.mean() else np.nan})
    rr = pd.DataFrame(rows).sort_values("n", ascending=False)
    print(f"\n  {'주체':16s} {'요일':8s} {'n':>3s} {'초과 중앙값':>11s} {'IQR':>8s} {'변동계수':>7s}")
    for _, r in rr.head(18).iterrows():
        print(f"  {r['주체']:16s} {r['요일유형']:8s} {int(r.n):3d} "
              f"{r['초과 중앙값']:11,.0f} {r['IQR']:8,.0f} {r['변동계수']:7.2f}")
    print(f"\n  변동계수 중앙값 = {rr['변동계수'].median():.2f}  "
          f"(0에 가까울수록 같은 주체가 매번 비슷한 초과를 만든다)")

    # ── (5) 종류·규모가 같은 서로 다른 행사 ─────────────────────────────
    print("\n" + "=" * 78)
    print("5. 종류·규모가 같은 묶음 — 서로 다른 행사라도 유형·관객규모·요일이 같으면")
    s2 = solo.dropna(subset=["scale"]).copy()
    s2["규모대"] = pd.cut(s2.scale, [0, 6000, 9000, 12000, 1e9],
                        labels=["~6천", "6~9천", "9~1.2만", "1.2만~"])
    grp = (s2.groupby(["event_type", "규모대", "daytype"], observed=True)
           .agg(n=("date", "count"), 중앙값=("excess", "median"),
                IQR=("excess", lambda x: x.quantile(.75) - x.quantile(.25)))
           .reset_index())
    grp = grp[grp.n >= 3].sort_values("n", ascending=False)
    print(f"  3일 이상 모이는 묶음 {len(grp)}개 (관객수가 확보된 KSPO DOME 단독 개최일 {len(s2)}일 중)")
    print(f"\n  {'유형':6s} {'규모대':8s} {'요일':8s} {'n':>3s} {'초과 중앙값':>11s} {'IQR':>9s} {'IQR/중앙값':>9s}")
    for _, r in grp.iterrows():
        print(f"  {r.event_type:6s} {str(r['규모대']):8s} {r.daytype:8s} {int(r.n):3d} "
              f"{r['중앙값']:11,.0f} {r['IQR']:9,.0f} {r['IQR']/r['중앙값']:9.2f}")

    rr.to_csv(os.path.join(OUT, "repeat_by_actor.csv"), index=False, encoding="utf-8-sig")
    grp.to_csv(os.path.join(OUT, "repeat_by_type_scale.csv"), index=False, encoding="utf-8-sig")
