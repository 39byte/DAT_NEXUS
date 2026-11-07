# -*- coding: utf-8 -*-
"""
02 TOPIS OD 전처리(29)

단계: 29
각 run_* 함수는 원본 스크립트 코드를 그대로 옮긴 것이다(경로만 common/paths.py 기준: 산출은 NEXUS_OUT 또는 outputs/).
실행: python 정기세션/scripts/pipeline/02_od_preprocess.py [단계 ...]   (단계를 빼면 이 파일의 모든 단계를 차례로)
전체 실행은 run_all.py(파일 번호 순서 = 실행 순서).
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import paths  # noqa: E402,F401

def run_29():
    """원본: scripts/29_od_preprocess.py (코드 그대로)"""
    # -*- coding: utf-8 -*-
    """
    29_od_preprocess.py — 서울시 TOPIS 대중교통 O/D 원자료(약 30GB) 전처리 → data/processed/od/*.parquet

    - 경로는 os.walk + NFC 정규화로 찾는다(macOS NFD 파일명). 한글 glob은 쓰지 않는다.
    - 인코딩: 대부분 cp949, 동별 목적OD는 UTF-8 → 파일마다 cp949 → utf-8 순으로 시도.
    - 2026년 동별 OD는 30번의 최종 홀드아웃 → 별도 파일(dong_mode_od_2026_holdout.parquet)로만 저장하고 통계를 내지 않는다.

    산출물
      dong_mode_od.parquet            오륜동·방이2동 출발 또는 도착 행 (2023~2025)
      dong_mode_od_2026_holdout.parquet  같은 행 (2026, 열지 않음)
      dong_origin_daily_control.parquet  송파구 대조 동(방이1동·잠실 계열) 출발 일별 합계 (2023~2025)
      seoul_od_daily_total.parquet     서울 전체 동별 수단OD 일별 합계 (k 계산용, 2023~2025)
      line_od.parquet                  지하철 호선별OD 전체
      station_od_monthend.parquet      역별OD 45일 중 승차역이 대상 역인 행
      station_od_monthend_all.parquet  역별OD 45일 전체(총 승객수만, 32번 9호선 평상시 링크 부하용)
      station_boardings_monthend.parquet  45일 역별 승차 합계(정규화용)
      bus_route_od_files.csv           버스 노선별OD 파일 목록만
    실행 (프로젝트 루트):  python 정기세션/scripts/pipeline/02_od_preprocess.py
    """
    import os
    import sys
    import time
    import unicodedata

    import numpy as np
    import pandas as pd

    T0 = time.time()
    ROOT = paths.ROOT
    OD_DIR = os.path.join(ROOT, "data", "external", "od")
    PROC = os.path.join(ROOT, "data", "processed")
    OUTD = os.path.join(PROC, "od")
    OUT = paths.OUT
    os.makedirs(OUTD, exist_ok=True)
    N = lambda s: unicodedata.normalize("NFC", s)
    TARGET_DONG = {("송파구", "오륜동"), ("송파구", "방이2동")}
    CONTROL_DONG = ["방이1동", "잠실본동", "잠실2동", "잠실3동", "잠실4동", "잠실6동", "잠실7동"]
    # 우리 패널 역명 → OD 역명 후보 (OD 표기는 실행 때 확인해 보고서에 표로 남김)
    TARGET_STATIONS = {"올림픽공원(5)": ("5호선", "올림픽공원"), "올림픽공원(9)": ("9호선", "올림픽공원"), "한성백제(9)": ("9호선", "한성백제"),
                       "둔촌오륜(9)": ("9호선", "둔촌오륜"), "몽촌토성(8)": ("8호선", "몽촌토성"), "방이(5)": ("5호선", "방이")}


    def files_of(kind):
        out = []
        for root, _, files in os.walk(OD_DIR):
            if N(root).endswith(kind):
                out += [os.path.join(root, f) for f in files if f.lower().endswith(".csv")]
        return sorted(out, key=lambda p: N(os.path.basename(p)))


    def read(path, **kw):
        for enc in ("cp949", "utf-8-sig"):
            try:
                return pd.read_csv(path, encoding=enc, **kw), enc
            except UnicodeDecodeError:
                continue
        raise RuntimeError(f"인코딩 실패: {N(path)}")


    def date_of(path):
        return pd.Timestamp(N(os.path.basename(path)).rsplit("_", 1)[-1][:8])


    def main():
        lines = []
        say = lambda s="": (print(s), lines.append(s))
        encs = {}

        # ---- 1. 동별 수단OD
        fs = files_of("동별/수단OD")
        keep, keep26, ctrl_rows, tot_rows = [], [], [], []
        print(f"[동별 수단OD] {len(fs)}개 파일")
        for i, p in enumerate(fs):
            d, enc = read(p, dtype={"기준일자": str})
            encs.setdefault("동별/수단OD", set()).add(enc)
            dt = date_of(p)
            o = list(zip(d["출발_구"], d["출발_동"]))
            a = list(zip(d["도착_구"], d["도착_동"]))
            m = np.array([x in TARGET_DONG for x in o]) | np.array([x in TARGET_DONG for x in a])
            sub = d[m].copy()
            sub["date"] = dt
            (keep26 if dt.year >= 2026 else keep).append(sub)
            if dt.year < 2026:
                c = d[(d["출발_구"] == "송파구") & d["출발_동"].isin(CONTROL_DONG)].groupby("출발_동")[["총_승객수", "지하철_승객수", "버스_승객수"]].sum()
                c["date"] = dt
                ctrl_rows.append(c.reset_index())
                tot_rows.append({"date": dt, **d[["총_승객수", "지하철_승객수", "버스_승객수"]].sum().to_dict(), "행수": len(d)})
            if i % 200 == 0:
                print(f"  {i}/{len(fs)} ({time.time() - T0:.0f}초)")
        dm = pd.concat(keep, ignore_index=True)
        dm.to_parquet(os.path.join(OUTD, "dong_mode_od.parquet"), index=False)
        pd.concat(keep26, ignore_index=True).to_parquet(os.path.join(OUTD, "dong_mode_od_2026_holdout.parquet"), index=False)
        pd.concat(ctrl_rows, ignore_index=True).to_parquet(os.path.join(OUTD, "dong_origin_daily_control.parquet"), index=False)
        tot = pd.DataFrame(tot_rows)
        tot.to_parquet(os.path.join(OUTD, "seoul_od_daily_total.parquet"), index=False)

        # ---- 2. 호선별OD
        fs_l = files_of("지하철/호선별OD")
        lo = []
        for p in fs_l:
            d, enc = read(p, dtype={"기준일자": str})
            encs.setdefault("지하철/호선별OD", set()).add(enc)
            d["date"] = date_of(p)
            lo.append(d)
        line_od = pd.concat(lo, ignore_index=True)
        line_od.to_parquet(os.path.join(OUTD, "line_od.parquet"), index=False)

        # ---- 3. 역별OD (45일)
        fs_s = files_of("지하철/역별OD")
        allr, tgt, brd = [], [], []
        names_seen = set()
        for p in fs_s:
            d, enc = read(p, dtype={"기준일자": str})
            encs.setdefault("지하철/역별OD", set()).add(enc)
            d["date"] = date_of(p)
            names_seen |= set(zip(d["승차_호선"], d["승차_역"]))
            allr.append(d[["date", "승차_호선", "승차_역", "하차_호선", "하차_역", "총_승객수"]])
            brd.append(d.groupby(["date", "승차_호선", "승차_역"], as_index=False)["총_승객수"].sum())
        st_all = pd.concat(allr, ignore_index=True)
        st_all.to_parquet(os.path.join(OUTD, "station_od_monthend_all.parquet"), index=False)
        pd.concat(brd, ignore_index=True).to_parquet(os.path.join(OUTD, "station_boardings_monthend.parquet"), index=False)
        match = {}
        for std, (ln, nm) in TARGET_STATIONS.items():
            cands = sorted(n for l, n in names_seen if l == ln and N(str(n)).split("(")[0] == nm)
            match[std] = (ln, cands)
        keys = {(ln, c) for ln, cs in match.values() for c in cs}
        st_t = st_all[[k in keys for k in zip(st_all["승차_호선"], st_all["승차_역"])]]
        st_t.to_parquet(os.path.join(OUTD, "station_od_monthend.parquet"), index=False)

        # ---- 4. 버스 노선별OD: 목록만
        fb = files_of("노선별/노선별OD")
        pd.DataFrame({"file": [N(os.path.relpath(p, OD_DIR)) for p in fb], "date": [date_of(p).date() for p in fb],
                      "size_MB": [round(os.path.getsize(p) / 1e6, 1) for p in fb]}).to_csv(
            os.path.join(OUTD, "bus_route_od_files.csv"), index=False, encoding="utf-8-sig")

        # ---- 판단 규칙: 오륜동+방이2동 출발 일별 지하철 승객수, 행사일 vs 비행사일 (2024 평일)
        ev = pd.read_csv(os.path.join(PROC, "events_all_v2.csv"), parse_dates=["date"])
        excl = pd.read_csv(os.path.join(PROC, "excluded_dates.csv"), parse_dates=["date"])["date"]
        cal = pd.read_csv(os.path.join(PROC, "calendar.csv"), parse_dates=["date"]).set_index("date")
        o2 = dm[[x in TARGET_DONG for x in zip(dm["출발_구"], dm["출발_동"])]].groupby("date")[["총_승객수", "지하철_승객수", "버스_승객수"]].sum()
        o2 = o2[~o2.index.isin(excl)]
        o2["행사일"] = o2.index.isin(ev["date"])
        o2["평일"] = cal.reindex(o2.index)["daytype"].eq("평일").to_numpy()
        y24 = o2[(o2.index.year == 2024) & o2["평일"]]
        m_non, m_ev = y24.loc[~y24["행사일"], "지하철_승객수"].median(), y24.loc[y24["행사일"], "지하철_승객수"].median()
        ok = m_ev > m_non * 1.2

        # ---- 보고
        alld = pd.date_range("2023-01-01", "2026-09-30")
        miss = lambda fl: [d.date() for d in alld if d not in set(date_of(p) for p in fl)]
        say("## 한 페이지 요약")
        say(f"- 동별 수단OD {len(fs)}일·호선별OD {len(fs_l)}일·역별OD {len(fs_s)}일·버스 노선별OD {len(fb)}일 파일 처리. 날짜 누락: 수단OD {len(miss(fs))}일, "
            f"호선별OD {len(miss(fs_l))}일.")
        say(f"- 판단 규칙: 오륜동+방이2동 출발 일별 지하철 승객수(2024 평일) 중앙값 비행사일 {m_non:,.0f} → 행사일 {m_ev:,.0f}명 "
            f"(지시서 사전 확인 21,766 → 29,536) → **{'재현됨, 계속 진행' if ok else '재현 안 됨'}**.")
        say("- 2026년 동별 OD는 홀드아웃 파일로만 저장(통계 미산출). 판단 필요: 없음.\n")
        say("## 산출 파일")
        for f in sorted(os.listdir(OUTD)):
            p = os.path.join(OUTD, f)
            n = len(pd.read_parquet(p, columns=None)) if f.endswith(".parquet") and "2026" not in f else ("(열지 않음)" if "2026" in f else "-")
            say(f"- {f}: {n if isinstance(n, str) else f'{n:,}행'}, {os.path.getsize(p) / 1e6:.1f}MB")
        say("\n## 인코딩")
        say("- " + "; ".join(f"{k}: {', '.join(sorted(v))}" for k, v in encs.items()) + "; 동별 목적OD: UTF-8 (이번 추출 대상 아님, 헤더만 확인)")
        say("\n## 컬럼 정의")
        say("- 동별 수단OD: 기준일자, 출발_구, 출발_동, 도착_구, 도착_동, 총_승객수, 지하철_승객수, 버스_승객수 (일별, 동→동)")
        say("- 지하철 호선별OD: 기준일자, 승차_호선, 하차_호선, 총_승객수 + 권종별 9종")
        say("- 지하철 역별OD: 기준일자, 승차_호선, 승차_역, 하차_호선, 하차_역, 총_승객수 + 권종별 9종 (매월 말일)")
        say("- 버스 노선별OD: 기준일자(YY/MM/DD), 노선명, 승차·하차 정류장 ARS·이름·순번, 승객수")
        say("\n## 역명 매칭 (패널 ↔ 역별OD)")
        say("| 패널 역명 | OD 호선 | OD 역명 |")
        say("|---|---|---|")
        for std, (ln, cs) in match.items():
            say(f"| {std} | {ln} | {', '.join(cs) if cs else '**없음**'} |")
        say("\n## 동명")
        say(f"- 대상: 송파구 오륜동·방이2동 (올림픽공원 소재). 대조: 송파구 {', '.join(CONTROL_DONG)} 출발 합계.")
        say(f"- 역별OD 날짜: " + ", ".join(str(date_of(p).date()) for p in fs_s))
        head = f"# 29번 보고서 — OD 데이터 전처리\n\n- 실행: `python 정기세션/scripts/pipeline/02_od_preprocess.py` / 걸린 시간 {time.time() - T0:.0f}초\n"
        with open(os.path.join(OUT, "29_report.md"), "w", encoding="utf-8") as f:
            f.write(head + "\n" + "\n".join(lines) + "\n")
    main()


STEPS = {"29": run_29}


if __name__ == "__main__":
    for k in (sys.argv[1:] or list(STEPS)):
        print(f"\n########## 02_od_preprocess.py : {k} ##########", flush=True)
        STEPS[k]()
