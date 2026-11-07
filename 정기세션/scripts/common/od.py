# -*- coding: utf-8 -*-
"""OD 자료 공통 함수 (30번에서 옮김)."""
import pandas as pd

from common.baselines import unified_baseline


def daily_excess(series_df, cal, base_events, ctrl_daily):
    """series_df: date × 이름 (일 합계). 통일 기준선 × k (k = 서울 총량 / 그 기준선).
    반환: (초과 DataFrame, 마지막 열의 baseline_method Series, k Series)"""
    def to_panel(s, name):
        return pd.DataFrame({"date": s.index, "station": name, "kind": "합계", "hour": 0, "n": s.to_numpy()})
    cpan = to_panel(ctrl_daily, "서울총량")
    cw = ctrl_daily.to_frame(0)
    cb = unified_baseline(cpan, cal, base_events, "서울총량", "합계", mode="symmetric", control=cw)
    k = (ctrl_daily / cb.set_index("date")["baseline_n"]).rename("k")
    out, meth = {}, None
    for name in series_df.columns:
        b = unified_baseline(to_panel(series_df[name], name), cal, base_events, name, "합계", mode="symmetric", control=cw)
        b = b.set_index("date")
        kk = k.reindex(b.index).where(b["baseline_method"] != "주말통합×대조군k", 1.0)
        out[name] = b["actual_n"] - b["baseline_n"] * kk
        meth = b["baseline_method"]
    return pd.DataFrame(out), meth, k
