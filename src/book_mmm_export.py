"""書籍（金本『因果推論』7 章、chap7_MMM.ipynb）の MMM を Conjura に当てはめるための入力を書き出す。
M3-4 と同じ 65 系列・5 媒体・同じ第 1 段の制御関数 Ĉ（phase5_m3_spec.build）を使う。
系列ごとに、その系列で使える媒体（ok_media）だけを channel にする。最初の L0 週は Ĉ が定義されないので、両モデルとも除く。
出力：results/book_mmm_input.csv（系列 × 週の長い表）。
使い方：PYTHONPATH=src .venv/bin/python src/book_mmm_export.py
"""
import sys

sys.path.insert(0, "src")
import numpy as np
import pandas as pd

import phase5_m3_multi as P3
import phase5_m3_spec as SP
from mmm import model as mm
from phase5_m3_fit import FX, RAW

P, cf, _ = SP.build(n_ho=0)
w = P["_w"]
cur = pd.read_csv(RAW, usecols=["MMM_TIMESERIES_ID", "CURRENCY_CODE"]).drop_duplicates("MMM_TIMESERIES_ID") \
    .set_index("MMM_TIMESERIES_ID").CURRENCY_CODE
rows = []
for g, (sid, d) in enumerate(w.groupby("mmm_timeseries_id", sort=True)):
    assert sid == P["ids"][g]
    d = d.reset_index(drop=True)
    n = len(d)
    ok = P3.ok_media(d)
    tt = np.arange(n)
    inW = (tt >= n - mm.L - 52) & (tt < n - mm.L)        # mm.mroas と同じ期間 W
    out = pd.DataFrame({"sid": sid, "date_week": d.week, "y": d.rev.to_numpy(), "inW": inW.astype(int),
                        "fx": FX[cur[sid]]})
    for j, m in enumerate(P3.MEDIA):
        s = P3.SHORT[j]
        out[s] = d[m].to_numpy().astype(float) if ok[j] else np.nan
        out[f"cf_{s}"] = cf[g, :n, j] if ok[j] else np.nan
    # 書籍のイベントのダミーにあたるもの：ブラックフライデーの週・クリスマスの週
    wk = d.week
    bf = pd.to_datetime([f"{y}-11-01" for y in wk.dt.year]) + pd.offsets.Week(weekday=3) * 4   # 11 月の第 4 木曜
    out["event_bf"] = ((bf >= wk) & (bf < wk + pd.Timedelta(days=7))).astype(float)
    xm = pd.to_datetime([f"{y}-12-25" for y in wk.dt.year])
    out["event_xmas"] = ((xm >= wk) & (xm < wk + pd.Timedelta(days=7))).astype(float)
    rows.append(out.iloc[P3.L0:].reset_index(drop=True).assign(t=lambda x: np.arange(len(x))))
df = pd.concat(rows, ignore_index=True)
df.to_csv("results/book_mmm_input.csv", index=False)
print(df.sid.nunique(), "系列", len(df), "行")
print(df.groupby("sid")[P3.SHORT].apply(lambda x: x.notna().any()).sum())
print("BF 週の数", df.groupby("sid").event_bf.sum().describe()[["min", "max"]].tolist())
