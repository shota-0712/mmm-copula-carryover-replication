"""Meridian と同じ形の検証（まばらに選んだ週を外す）の部品（2026-12-02）。
Meridian の holdout_id と同じ考え方：検証の週は期間全体からまばらに選び、時期に偏らないようにする。外した週の売上は推定に使わないが、
広告費は持ち越しの計算に使う（https://developers.google.com/meridian/docs/advanced-modeling/holdout-observations）。
マスクの作り方：各ブランドの本の入力の週（results/book_mmm_input.csv、パネルの L0 週目から先）のうち、最初の 4 週（局所水準の初めの値の影響）を除いた週を、
時間の順に 7 つの区間に分け、各区間から約 15% を乱数で選ぶ（層別）。乱数のシードを固定したマスクを 2 通り（A・B）作り、6 つのモデル全部で同じものを使う。
出力：results/sparse/mask_{A,B}.csv（sid, date_week, ho）。作り直し：PYTHONPATH=src .venv/bin/python -m common.sparse
"""
import os

import numpy as np
import pandas as pd

FRAC, NBLK, SKIP = 0.15, 7, 4
SEEDS = {"A": 20261202, "B": 20261203}
L0 = 9                       # phase5_m3_multi.L0 と同じ（パネルの L0 週目から先が本の入力の週）


def make_masks():
    d = pd.read_csv("results/book_mmm_input.csv", usecols=["sid", "date_week"], parse_dates=["date_week"])
    os.makedirs("results/sparse", exist_ok=True)
    for name, seed in SEEDS.items():
        rng = np.random.default_rng(seed); out = []
        for sid, g in d.groupby("sid", sort=True):
            n = len(g); ho = np.zeros(n, bool)
            for blk in np.array_split(np.arange(SKIP, n), NBLK):
                k = int(round(FRAC * len(blk)))
                ho[rng.choice(blk, k, replace=False)] = True
            out.append(pd.DataFrame(dict(sid=sid, date_week=g.date_week.to_numpy(), ho=ho)))
        pd.concat(out).to_csv(f"results/sparse/mask_{name}.csv", index=False)


def book_hold(sid, name):
    """本の入力の週（時間の順）ごとの、外す週の印（bool, 長さ ＝ そのブランドの本の入力の週の数）"""
    m = pd.read_csv(f"results/sparse/mask_{name}.csv")
    return m[m.sid == sid].ho.to_numpy().astype(bool)


def panel_hold(P, name):
    """パネル（phase5_m3_spec.build の P）の位置での、外す週の印（G, T）"""
    m = pd.read_csv(f"results/sparse/mask_{name}.csv")
    G, T = P["mask"].shape; out = np.zeros((G, T), bool)
    for g, sid in enumerate(P["ids"]):
        h = m[m.sid == sid].ho.to_numpy().astype(bool); out[g, L0:L0 + len(h)] = h
    return out


def raw_weeks_filter(raw, P, allowed):
    """日次の元のデータ raw（MMM_TIMESERIES_ID・DATE_DAY）を、パネルの週 allowed（G, T の bool）に入る日だけに絞る。
    ブランドの属性（売上の規模・客単価など）を、推定に使う週だけから作るため（検証の週の売上を属性に入れない）"""
    wk = pd.to_datetime(raw.DATE_DAY) - pd.to_timedelta(pd.to_datetime(raw.DATE_DAY).dt.weekday, unit="D")
    keys = []
    for g, (sid, d) in enumerate(P["_w"].groupby("mmm_timeseries_id", sort=True)):
        w = d.week.to_numpy(); a = allowed[g, :len(w)]
        keys.append(pd.DataFrame(dict(MMM_TIMESERIES_ID=sid, _wk=w[a])))
    ok = pd.concat(keys)
    r = raw.assign(_wk=wk.to_numpy())
    return r.merge(ok, on=["MMM_TIMESERIES_ID", "_wk"], how="inner").drop(columns="_wk")


if __name__ == "__main__":
    make_masks()
    for n in SEEDS:
        m = pd.read_csv(f"results/sparse/mask_{n}.csv"); print(n, "外す週", int(m.ho.sum()), "／", len(m), f"{m.ho.mean():.3f}")
