"""主分析用の週次パネル（D1: 純売上, D2: All Territories から cab85a01 を除く, D3: 週次 月〜日, D19: 2020-02-10 以降）。"""
import pandas as pd

RAW = "data/raw/conjura_mmm_data.csv"
EXCLUDE = ("cab85a01",)
START = "2020-02-10"   # D19: それ以前は週あたり10系列未満で暦週FEが不安定


def load_weekly(path: str = RAW, start: str | None = START) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = df.columns.str.lower()
    df = df[(df.territory_name == "All Territories") & ~df.mmm_timeseries_id.str.startswith(EXCLUDE)].copy()
    df["date_day"] = pd.to_datetime(df.date_day)
    df["rev"] = df.all_purchases_original_price - df.all_purchases_gross_discount
    df["week"] = df.date_day.dt.to_period("W-SUN").dt.start_time
    num = ["rev", "first_purchases", "all_purchases"] + [c for c in df.columns if c.endswith("_spend")]
    w = df.groupby(["mmm_timeseries_id", "week"]).agg(
        **{c: (c, "sum") for c in num}, ndays=("date_day", "size")).reset_index()
    w = w[w.ndays == 7].drop(columns="ndays")   # 端の不完全な週を除外
    return w if start is None else w[w.week >= start].reset_index(drop=True)
