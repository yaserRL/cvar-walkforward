"""Download the public series used to build the 12-series daily panel.

Fama-French 5 factors (daily) come from the Kenneth R. French Data Library;
the FX and Treasury series come from FRED. Gold and copper are not fetched
here: see data/README.md.
"""
from __future__ import annotations

import argparse
import io
import zipfile
from pathlib import Path

import pandas as pd
import requests

FF5_URL = (
    "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
    "F-F_Research_Data_5_Factors_2x3_daily_CSV.zip"
)
FRED_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={series}"
FRED_SERIES = {
    "DEXJPUS": "DEXJPUS",  # JPY per USD
    "US_2Y": "DGS2",
    "US_5Y": "DGS5",
    "US_10Y": "DGS10",
    "Brent": "DCOILBRENTEU",  # EIA Brent spot, via FRED
}
FF_COLS = ["Mkt-RF", "SMB", "HML", "RMW", "CMA"]
TIMEOUT = 60


def fetch_ff5() -> pd.DataFrame:
    r = requests.get(FF5_URL, timeout=TIMEOUT)
    r.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(r.content)) as z:
        raw = z.read(z.namelist()[0]).decode("latin-1").splitlines()
    start = next(i for i, line in enumerate(raw) if line.strip().startswith(",Mkt-RF"))
    rows = [line for line in raw[start + 1 :] if line[:8].strip().isdigit()]
    df = pd.read_csv(io.StringIO("\n".join(rows)), header=None,
                     names=["DATE", *FF_COLS, "RF"])
    df["DATE"] = pd.to_datetime(df["DATE"].astype(str), format="%Y%m%d")
    return df.set_index("DATE")[FF_COLS]


def fetch_fred(series: str) -> pd.Series:
    r = requests.get(FRED_URL.format(series=series), timeout=TIMEOUT)
    r.raise_for_status()
    s = pd.read_csv(io.StringIO(r.text), na_values=".")
    s.columns = ["DATE", series]
    s["DATE"] = pd.to_datetime(s["DATE"])
    return s.set_index("DATE")[series]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("data/raw"))
    p.add_argument("--start", default="1990-01-01")
    p.add_argument("--end", default="2025-04-30")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    ff = fetch_ff5().loc[a.start : a.end]
    ff.to_csv(a.out / "ff5_daily.csv")
    print(f"ff5_daily.csv: {len(ff)} rows")

    fred = pd.concat({name: fetch_fred(sid) for name, sid in FRED_SERIES.items()}, axis=1)
    fred = fred.loc[a.start : a.end]
    fred.to_csv(a.out / "fred_daily.csv")
    print(f"fred_daily.csv: {len(fred)} rows, columns {list(fred.columns)}")


if __name__ == "__main__":
    main()
