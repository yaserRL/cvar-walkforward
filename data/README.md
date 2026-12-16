# Data

No raw data are redistributed in this repository. The panel is rebuilt from public sources.

## Panel

Daily, 2 January 1990 – 30 April 2025, 12 series:

| Column | Description | Source | Fetched by script |
|---|---|---|---|
| `Mkt-RF`, `SMB`, `HML`, `RMW`, `CMA` | Fama–French 5 factors (2×3), daily | [Kenneth R. French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html) | yes |
| `DEXJPUS` | Japanese yen per US dollar | FRED `DEXJPUS` | yes |
| `US_2Y`, `US_5Y`, `US_10Y` | US Treasury constant-maturity yields | FRED `DGS2`, `DGS5`, `DGS10` | yes |
| `Brent` | Brent crude spot price | EIA, via FRED `DCOILBRENTEU` | yes |
| `Gold` | Gold price | *to be documented* | no |
| `Copper` | Copper price | *to be documented* | no |

```bash
python scripts/download_public_data.py --out data/raw
```

## Representation in the original panel

The panel used in the paper stores levels, not returns. Checks of the rebuilt series against the original panel:

| Series | Stored as | Check against the public source |
|---|---|---|
| Fama–French factors | cumulative index, ∏(1 + r/100) | matches within ~0.5% (consistent with Data Library revisions) |
| `DEXJPUS` | raw FRED level | exact match |
| `Brent` | price level | correlation 0.999 |
| `US_2Y`, `US_5Y`, `US_10Y` | price-like transform of the yield (≈0.75–1.0) | transform not yet identified; to be documented |
| `Gold` | price level; values ≥ 1,000 contain thousands separators and must be parsed | source to be documented |

## Walk-forward splits and regimes

The paper uses four non-overlapping walk-forward splits with test windows starting in 2004, 2009, 2014 and 2019. Regime labels come from the ADS/Kalman macro pipeline and PELT change-point detection described in Section II of the paper. The split-construction code will be released with the pipeline.

## Terms of use

Each provider's terms apply. Fama–French data: see the Data Library's terms; FRED series: see each series' notes on fred.stlouisfed.org.
