# Generative Scenario Augmentation for CVaR-Optimised Multi-Asset Risk-Factor Exposures

Accepted for presentation at IEEE CIFEr 2026 (Tokyo, Japan, 10–11 September 2026); not presented and not included in the conference proceedings.

Companion repository for the paper

> **Generative Scenario Augmentation for CVaR-Optimised Multi-Asset Risk-Factor Exposures: A Walk-Forward Evaluation**
> Yaser Kord, Andre Santos, Nicola Cantarutti
> Manuscript, 2026. The PDF is not included here.

> **Status:** the core CVaR optimisation and walk-forward backtest engine is in `src/walkforward_cvar.py`. The scenario generators (CVAE, diffusion, classical baselines) and the scripts behind the paper's tables are **not included**, so the results in the abstract cannot be reproduced from this repository alone. See [`docs/RELEASE_CHECKLIST.md`](docs/RELEASE_CHECKLIST.md).

## Abstract

We evaluate whether synthetic one-day scenarios from deep generative models change the downstream behaviour of a turnover-penalised CVaR-optimised allocation over non-tradeable multi-asset risk-factor exposures. The study compares a conditional variational autoencoder (CVAE) and a lightweight diffusion control with classical scenario generators, including Gaussian, Student-t, empirical-marginal Gaussian copula, bootstrap, filtered historical simulation (FHS), regime-aware controls, and a strict 252-day no-augmentation historical reference. Because the optimiser directly minimises CVaR plus a turnover penalty, realised Tail5/CVaR5 loss is the primary endpoint; Sharpe, drawdown, turnover and concentration are secondary diagnostics.

On the cleaned 12-factor panel from 1990–2025, the best strict realised-tail baseline is the Gaussian copula (Tail5 = −24.58 bps/day, Sharpe = 0.728). CVAE Mix 20% is the strongest generative configuration (Tail5 = −24.93 bps/day, Sharpe = 0.671): it improves on the Hist-252 reference and the regime-conditional Gaussian, but does not dominate the Gaussian copula, Gaussian MVN or Student-t on strict realised tail loss. Across 660 matched generator–baseline–split–configuration comparisons, CVAE improves Tail5 in 62.1% of tests (median ΔTail5 = +0.99 bps; Benjamini–Hochberg-significant CVaR5 differences in 64.4%).

**Take-away:** mixed CVAE augmentation is competitive with strong classical scenario generators, while classical copula models remain the strict realised-tail benchmark.

## Repository layout

| Path | Contents |
|---|---|
| `src/walkforward_cvar.py` | CVaR optimiser (turnover-penalised, long-only), walk-forward backtest with weight drift and transaction costs, performance metrics, block-bootstrap test |
| `data/` | How to rebuild the 12-series daily panel (no raw data is redistributed) |
| `scripts/download_public_data.py` | Downloads the Fama–French and FRED series |
| `results/` | Published result tables (added with the pipeline release) |
| `docs/RELEASE_CHECKLIST.md` | What remains before the full code release |

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/download_public_data.py --out data/raw

# run the historical-scenario CVaR backtest on a daily panel
python src/walkforward_cvar.py --data path/to/panel.csv --eval-start 2015-01-01 --out backtest_results
```

The panel CSV needs a `DATE` column, one column per series (levels or returns) and, optionally, a `regime_id` column. Run `python src/walkforward_cvar.py --help` for all options.

## Scope

The allocations are over non-tradeable risk-factor exposures. This is a methodological comparison of scenario generators, not a trading strategy and not investment advice.

## Citation

```bibtex
@misc{kord2026generative,
  title  = {Generative Scenario Augmentation for {CVaR}-Optimised Multi-Asset Risk-Factor Exposures: A Walk-Forward Evaluation},
  author = {Kord, Yaser and Santos, Andre and Cantarutti, Nicola},
  year   = {2026},
  note   = {Preprint}
}
```

## License

Code: MIT (see `LICENSE`). The paper text is not covered by this license. Third-party data remain under their providers' terms.
