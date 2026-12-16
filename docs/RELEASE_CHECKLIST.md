# Release checklist

## Open
- [ ] Source and licence documented for Gold and Copper (and confirmed for all 12 series)
- [ ] Preprint posted and linked from README and CITATION.cff

## Full code release (v1.0)
- [ ] Final pipeline recovered: CVAE, lightweight diffusion, classical generators (MVN, Student-t, Gaussian copula, bootstrap, block bootstrap, FHS, regime-aware), CVaR optimiser with turnover penalty, walk-forward runner, block-bootstrap + Benjamini–Hochberg tests
- [ ] Code refactored into `src/`, configs in `configs/` (splits, base, CVAE, diffusion)
- [ ] Seeds 42, 123, 456 fixed and recorded
- [ ] One command per table (`make table3` … `make table7`); outputs match the paper within tolerance
- [ ] Methods for Table III rows "Mix 10%", "Full-hist Gaussian" and "Min Volatility" documented
- [ ] Environment pinned (Python 3.11, solver version recorded)
- [ ] Notebook outputs stripped; no absolute paths, personal emails or credentials
- [ ] Tag `v1.0`; optional Zenodo DOI
