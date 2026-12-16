import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from walkforward_cvar import BacktestEngine, CVaROptimizer

R = np.random.default_rng(0).standard_t(5, (600, 5)) * 0.01


def test_weights_are_long_only_capped_and_sum_to_one():
    w = CVaROptimizer(max_weight=0.30).optimize(R)["weights"]
    assert abs(w.sum() - 1) < 1e-6 and w.min() >= -1e-9 and w.max() <= 0.30 + 1e-9


def test_optimised_cvar_is_no_worse_than_equal_weights():
    p = R.mean(1)
    equal = -p[p <= np.percentile(p, 5)].mean()
    assert CVaROptimizer(turnover_penalty=0).optimize(R)["cvar"] <= equal + 1e-9


def test_cvar_is_the_tail_mean_and_not_the_quantile():
    r = pd.Series(R[:, 0])
    m = BacktestEngine(pd.DataFrame(R), list(range(5)))._compute_metrics(r, pd.Series([0.0]))
    assert m["cvar_05"] == r[r <= r.quantile(0.05)].mean()
    assert m["cvar_05"] < m["var_05"]


def test_scenarios_never_include_the_current_day_or_later():
    df = pd.DataFrame(R, index=pd.bdate_range("2020-01-01", periods=600), columns=list("ABCDE"))
    s = BacktestEngine(df, list("ABCDE"))._get_scenarios(df.index[300], "historical", 252)
    assert np.array_equal(s, R[48:300])
