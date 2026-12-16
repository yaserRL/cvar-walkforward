"""
CVaR portfolio optimisation and walk-forward backtest.

Core engine used in the project behind "Generative Scenario Augmentation for
CVaR-Optimised Multi-Asset Risk-Factor Exposures: A Walk-Forward Evaluation"
(Kord, Santos, Cantarutti, 2026). It contains:

- DataLoader: loads the daily panel and converts levels to simple returns
- CVaROptimizer: long-only CVaR minimisation with a turnover penalty (SLSQP)
- BacktestEngine: walk-forward rebalancing with weight drift and transaction costs
- block_bootstrap_test: block-bootstrap test of the Sharpe-ratio difference
- SyntheticScenarioGenerator: optional hook for a trained generative model

Scenario sources: a rolling historical window ("historical") or a trained
generator ("synthetic"). The generative models themselves are not included.

Usage:
    python src/walkforward_cvar.py --data final_dataset_PELT_2019.csv --eval-start 2015-01-01

Outputs (in --out): weights_*.csv, returns_*.csv, comparison.csv, bootstrap_test.csv
"""

import numpy as np
import pandas as pd
from pathlib import Path
import pickle
from scipy.optimize import minimize
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# Try to import torch for GAN functionality (optional)
try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    print("Warning: PyTorch not available. Synthetic scenario generation disabled.")


# ============================================================================
# CLASS: DataLoader
# ============================================================================
class DataLoader:
    """Load and preprocess historical financial data."""

    def __init__(self, csv_path):
        """
        Parameters:
        -----------
        csv_path : str
            Path to final_dataset_PELT_2019.csv
        """
        self.csv_path = csv_path
        self.df = None
        self.asset_cols = None
        self.return_type = None  # Track what we loaded

    def load_data(self):
        """Load and process the CSV file."""
        print("=" * 70)
        print("LOADING DATA")
        print("=" * 70)

        # Load CSV
        self.df = pd.read_csv(self.csv_path)
        print(f"Loaded {len(self.df)} rows from {self.csv_path}")

        # Parse dates
        self.df['DATE'] = pd.to_datetime(self.df['DATE'])
        self.df = self.df.set_index('DATE')
        print(f"Date range: {self.df.index[0].date()} to {self.df.index[-1].date()}")

        # Identify asset columns
        exclude_cols = {'regime_id', 'regime_name'}
        self.asset_cols = [col for col in self.df.columns if col not in exclude_cols]
        print(f"Assets: {len(self.asset_cols)} -> {self.asset_cols}")

        # Convert to SIMPLE returns consistently
        print("\nConverting to SIMPLE returns...")
        sample_max = self.df[self.asset_cols].iloc[:100].abs().max().max()

        if sample_max > 1.0:
            # Data is cumulative -> convert to simple returns
            print(f"Data is cumulative (max={sample_max:.2f})")
            for col in self.asset_cols:
                self.df[col] = self.df[col].pct_change()  # Simple returns: (P_t - P_{t-1}) / P_{t-1}
            self.df = self.df.iloc[1:]  # Drop first row (NaN)
            print("Converted to SIMPLE returns via .pct_change()")
            self.return_type = 'simple'
        else:
            # Assume already in returns format
            print(f"Data already in returns format (max={sample_max:.4f})")
            # Check if log or simple by inspecting magnitude
            if sample_max < 0.5:  # Likely log returns (typically |r| < 0.2)
                print("Warning: WARNING: Data appears to be LOG returns (converting to simple)...")
                for col in self.asset_cols:
                    self.df[col] = np.exp(self.df[col]) - 1  # Convert log -> simple
                print("Converted log returns to simple returns")
            self.return_type = 'simple'

        # Handle NaN values
        nan_count = self.df[self.asset_cols].isna().sum().sum()
        if nan_count > 0:
            print(f"Warning: Found {nan_count} NaN values")
            self.df[self.asset_cols] = self.df[self.asset_cols].fillna(0)  # Zero for missing returns
            print(f"Filled {nan_count} NaN values with 0")

        # Ensure regime_id is integer
        if 'regime_id' in self.df.columns:
            self.df['regime_id'] = self.df['regime_id'].astype(int)

        print(f"\nData ready: {len(self.df)} periods, {len(self.asset_cols)} assets")
        print(f"Return type: {self.return_type.upper()}")
        print(f"Return range: [{self.df[self.asset_cols].min().min():.4f}, {self.df[self.asset_cols].max().max():.4f}]")
        print("=" * 70)

        return self.df


# ============================================================================
# CLASS: SyntheticScenarioGenerator
# ============================================================================
class SyntheticScenarioGenerator:
    """Generate synthetic scenarios from trained TimeGAN models ."""

    def __init__(self, models_dir=None, normalization_file=None):
        """
        Parameters:
        -----------
        models_dir : str or None
            Directory containing timegan_regime_{0,1,2,3}.pth
        normalization_file : str or None
            Path to normalization.pkl
        """
        self.models_dir = Path(models_dir) if models_dir else None
        self.norm_file = normalization_file
        self.models = {}
        self.norm_params = None

        if self.models_dir and self.norm_file:
            self.load_models()

    def load_models(self):
        """Load trained TimeGAN models."""
        if not TORCH_AVAILABLE:
            print("Warning: PyTorch not available. Cannot load GAN models.")
            return

        try:
            from TimeGAN import load_models as load_timegan

            # Load normalization parameters
            with open(self.norm_file, 'rb') as f:
                self.norm_params = pickle.load(f)
            print("Loaded normalization parameters")

            # Check for correct keys
            if 'featurecols' not in self.norm_params:
                raise KeyError("normalization.pkl must contain 'featurecols' key ")

            # GAN architecture parameters
            n_features = len(self.norm_params['featurecols'])
            parameters = {
                'hidden_dim': 24,
                'num_layers': 3,
                'module': 'gru',
                'features': n_features,
                'activation': torch.sigmoid,
                'device': torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            }

            # Load models for each regime
            for regime_id in range(4):
                model_path = self.models_dir / f'timegan_regime_{regime_id}.pth'
                if model_path.exists():
                    Generator, Embedder, Supervisor, Recovery = load_timegan(
                        parameters=parameters,
                        path=str(model_path),
                        device=parameters['device']
                    )
                    Generator.eval()
                    Supervisor.eval()
                    Recovery.eval()

                    self.models[regime_id] = {
                        'Generator': Generator,
                        'Supervisor': Supervisor,
                        'Recovery': Recovery,
                        'device': parameters['device']
                    }
                    print(f"Loaded GAN for Regime {regime_id}")

            print(f"Loaded {len(self.models)} GAN models")

        except Exception as e:
            print(f"Warning: Could not load GAN models: {e}")
            self.models = {}

    def generate_scenarios(self, regime_id, n_scenarios=1000, seq_len=24):
        """
        Generate synthetic scenarios for a regime.

        Returns SIMPLE returns (not log returns).
        """
        if regime_id not in self.models:
            print(f"Warning: No model for regime {regime_id}, using historical fallback")
            return None

        try:
            from TimeGAN import generate_timegan_data

            models = self.models[regime_id]

            # Generate synthetic data (normalized)
            with torch.no_grad():
                synthetic_normalized = generate_timegan_data(
                    Generator=models['Generator'],
                    Recovery=models['Recovery'],
                    Supervisor=models['Supervisor'],
                    num_samples=n_scenarios,
                    seq_len=seq_len,
                    F=len(self.norm_params['featurecols']),  # use featurecols
                    device=models['device'],
                )

            # Denormalize
            mu = self.norm_params.get('mean', 0)
            sigma = self.norm_params.get('std', 1)
            synthetic_denormalized = synthetic_normalized * sigma + mu

            # Extract last timestep and convert log returns -> simple returns
            scenarios_log = synthetic_denormalized[:, -1, :]  # Shape: (n_scenarios, n_features)
            scenarios_simple = np.exp(scenarios_log) - 1  # Convert log -> simple returns

            # Sanity check
            if np.any(np.isnan(scenarios_simple)):
                print(f"Warning: NaN in generated scenarios for regime {regime_id}")
                return None

            return scenarios_simple  # Shape: (n_scenarios, n_assets)

        except Exception as e:
            print(f"Error: Error generating scenarios: {e}")
            return None


# ============================================================================
# CLASS: CVaROptimizer
# ============================================================================
class CVaROptimizer:
    """CVaR portfolio optimization."""

    def __init__(self, alpha=0.05, max_weight=0.30, turnover_penalty=0.01):
        """
        Parameters:
        -----------
        alpha : float
            CVaR confidence level (0.05 = 95% CVaR)
        max_weight : float
            Maximum weight per asset
        turnover_penalty : float
            Penalty for portfolio turnover
        """
        self.alpha = alpha
        self.max_weight = max_weight
        self.turnover_penalty = turnover_penalty

    def optimize(self, scenarios, prev_weights=None, method='cvar'):
        """
        Optimize portfolio.

        Parameters:
        -----------
        scenarios : np.array
            Shape (n_scenarios, n_assets) - SIMPLE returns
        prev_weights : np.array or None
            Previous weights for turnover penalty
        method : str
            'cvar' - CVaR optimization
            'meanvar' - Mean-variance (Markowitz)

        Returns:
        --------
        result : dict
            weights: optimal weights
            cvar: CVaR value
            success: optimization success flag
        """
        n_scenarios, n_assets = scenarios.shape

        if method == 'cvar':
            return self._optimize_cvar(scenarios, prev_weights, n_assets)
        elif method == 'meanvar':
            return self._optimize_meanvar(scenarios, prev_weights, n_assets)
        else:
            raise ValueError(f"Unknown method: {method}")

    def _optimize_cvar(self, scenarios, prev_weights, n_assets):
        """CVaR optimization."""
        def objective(w):
            # Portfolio returns for each scenario
            portfolio_returns = scenarios @ w

            # CVaR: mean of alpha% worst returns
            var_threshold = np.percentile(portfolio_returns, self.alpha * 100)
            tail_losses = portfolio_returns[portfolio_returns <= var_threshold]
            cvar = -tail_losses.mean() if len(tail_losses) > 0 else -var_threshold

            # Turnover penalty
            if prev_weights is not None:
                turnover = np.sum(np.abs(w - prev_weights))
                cvar += self.turnover_penalty * turnover

            return cvar

        # Constraints and bounds
        constraints = {'type': 'eq', 'fun': lambda w: np.sum(w) - 1.0}
        bounds = [(0.0, self.max_weight) for _ in range(n_assets)]
        w0 = np.ones(n_assets) / n_assets

        # Optimize
        result = minimize(
            fun=objective,
            x0=w0,
            method='SLSQP',
            bounds=bounds,
            constraints=constraints,
            options={'maxiter': 10000, 'ftol': 1e-9}
        )

        optimal_weights = result.x
        portfolio_returns = scenarios @ optimal_weights
        var_value = np.percentile(portfolio_returns, self.alpha * 100)
        cvar_value = -portfolio_returns[portfolio_returns <= var_value].mean()

        return {
            'weights': optimal_weights,
            'cvar': cvar_value,
            'var': -var_value,
            'success': result.success,
            'message': result.message
        }

    def _optimize_meanvar(self, scenarios, prev_weights, n_assets):
        """Mean-variance optimization."""
        # Compute mean and covariance
        mean_returns = scenarios.mean(axis=0)
        cov_matrix = np.cov(scenarios.T)

        def objective(w):
            return w @ cov_matrix @ w  # Minimize variance

        def constraint_return(w):
            return w @ mean_returns - 0.0015  # Target return

        constraints = [
            {'type': 'eq', 'fun': lambda w: np.sum(w) - 1.0},
            {'type': 'ineq', 'fun': constraint_return}
        ]
        bounds = [(0.0, self.max_weight) for _ in range(n_assets)]
        w0 = np.ones(n_assets) / n_assets

        result = minimize(
            fun=objective,
            x0=w0,
            method='SLSQP',
            bounds=bounds,
            constraints=constraints,
            options={'maxiter': 10000, 'ftol': 1e-9}
        )

        return {
            'weights': result.x,
            'cvar': np.nan,
            'var': np.nan,
            'success': result.success,
            'message': result.message
        }


# ============================================================================
# CLASS: BacktestEngine
# ============================================================================
class BacktestEngine:
    """Complete backtesting engine."""

    def __init__(self, historical_df, asset_cols, scenario_generator=None):
        """
        Parameters:
        -----------
        historical_df : pd.DataFrame
            Historical data with SIMPLE returns
        asset_cols : list
            List of asset column names
        scenario_generator : SyntheticScenarioGenerator or None
            Generator for synthetic scenarios
        """
        self.df = historical_df
        self.asset_cols = asset_cols
        self.scenario_gen = scenario_generator
        self.optimizer = CVaROptimizer(alpha=0.05, max_weight=0.30)

    def run_backtest(self, start_date=None, end_date=None, rebalance_freq=21,
                     method='historical', window_size=252, transaction_cost=0.001):
        """
        Run complete backtest.

        Parameters:
        -----------
        start_date : str or None
            Start date
        end_date : str or None
            End date
        rebalance_freq : int
            Rebalance every N days
        method : str
            'historical' - Historical scenarios baseline
            'synthetic' - generator scenarios
        window_size : int
            Historical window size
        transaction_cost : float
            Transaction cost (bps as decimal, e.g., 0.001 = 10 bps)

        Returns:
        --------
        results : dict
            weights: Portfolio weights over time
            returns: Realized returns
            metrics: Performance metrics
        """
        print(f"{'=' * 70}")
        print(f"RUNNING BACKTEST: {method.upper()} METHOD")
        print(f"{'=' * 70}")

        # Setup dates
        if start_date is None:
            start_date = self.df.index[window_size]
        else:
            start_date = pd.to_datetime(start_date)

        if end_date is None:
            end_date = self.df.index[-1]
        else:
            end_date = pd.to_datetime(end_date)

        mask = (self.df.index >= start_date) & (self.df.index <= end_date)
        trading_dates = self.df.index[mask]

        print(f"Period: {start_date.date()} to {end_date.date()}")
        print(f"Total days: {len(trading_dates)}")
        print(f"Rebalance frequency: {rebalance_freq} days")

        # Storage
        weights_list = []
        returns_list = []
        dates_list = []
        transaction_costs_list = []
        prev_weights = None

        # Main backtest loop
        for i, date in enumerate(trading_dates):
            # Check if rebalance day
            if i % rebalance_freq != 0 and i > 0:
                # Not a rebalance day -> drift weights with market
                if prev_weights is not None:
                    actual_returns = self.df.loc[date, self.asset_cols].values

                    # Weight drift: w_t = w_{t-1} * (1 + r_t) / sum(w_{t-1} * (1 + r_t))
                    drifted_values = prev_weights * (1 + actual_returns)
                    drifted_weights = drifted_values / np.sum(drifted_values)

                    # Portfolio return
                    portfolio_return = np.dot(prev_weights, actual_returns)

                    weights_list.append(drifted_weights)
                    dates_list.append(date)
                    returns_list.append(portfolio_return)
                    transaction_costs_list.append(0.0)  # No trading

                    prev_weights = drifted_weights
                continue

            # Rebalance day
            try:
                # Get scenarios
                scenarios = self._get_scenarios(date, method, window_size)

                if scenarios is None:
                    # Fallback to equal weight
                    optimal_weights = np.ones(len(self.asset_cols)) / len(self.asset_cols)
                else:
                    # Optimize
                    result = self.optimizer.optimize(scenarios, prev_weights)
                    if result['success']:
                        optimal_weights = result['weights']
                    else:
                        # Optimization failed -> keep previous or equal weight
                        optimal_weights = prev_weights if prev_weights is not None else np.ones(len(self.asset_cols)) / len(self.asset_cols)

            except Exception as e:
                print(f"Error: Error at {date.date()}: {e}")
                optimal_weights = prev_weights if prev_weights is not None else np.ones(len(self.asset_cols)) / len(self.asset_cols)

            # Compute transaction cost
            if prev_weights is not None:
                turnover = np.sum(np.abs(optimal_weights - prev_weights))
                tc = turnover * transaction_cost
            else:
                tc = transaction_cost  # Initial allocation cost

            # Store weights
            weights_list.append(optimal_weights)
            dates_list.append(date)
            transaction_costs_list.append(tc)

            # Compute realized return (AFTER rebalancing, net of costs)
            actual_returns = self.df.loc[date, self.asset_cols].values
            portfolio_return = np.dot(optimal_weights, actual_returns) - tc
            returns_list.append(portfolio_return)

            prev_weights = optimal_weights

            # Progress
            if (i + 1) % 100 == 0:
                print(f"Progress: {i + 1}/{len(trading_dates)} days")

        print(f"Backtest complete")
        print("=" * 70)

        # Create DataFrames
        weights_df = pd.DataFrame(weights_list, index=dates_list, columns=self.asset_cols)
        returns_series = pd.Series(returns_list, index=dates_list)
        tc_series = pd.Series(transaction_costs_list, index=dates_list)

        # Compute metrics
        metrics = self._compute_metrics(returns_series, tc_series)

        return {
            'weights': weights_df,
            'returns': returns_series,
            'transaction_costs': tc_series,
            'metrics': metrics
        }

    def _get_scenarios(self, date, method, window_size):
        """Get scenarios for optimization."""
        if method == 'historical':
            # Historical scenarios
            end_idx = self.df.index.get_loc(date)
            start_idx = max(0, end_idx - window_size)
            window_df = self.df[self.asset_cols].iloc[start_idx:end_idx]
            return window_df.values  # Shape: (window_size, n_assets)

        elif method == 'synthetic':
            # Synthetic scenarios
            if self.scenario_gen is None or len(self.scenario_gen.models) == 0:
                print(f"Warning: No GAN models, falling back to historical")
                return self._get_scenarios(date, 'historical', window_size)

            # Get regime
            regime_id = int(self.df.loc[date, 'regime_id']) if 'regime_id' in self.df.columns else 0

            # Generate scenarios
            scenarios = self.scenario_gen.generate_scenarios(regime_id, n_scenarios=1000)

            if scenarios is None:
                # Fallback to historical
                return self._get_scenarios(date, 'historical', window_size)

            return scenarios  # Shape: (1000, n_assets)

        else:
            raise ValueError(f"Unknown method: {method}")

    def _compute_metrics(self, returns, transaction_costs):
        """Compute performance metrics."""
        # Annualized return (simple returns)
        ann_return = returns.mean() * 252

        # Annualized volatility
        ann_vol = returns.std() * np.sqrt(252)

        # Sharpe ratio
        sharpe = ann_return / ann_vol if ann_vol > 0 else 0

        # Cumulative return (simple returns)
        cumulative = (1 + returns).cumprod()
        total_return = cumulative.iloc[-1] - 1 if len(cumulative) > 0 else 0

        # Maximum drawdown
        running_max = cumulative.cummax()
        drawdown = (cumulative - running_max) / running_max
        max_drawdown = drawdown.min()

        # Calmar ratio
        calmar = ann_return / abs(max_drawdown) if max_drawdown != 0 else 0

        # VaR: tail quantile. CVaR: mean of the returns at or below it.
        var_05, var_01 = returns.quantile(0.05), returns.quantile(0.01)
        cvar_05 = returns[returns <= var_05].mean()
        cvar_01 = returns[returns <= var_01].mean()

        # Transaction costs
        total_tc = transaction_costs.sum()
        avg_tc = transaction_costs.mean()

        return {
            'ann_return': ann_return,
            'ann_vol': ann_vol,
            'sharpe': sharpe,
            'total_return': total_return,
            'max_drawdown': max_drawdown,
            'calmar': calmar,
            'var_05': var_05,
            'var_01': var_01,
            'cvar_05': cvar_05,
            'cvar_01': cvar_01,
            'total_transaction_costs': total_tc,
            'avg_transaction_cost': avg_tc
        }


# ============================================================================
# FUNCTION: Block Bootstrap Test
# ============================================================================
def block_bootstrap_test(returns_a, returns_b, n_bootstraps=1000, block_size=21):
    """
    Block bootstrap test for difference in Sharpe ratios .

    More robust than paired t-test for financial returns.
    """
    returns_a = np.array(returns_a)
    returns_b = np.array(returns_b)
    n = len(returns_a)

    # Observed difference
    sharpe_a = returns_a.mean() / returns_a.std() * np.sqrt(252)
    sharpe_b = returns_b.mean() / returns_b.std() * np.sqrt(252)
    obs_diff = sharpe_b - sharpe_a

    # Bootstrap
    boot_diffs = []
    for _ in range(n_bootstraps):
        # Sample blocks
        n_blocks = int(np.ceil(n / block_size))
        boot_indices = []
        for _ in range(n_blocks):
            start = np.random.randint(0, n - block_size + 1)
            boot_indices.extend(range(start, start + block_size))
        boot_indices = boot_indices[:n]

        # Compute bootstrap difference
        boot_a = returns_a[boot_indices]
        boot_b = returns_b[boot_indices]
        boot_sharpe_a = boot_a.mean() / boot_a.std() * np.sqrt(252)
        boot_sharpe_b = boot_b.mean() / boot_b.std() * np.sqrt(252)
        boot_diffs.append(boot_sharpe_b - boot_sharpe_a)

    boot_diffs = np.array(boot_diffs)

    # Two-sided p-value
    p_value = np.mean(np.abs(boot_diffs) >= np.abs(obs_diff))

    # Confidence interval
    ci_lower = np.percentile(boot_diffs, 2.5)
    ci_upper = np.percentile(boot_diffs, 97.5)

    return {
        'observed_diff': obs_diff,
        'p_value': p_value,
        'ci_lower': ci_lower,
        'ci_upper': ci_upper,
        'significant': p_value < 0.05
    }


# ============================================================================
# MAIN EXECUTION
# ============================================================================
def main():
    """Main execution function."""
    print("=" * 70)
    print("UNIFIED OPTIMIZATION PIPELINE")
    print("=" * 70)
    print("Mode: Complete backtesting with comparison")
    print("=" * 70)

    # ========================================================================
    # CONFIGURATION
    # ========================================================================

    import argparse
    p = argparse.ArgumentParser(description="CVaR walk-forward backtest")
    p.add_argument("--data", default="final_dataset_PELT_2019.csv", help="daily panel CSV (DATE, asset columns, optional regime_id)")
    p.add_argument("--models-dir", default=None, help="directory with trained generator checkpoints (optional)")
    p.add_argument("--norm-file", default=None, help="normalisation pickle for the generator (optional)")
    p.add_argument("--eval-start", default="2015-01-01")
    p.add_argument("--eval-end", default=None)
    p.add_argument("--rebalance", type=int, default=21, help="rebalance every N trading days")
    p.add_argument("--window", type=int, default=252, help="historical window length")
    p.add_argument("--tc", type=float, default=0.001, help="transaction cost per unit turnover (0.001 = 10 bps)")
    p.add_argument("--out", default="backtest_results")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    np.random.seed(args.seed)

    HISTORICAL_CSV = args.data
    GAN_MODELS_DIR = args.models_dir
    GAN_NORM_FILE = args.norm_file
    REBALANCE_FREQ = args.rebalance
    WINDOW_SIZE = args.window
    TRANSACTION_COST = args.tc
    EVAL_START = args.eval_start  # must be out-of-sample for any trained generator
    EVAL_END = args.eval_end
    OUTPUT_DIR = args.out
    Path(OUTPUT_DIR).mkdir(exist_ok=True, parents=True)

    # ========================================================================
    # STEP 1: Load Historical Data
    # ========================================================================
    print("\n" + "=" * 70)
    print("STEP 1: LOAD HISTORICAL DATA")
    print("=" * 70)

    loader = DataLoader(HISTORICAL_CSV)
    df = loader.load_data()

    # Validation: Check regime labels
    if 'regime_id' in df.columns:
        print(f"\nRegime labels found: {sorted(df['regime_id'].unique())}")
        print("Warning: CRITICAL: Ensure these labels are causally available (no lookahead)!")
    else:
        print("\nWarning: No regime_id column found. GAN method will use regime 0 for all periods.")

    # ========================================================================
    # STEP 2: Load GAN Models (Optional)
    # ========================================================================
    print("\n" + "=" * 70)
    print("STEP 2: LOAD GAN MODELS (OPTIONAL)")
    print("=" * 70)

    scenario_gen = None
    if GAN_MODELS_DIR and GAN_NORM_FILE and TORCH_AVAILABLE:
        print("Initializing synthetic scenario generator...")
        scenario_gen = SyntheticScenarioGenerator(GAN_MODELS_DIR, GAN_NORM_FILE)
        if len(scenario_gen.models) > 0:
            print(f"GAN scenarios enabled ({len(scenario_gen.models)} regimes)")
        else:
            print("GAN scenarios disabled (models not loaded)")
    else:
        print("GAN scenarios disabled (paths not configured or PyTorch unavailable)")

    # ========================================================================
    # STEP 3: Initialize Backtest Engine
    # ========================================================================
    print("\n" + "=" * 70)
    print("STEP 3: INITIALIZE BACKTEST ENGINE")
    print("=" * 70)

    backtest = BacktestEngine(
        historical_df=df,
        asset_cols=loader.asset_cols,
        scenario_generator=scenario_gen
    )
    print("Backtest engine initialized")

    # ========================================================================
    # STEP 4: Run Baseline (Historical)
    # ========================================================================
    print("\n" + "=" * 70)
    print("STEP 4: RUN BASELINE STRATEGY (HISTORICAL)")
    print("=" * 70)

    results_baseline = backtest.run_backtest(
        start_date=EVAL_START,
        end_date=EVAL_END,
        rebalance_freq=REBALANCE_FREQ,
        method='historical',
        window_size=WINDOW_SIZE,
        transaction_cost=TRANSACTION_COST
    )

    # Save baseline results
    results_baseline['weights'].to_csv(f'{OUTPUT_DIR}/weights_baseline.csv')
    results_baseline['returns'].to_csv(f'{OUTPUT_DIR}/returns_baseline.csv')

    # Print baseline metrics
    print("\nBASELINE PERFORMANCE")
    print("-" * 70)
    for key, value in results_baseline['metrics'].items():
        if isinstance(value, float):
            if 'return' in key.lower() or 'drawdown' in key.lower() or 'cvar' in key.lower() or 'cost' in key.lower():
                print(f"{key:30s} {value*100:8.2f}%")
            else:
                print(f"{key:30s} {value:8.4f}")
    print("-" * 70)

    # ========================================================================
    # STEP 5: Run GAN Method (if available)
    # ========================================================================
    if scenario_gen and len(scenario_gen.models) > 0:
        print("\n" + "=" * 70)
        print("STEP 5: RUN SYNTHETIC-SCENARIO STRATEGY")
        print("=" * 70)

        results_gan = backtest.run_backtest(
            start_date=EVAL_START,
            end_date=EVAL_END,
            rebalance_freq=REBALANCE_FREQ,
            method='synthetic',
            window_size=WINDOW_SIZE,
            transaction_cost=TRANSACTION_COST
        )

        # Save GAN results
        results_gan['weights'].to_csv(f'{OUTPUT_DIR}/weights_gan.csv')
        results_gan['returns'].to_csv(f'{OUTPUT_DIR}/returns_gan.csv')

        # Print GAN metrics
        print("\nSYNTHETIC-SCENARIO PERFORMANCE")
        print("-" * 70)
        for key, value in results_gan['metrics'].items():
            if isinstance(value, float):
                if 'return' in key.lower() or 'drawdown' in key.lower() or 'cvar' in key.lower() or 'cost' in key.lower():
                    print(f"{key:30s} {value*100:8.2f}%")
                else:
                    print(f"{key:30s} {value:8.4f}")
        print("-" * 70)

        # ====================================================================
        # STEP 6: Comparison
        # ====================================================================
        print("\n" + "=" * 70)
        print("STEP 6: COMPARISON (BASELINE vs SYNTHETIC)")
        print("=" * 70)

        # Comparison table
        comparison = pd.DataFrame({
            'Baseline': results_baseline['metrics'],
            'Synthetic': results_gan['metrics']
        })
        comparison['Improvement'] = comparison['Synthetic'] - comparison['Baseline']
        comparison['Improvement (%)'] = (comparison['Synthetic'] / comparison['Baseline'] - 1) * 100

        print(comparison)
        print("=" * 70)

        # Save comparison
        comparison.to_csv(f'{OUTPUT_DIR}/comparison.csv')

        # Statistical test (block bootstrap)
        print("\n" + "=" * 70)
        print("STEP 7: STATISTICAL SIGNIFICANCE TEST")
        print("=" * 70)
        print("Method: Block bootstrap (block_size=21, n_bootstraps=1000)")
        print("-" * 70)

        boot_result = block_bootstrap_test(
            results_baseline['returns'],
            results_gan['returns'],
            n_bootstraps=1000,
            block_size=21
        )

        print(f"Observed Sharpe difference:  {boot_result['observed_diff']:.4f}")
        print(f"Bootstrap p-value:           {boot_result['p_value']:.4f}")
        print(f"95% CI:                      [{boot_result['ci_lower']:.4f}, {boot_result['ci_upper']:.4f}]")

        if boot_result['significant']:
            print("\nImprovement is statistically significant (p < 0.05)")
        else:
            print("\nImprovement is not statistically significant (p >= 0.05)")
        print("=" * 70)

        # Save bootstrap results
        pd.DataFrame([boot_result]).to_csv(f'{OUTPUT_DIR}/bootstrap_test.csv')

    else:
        print("\nGAN method skipped (no models loaded)")

    # ========================================================================
    # DONE
    # ========================================================================
    print("\n" + "=" * 70)
    print("COMPLETE!")
    print("=" * 70)
    print(f"Results saved to {OUTPUT_DIR}/")
    print("\nFiles created:")
    print("  - weights_baseline.csv")
    print("  - returns_baseline.csv")
    if scenario_gen and len(scenario_gen.models) > 0:
        print("  - weights_gan.csv")
        print("  - returns_gan.csv")
        print("  - comparison.csv")
        print("  - bootstrap_test.csv")
    print("=" * 70)


if __name__ == '__main__':
    main()
