#20210322-长江证券-基础因子研究（十七）：高频因子（十一），高频数据的微观划分

import pandas as pd
import os
import numpy as np
from abc import ABC, abstractmethod
from scipy.stats import spearmanr
import quantstats as qs


# --- Step 0 - Data Configuration ---
def load_tick_data(ticker, date_str):
    """Loads tick data from local storage."""
    file_path = os.path.join(TICK_DIR, f'{ticker}_{date_str}.parquet')
    if os.path.exists(file_path):
        return pd.read_parquet(file_path)
    else:
        return None

def load_1min_data(ticker, date_str):
    """Loads 1-minute bar data from local storage."""
    file_path = os.path.join(MIN_BAR_DIR, f'{ticker}_{date_str}.parquet')
    if os.path.exists(file_path):
        return pd.read_parquet(file_path)
    else:
        return None

def load_daily_data(ticker):
    """Loads daily OHLCV data from local storage."""
    file_path = os.path.join(DAILY_DIR, f'{ticker}.parquet')
    if os.path.exists(file_path):
        return pd.read_parquet(file_path)
    else:
        return None


# ---Step 1: Data Preprocessing ---
def classify_intraday_regime(one_min_data):
    """Classifies 1-min bars into 'normal' and 'abnormal' based on volume."""
    if one_min_data.empty or one_min_data['volume'].sum() == 0:
        return one_min_data.assign(regime=None)

    vol_mean = one_min_data['volume'].mean()
    vol_std = one_min_data['volume'].std()
    threshold = vol_mean + 1 * vol_std

    one_min_data['regime'] = np.where(one_min_data['volume'] > threshold, 'abnormal', 'normal')
    return one_min_data

def process_ticks_to_1min_bars(tick_df):
    """Converts raw tick data to 1-minute OHLCV bars."""
    if tick_df is None or tick_df.empty:
        return None

    tick_df['timestamp'] = pd.to_datetime(tick_df['ts_recv_nanoseconds'] / 1e9, unit='s')
    tick_df = tick_df.set_index('timestamp')
    agg_rules = {
        'price': 'ohlc',
        'size': 'sum',
    }
    min_bars = tick_df.resample('1T').agg(agg_rules)
    min_bars.columns = ['open', 'high', 'low', 'close', 'volume']
    min_bars['amount'] = min_bars['close'] * min_bars['volume']
    min_bars[['open', 'high', 'low', 'close']] = min_bars[['open', 'high', 'low', 'close']].fillna(method='ffill')
    min_bars['volume'] = min_bars['volume'].fillna(0)
    min_bars['amount'] = min_bars['amount'].fillna(0)
    return min_bars


# ---Step 2: Factor Construction ---
def calc_reversal_factor(one_min_data, lookback=30):
    """Calculates the volume-weighted reversal factor."""
    if len(one_min_data) < lookback:
        return np.nan

    data = one_min_data.iloc[-lookback:]
    log_returns = np.log(data['close'] / data['close'].shift(1)).fillna(0)
    weights = data['volume'] / data['volume'].sum()

    if weights.sum() == 0:
        return 0.0

    return np.sum(weights * log_returns)

def calc_volatility_factor(one_min_data):
    """Calculates the volatility factor as the standard deviation of returns."""
    if len(one_min_data) < 2:
        return np.nan

    returns = one_min_data['close'].pct_change().dropna()
    return returns.std()

def calc_liquidity_factor(one_min_data):
    """Calculates the illiquidity factor based on the report's formula."""
    if one_min_data.empty or one_min_data['amount'].sum() == 0:
        return np.nan

    returns = one_min_data['close'].pct_change().abs().dropna()
    total_amount = one_min_data['amount'].sum()

    if total_amount == 0:
        return np.nan

    log_sum_ret = np.sum(np.log1p(returns))
    illiq_value = log_sum_ret - np.log(total_amount)
    return illiq_value


# ---Step 3: Backtest Logic and Trading Rules ---
class FactorBacktester(ABC):
    """Abstract Base Class for factor backtesting."""
    def __init__(self, tickers, start_date, end_date, data_dir, rebalance_freq='M'):
        self.tickers = tickers
        self.start_date = pd.to_datetime(start_date)
        self.end_date = pd.to_datetime(end_date)
        self.data_dir = data_dir
        self.rebalance_dates = pd.date_range(start=self.start_date, end=self.end_date, freq=rebalance_freq)
        self.results = {}

    @abstractmethod
    def calculate_factors_for_date(self, date):
        """Calculates factor values for all tickers on a given date."""
        pass

    def run_backtest(self):
        """Main backtesting loop."""
        all_factor_data = []
        for date in self.rebalance_dates:
            print(f"Processing {date.date()}...")
            factor_lookback_date = date - pd.Timedelta(days=1)
            factors = self.calculate_factors_for_date(factor_lookback_date)
            daily_returns = self.get_forward_returns(date)

            if factors is not None and daily_returns is not None:
                combined = factors.join(daily_returns, how='inner')
                combined['date'] = date
                all_factor_data.append(combined)

        self.results['factor_data'] = pd.concat(all_factor_data).reset_index()
        return self.results

    def get_forward_returns(self, date):
        # Helper to get next period's returns.
        # This function would load daily data and calculate returns until the next rebalance date.
        daily_returns = {}
        next_rebalance_date = (self.rebalance_dates[self.rebalance_dates > date].min()
                                if len(self.rebalance_dates[self.rebalance_dates > date]) > 0
                                else self.end_date)

        for ticker in self.tickers:
            daily_data = load_daily_data(ticker)
            if daily_data is not None:
                daily_data = daily_data.set_index(pd.to_datetime(daily_data['date']))
                # Ensure next_rebalance_date is within the daily_data range.
                if next_rebalance_date <= daily_data.index.max():
                    # Calculate returns from the day *after* the factor date
                    returns = daily_data.loc[date + pd.Timedelta(days=1):next_rebalance_date - pd.Timedelta(days=1), 'close'].pct_change().dropna()
                    if not returns.empty:
                        daily_returns[ticker] = returns.mean() #Simplified using mean return.
        return pd.DataFrame.from_dict(daily_returns, orient='index', columns=['forward_return']) if daily_returns else None

    def evaluate_performance(self, factor_name, higher_is_better=True):
        """Evaluates factor performance using decile analysis and metrics."""
        df = self.results['factor_data'].copy()
        df = df.dropna(subset=[factor_name, 'forward_return'])

        df['decile'] = df.groupby('date')[factor_name].transform(
            lambda x: pd.qcut(x, 10, labels=False, duplicates='drop')
        )

        if not higher_is_better:
            df['decile'] = 9 - df['decile']

        # --- Calculate Metrics ---
        top_decile_returns = df[df['decile'] == 9].groupby('date')['forward_return'].mean()
        bottom_decile_returns = df[df['decile'] == 0].groupby('date')['forward_return'].mean()
        long_short_returns = top_decile_returns - bottom_decile_returns

        annual_ls_return = long_short_returns.mean() * 12 # Monthly rebalancing
        annual_ls_vol = long_short_returns.std() * np.sqrt(12)
        long_short_sharpe = annual_ls_return / annual_ls_vol

        ic_series = df.groupby('date').apply(
            lambda x: spearmanr(x[factor_name], x['forward_return'])[0]
        )
        mean_ic = ic_series.mean()
        icir = mean_ic / ic_series.std()

        market_returns = df.groupby('date')['forward_return'].mean()
        excess_returns = top_decile_returns - market_returns
        annual_excess_return = excess_returns.mean() * 12
        tracking_error = excess_returns.std() * np.sqrt(12)
        info_ratio = annual_excess_return / tracking_error

        performance_summary = {
            'Factor': factor_name,
            'Mean IC': f"{mean_ic:.4f}",
            'ICIR': f"{icir:.2f}",
            'Annual Long-Short Return': f"{annual_ls_return:.2%}",
            'Long-Short Sharpe Ratio': f"{long_short_sharpe:.2f}",
            'Top Decile Information Ratio': f"{info_ratio:.2f}"
        }
        return performance_summary

class ReversalFactorBacktester(FactorBacktester):
    def calculate_factors_for_date(self, date):
        factors = {}
        date_str = date.strftime('%Y-%m-%d')
        for ticker in self.tickers:
            one_min_data = load_1min_data(ticker, date_str)
            if one_min_data is None:
                continue

            one_min_data = classify_intraday_regime(one_min_data)
            abnormal_df = one_min_data[one_min_data['regime'] == 'abnormal']
            rev_abnormal = calc_reversal_factor(abnormal_df)

            normal_df = one_min_data[one_min_data['regime'] == 'normal']
            rev_normal = calc_reversal_factor(normal_df)

            factors[ticker] = {'rev_abnormal': rev_abnormal, 'rev_normal': rev_normal}

        return pd.DataFrame.from_dict(factors, orient='index')

class VolatilityFactorBacktester(FactorBacktester):
    def calculate_factors_for_date(self, date):
        factors = {}
        date_str = date.strftime('%Y-%m-%d')
        for ticker in self.tickers:
            one_min_data = load_1min_data(ticker, date_str)
            if one_min_data is None:
                continue
            volatility = calc_volatility_factor(one_min_data)
            factors[ticker] = {'volatility': volatility}
        return pd.DataFrame.from_dict(factors, orient='index')

class LiquidityFactorBacktester(FactorBacktester):
    def calculate_factors_for_date(self, date):
        factors = {}
        date_str = date.strftime('%Y-%m-%d')
        for ticker in self.tickers:
            one_min_data = load_1min_data(ticker, date_str)
            if one_min_data is None:
                continue
            liquidity = calc_liquidity_factor(one_min_data)
            factors[ticker] = {'liquidity': liquidity}
        return pd.DataFrame.from_dict(factors, orient='index')


if __name__ == "__main__":

    # --- Configuration ---
    START_DATE = '2018-01-01'
    END_DATE = '2025-06-30'
    DATA_PATH = 'local_data'
    TICK_DIR = os.path.join(DATA_DIR, 'tick')
    MIN_BAR_DIR = os.path.join(DATA_DIR, '1min')
    DAILY_DIR = os.path.join(DATA_DIR, 'daily')
    nasdaq_100_tickers = ['AAPL.US', 'MSFT.US', 'GOOGL.US'] 
    UNIVERSE = nasdaq_100_tickers
    # For real implementation, use the Nasdaq 100 list.

    # --- Run Reversal Factor Backtest ---
    print("--- Starting Reversal Factor Backtest ---")
    reversal_backtester = ReversalFactorBacktester(
        tickers=UNIVERSE,
        start_date=START_DATE,
        end_date=END_DATE,
        data_dir=DATA_PATH,
        rebalance_freq='M'
    )
    reversal_results = reversal_backtester.run_backtest()

    # --- Run Volatility Factor Backtest ---
    print("\n--- Starting Volatility Factor Backtest ---")
    volatility_backtester = VolatilityFactorBacktester(
        tickers=UNIVERSE,
        start_date=START_DATE,
        end_date=END_DATE,
        data_dir=DATA_PATH,
        rebalance_freq='M'
    )
    volatility_results = volatility_backtester.run_backtest()

    # --- Run Liquidity Factor Backtest ---
    print("\n--- Starting Liquidity Factor Backtest ---")
    liquidity_backtester = LiquidityFactorBacktester(
        tickers=UNIVERSE,
        start_date=START_DATE,
        end_date=END_DATE,
        data_dir=DATA_PATH,
        rebalance_freq='M'
    )
    liquidity_results = liquidity_backtester.run_backtest()

    # ---Step 5: Performance Evaluation ---
    # --- Evaluate Reversal Factor Performance ---
    print("\n--- Performance Evaluation: Reversal Factors ---")
    perf_abnormal = reversal_backtester.evaluate_performance(
        factor_name='rev_abnormal',
        higher_is_better=False # Reversal: Higher factor value means expecting a downturn.
    )
    print("Abnormal Regime Performance:")
    print(pd.Series(perf_abnormal))

    perf_normal = reversal_backtester.evaluate_performance(
        factor_name='rev_normal',
        higher_is_better=False
    )
    print("\nNormal Regime Performance:")
    print(pd.Series(perf_normal))

    # --- Evaluate Volatility Factor Performance ---
    print("\n--- Performance Evaluation: Volatility Factor ---")
    perf_volatility = volatility_backtester.evaluate_performance(
        factor_name='volatility',
        higher_is_better=False # Lower volatility is generally better.
    )
    print(pd.Series(perf_volatility))

    # --- Evaluate Liquidity Factor Performance ---
    print("\n--- Performance Evaluation: Liquidity Factor ---")
    perf_liquidity = liquidity_backtester.evaluate_performance(
        factor_name='liquidity',
        higher_is_better=True # Higher liquidity is generally better
    )
    print(pd.Series(perf_liquidity))

    # --- Quantstats for S&P 500 Comparison---
    sp500_returns =  pd.read_csv('sp500_returns.csv', index_col='Date', parse_dates=True)['Returns'] #Load your S&P500 Data Here

    reversal_factor_data = reversal_backtester.results['factor_data']
    reversal_returns = reversal_factor_data.groupby('date')[['forward_return']].mean()

    try:
        sp500_returns = pd.read_csv('sp500_returns.csv', index_col='Date', parse_dates=True)['Returns']
        sp500_returns = sp500_returns.loc[reversal_returns.index] # Align dates

        # Create a combined return series.
        combined_returns = pd.DataFrame({'Strategy': reversal_returns['forward_return'], 'SP500': sp500_returns})

        # Use quantstats for the analysis.
        qs.reports.full(combined_returns['Strategy'], benchmark=combined_returns['SP500'], title='Reversal Factor Backtest vs S&P 500')
        qs.plots.yearly_returns(combined_returns['Strategy'], benchmark=combined_returns['SP500'])
        qs.plots.drawdown(combined_returns['Strategy'], benchmark=combined_returns['SP500'])
        qs.show_stats(combined_returns['Strategy'], benchmark=combined_returns['SP500'])

    except FileNotFoundError:
        print("Error: Could not load S&P 500 returns data.  Ensure 'sp500_returns.csv' exists.")
    except KeyError:
        print("Error:  Ensure the 'Returns' column exists in 'sp500_returns.csv'.")
    except Exception as e:
        print(f"An error occurred during quantstats analysis: {e}")


