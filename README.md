# Strategy-Backtest-High-Frequency-Microstructure-Factors-Equities-Long-Short-Portfolio-Strategy

## Overview

This repository presents a trading strategy that exploits high-frequency market microstructure, specifically focusing on the identification and utilization of short-term price reversals within the equities market. This strategy aims to enhance trading performance by identifying periods of potential price reversals based on high-frequency data analysis.

## Strategy Concept

The core concept is to leverage high-frequency data to classify and differentiate trading behaviors. The strategy focuses on segmenting trading sessions based on volume, aiming to identify periods where price movements exhibit reversal patterns. The strategy posits that different trading characteristics exist in different time windows, leading to variations in factor performance. The strategy builds upon the knowledge that in periods of high-volume trading, price changes tend to show reversal effects.

## Methodology

### 1. Data Acquisition and Preprocessing

-   **Data Source:**  The strategy utilizes high-frequency intraday data (1-minute) and daily EOD data, acquired through the EODHD API.
-   **Data Loading:**  Functions are provided to efficiently load tick, 1-minute bar, and daily OHLCV data from local storage, enhancing the backtesting process.
-   **Intraday Regime Classification:**  The  classify_intraday_regime()  function classifies 1-minute bars into "normal" and "abnormal" regimes based on trading volume, using the mean and standard deviation of the volume.

### 2. Factor Construction: Local Reversal Factor

-   **Local Reversal Factor:**  The strategy incorporates a local reversal factor calculated from intraday data. The factor measures the price reversal effect within different volume-based trading regimes.
-   **Calculation:**  This involves grouping returns based on volume and calculating the local reversal factor for each group  . The formula for the local reversal factor is presented in the research.

### 3. Backtesting and Performance Evaluation

-   **Backtesting Framework:**  The provided code incorporates a backtesting framework to evaluate the strategy's performance using the  quantstats  library  .
-   **Portfolio Construction:**  Portfolios are constructed based on the factor values, e.g. long/short based on top/bottom quintiles  .
-   **Rebalancing:**  The strategy can be configured for monthly or other periodic rebalancing  .
-   **Performance Metrics:**  The backtests calculate and report standard performance metrics, including annualized returns, Sharpe ratio, and other key statistics  .

## Code Structure

The codebase includes the following key components:

-   load_tick_data(),  load_1min_data(), and  load_daily_data(): Functions for loading data  .
-   classify_intraday_regime(): Classifies intraday trading regimes based on volume  .
-   calculate_factors_for_date(): Calculates the reversal factors  .
-   ReversalFactorBacktester: A class designed for backtesting the reversal strategy, utilizing daily data.
