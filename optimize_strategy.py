import pandas as pd
import itertools
from backtest_hybrid_strategy import load_data, run_hybrid_backtest

def optimize_strategy():
    """
    Performs a grid search to find the best parameters for the hybrid strategy.
    """
    # --- 1. Load Data ---
    try:
        data = load_data()
    except FileNotFoundError:
        print("Error: sp500_data.csv not found. Please run the data download script first.")
        return

    # --- 2. Define Parameter Grid ---
    # Keep the grid small to ensure it runs within the timeout
    p_adx_threshold = [20, 25, 30]
    p_rsi_oversold = [20, 30]
    p_rsi_overbought = [70, 80]

    # Create all possible combinations of the parameters
    param_grid = list(itertools.product(p_adx_threshold, p_rsi_oversold, p_rsi_overbought))

    print(f"Starting optimization... Testing {len(param_grid)} parameter combinations.")

    # --- 3. Run Optimization Loop ---
    all_results = []

    for params in param_grid:
        adx_thresh, rsi_os, rsi_ob = params

        # Skip invalid combinations
        if rsi_os >= rsi_ob:
            continue

        print(f"Testing params: ADX Thresh={adx_thresh}, RSI Oversold={rsi_os}, RSI Overbought={rsi_ob}")

        # Run the backtest with the current set of parameters
        # Using default values for other parameters like SMA windows for now
        results = run_hybrid_backtest(
            data=data,
            adx_threshold=adx_thresh,
            rsi_oversold=rsi_os,
            rsi_overbought=rsi_ob
        )

        # Store the parameters and the results
        results['adx_threshold'] = adx_thresh
        results['rsi_oversold'] = rsi_os
        results['rsi_overbought'] = rsi_ob
        all_results.append(results)

    # --- 4. Find and Report Best Results ---
    if not all_results:
        print("Optimization did not produce any results.")
        return

    results_df = pd.DataFrame(all_results)

    # Sort by annualized return to find the best performers
    top_results = results_df.sort_values(by='annualized_return', ascending=False)

    print("\n--- Optimization Complete ---")
    print("Top 5 Performing Parameter Sets:")

    # Reorder columns for better readability
    cols_to_show = [
        'annualized_return', 'total_return', 'win_rate', 'total_trades',
        'adx_threshold', 'rsi_oversold', 'rsi_overbought'
    ]
    top_results = top_results[cols_to_show]

    # Format the output for printing
    top_results_formatted = top_results.head(5).copy()
    top_results_formatted['annualized_return'] = top_results_formatted['annualized_return'].map('{:.2%}'.format)
    top_results_formatted['total_return'] = top_results_formatted['total_return'].map('{:.2%}'.format)
    top_results_formatted['win_rate'] = top_results_formatted['win_rate'].map('{:.2%}'.format)

    print(top_results_formatted.to_string())


if __name__ == "__main__":
    optimize_strategy()
