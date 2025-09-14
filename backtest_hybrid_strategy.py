import pandas as pd
import pandas_ta as ta
import numpy as np

def run_hybrid_backtest(data, short_window=50, long_window=200, adx_length=14, adx_threshold=25, rsi_length=14, rsi_oversold=30, rsi_overbought=70):
    """
    Runs a backtest for a hybrid strategy and returns performance metrics.
    """
    # Make a copy to avoid modifying the original dataframe
    data = data.copy()

    # --- 1. Calculate Indicators ---
    # Use pandas_ta to calculate indicators. Let it use default names.
    data.ta.sma(length=short_window, append=True)
    data.ta.sma(length=long_window, append=True)
    data.ta.adx(length=adx_length, append=True)
    data.ta.rsi(length=rsi_length, append=True)

    # Rename columns for easier access
    data.rename(columns={
        f"SMA_{short_window}": "short_mavg",
        f"SMA_{long_window}": "long_mavg",
        f"ADX_{adx_length}": "adx",
        f"RSI_{rsi_length}": "rsi"
    }, inplace=True)

    data.dropna(inplace=True)

    # --- 2. Determine Market Regime ---
    data['regime'] = np.where(data["adx"] > adx_threshold, 'Trend', 'Range')

    # --- 3. Generate Signals ---
    data['trend_signal'] = np.where(data["short_mavg"] > data["long_mavg"], 1, -1)
    data['range_signal'] = np.where(data["rsi"] < rsi_oversold, 1, np.where(data["rsi"] > rsi_overbought, -1, 0))

    data['combined_signal'] = 0
    data.loc[data['regime'] == 'Trend', 'combined_signal'] = data['trend_signal']
    data.loc[data['regime'] == 'Range', 'combined_signal'] = data['range_signal']

    # --- 4. Simulation ---
    position = 0
    trades = []
    entry_price = 0

    for i in range(1, len(data)):
        prev_signal = data['combined_signal'].iloc[i-1]
        current_signal = data['combined_signal'].iloc[i]

        if current_signal == 1 and prev_signal != 1 and position == 0:
            entry_price = data['Adj Close'].iloc[i]
            position = 1
        elif current_signal == -1 and prev_signal != -1 and position == 1:
            exit_price = data['Adj Close'].iloc[i]
            trades.append((exit_price / entry_price) - 1)
            position = 0

    # --- 5. Performance Metrics ---
    if not trades:
        return {'annualized_return': 0, 'total_return': 0, 'total_trades': 0, 'win_rate': 0}

    total_trades = len(trades)
    win_rate = (sum(1 for t in trades if t > 0) / total_trades) if total_trades > 0 else 0
    total_return = (pd.Series(trades) + 1).prod() - 1

    days = (data.index[-1] - data.index[0]).days
    annualized_return = ((1 + total_return) ** (365.0 / days)) - 1 if days > 0 else 0

    return {
        'annualized_return': annualized_return,
        'total_return': total_return,
        'total_trades': total_trades,
        'win_rate': win_rate
    }

def load_data(filepath="sp500_data.csv"):
    """Loads and prepares the S&P 500 data."""
    sp500_data = pd.read_csv(filepath, header=[0, 1], index_col=0, parse_dates=True)
    sp500_data.columns = ['_'.join(col).strip() for col in sp500_data.columns.values]
    sp500_data.columns = [col.split('_')[0] for col in sp500_data.columns]

    if 'Adj Close' not in sp500_data.columns and 'Close' in sp500_data.columns:
        sp500_data['Adj Close'] = sp500_data['Close']
    return sp500_data

if __name__ == "__main__":
    try:
        data = load_data()
        # Run with default parameters
        results = run_hybrid_backtest(data)

        print("--- Default Hybrid Strategy Backtest ---")
        print(f"Annualized Return: {results['annualized_return']:.2%}")
        print(f"Total Return: {results['total_return']:.2%}")
        print(f"Total Trades: {results['total_trades']}")
        print(f"Win Rate: {results['win_rate']:.2%}")

    except FileNotFoundError:
        print("Error: sp500_data.csv not found.")
    except Exception as e:
        print(f"An error occurred: {e}")
