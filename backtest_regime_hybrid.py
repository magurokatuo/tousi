import pandas as pd
import pandas_ta as ta
import numpy as np

def run_three_regime_backtest(data):
    """
    Runs a backtest for a three-regime hybrid strategy.
    """
    # Make a copy to avoid modifying the original dataframe
    data = data.copy()

    # --- 1. Calculate All Indicators ---
    data.ta.sma(length=50, append=True)
    data.ta.sma(length=200, append=True)
    data.ta.rsi(length=14, append=True)
    data.ta.atr(length=14, append=True)
    data['daily_return'] = data['Adj Close'].pct_change()

    data.rename(columns={
        "SMA_50": "short_mavg", "SMA_200": "long_mavg",
        "RSI_14": "rsi", "ATRr_14": "atr"
    }, inplace=True)
    data.dropna(inplace=True)

    # --- 2. Define Market Regimes via ATR ---
    low_vol_thresh = data['atr'].quantile(0.33)
    high_vol_thresh = data['atr'].quantile(0.67)

    data['regime'] = np.where(data['atr'] < low_vol_thresh, 'Low Volatility',
                           np.where(data['atr'] > high_vol_thresh, 'High Volatility', 'Normal Volatility'))

    # --- 3. Generate Signals for Each Sub-Strategy ---
    # Normal Volatility: Trend-Following (MA Crossover)
    data['trend_signal'] = np.where(data['short_mavg'] > data['long_mavg'], 1, -1)

    # Low Volatility: Mean-Reversion (RSI)
    data['range_signal'] = np.where(data['rsi'] < 30, 1, np.where(data['rsi'] > 70, -1, 0))

    # High Volatility: Short-Term Momentum/Breakout
    # Simple rule: Buy on a big up day (>2%), sell on a big down day (<-2%)
    data['momentum_signal'] = np.where(data['daily_return'] > 0.02, 1, np.where(data['daily_return'] < -0.02, -1, 0))

    # --- 4. Combine Signals Based on Regime ---
    data['combined_signal'] = 0
    data.loc[data['regime'] == 'Normal Volatility', 'combined_signal'] = data['trend_signal']
    data.loc[data['regime'] == 'Low Volatility', 'combined_signal'] = data['range_signal']
    data.loc[data['regime'] == 'High Volatility', 'combined_signal'] = data['momentum_signal']

    # --- 5. Backtest Simulation ---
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
            entry_price = 0

    # --- 6. Performance Metrics ---
    if not trades:
        print("No trades were executed.")
        return

    total_trades = len(trades)
    wins = sum(1 for t in trades if t > 0)
    win_rate = (wins / total_trades) if total_trades > 0 else 0
    total_return = (pd.Series(trades) + 1).prod() - 1

    start_date = data.index[0]
    end_date = data.index[-1]
    days = (end_date - start_date).days
    annualized_return = ((1 + total_return) ** (365.0 / days)) - 1 if days > 0 else 0

    buy_and_hold_return = (data['Adj Close'][-1] / data['Adj Close'][0]) - 1
    buy_and_hold_annualized = ((1 + buy_and_hold_return) ** (365.0 / days)) - 1 if days > 0 else 0

    # --- 7. Print Summary ---
    print("--- Three-Regime (Volatility) Hybrid Strategy Backtest ---")
    print(f"Period: {start_date.date()} to {end_date.date()}\n")
    print(f"Regime Split: Low Vol (<{low_vol_thresh:.2f}), Normal, High Vol (>{high_vol_thresh:.2f})\n")

    print("--- Performance ---")
    print(f"3-Regime Hybrid Total Return: {total_return:.2%}")
    print(f"3-Regime Hybrid Annualized Return: {annualized_return:.2%}")
    print("-" * 20)
    print(f"Buy & Hold Annualized Return: {buy_and_hold_annualized:.2%}")
    print("-" * 20)
    print(f"Total Trades: {total_trades}")
    print(f"Win Rate: {win_rate:.2%}")

if __name__ == "__main__":
    try:
        sp500_data = pd.read_csv("sp500_data.csv", header=[0, 1], index_col=0, parse_dates=True)
        sp500_data.columns = ['_'.join(col).strip() for col in sp500_data.columns.values]
        sp500_data.columns = [col.split('_')[0] for col in sp500_data.columns]

        if 'Adj Close' not in sp500_data.columns and 'Close' in sp500_data.columns:
            sp500_data['Adj Close'] = sp500_data['Close']

        run_three_regime_backtest(sp500_data.copy())

    except FileNotFoundError:
        print("Error: sp500_data.csv not found.")
    except Exception as e:
        print(f"An error occurred: {e}")
