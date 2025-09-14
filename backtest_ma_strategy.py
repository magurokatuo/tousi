import pandas as pd
import pandas_ta as ta
import numpy as np

def run_backtest(data, short_window=50, long_window=200, atr_length=14, atr_threshold_percentile=0.75):
    """
    Runs a backtest for a moving average crossover strategy with a volatility filter.
    """
    # --- 1. Calculate Indicators ---
    signals = pd.DataFrame(index=data.index)
    signals['price'] = data['Adj Close']
    signals['short_mavg'] = data['Adj Close'].rolling(window=short_window, min_periods=1, center=False).mean()
    signals['long_mavg'] = data['Adj Close'].rolling(window=long_window, min_periods=1, center=False).mean()

    # Calculate ATR for volatility filtering
    # We need to provide high, low, close columns to the ta.atr function
    signals.ta.atr(high=data['High'], low=data['Low'], close=data['Adj Close'], length=atr_length, append=True)
    signals.rename(columns={f"ATRr_{atr_length}": "atr"}, inplace=True)
    signals.dropna(inplace=True)

    # --- 2. Generate Base Signals ---
    signals['signal'] = 0.0
    signals['signal'][short_window:] = np.where(signals['short_mavg'][short_window:] > signals['long_mavg'][short_window:], 1.0, 0.0)

    # --- 3. Apply Volatility Filter ---
    atr_threshold = signals['atr'].quantile(atr_threshold_percentile)
    # Only allow trading when volatility is NOT in the top percentile
    signals['filtered_signal'] = np.where(signals['atr'] < atr_threshold, signals['signal'], 0.0)

    # Generate trading orders from the *filtered* signal
    signals['positions'] = signals['filtered_signal'].diff()

    # --- 4. Simulation ---
    initial_capital = float(100000.0)
    positions_df = pd.DataFrame(index=signals.index).fillna(0.0)
    portfolio = pd.DataFrame(index=signals.index).fillna(0.0)

    positions_df['S&P500'] = 100 * signals['filtered_signal']
    portfolio['positions'] = (positions_df.multiply(signals['price'], axis=0))
    portfolio['cash'] = initial_capital - (positions_df.diff().multiply(signals['price'], axis=0)).cumsum()
    portfolio['total'] = portfolio['cash'] + portfolio['positions']
    portfolio['returns'] = portfolio['total'].pct_change()

    # --- 5. Performance Metrics ---
    # Use a common start point after the long window for fair comparison
    start_idx = signals.index.get_loc(data.index[long_window])

    total_return = (portfolio['total'].iloc[-1] / portfolio['total'].iloc[start_idx]) - 1

    days = (portfolio.index[-1] - portfolio.index[start_idx]).days
    annualized_return = ((1 + total_return) ** (365.0 / days)) - 1 if days > 0 else 0

    buy_and_hold_return = (data['Adj Close'].iloc[-1] / data['Adj Close'].iloc[start_idx]) - 1
    buy_and_hold_annualized = ((1 + buy_and_hold_return) ** (365.0 / days)) - 1 if days > 0 else 0

    trades = signals['positions'][signals['positions'] != 0]
    trade_log = []
    position_open = False
    entry_price = 0

    for i, signal in trades.items():
        if signal > 0 and not position_open: # Buy
            entry_price = signals.loc[i]['price']
            position_open = True
        elif signal < 0 and position_open: # Sell
            exit_price = signals.loc[i]['price']
            trade_log.append(exit_price / entry_price - 1)
            position_open = False

    win_rate = (sum(1 for trade in trade_log if trade > 0) / len(trade_log)) if trade_log else 0

    # --- 6. Print Summary ---
    print("--- MA Crossover with Volatility (ATR) Filter Backtest ---")
    print(f"Filters out trades when ATR is in the top {(1-atr_threshold_percentile):.0%}.\n")

    print("--- Performance ---")
    print(f"Filtered Strategy Total Return: {total_return:.2%}")
    print(f"Filtered Strategy Annualized Return: {annualized_return:.2%}")
    print("-" * 20)
    print(f"Buy & Hold Total Return: {buy_and_hold_return:.2%}")
    print(f"Buy & Hold Annualized Return: {buy_and_hold_annualized:.2%}")
    print("-" * 20)
    print(f"Number of Trades: {len(trade_log)}")
    print(f"Win Rate: {win_rate:.2%}\n")


if __name__ == "__main__":
    try:
        sp500_data = pd.read_csv("sp500_data.csv", header=[0, 1], index_col=0, parse_dates=True)
        sp500_data.columns = ['_'.join(col).strip() for col in sp500_data.columns.values]
        sp500_data.columns = [col.split('_')[0] for col in sp500_data.columns]

        if 'Adj Close' not in sp500_data.columns and 'Close' in sp500_data.columns:
            sp500_data['Adj Close'] = sp500_data['Close']

        run_backtest(sp500_data)

    except FileNotFoundError:
        print("Error: sp500_data.csv not found.")
    except Exception as e:
        print(f"An error occurred: {e}")
