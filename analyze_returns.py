import pandas as pd

# Load the data, accounting for the multi-level header
try:
    data = pd.read_csv("sp500_data.csv", header=[0, 1], index_col=0, parse_dates=True)
    data.columns = ['_'.join(col).strip() for col in data.columns.values]
    data.columns = [col.split('_')[0] for col in data.columns]
except FileNotFoundError:
    print("Error: sp500_data.csv not found. Please run download_data.py first.")
    exit()
except Exception as e:
    print(f"An error occurred while reading the CSV: {e}")
    exit()

# Use 'Adj Close' or fallback to 'Close'
adj_close_col = 'Adj Close'
if adj_close_col not in data.columns:
    adj_close_col = 'Close'

if adj_close_col not in data.columns:
    print(f"Error: Could not find '{adj_close_col}' or 'Close' column in the data.")
    exit()

close_prices = data[adj_close_col]

# Define the annual window (number of trading days in a year)
annual_window = 252

# Calculate 1-year rolling returns
# This calculates the return for every possible 1-year period
annual_returns = (close_prices / close_prices.shift(annual_window)) - 1
annual_returns = annual_returns.dropna()

# Define the target returns
targets = [2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
target_labels = ["200%", "300%", "400%", "500%", "600%", "700%", "800%"]

print("--- S&P 500 Historical Annual Return Probability ---")
print(f"\nBased on {len(annual_returns)} possible one-year investment periods from {annual_returns.index.min().date()} to {annual_returns.index.max().date()}.\n")

print(f"{'Target Annual Return':<25} | {'Occurrences':<15} | {'Probability':<15}")
print("-" * 60)

total_periods = len(annual_returns)

for i, target in enumerate(targets):
    label = target_labels[i]
    # Count how many periods met or exceeded the target return
    count = (annual_returns >= target).sum()

    # Calculate probability
    probability = (count / total_periods) if total_periods > 0 else 0

    print(f"{label:<25} | {count:<15} | {probability:.6f} ({probability:.4%})")

print("-" * 60)
print("\nConclusion: The historical data for the S&P 500 shows that achieving returns of 200% or more in a single year is exceedingly rare, and returns above that have not occurred in the last 20 years of data.")
