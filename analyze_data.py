import pandas as pd

# Load the data, accounting for the multi-level header
try:
    # Use header=[0, 1] to parse the first two rows as a multi-index header
    # and index_col=0 to use the first column (the dates) as the index.
    data = pd.read_csv("sp500_data.csv", header=[0, 1], index_col=0, parse_dates=True)

    # Flatten the multi-level column headers
    data.columns = ['_'.join(col).strip() for col in data.columns.values]

    # Ensure the column names are clean (e.g., 'Adj Close_^GSPC' -> 'Adj Close')
    data.columns = [col.split('_')[0] for col in data.columns]

except FileNotFoundError:
    print("Error: sp500_data.csv not found. Please run download_data.py first.")
    exit()
except Exception as e:
    print(f"An error occurred while reading the CSV: {e}")
    exit()

# Calculate daily returns from 'Adj Close'
# yfinance might download adjusted close as 'Close' when auto_adjust=True,
# or as 'Adj Close'. We will check for 'Adj Close' first.
adj_close_col = 'Adj Close'
if adj_close_col not in data.columns:
    adj_close_col = 'Close' # Fallback to 'Close' if 'Adj Close' is not present

if adj_close_col not in data.columns:
    print(f"Error: Could not find '{adj_close_col}' or 'Close' column in the data.")
    exit()

data['daily_return'] = data[adj_close_col].pct_change()

# Define rolling window
window = 90

# Calculate rolling volatility (risk) and rolling return
data['risk'] = data['daily_return'].rolling(window=window).std() * (252**0.5) # Annualized volatility
data['return'] = data[adj_close_col].rolling(window=window).apply(lambda x: (x[-1] / x[0]) - 1) * (252 / window) # Annualized return

# Drop NA values created by rolling calculations
analysis_df = data[['risk', 'return']].dropna()

# Define quantiles for "low" and "high"
low_risk_threshold = analysis_df['risk'].quantile(0.25)
high_return_threshold = analysis_df['return'].quantile(0.75)

# --- Analysis ---

# 1. What is the average return when risk is low?
avg_return_in_low_risk = analysis_df[analysis_df['risk'] <= low_risk_threshold]['return'].mean()

# 2. What is the average risk when return is high?
avg_risk_in_high_return = analysis_df[analysis_df['return'] >= high_return_threshold]['risk'].mean()

# 3. Identify "low-risk, high-return" (LRHR) periods
lrhr_periods = analysis_df[
    (analysis_df['risk'] <= low_risk_threshold) &
    (analysis_df['return'] >= high_return_threshold)
]

# 4. What is the probability of high return given low risk?
total_low_risk_periods = len(analysis_df[analysis_df['risk'] <= low_risk_threshold])
lrhr_count = len(lrhr_periods)
probability_of_hr_in_lr = (lrhr_count / total_low_risk_periods) if total_low_risk_periods > 0 else 0

# --- Print Findings ---

print("--- S&P 500 Risk/Return Analysis (90-Day Rolling Window) ---")
print(f"\nAnalysis based on {len(analysis_df)} periods from {analysis_df.index.min().date()} to {analysis_df.index.max().date()}.\n")

print(f"Low Risk Threshold (25th percentile volatility): {low_risk_threshold:.4f}")
print(f"High Return Threshold (75th percentile return): {high_return_threshold:.4f}\n")

print("--- Key Findings ---")
print(f"1. Average annualized return during low-risk periods: {avg_return_in_low_risk:.4f}")
print(f"2. Average annualized risk during high-return periods: {avg_risk_in_high_return:.4f}")
print("\n--- The 'Low-Risk, High-Return' Hypothesis Test ---")
print(f"We define 'Low-Risk, High-Return' as periods where risk is in the bottom 25% AND return is in the top 25%.")
print(f"\nNumber of periods that were 'Low-Risk, High-Return': {lrhr_count}")
print(f"Total number of 'Low-Risk' periods: {total_low_risk_periods}")
print(f"Probability of achieving a high return during a low-risk period: {probability_of_hr_in_lr:.4f} ({probability_of_hr_in_lr:.2%})")

if lrhr_count == 0:
    print("\nConclusion: The data does not show any periods satisfying the 'low-risk, high-return' criteria. This aligns with the financial principle that risk and return are correlated.")
else:
    print("\nConclusion: While extremely rare, some periods satisfying the criteria were found. This does not imply predictability.")
