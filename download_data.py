import yfinance as yf
import datetime

# Set the ticker for the S&P 500
ticker = "^GSPC"

# Set the start and end dates
end_date = datetime.date.today()
start_date = end_date - datetime.timedelta(days=20*365)

# Download the data
data = yf.download(ticker, start=start_date, end=end_date)

# Save the data to a CSV file
data.to_csv("sp500_data.csv")

print("S&P 500 data downloaded successfully and saved to sp500_data.csv")
