import pandas as pd
import krakenex
from pykrakenapi import KrakenAPI
import time
import datetime

LOG_FILE = "debug_log.txt"

def log_message(message):
    """Appends a message to the log file."""
    with open(LOG_FILE, "a") as f:
        f.write(f"{datetime.datetime.now(datetime.timezone.utc)}: {message}\n")

def download_kraken_data(pair, interval, since):
    """
    Downloads historical OHLC data from Kraken.
    """
    api = KrakenAPI(krakenex.API())
    log_message("KrakenAPI initialized.")

    all_data = []
    last_timestamp = since

    log_message(f"Starting download loop with since={last_timestamp}")
    while True:
        try:
            log_message(f"Calling API with since={last_timestamp}")
            ohlc, last = api.get_ohlc_data(pair, interval=interval, since=last_timestamp)
            log_message(f"API call returned. Received {len(ohlc)} records.")

            if ohlc.empty:
                log_message("Empty dataframe received. Exiting loop.")
                break

            all_data.append(ohlc)
            last_timestamp = last

            log_message("Sleeping for 1 second.")
            time.sleep(1)

            if last / 1e9 > time.time():
                log_message("Fetched data up to present. Exiting loop.")
                break

        except Exception as e:
            log_message(f"!!! An explicit error occurred: {e}")
            break

    if not all_data:
        log_message("No data was collected.")
        return pd.DataFrame()

    log_message("Concatenating dataframes...")
    full_df = pd.concat(all_data)
    full_df.index = pd.to_datetime(full_df.index, unit='s').tz_localize('UTC')
    log_message("Data processing complete.")
    return full_df

if __name__ == "__main__":
    # Clear log file at the start of a run
    with open(LOG_FILE, "w") as f:
        f.write("--- New Run ---\n")

    pair = "XBT/JPY"
    interval = 60 # 1 hour
    since_date = datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(days=30)
    since_timestamp = int(since_date.timestamp())

    log_message(f"Downloading {interval}-minute (hourly) data for {pair} since {since_date.strftime('%Y-%m-%d %H:%M:%S UTC')}...")
    data_df = download_kraken_data(pair, interval, since_timestamp)

    if not data_df.empty:
        output_filename = "btcjpy_hour_data.csv"
        data_df.reset_index().to_csv(output_filename, index=False)
        log_message(f"Data saved to {output_filename}")
        print(f"Data downloaded successfully. See {LOG_FILE} for details.")
    else:
        log_message("Failed to download data.")
        print(f"Failed to download data. See {LOG_FILE} for details.")
