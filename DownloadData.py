import requests
import pandas as pd
import time
from datetime import datetime, timedelta
import logging
import os

class DataDownloader:
  def __init__(self, symbol="BTC_USDT", settle="usdt", interval="1h", output_file="btc_usdt_1h_data.csv"):
    """Initialize DataDownloader with API and data parameters."""
    # Configure logging
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
    self.logger = logging.getLogger(__name__)
    
    # API settings
    self.base_url = "https://api.gateio.ws/api/v4"
    self.symbol = symbol
    self.settle = settle
    self.interval = interval
    self.output_file = output_file

  def fetch_candlesticks(self, from_time, to_time):
    """Fetch candlestick data from Gate.io API."""
    url = f"{self.base_url}/futures/{self.settle}/candlesticks"
    params = {
        "contract": self.symbol,
        "interval": self.interval,
        "from": int(from_time),
        "to": int(to_time)
    }
    try:
        response = requests.get(url, params=params)
        response.raise_for_status()
        data = response.json()
        if not data:
            self.logger.warning("No data returned for the given time range")
            return None
        return pd.DataFrame(data, columns=["t", "v", "c", "h", "l", "o"])
    except requests.exceptions.HTTPError as e:
        self.logger.error(f"HTTP Error: {e}")
        return None
    except requests.exceptions.RequestException as e:
        self.logger.error(f"Request Exception: {e}")
        return None

  def process_data(self, df):
    """Process raw candlestick data into formatted DataFrame."""
    if df is None or df.empty:
        return None
    df["t"] = pd.to_datetime(df["t"], unit="s")
    df = df.rename(columns={
        "t": "timestamp",
        "o": "open",
        "h": "high",
        "l": "low",
        "c": "close",
        "v": "volume"
    })
    df = df[["timestamp", "open", "high", "low", "close", "volume"]]
    df[["open", "high", "low", "close", "volume"]] = df[["open", "high", "low", "close", "volume"]].astype(float)
    return df

  def collect_data(self, start_date, end_date):
    """Collect data for the specified date range and save to CSV."""
    start_timestamp = int(datetime.strptime(start_date, "%Y-%m-%d").timestamp())
    end_timestamp = int(datetime.strptime(end_date, "%Y-%m-%d").timestamp())
    all_data = pd.DataFrame()

    while start_timestamp < end_timestamp:
        to_timestamp = min(start_timestamp + 1000 * 3600, end_timestamp)  # Request in 1000-hour chunks
        self.logger.info(f"Fetching data from {datetime.fromtimestamp(start_timestamp)} to {datetime.fromtimestamp(to_timestamp)}")
        df = self.fetch_candlesticks(start_timestamp, to_timestamp)
        if df is not None:
            df = self.process_data(df)
            if df is not None:
                all_data = pd.concat([all_data, df], ignore_index=True)
        start_timestamp = to_timestamp
        time.sleep(0.5)  # Respect API rate limits

    # Remove duplicates and save
    if not all_data.empty:
        all_data = all_data.drop_duplicates(subset=["timestamp"])
        all_data = all_data.sort_values(by="timestamp")
        all_data.to_csv(self.output_file, index=False)
        self.logger.info(f"Data saved to {self.output_file}. Total rows: {len(all_data)}")
    return all_data

  def merge_with_existing(self, existing_file, new_data):
    """Merge new data with existing data and save to CSV."""
    if os.path.exists(existing_file):
        existing_data = pd.read_csv(existing_file)
        existing_data["timestamp"] = pd.to_datetime(existing_data["timestamp"])
        combined_data = pd.concat([existing_data, new_data], ignore_index=True)
        combined_data = combined_data.drop_duplicates(subset=["timestamp"])
        combined_data = combined_data.sort_values(by="timestamp")
        combined_data.to_csv(existing_file, index=False)
        self.logger.info(f"Merged data saved to {existing_file}. Total rows: {len(combined_data)}")
        return combined_data
    else:
        new_data.to_csv(existing_file, index=False)
        self.logger.info(f"New data saved to {existing_file}. Total rows: {len(new_data)}")
        return new_data

  def run(self, start_date, end_date, existing_file=None):
    """Execute the data collection and merging process."""
    new_data = self.collect_data(start_date, end_date)
    if not new_data.empty:
        if existing_file:
            combined_data = self.merge_with_existing(existing_file, new_data)
            self.logger.info(f"Final dataset has {len(combined_data)} rows")
            return combined_data
        else:
            self.logger.info(f"Final dataset has {len(new_data)} rows")
            return new_data
    else:
        self.logger.error("No new data collected")
        return new_data

if __name__ == "__main__":
  # Initialize and run the data downloader
  interval="1h"
  output_file="btc_usdt_1h_data.csv"

  downloader = DataDownloader(interval=interval, output_file=output_file)
  start_date = "2019-11-17"
  end_date = datetime.now().strftime("%Y-%m-%d")
  # existing_file = "existing_btc_usdt_1h_data.csv"
  raw_data = downloader.run(start_date, end_date)