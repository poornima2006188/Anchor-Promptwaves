"""Download completed daily sessions for the development profile."""
from datetime import date, timedelta
from pathlib import Path
import pandas as pd



def download(symbol):
    import yfinance as yf
    today = date.today()
    return yf.download(symbol, start=today-timedelta(days=730), end=today,
                       auto_adjust=False, multi_level_index=False, progress=False)


def save_history(stock,index,directory):
    prices = stock.join(index, how="inner").dropna()
    if len(prices) < 60:
        raise SystemExit("Too few aligned sessions. Check the connection and retry.")
    prices = prices.rename(columns={"Close":"close", "Volume":"volume"})
    prices.index.name = "date"
    prices["company"] = "RELIANCE"
    prices["sector"] = "Energy"
    directory.mkdir(exist_ok=True)
    temporary = directory / "prices.tmp"
    prices.to_csv(temporary, date_format="%Y-%m-%d")
    temporary.replace(directory / "prices.csv")
    print(f"Saved {len(prices)} aligned sessions to {directory / 'prices.csv'}")

if __name__ == "__main__":
    stock=download("RELIANCE.NS")[["Close","Volume"]]
    index=download("^NSEI")["Close"].rename("benchmark")
    save_history(stock,index,Path(__file__).parent/"dev_data")
