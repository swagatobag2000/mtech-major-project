"""
data/ingestion.py — Multi-Source Market Data Ingestion
Supports: yfinance (daily), Zerodha Kite Connect (intraday), True Data API
"""

import os, time, json, warnings
import numpy as np
import pandas as pd
import yfinance as yf
from pathlib import Path
from datetime import datetime, timedelta
from typing import Optional, Dict, List, Tuple

warnings.filterwarnings("ignore")

try:
    from kiteconnect import KiteConnect
    KITE_AVAILABLE = True
except ImportError:
    KITE_AVAILABLE = False

try:
    import truedata_ws.historical as td
    TRUEDATA_AVAILABLE = True
except ImportError:
    TRUEDATA_AVAILABLE = False

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import *

# ────────────────────────────────────────────────────────────────────────────
# YAHOO FINANCE — Primary daily data source
# ────────────────────────────────────────────────────────────────────────────

def download_daily_yfinance(
    tickers: List[str],
    start: str = DATA_START,
    end: str   = DATA_END,
    cache_dir: Path = DATA_DIR,
    force_refresh: bool = False,
) -> Dict[str, pd.DataFrame]:
    """
    Download daily OHLCV from Yahoo Finance for all tickers.
    Returns dict of {ticker: DataFrame(O,H,L,C,V,Adj_Close)}.
    Caches to parquet for fast reload.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    result = {}
    skipped = []

    print(f"\n{'='*60}")
    print(f"PHASE 2 · Daily Data Download via yfinance")
    print(f"  Tickers : {len(tickers)}")
    print(f"  Span    : {start} → {end}")
    print(f"{'='*60}")

    for i, ticker in enumerate(tickers):
        cache_file = cache_dir / f"{ticker.replace('.','_')}_daily.parquet"

        if cache_file.exists() and not force_refresh:
            df = pd.read_parquet(cache_file)
            print(f"  [{i+1:2d}/{len(tickers)}] {ticker:20s} ← cache  ({len(df):,} rows)")
        else:
            try:
                raw = yf.download(
                    ticker, start=start, end=end,
                    auto_adjust=True, progress=False, threads=False,
                )
                if len(raw) < MIN_TRADING_DAYS:
                    print(f"  [{i+1:2d}/{len(tickers)}] {ticker:20s} ✗  only {len(raw)} rows — skip")
                    skipped.append(ticker)
                    continue

                df = raw[["Open","High","Low","Close","Volume"]].copy()
                df.columns = ["open","high","low","close","volume"]
                df.index = pd.to_datetime(df.index)
                df.index.name = "date"
                df.to_parquet(cache_file)
                print(f"  [{i+1:2d}/{len(tickers)}] {ticker:20s} ✓  {len(df):,} rows  ({df.index[0].date()} → {df.index[-1].date()})")
                time.sleep(0.3)   # rate-limit courtesy
            except Exception as e:
                print(f"  [{i+1:2d}/{len(tickers)}] {ticker:20s} ✗  ERROR: {e}")
                skipped.append(ticker)
                continue

        result[ticker] = df

    print(f"\n  ✔ Downloaded: {len(result)} tickers  |  Skipped: {len(skipped)}")
    if skipped:
        print(f"  Skipped: {skipped}")
    return result


# ────────────────────────────────────────────────────────────────────────────
# INTRADAY via yfinance (limited history but free)
# ────────────────────────────────────────────────────────────────────────────

def download_intraday_yfinance(
    tickers: List[str],
    interval: str = "1h",    # "1m","5m","15m","30m","60m"
    period: str   = "730d",  # max period for interval
    cache_dir: Path = DATA_DIR,
) -> Dict[str, pd.DataFrame]:
    """
    Download intraday OHLCV from yfinance.
    Note: 1-min limited to 7 days; 1-hour up to 730 days.
    """
    interval_map = {"1m":"7d","5m":"60d","15m":"60d","30m":"60d","60m":"730d","1h":"730d"}
    actual_period = interval_map.get(interval, period)

    out_dir = cache_dir / "intraday" / interval.replace("m","min").replace("h","hr")
    out_dir.mkdir(parents=True, exist_ok=True)
    result = {}

    print(f"\n  Downloading intraday [{interval}] for {len(tickers)} tickers (period={actual_period})")

    for ticker in tickers:
        cache_file = out_dir / f"{ticker.replace('.','_')}.parquet"
        try:
            raw = yf.download(ticker, period=actual_period, interval=interval,
                              auto_adjust=True, progress=False)
            if raw.empty:
                continue
            df = raw[["Open","High","Low","Close","Volume"]].copy()
            df.columns = ["open","high","low","close","volume"]
            df.index = pd.to_datetime(df.index)
            # Filter NSE session: 09:15–15:30 IST
            if interval not in ["1d","1wk"]:
                df = df.between_time("09:15","15:30")
            df.to_parquet(cache_file)
            result[ticker] = df
            time.sleep(0.2)
        except Exception as e:
            print(f"    {ticker}: ERROR {e}")
    print(f"  ✔ {len(result)} intraday [{interval}] series downloaded")
    return result


# ────────────────────────────────────────────────────────────────────────────
# ZERODHA KITE CONNECT — Live intraday (requires API key)
# ────────────────────────────────────────────────────────────────────────────

class KiteDataFetcher:
    """
    Zerodha Kite Connect data fetcher.
    Usage:
        kite_fetcher = KiteDataFetcher(api_key=..., access_token=...)
        df = kite_fetcher.fetch_historical("NSE:RELIANCE", "minute", from_date, to_date)
    """
    def __init__(self, api_key: str = None, access_token: str = None):
        if not KITE_AVAILABLE:
            raise ImportError("Install kiteconnect: pip install kiteconnect")
        self.kite = KiteConnect(api_key=api_key or KITE_API_KEY)
        if access_token:
            self.kite.set_access_token(access_token)
        print("  KiteConnect initialised. Login URL:")
        print(f"  {self.kite.login_url()}")

    def generate_session(self, request_token: str, api_secret: str = None):
        data = self.kite.generate_session(request_token, api_secret=api_secret or KITE_API_SECRET)
        self.kite.set_access_token(data["access_token"])
        return data["access_token"]

    def fetch_historical(
        self,
        instrument_token: int,
        interval: str,          # "minute","5minute","15minute","60minute","day"
        from_date: datetime,
        to_date: datetime,
        continuous: bool = False,
    ) -> pd.DataFrame:
        """Fetch OHLCV bars from Kite historical API."""
        records = self.kite.historical_data(
            instrument_token, from_date, to_date, interval, continuous
        )
        df = pd.DataFrame(records)
        df = df.rename(columns={"date":"datetime","open":"open","high":"high",
                                 "low":"low","close":"close","volume":"volume"})
        df = df.set_index("datetime")
        df.index = pd.to_datetime(df.index)
        return df[["open","high","low","close","volume"]]

    def get_nse_instruments(self) -> pd.DataFrame:
        """Return all NSE instruments (needed for instrument_token lookup)."""
        return pd.DataFrame(self.kite.instruments("NSE"))

    def fetch_live_archive(
        self,
        tickers_tokens: Dict[str, int],   # {ticker: instrument_token}
        interval: str = "5minute",
        days_back: int = 60,
        save_dir: Path = DATA_DIR / "kite_intraday",
    ) -> Dict[str, pd.DataFrame]:
        """Bulk download historical intraday data and cache to parquet."""
        save_dir.mkdir(parents=True, exist_ok=True)
        to_date   = datetime.now()
        from_date = to_date - timedelta(days=days_back)
        result    = {}

        for ticker, token in tickers_tokens.items():
            try:
                df = self.fetch_historical(token, interval, from_date, to_date)
                fpath = save_dir / f"{ticker.replace('.','_')}_{interval}.parquet"
                df.to_parquet(fpath)
                result[ticker] = df
                print(f"  ✔ Kite [{interval}] {ticker}: {len(df)} bars")
                time.sleep(0.5)
            except Exception as e:
                print(f"  ✗ Kite [{interval}] {ticker}: {e}")
        return result


# ────────────────────────────────────────────────────────────────────────────
# TRUE DATA — Deeper intraday history (paid API)
# ────────────────────────────────────────────────────────────────────────────

class TrueDataFetcher:
    """
    True Data API wrapper. Provides 5-min up to 3 years, 15-min up to 5 years.
    Install: pip install truedata-ws
    """
    def __init__(self, username: str = None, password: str = None):
        if not TRUEDATA_AVAILABLE:
            raise ImportError("Install truedata_ws: pip install truedata-ws")
        self.td = td.TDHistorical(
            username or TRUEDATA_USER,
            password or TRUEDATA_PASS
        )
        print("  TrueData connection established")

    def fetch(
        self,
        symbol: str,        # e.g. "NIFTY-I" or "RELIANCE-EQ"
        interval: str,      # "1min","5min","15min","1hour","EOD"
        start: str,         # "YYYY-MM-DD"
        end: str,           # "YYYY-MM-DD"
    ) -> pd.DataFrame:
        data = self.td.get_historic_data(symbol, duration=None,
                                          start_time=start, end_time=end,
                                          bar_size=interval)
        df = pd.DataFrame(data, columns=["datetime","open","high","low","close","volume","oi"])
        df = df.set_index("datetime")
        df.index = pd.to_datetime(df.index)
        return df[["open","high","low","close","volume"]]


# ────────────────────────────────────────────────────────────────────────────
# GITHUB REPO SYNC (for Colab usage — clone or pull latest code)
# ────────────────────────────────────────────────────────────────────────────

def setup_from_github(repo_url: str = None, branch: str = "main"):
    """
    Clone the project repo in Colab and install requirements.
    Call this at the top of your Colab notebook.

    Usage in Colab:
        from data.ingestion import setup_from_github
        setup_from_github("https://github.com/YOUR_USERNAME/finforecast")
    """
    import subprocess

    if repo_url:
        print(f"  Cloning {repo_url} ...")
        subprocess.run(["git","clone","--depth","1","-b",branch,repo_url,"/content/finforecast"],
                       check=False, capture_output=True)
        os.chdir("/content/finforecast")
        print("  ✔ Repo cloned. CWD set to /content/finforecast")
    else:
        print("  No repo URL provided — using local files")


# ────────────────────────────────────────────────────────────────────────────
# UNIFIED LOADER: loads data from cache or downloads fresh
# ────────────────────────────────────────────────────────────────────────────

def load_data(
    tickers: List[str] = None,
    force_refresh: bool = False,
    include_intraday: bool = False,
    intraday_source: str = "yfinance",  # "yfinance" | "kite" | "truedata"
) -> Tuple[Dict[str, pd.DataFrame], Optional[Dict[str, Dict[str, pd.DataFrame]]]]:
    """
    Master data loader. Returns (daily_data, intraday_data).
    intraday_data structure: {ticker: {interval: DataFrame}}
    """
    if tickers is None:
        tickers = NSE_TICKERS

    # ── Daily data (always from yfinance)
    daily_data = download_daily_yfinance(tickers, force_refresh=force_refresh)

    # ── Intraday data (optional)
    intraday_data = None
    if include_intraday:
        intraday_data = {}
        for ticker in list(daily_data.keys())[:5]:   # limit to 5 for Colab quota
            intraday_data[ticker] = {}
            for interval in ["5m","15m","60m"]:
                dfs = download_intraday_yfinance([ticker], interval=interval)
                if ticker in dfs:
                    intraday_data[ticker][interval] = dfs[ticker]

    return daily_data, intraday_data
