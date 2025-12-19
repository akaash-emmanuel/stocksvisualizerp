import asyncio
import pandas as pd
import ccxt.async_support as ccxt
import yfinance as yf
from datetime import datetime, timedelta
import time
import numpy as np

class DataManager:
    """
    Central manager for holding unified asset state.
    Stores OHLCV and Order Book data for advanced viz.
    """
    def __init__(self):
        self._data_lock = asyncio.Lock()
        
        # Real-time Ticker Data (Fast)
        self.crypto_data = {} 
        self.stock_data = {}
        
        # Advanced Data (Slower update)
        self.ohlcv_data = {} # {symbol: DataFrame(OHLCV)}
        self.order_book_data = {} # {symbol: {bids: [], asks: []}}
        
        # History buffers for ML (Correlation)
        self.history_df = pd.DataFrame() 
        self._history_buffer = {} # Temp buffer before merge

    async def update_crypto(self, symbol, price, volume):
        async with self._data_lock:
            now = datetime.now()
            self.crypto_data[symbol] = {"price": price, "volume": volume, "timestamp": now}
            self._append_to_history(symbol, price, now)

    async def update_stock(self, ticker, price, change):
        async with self._data_lock:
            now = datetime.now()
            self.stock_data[ticker] = {"price": price, "change": change, "timestamp": now}
            self._append_to_history(ticker, price, now)

    async def update_ohlcv(self, symbol, df):
        async with self._data_lock:
            self.ohlcv_data[symbol] = df

    async def update_order_book(self, symbol, order_book):
        async with self._data_lock:
            self.order_book_data[symbol] = order_book

    def _append_to_history(self, symbol, price, timestamp):
        # Quick buffer append
        if symbol not in self._history_buffer:
            self._history_buffer[symbol] = []
        self._history_buffer[symbol].append({"timestamp": timestamp, "price": price})
        
        # Trim buffer
        if len(self._history_buffer[symbol]) > 100:
            self._history_buffer[symbol].pop(0)

    def get_history_df(self):
        # Merge buffers into aligned DF (Sync accessor)
        data = {}
        for sym, records in self._history_buffer.items():
            if records:
                 data[sym] = pd.Series([r['price'] for r in records])
        return pd.DataFrame(data)

class CryptoStreamer:
    """
    Handles connection to Binance via CCXT.
    Fetches Tickers (Fast) and OHLCV/Depth (Interval).
    """
    def __init__(self, data_manager: DataManager, symbols=['BTC/USDT', 'ETH/USDT', 'SOL/USDT', 'DOGE/USDT', 'BNB/USDT', 'XRP/USDT', 'ADA/USDT']):
        self.exchange = ccxt.binance({'enableRateLimit': True})
        self.symbols = symbols
        self.data_manager = data_manager
        self.is_running = False

    async def start_stream(self):
        self.is_running = True
        print(f"Starting Crypto Advanced Stream for {self.symbols}...")
        try:
            while self.is_running:
                # 1. Fast Ticker Loop
                tasks = [self.exchange.fetch_ticker(symbol) for symbol in self.symbols]
                tickers = await asyncio.gather(*tasks, return_exceptions=True)
                
                for i, res in enumerate(tickers):
                    if not isinstance(res, Exception):
                        await self.data_manager.update_crypto(self.symbols[i], res['last'], res['quoteVolume'])

                # 2. Slow Loop (OHLCV/Depth) - every 10th iteration approx (5s)
                # In prod, separate loops. Here, simple modulo logic or just run it.
                # Let's run it every loop for demo "liveness" but strictly it updates slower.
                
                for symbol in self.symbols:
                    # OHLCV
                    try:
                        ohlcv = await self.exchange.fetch_ohlcv(symbol, timeframe='1m', limit=50)
                        df = pd.DataFrame(ohlcv, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
                        df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
                        await self.data_manager.update_ohlcv(symbol, df)
                        
                        # Order Book
                        depth = await self.exchange.fetch_order_book(symbol, limit=10)
                        await self.data_manager.update_order_book(symbol, depth)
                    except Exception as e:
                        print(f"Adv Data Error {symbol}: {e}")

                await asyncio.sleep(2.0) # 2s poll for everything
        except Exception as e:
            print(f"Crypto Stream Critical Error: {e}")
        finally:
            await self.exchange.close()

class StockFetcher:
    """
    Handles yfinance.
    Fetches real-time price + history for Candles.
    """
    def __init__(self, data_manager: DataManager, tickers=[
        'NVDA', 'TSLA', 'AAPL', 'MSFT', 'GOOGL', 'AMZN', 'AMD', 'SPY', 'QQQ', # US Tech & ETFs
        'RELIANCE.NS', 'TCS.NS', 'INFY.NS', 'SBIN.NS', 'TATAMOTORS.NS', '^NSEI', # India Core
        'HDFCBANK.NS', 'ICICIBANK.NS', 'BAJFINANCE.NS', 'ADANIENT.NS', 'ASIANPAINT.NS', 'MARUTI.NS', # India Expansion
        'GC=F', 'CL=F', 'SI=F' # Commodities
    ]):
        self.tickers = tickers
        self.data_manager = data_manager
        self.is_running = False

    async def start_loop(self):
        self.is_running = True
        print(f"Starting Stock Stream for {self.tickers}...")
        while self.is_running:
            try:
                data = await asyncio.to_thread(self._fetch_sync)
                if data:
                    for ticker, info in data.items():
                        await self.data_manager.update_stock(ticker, info['price'], info['change'])
                        if 'history' in info:
                            await self.data_manager.update_ohlcv(ticker, info['history'])
                
                await asyncio.sleep(10) # 10s update for stocks
            except Exception as e:
                print(f"Stock Fetch Error: {e}")
                await asyncio.sleep(10)

    def _fetch_sync(self):
        results = {}
        for ticker_symbol in self.tickers:
            try:
                t = yf.Ticker(ticker_symbol)
                # Fast info
                price = t.fast_info.last_price
                prev_close = t.fast_info.previous_close
                change = 0.0
                if price and prev_close:
                    change = ((price - prev_close) / prev_close) * 100
                    
                # History (Intraday if market open, else daily)
                # using period='1d', interval='5m' or '1m'
                hist = t.history(period="1d", interval="5m")
                
                # Normalize columns for consistency with Crypto (lowercase)
                hist.columns = [c.lower() for c in hist.columns]
                
                results[ticker_symbol] = {
                    'price': price, 
                    'change': change,
                    'history': hist
                }
            except Exception as e:
                pass
        return results
