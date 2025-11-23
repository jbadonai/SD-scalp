import os
import time
import asyncio
import pandas as pd
import numpy as np
from datetime import datetime
from dotenv import load_dotenv
import requests
from typing import Dict, List, Tuple, Optional

# Load environment variables
load_dotenv()


# ============================================================================
# CONFIGURATION FROM .env FILE
# ============================================================================
class Config:
    # Telegram settings
    TELEGRAM_BOT_TOKEN = os.getenv('TELEGRAM_BOT_TOKEN', '')
    TELEGRAM_CHAT_ID = os.getenv('TELEGRAM_CHAT_ID', '')

    # Trading pairs (comma-separated in .env)
    PAIRS = os.getenv('PAIRS', 'LTCUSDT,DOTUSDT').split(',')

    # Scan interval in seconds (default 60 = 1 minute)
    SCAN_INTERVAL = int(os.getenv('SCAN_INTERVAL', '60'))

    # Strategy parameters
    MA_LENGTH = int(os.getenv('MA_LENGTH', '10'))
    STD_MULT = float(os.getenv('STD_MULT', '1.0'))

    # Risk management
    ATR_SL_MULTIPLIER = float(os.getenv('ATR_SL_MULTIPLIER', '1.5'))
    RISK_REWARD_RATIO = float(os.getenv('RISK_REWARD_RATIO', '2.0'))

    # Touch mode: 'wick' or 'close'
    TOUCH_MODE = os.getenv('TOUCH_MODE', 'wick').lower()

    # Momentum filter
    USE_MOMENTUM_FILTER = os.getenv('USE_MOMENTUM_FILTER', 'false').lower() == 'true'
    MOMENTUM_TYPE = os.getenv('MOMENTUM_TYPE', 'atr').lower()  # 'atr' or 'percent'
    ATR_MULT = float(os.getenv('ATR_MULT', '2.0'))
    RANGE_PCT_LIMIT = float(os.getenv('RANGE_PCT_LIMIT', '1.0'))

    # Binance API
    BINANCE_BASE_URL = 'https://api.binance.com'


# ============================================================================
# BINANCE DATA FETCHER (Optimized for minimal API calls)
# ============================================================================
class BinanceDataFetcher:
    """Efficient data fetcher with caching to minimize API calls"""

    def __init__(self):
        self.session = requests.Session()
        self.last_fetch = {}
        self.cache_duration = 50  # Cache for 50 seconds (before 1min interval)

    def get_5m_klines(self, symbol: str, limit: int = 100) -> Optional[pd.DataFrame]:
        """
        Fetch 5-minute klines from Binance
        Returns DataFrame with columns: timestamp, open, high, low, close, volume
        """
        try:
            # Check cache
            cache_key = f"{symbol}_5m"
            current_time = time.time()

            if cache_key in self.last_fetch:
                cached_time, cached_data = self.last_fetch[cache_key]
                if current_time - cached_time < self.cache_duration:
                    return cached_data

            url = f"{Config.BINANCE_BASE_URL}/api/v3/klines"
            params = {
                'symbol': symbol,
                'interval': '5m',
                'limit': limit
            }

            response = self.session.get(url, params=params, timeout=10)
            response.raise_for_status()

            data = response.json()

            # Convert to DataFrame
            df = pd.DataFrame(data, columns=[
                'timestamp', 'open', 'high', 'low', 'close', 'volume',
                'close_time', 'quote_volume', 'trades', 'taker_buy_base',
                'taker_buy_quote', 'ignore'
            ])

            # Convert to numeric
            df['open'] = pd.to_numeric(df['open'])
            df['high'] = pd.to_numeric(df['high'])
            df['low'] = pd.to_numeric(df['low'])
            df['close'] = pd.to_numeric(df['close'])
            df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')

            # Keep only necessary columns
            df = df[['timestamp', 'open', 'high', 'low', 'close', 'volume']]

            # Cache the result
            self.last_fetch[cache_key] = (current_time, df)

            return df

        except Exception as e:
            print(f"Error fetching data for {symbol}: {e}")
            return None


# ============================================================================
# STRATEGY CALCULATOR
# ============================================================================
class StrategyCalculator:
    """Calculate strategy indicators and signals"""

    @staticmethod
    def calculate_sma(series: pd.Series, length: int) -> pd.Series:
        """Simple Moving Average"""
        return series.rolling(window=length).mean()

    @staticmethod
    def calculate_std(series: pd.Series, length: int) -> pd.Series:
        """Standard Deviation"""
        return series.rolling(window=length).std()

    @staticmethod
    def calculate_atr(df: pd.DataFrame, length: int = 14) -> pd.Series:
        """Average True Range"""
        high = df['high']
        low = df['low']
        close = df['close']

        tr1 = high - low
        tr2 = abs(high - close.shift(1))
        tr3 = abs(low - close.shift(1))

        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        atr = tr.rolling(window=length).mean()

        return atr

    @staticmethod
    def detect_signal(df: pd.DataFrame) -> Tuple[bool, bool, Dict]:
        """
        Detect long/short signals based on strategy logic
        Returns: (long_signal, short_signal, signal_data)
        """
        if len(df) < Config.MA_LENGTH + 1:
            return False, False, {}

        # Calculate indicators on 5-minute data
        df['ma'] = StrategyCalculator.calculate_sma(df['close'], Config.MA_LENGTH)
        df['std'] = StrategyCalculator.calculate_std(df['close'], Config.MA_LENGTH)
        df['atr'] = StrategyCalculator.calculate_atr(df, 14)

        # Bollinger-style bands
        df['upper'] = df['ma'] + Config.STD_MULT * df['std']
        df['lower'] = df['ma'] - Config.STD_MULT * df['std']

        # Get current and previous bar
        curr = df.iloc[-1]
        prev = df.iloc[-2]

        # Trend detection
        ma_rising = curr['ma'] > prev['ma']
        ma_falling = curr['ma'] < prev['ma']
        uptrend = curr['close'] > curr['ma'] and ma_rising
        downtrend = curr['close'] < curr['ma'] and ma_falling

        # Touch detection
        if Config.TOUCH_MODE == 'wick':
            long_touch = curr['low'] < curr['lower']
            short_touch = curr['high'] > curr['upper']
        else:  # close
            long_touch = curr['close'] < curr['lower']
            short_touch = curr['close'] > curr['upper']

        # Base conditions
        long_cond = uptrend and long_touch
        short_cond = downtrend and short_touch

        # Momentum filter
        momentum_ok = True
        if Config.USE_MOMENTUM_FILTER:
            candle_range = curr['high'] - curr['low']

            if Config.MOMENTUM_TYPE == 'atr':
                momentum_ok = candle_range < curr['atr'] * Config.ATR_MULT
            else:  # percent
                candle_pct = (candle_range / curr['close']) * 100.0
                momentum_ok = candle_pct < Config.RANGE_PCT_LIMIT

        # Final conditions
        long_final = long_cond and momentum_ok
        short_final = short_cond and momentum_ok

        # Rising edge detection (check if previous bar didn't have signal)
        prev_df = df.iloc[:-1].copy()
        if len(prev_df) >= Config.MA_LENGTH:
            prev_df['ma'] = StrategyCalculator.calculate_sma(prev_df['close'], Config.MA_LENGTH)
            prev_df['std'] = StrategyCalculator.calculate_std(prev_df['close'], Config.MA_LENGTH)
            prev_df['upper'] = prev_df['ma'] + Config.STD_MULT * prev_df['std']
            prev_df['lower'] = prev_df['ma'] - Config.STD_MULT * prev_df['std']

            prev_bar = prev_df.iloc[-1]
            prev_ma_rising = prev_bar['ma'] > prev_df.iloc[-2]['ma'] if len(prev_df) > 1 else False
            prev_ma_falling = prev_bar['ma'] < prev_df.iloc[-2]['ma'] if len(prev_df) > 1 else False
            prev_uptrend = prev_bar['close'] > prev_bar['ma'] and prev_ma_rising
            prev_downtrend = prev_bar['close'] < prev_bar['ma'] and prev_ma_falling

            if Config.TOUCH_MODE == 'wick':
                prev_long_touch = prev_bar['low'] < prev_bar['lower']
                prev_short_touch = prev_bar['high'] > prev_bar['upper']
            else:
                prev_long_touch = prev_bar['close'] < prev_bar['lower']
                prev_short_touch = prev_bar['close'] > prev_bar['upper']

            prev_long_cond = prev_uptrend and prev_long_touch and momentum_ok
            prev_short_cond = prev_downtrend and prev_short_touch and momentum_ok
        else:
            prev_long_cond = False
            prev_short_cond = False

        # Trigger only on rising edge
        long_trigger = long_final and not prev_long_cond
        short_trigger = short_final and not prev_short_cond

        # Prepare signal data
        signal_data = {
            'entry': float(curr['close']),
            'atr': float(curr['atr']),
            'ma': float(curr['ma']),
            'upper': float(curr['upper']),
            'lower': float(curr['lower']),
            'timestamp': curr['timestamp']
        }

        return long_trigger, short_trigger, signal_data


# ============================================================================
# TELEGRAM NOTIFIER
# ============================================================================
class TelegramNotifier:
    """Send signals to Telegram"""

    @staticmethod
    def send_message(message: str):
        """Send message to Telegram"""
        if not Config.TELEGRAM_BOT_TOKEN or not Config.TELEGRAM_CHAT_ID:
            print("Telegram credentials not configured")
            return

        try:
            url = f"https://api.telegram.org/bot{Config.TELEGRAM_BOT_TOKEN}/sendMessage"
            payload = {
                'chat_id': Config.TELEGRAM_CHAT_ID,
                'text': message,
                'parse_mode': 'HTML'
            }
            response = requests.post(url, json=payload, timeout=10)
            response.raise_for_status()
        except Exception as e:
            print(f"Error sending Telegram message: {e}")

    @staticmethod
    def send_signal(symbol: str, signal_type: str, signal_data: Dict):
        """Format and send trading signal"""
        entry = signal_data['entry']
        atr = signal_data['atr']

        # Calculate stop loss buffered with ATR
        atr_buffer = atr * Config.ATR_SL_MULTIPLIER

        if signal_type == 'LONG':
            sl = entry - atr_buffer
            # Calculate take profit based on risk:reward ratio
            risk = entry - sl
            tp = entry + (risk * Config.RISK_REWARD_RATIO)
            emoji = "🟢"
        else:  # SHORT
            sl = entry + atr_buffer
            # Calculate take profit based on risk:reward ratio
            risk = sl - entry
            tp = entry - (risk * Config.RISK_REWARD_RATIO)
            emoji = "🔴"

        timestamp = signal_data['timestamp'].strftime('%Y-%m-%d %H:%M:%S')

        # Calculate risk and reward in points
        risk_points = abs(entry - sl)
        reward_points = abs(tp - entry)

        message = f"""
{emoji} <b>{signal_type} SIGNAL</b> {emoji}

<b>Pair:</b> {symbol}
<b>Entry:</b> {entry:.8f}
<b>Take Profit:</b> {tp:.8f}
<b>Stop Loss:</b> {sl:.8f}

<b>ATR:</b> {atr:.8f}
<b>Risk:</b> {risk_points:.8f} ({Config.ATR_SL_MULTIPLIER}x ATR)
<b>Reward:</b> {reward_points:.8f} (RR 1:{Config.RISK_REWARD_RATIO})

<b>Time:</b> {timestamp}
<b>MA:</b> {signal_data['ma']:.8f}
"""

        TelegramNotifier.send_message(message.strip())
        print(f"\n{signal_type} signal sent for {symbol} at {entry:.8f}")


# ============================================================================
# MAIN SCANNER
# ============================================================================
class CryptoScanner:
    """Main scanner class"""

    def __init__(self):
        self.fetcher = BinanceDataFetcher()
        self.last_signals = {}  # Track last signal time to avoid duplicates

    def scan_pair(self, symbol: str):
        """Scan a single pair for signals"""
        try:
            # Fetch 5-minute data
            df = self.fetcher.get_5m_klines(symbol, limit=100)

            if df is None or len(df) < Config.MA_LENGTH + 1:
                return

            # Detect signals
            long_signal, short_signal, signal_data = StrategyCalculator.detect_signal(df)

            # Send signals
            current_time = time.time()

            if long_signal:
                # Avoid duplicate signals within 5 minutes
                last_signal_time = self.last_signals.get(f"{symbol}_LONG", 0)
                if current_time - last_signal_time > 300:  # 5 minutes
                    TelegramNotifier.send_signal(symbol, 'LONG', signal_data)
                    self.last_signals[f"{symbol}_LONG"] = current_time

            if short_signal:
                last_signal_time = self.last_signals.get(f"{symbol}_SHORT", 0)
                if current_time - last_signal_time > 300:
                    TelegramNotifier.send_signal(symbol, 'SHORT', signal_data)
                    self.last_signals[f"{symbol}_SHORT"] = current_time

        except Exception as e:
            print(f"Error scanning {symbol}: {e}")

    async def scan_all_pairs(self):
        """Scan all pairs concurrently"""
        for symbol in Config.PAIRS:
            self.scan_pair(symbol.strip())

    def run(self):
        """Main loop"""
        print("=" * 60)
        print("5M SD Scalp Strategy - Crypto Scanner")
        print("=" * 60)
        print(f"Pairs: {', '.join(Config.PAIRS)}")
        print(f"Scan Interval: {Config.SCAN_INTERVAL} seconds")
        print(f"MA Length: {Config.MA_LENGTH}")
        print(f"Touch Mode: {Config.TOUCH_MODE}")
        print(f"ATR SL Multiplier: {Config.ATR_SL_MULTIPLIER}x")
        print(f"Risk:Reward Ratio: 1:{Config.RISK_REWARD_RATIO}")
        print(f"Momentum Filter: {Config.USE_MOMENTUM_FILTER}")
        print("=" * 60)
        print("\nScanner started. Press Ctrl+C to stop.\n")

        while True:
            try:
                scan_start_time = time.time()

                # Scan all pairs
                asyncio.run(self.scan_all_pairs())

                # Calculate elapsed time for scanning
                scan_elapsed = time.time() - scan_start_time

                # Always wait for the full scan interval after completing the scan
                print(
                    f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] ✓ Scan completed in {scan_elapsed:.2f}s. Waiting {Config.SCAN_INTERVAL}s before next scan...")

                # Sleep for the configured interval (regardless of scan duration)
                time.sleep(Config.SCAN_INTERVAL)

            except KeyboardInterrupt:
                print("\n\nScanner stopped by user.")
                break
            except Exception as e:
                print(f"Error in main loop: {e}")
                time.sleep(Config.SCAN_INTERVAL)


# ============================================================================
# ENTRY POINT
# ============================================================================
if __name__ == "__main__":
    scanner = CryptoScanner()
    scanner.run()