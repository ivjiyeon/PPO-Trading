import pandas as pd
from ta.trend import SMAIndicator, EMAIndicator, MACD, IchimokuIndicator
from ta.momentum import RSIIndicator, StochasticOscillator
from ta.volatility import BollingerBands, AverageTrueRange
from ta.volume import OnBalanceVolumeIndicator, VolumeWeightedAveragePrice, ChaikinMoneyFlowIndicator

class TechnicalIndicators:
    """
    A class to add technical indicators to a single timeframe BTC DataFrame using the 'ta' library.
    
    Assumes input DataFrame has columns: 'timestamp', 'open', 'high', 'low', 'close', 'volume'.
    Timestamp should be datetime; if not, it will be converted.
    """
    
    def __init__(self, raw_data, prefix=''):
        """
        Initialize with raw data for a single timeframe.
        
        Args:
            raw_data (pd.DataFrame): BTC data for a single timeframe (e.g., 1h or 4h).
            prefix (str): Prefix for indicator column names (e.g., '_1h' or '_4h').
        """
        self.raw_data = raw_data.copy()
        self.prefix = prefix
        
        # Ensure timestamp is datetime
        self.raw_data['timestamp'] = pd.to_datetime(self.raw_data['timestamp'])
        
        # Set timestamp as index
        self.raw_data = self.raw_data.set_index('timestamp')
        
    def add_indicators(self):
        """
        Add technical indicators to the DataFrame using the 'ta' library.
        
        Indicators added:
        - SMA (20, 50 periods)
        - EMA (12, 26 periods)
        - RSI (14 periods)
        - MACD and Signal line
        - Bollinger Bands (20 periods, 2 std)
        - ATR (14 periods)
        - OBV
        - Stochastic Oscillator (%K, %D, 14 periods)
        - VWAP (14 periods)
        - Chaikin Money Flow (20 periods)
        
        Returns:
            pd.DataFrame: DataFrame with added indicators, prefixed with self.prefix.
        """
        df = self.raw_data.copy()
        
        # # Simple Moving Averages
        # df[f'sma_20{self.prefix}'] = SMAIndicator(df['close'], window=20).sma_indicator()
        # df[f'sma_50{self.prefix}'] = SMAIndicator(df['close'], window=50).sma_indicator()
        
        # Exponential Moving Averages
        df[f'ema_20{self.prefix}'] = EMAIndicator(df['close'], window=20).ema_indicator()
        df[f'ema_50{self.prefix}'] = EMAIndicator(df['close'], window=50).ema_indicator()
        df[f'ema_100{self.prefix}'] = EMAIndicator(df['close'], window=100).ema_indicator()
        df[f'ema_200{self.prefix}'] = EMAIndicator(df['close'], window=200).ema_indicator()
        
        # RSI (14 periods)
        df[f'rsi_14{self.prefix}'] = RSIIndicator(df['close'], window=14).rsi()
        
        # MACD
        macd = MACD(df['close'], window_slow=26, window_fast=12, window_sign=9)
        df[f'macd{self.prefix}'] = macd.macd()
        df[f'macd_signal{self.prefix}'] = macd.macd_signal()
        
        # Bollinger Bands (20 periods, 2 std)
        bb = BollingerBands(df['close'], window=20, window_dev=2)
        df[f'bb_upper{self.prefix}'] = bb.bollinger_hband()
        df[f'bb_lower{self.prefix}'] = bb.bollinger_lband()
        df[f'bb_width{self.prefix}'] = df[f'bb_upper{self.prefix}'] - df[f'bb_lower{self.prefix}']
        
        # Average True Range (14 periods)
        df[f'atr_14{self.prefix}'] = AverageTrueRange(df['high'], df['low'], df['close'], window=14).average_true_range()
        
        # On-Balance Volume
        df[f'obv{self.prefix}'] = OnBalanceVolumeIndicator(df['close'], df['volume']).on_balance_volume()
        
        # Stochastic Oscillator (14 periods)
        stoch = StochasticOscillator(df['high'], df['low'], df['close'], window=14, smooth_window=3)
        df[f'stoch_k{self.prefix}'] = stoch.stoch()
        df[f'stoch_d{self.prefix}'] = stoch.stoch_signal()
        
        # Volume-Weighted Average Price (14 periods)
        df[f'vwap{self.prefix}'] = VolumeWeightedAveragePrice(df['high'], df['low'], df['close'], df['volume'], window=14).volume_weighted_average_price()
        
        # Chaikin Money Flow (20 periods)
        df[f'cmf_20{self.prefix}'] = ChaikinMoneyFlowIndicator(df['high'], df['low'], df['close'], df['volume'], window=20).chaikin_money_flow()
        
        # Initialize the IchimokuIndicator
        ichimoku = IchimokuIndicator(high=df['high'], low=df['low'])

        # Add Ichimoku Cloud indicators to the DataFrame
        df['ichimoku_a'] = ichimoku.ichimoku_a()
        df['ichimoku_b'] = ichimoku.ichimoku_b()
        df['ichimoku_base_line'] = ichimoku.ichimoku_base_line()
        df['ichimoku_conversion_line'] = ichimoku.ichimoku_conversion_line()

        # Drop rows with NaN (from rolling windows)
        df = df.dropna()
        
        return df