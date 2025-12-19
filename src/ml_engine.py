import pandas as pd
import numpy as np

class MLEngine:
    @staticmethod
    def calculate_correlations(df: pd.DataFrame):
        """
        Calculates the correlation matrix of the assets in the dataframe.
        """
        if df.empty or len(df) < 2:
            return pd.DataFrame()
        return df.corr()

    @staticmethod
    def calculate_rsi(series: pd.Series, period=14):
        """
        Relative Strength Index (RSI).
        """
        if len(series) < period:
            return None
            
        delta = series.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()

        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))
        return rsi

    @staticmethod
    def calculate_macd(series: pd.Series, fast=12, slow=26, signal=9):
        """
        MACD Oscillator.
        Returns: (macd_line, signal_line, histogram)
        """
        if len(series) < slow:
            return None, None, None
            
        ema_fast = series.ewm(span=fast, adjust=False).mean()
        ema_slow = series.ewm(span=slow, adjust=False).mean()
        macd = ema_fast - ema_slow
        sig = macd.ewm(span=signal, adjust=False).mean()
        hist = macd - sig
        return macd, sig, hist

    @staticmethod
    def calculate_bollinger_bands(series: pd.Series, window=20, num_std=2):
        """
        Bollinger Bands.
        Returns: (upper, lower)
        """
        if len(series) < window:
            return None, None
            
        rolling_mean = series.rolling(window=window).mean()
        rolling_std = series.rolling(window=window).std()
        
        upper = rolling_mean + (rolling_std * num_std)
        lower = rolling_mean - (rolling_std * num_std)
        return upper, lower

    @staticmethod
    def forecast_with_conf(history: list, steps=5):
        """
        Forecasts future price using Linear Regression (Trend) + Volatility (Cone).
        Returns: DataFrame with [step, forecast, lower, upper]
        """
        if not history or len(history) < 10:
            return pd.DataFrame()
        
        # Use recent history for relevance (last 50 points)
        recent_history = history[-50:]
        y = np.array(recent_history)
        x = np.arange(len(y))
        
        # 1. Linear Regression (Trend) using Numpy Polyfit
        slope, intercept = np.polyfit(x, y, 1)
        
        # 2. Calculate Residuals (Volatility measure around trend)
        trend_line = slope * x + intercept
        residuals = y - trend_line
        std_error = np.std(residuals)
        
        # 3. Project Future
        future_data = []
        last_x = x[-1]
        
        for i in range(1, steps + 1):
            next_x = last_x + i
            forecast_val = slope * next_x + intercept
            
            # Cone of Uncertainty: Widens with time (Square root of time Rule)
            # 1.96 * std_error is approx 95% confidence for normal dist
            uncertainty = 1.96 * std_error * np.sqrt(i) 
            
            future_data.append({
                "step": f"T+{i}",
                "forecast": forecast_val,
                "lower": forecast_val - uncertainty,
                "upper": forecast_val + uncertainty
            })
            
        return pd.DataFrame(future_data)

    @staticmethod
    def forecast_volatility(history: list, window=30):
        """
        Calculates Annualized Historical Volatility.
        """
        if not history or len(history) < window:
            return 0.0
            
        series = pd.Series(history)
        ret = np.log(series / series.shift(1))
        vol = ret.rolling(window=window).std().iloc[-1]
        
        # Annualize (assuming daily data approx 252 days, or minutes... )
        # For general purpose we just return the raw std dev as "High/Low" volatility score
        # or multiply by sqrt(252) if daily. 
        # Let's return a scaled score 0-100 for UI simplicity
        return vol * 100 * 16 # Approx scaling for daily-like view
