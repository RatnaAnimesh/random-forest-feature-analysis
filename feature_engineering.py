import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from scipy.stats import entropy

def shock_to_vol(df, window=20):
    returns = np.log(df['Close']).diff()
    rolling_vol = returns.rolling(window).std()
    return (returns.abs() / rolling_vol).fillna(0)

def vcei(df, short=5, long=20):
    returns = np.log(df['Close']).diff()
    short_vol = returns.rolling(short).std()
    long_vol = returns.rolling(long).std()
    return (short_vol / long_vol).fillna(0)

def direction_change_duration(df, threshold=0.02):
    close = df['Close']
    last_change_idx = 0
    durations = []
    for i in range(1, len(close)):
        change = (close.iloc[i] - close.iloc[last_change_idx]) / close.iloc[last_change_idx]
        if abs(change) >= threshold:
            last_change_idx = i
        durations.append(i - last_change_idx)
    return pd.Series(durations, index=df.index[1:])

def volume_price_conviction(df, window=20):
    returns = np.log(df['Close']).diff()
    vol_ratio = df['Volume'] / df['Volume'].rolling(window).median()
    return (returns * vol_ratio).fillna(0)

def rolling_corr_with_market(df, market_df, window=20):
    stock_returns = np.log(df['Close']).diff()
    market_returns = np.log(market_df['Close']).diff()
    return stock_returns.rolling(window).corr(market_returns)

def vats(df, window=20):
    vats_values = []
    for i in range(len(df)):
        if i < window:
            vats_values.append(np.nan)
            continue
        y = df['Close'].iloc[i-window+1:i+1].values.reshape(-1, 1)
        x = np.arange(window).reshape(-1, 1)
        slope = LinearRegression().fit(x, y).coef_[0][0]
        vol = np.log(df['Close']).diff().iloc[i-window+1:i+1].std()
        vats_values.append(slope / vol if vol != 0 else np.nan)
    return pd.Series(vats_values, index=df.index)

def liquidity_shock_indicator(df, window=20):
    median_vol = df['Volume'].rolling(window).median()
    mad_vol = (df['Volume'] - median_vol).abs().rolling(window).median()
    return ((df['Volume'] - median_vol) / mad_vol).fillna(0)

def entropy_of_returns(df, window=20, bins=10):
    returns = np.log(df['Close']).diff()
    ent_values = []
    for i in range(len(returns)):
        if i < window:
            ent_values.append(np.nan)
            continue
        hist, _ = np.histogram(returns.iloc[i-window+1:i+1], bins=bins, density=True)
        hist = hist[hist > 0]
        ent_values.append(entropy(hist))
    return pd.Series(ent_values, index=df.index)

def tail_risk_skew(df, window=60, q=0.1):
    returns = np.log(df['Close']).diff()
    trs_values = []
    for i in range(len(returns)):
        if i < window:
            trs_values.append(np.nan)
            continue
        window_returns = returns.iloc[i-window+1:i+1]
        bottom_mean = window_returns.quantile(q).mean() if not window_returns.empty else np.nan
        top_mean = window_returns.quantile(1-q).mean() if not window_returns.empty else np.nan
        trs_values.append(bottom_mean / top_mean if top_mean != 0 else np.nan)
    return pd.Series(trs_values, index=df.index)

def momentum_reversal_intensity(df, trend_window=10, reversal_window=3):
    returns = np.log(df['Close']).diff()
    mri_values = []
    for i in range(len(df)):
        if i < trend_window + reversal_window:
            mri_values.append(np.nan)
            continue
        past_trend = returns.iloc[i-trend_window-reversal_window+1:i-reversal_window+1].sum()
        reversal = returns.iloc[i-reversal_window+1:i+1].sum()
        vol = returns.iloc[i-trend_window-reversal_window+1:i+1].std()
        mri_values.append((reversal / vol) if past_trend * reversal < 0 else 0)
    return pd.Series(mri_values, index=df.index)

def information_asymmetry_proxy(df, window=20):
    returns = np.log(df['Close']).diff()
    avg_volume = df['Volume'].rolling(window).mean()
    iap_values = (returns.abs() / (df['Volume'] / avg_volume)).replace([np.inf, -np.inf], np.nan).fillna(0)
    return iap_values

def volatility_skew_change(df, window=20, change_window=5):
    returns = np.log(df['Close']).diff()
    rolling_skew = returns.rolling(window=window).skew()
    skew_change = rolling_skew.diff(change_window)
    return skew_change.fillna(0)

def price_volume_divergence(df, window=20):
    price_returns = np.log(df['Close']).diff()
    volume_changes = df['Volume'].diff()
    price_trend_strength = price_returns.rolling(window).sum()
    volume_trend_strength = volume_changes.rolling(window).sum()
    pvd = np.sign(price_trend_strength) * np.sign(volume_trend_strength)
    return pvd.fillna(0)

def autocorrelation_absolute_returns(df, window=20, lag=1):
    returns = np.log(df['Close']).diff()
    abs_returns = returns.abs()
    acar = abs_returns.rolling(window).corr(abs_returns.shift(lag))
    return acar.fillna(0)

def hurst_exponent_proxy(df, window=100):
    returns = np.log(df['Close']).diff().dropna()
    hurst_values = []
    for i in range(len(returns)):
        if i < window - 1:
            hurst_values.append(np.nan)
            continue
        series = returns.iloc[i - window + 1 : i + 1]
        if len(series) < 2 or series.std() == 0:
            hurst_values.append(np.nan)
            continue
        
        mean_series = series.mean()
        deviations = series - mean_series
        cumulative_deviations = deviations.cumsum()
        
        R = cumulative_deviations.max() - cumulative_deviations.min()
        S = series.std()
        
        if S == 0:
            hurst_values.append(np.nan)
        else:
            hurst_values.append(np.log(R / S) / np.log(window))
    return pd.Series(hurst_values, index=df.index[len(df.index) - len(hurst_values):])

def create_manual_features(df, market_df):
    """
    Engineers a wide variety of features from the OHLCV data.
    """
    print("Creating features...")
    df_features = df.copy()

    # Moving Averages
    for window in [10, 20, 50, 100, 200]:
        df_features[f'sma_{window}'] = df_features['Close'].rolling(window=window).mean()
        df_features[f'ema_{window}'] = df_features['Close'].ewm(span=window, adjust=False).mean()

    # Rolling Standard Deviation
    for window in [10, 20, 50, 100, 200]:
        df_features[f'rolling_std_{window}'] = df_features['Close'].rolling(window=window).std()

    # Lagged Returns
    for lag in [1, 2, 3, 5, 10, 21]:
        df_features[f'lag_ret_{lag}'] = df_features['Close'].pct_change(lag)

    # Day of week
    df_features['day_of_week'] = df_features.index.dayofweek

    # Volume-based features
    df_features['obv'] = (np.sign(df_features['Close'].diff()) * df_features['Volume']).fillna(0).cumsum()
    df_features['vwap'] = (df_features['Volume'] * (df_features['High'] + df_features['Low']) / 2).cumsum() / df_features['Volume'].cumsum()

    # Other price-based features
    df_features['roc'] = ((df_features['Close'] - df_features['Close'].shift(12)) / df_features['Close'].shift(12)) * 100
    
    high_low = df_features['High'] - df_features['Low']
    high_close = np.abs(df_features['High'] - df_features['Close'].shift())
    low_close = np.abs(df_features['Low'] - df_features['Close'].shift())
    ranges = pd.concat([high_low, high_close, low_close], axis=1)
    true_range = np.max(ranges, axis=1)
    df_features['atr'] = true_range.rolling(window=14).mean()

    # Moving Average Ratios
    df_features['sma_ratio_50_200'] = df_features['sma_50'] / df_features['sma_200']
    df_features['ema_ratio_50_200'] = df_features['ema_50'] / df_features['ema_200']

    # GPT-5 Features (First Set)
    df_features['shock_to_vol'] = shock_to_vol(df_features)
    df_features['vcei'] = vcei(df_features)
    df_features['direction_change_duration'] = direction_change_duration(df_features)
    df_features['volume_price_conviction'] = volume_price_conviction(df_features)
    df_features['rolling_corr_with_market'] = rolling_corr_with_market(df_features, market_df)
    df_features['vats'] = vats(df_features)
    df_features['liquidity_shock_indicator'] = liquidity_shock_indicator(df_features)
    df_features['entropy_of_returns'] = entropy_of_returns(df_features)
    df_features['tail_risk_skew'] = tail_risk_skew(df_features)
    df_features['momentum_reversal_intensity'] = momentum_reversal_intensity(df_features)

    # GPT-5 Features (Second Set - Novel Features)
    df_features['information_asymmetry_proxy'] = information_asymmetry_proxy(df_features)
    df_features['volatility_skew_change'] = volatility_skew_change(df_features)
    df_features['price_volume_divergence'] = price_volume_divergence(df_features)
    df_features['autocorrelation_absolute_returns'] = autocorrelation_absolute_returns(df_features)
    df_features['hurst_exponent_proxy'] = hurst_exponent_proxy(df_features)

    print(f"Created {len(df_features.columns) - len(df.columns)} new features.")
    return df_features.dropna()