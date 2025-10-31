"""
cashflow_forecaster.py

A single-file Python script that:
- Loads a bank statement CSV (user-specified date and amount columns)
- Cleans and aggregates transactions into daily net cashflow
- Trains a forecasting model and predicts daily cashflow for the next 90 days (3 months)
- Saves a CSV of the forecast and a PNG plot

Usage example:
    python cashflow_forecaster.py --input statement.csv --date-col Date --amount-col Amount --out-dir ./output --periods 90

Requirements (install via pip):
    pip install pandas numpy matplotlib python-dateutil statsmodels prophet

The script will try to use Prophet (better at capturing holidays/trends). If Prophet is not available, it falls back to Statsmodels' ExponentialSmoothing.

Note: the code is conservative about assumptions. Inspect aggregated daily series before trusting the forecast for decisions.
"""

import argparse
import os
from datetime import timedelta
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

# Try to import Prophet (fbprophet / prophet has different package names depending on install)
_PROPHET_AVAILABLE = False
try:
    # new package name
    from prophet import Prophet
    _PROPHET_AVAILABLE = True
except Exception:
    try:
        # older name
        from fbprophet import Prophet
        _PROPHET_AVAILABLE = True
    except Exception:
        _PROPHET_AVAILABLE = False

# Fallback: statsmodels ExponentialSmoothing
try:
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    _STSM_AVAILABLE = True
except Exception:
    _STSM_AVAILABLE = False


def parse_args():
    p = argparse.ArgumentParser(description="Forecast daily cashflow from a bank statement CSV")
    p.add_argument("--input", required=True, help="Path to bank statement CSV file")
    p.add_argument("--date-col", default="Date", help="Column name for transaction date")
    p.add_argument("--amount-col", default="Amount", help="Column name for transaction amount (inflow positive, outflow negative)")
    p.add_argument("--date-format", default=None, help="Optional date format string for pandas.to_datetime")
    p.add_argument("--out-dir", default="./cashflow_output", help="Directory to save forecast CSV and plot")
    p.add_argument("--periods", type=int, default=90, help="Number of days to forecast (default 90 ~ 3 months)")
    p.add_argument("--fill-missing-with", type=float, default=0.0, help="Value to fill for missing dates (default 0)")
    p.add_argument("--freq", default="D", help="Frequency to resample to (default D for daily)")
    return p.parse_args()


def load_and_prepare(path, date_col="Date", amount_col="Amount", date_format=None, freq="D", fill_missing_with=0.0):
    df = pd.read_csv(path)
    if date_col not in df.columns:
        raise ValueError(f"Date column '{date_col}' not found in CSV columns: {list(df.columns)}")
    if amount_col not in df.columns:
        raise ValueError(f"Amount column '{amount_col}' not found in CSV columns: {list(df.columns)}")

    # parse dates
    df[date_col] = pd.to_datetime(df[date_col], format=date_format, errors="coerce")
    if df[date_col].isna().any():
        nbad = df[date_col].isna().sum()
        print(f"Warning: {nbad} rows had unparseable dates and will be dropped.")
    df = df.dropna(subset=[date_col])

    # ensure amounts numeric
    df[amount_col] = pd.to_numeric(df[amount_col], errors="coerce").fillna(0.0)

    # aggregate by date
    daily = df.groupby(df[date_col].dt.date)[amount_col].sum().reset_index()
    daily.columns = ["date", "net_amount"]
    daily["date"] = pd.to_datetime(daily["date"])
    daily = daily.set_index("date").sort_index()

    # create continuous daily index
    idx = pd.date_range(start=daily.index.min(), end=daily.index.max(), freq=freq)
    daily = daily.reindex(idx)
    daily.index.name = "date"
    daily["net_amount"] = daily["net_amount"].fillna(fill_missing_with)

    return daily


def forecast_with_prophet(daily, periods=90):
    # Prophet expects columns ds, y
    dfp = daily.reset_index().rename(columns={"date": "ds", "net_amount": "y"})
    model = Prophet(daily_seasonality=False)
    # add weekly seasonality
    model.add_seasonality(name='weekly', period=7, fourier_order=5)
    model.fit(dfp)
    future = model.make_future_dataframe(periods=periods)
    forecast = model.predict(future)
    # Keep only forecast for last `periods` days
    fc = forecast[['ds', 'yhat', 'yhat_lower', 'yhat_upper']].set_index('ds')
    return fc


def forecast_with_expsmooth(daily, periods=90):
    # simple Holt-Winters with additive trend and weekly seasonality
    series = daily['net_amount'].asfreq('D').fillna(0.0)
    # determine seasonal_periods = 7 for weekly cycle if has > 14 days
    seasonal_periods = 7 if len(series) >= 14 else None
    if seasonal_periods:
        model = ExponentialSmoothing(series, trend='add', seasonal='add', seasonal_periods=seasonal_periods)
    else:
        model = ExponentialSmoothing(series, trend='add', seasonal=None)
    fit = model.fit(optimized=True)
    fc = fit.forecast(periods)
    # create DataFrame with placeholders for bounds
    idx = pd.date_range(start=series.index[-1] + timedelta(days=1), periods=periods, freq='D')
    df_fc = pd.DataFrame({'yhat': fc.values}, index=idx)
    df_fc['yhat_lower'] = df_fc['yhat'] - 1.96 * df_fc['yhat'].abs().replace(0, 1)
    df_fc['yhat_upper'] = df_fc['yhat'] + 1.96 * df_fc['yhat'].abs().replace(0, 1)
    return df_fc


def save_forecast_and_plot(daily, forecast_df, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    # Save historical aggregated daily series
    hist_path = os.path.join(out_dir, 'daily_aggregated.csv')
    daily.reset_index().rename(columns={'date':'date','net_amount':'net_amount'}).to_csv(hist_path, index=False)

    # Save forecast
    forecast_out = forecast_df.reset_index().rename(columns={'index':'date'})
    forecast_out['date'] = pd.to_datetime(forecast_out['ds'] if 'ds' in forecast_out.columns else forecast_out['date'])
    forecast_csv_path = os.path.join(out_dir, 'forecast_next_days.csv')
    forecast_out.to_csv(forecast_csv_path, index=False)

    # Plot
    plt.figure(figsize=(12,6))
    plt.plot(daily.index, daily['net_amount'], label='Historical (daily aggregated)')

    # If forecast index overlaps or contains ds
    if 'yhat' in forecast_df.columns:
        f_idx = forecast_df.index
        plt.plot(f_idx, forecast_df['yhat'], label='Forecast')
        if 'yhat_lower' in forecast_df.columns and 'yhat_upper' in forecast_df.columns:
            plt.fill_between(f_idx, forecast_df['yhat_lower'], forecast_df['yhat_upper'], alpha=0.2, label='Confidence interval')
    elif 'yhat' not in forecast_df.columns and 'yhat' in forecast_out.columns:
        f_idx = pd.to_datetime(forecast_out['date'])
        plt.plot(f_idx, forecast_out['yhat'], label='Forecast')

    plt.axhline(0, color='k', linewidth=0.6)
    plt.title('Daily net cashflow: historical and forecast')
    plt.xlabel('Date')
    plt.ylabel('Net amount')
    plt.legend()
    plt.tight_layout()
    plot_path = os.path.join(out_dir, 'cashflow_forecast.png')
    plt.savefig(plot_path)
    plt.close()

    return hist_path, forecast_csv_path, plot_path


def main():
    args = parse_args()
    print("Loading and preparing statement...")
    daily = load_and_prepare(args.input, date_col=args.date_col, amount_col=args.amount_col,
                             date_format=args.date_format, freq=args.freq, fill_missing_with=args.fill_missing_with)

    print(f"Data loaded. {len(daily)} days from {daily.index.min().date()} to {daily.index.max().date()}.")

    # choose model
    if _PROPHET_AVAILABLE:
        print("Prophet available — training Prophet model (this may take some seconds)...")
        forecast_df = forecast_with_prophet(daily, periods=args.periods)
    elif _STSM_AVAILABLE:
        print("Prophet not available. Using statsmodels ExponentialSmoothing fallback...")
        forecast_df = forecast_with_expsmooth(daily, periods=args.periods)
    else:
        print("Neither Prophet nor statsmodels ExponentialSmoothing available. Using simple rolling average fallback.")
        # simple fallback: use 14-day rolling mean
        series = daily['net_amount'].asfreq('D').fillna(0.0)
        last = series[-14:].mean() if len(series) >= 14 else series.mean()
        idx = pd.date_range(start=series.index[-1] + timedelta(days=1), periods=args.periods, freq='D')
        forecast_df = pd.DataFrame({'yhat': np.repeat(last, args.periods)}, index=idx)
        forecast_df['yhat_lower'] = forecast_df['yhat'] - abs(forecast_df['yhat']) * 0.2
        forecast_df['yhat_upper'] = forecast_df['yhat'] + abs(forecast_df['yhat']) * 0.2

    print("Saving forecast and plot...")
    # If Prophet produced columns named yhat etc. normalize to expected columns
    # For generality, ensure forecast_df has yhat, yhat_lower, yhat_upper and index of dates
    if 'yhat' not in forecast_df.columns and 'yhat' in forecast_df.columns:
        pass

    # Some Prophet outputs may call column yhat; others may already be named. If Prophet used, forecast_df index is ds
    # Normalize forecast_df: ensure index is datetime
    if not isinstance(forecast_df.index, pd.DatetimeIndex):
        # try to convert
        try:
            forecast_df.index = pd.to_datetime(forecast_df.index)
        except Exception:
            # if Prophet produced 'ds' column instead, move it
            if 'ds' in forecast_df.columns:
                forecast_df = forecast_df.set_index(pd.to_datetime(forecast_df['ds']))

    hist_path, forecast_csv_path, plot_path = save_forecast_and_plot(daily, forecast_df, args.out_dir)
    print(f"Saved aggregated historical data to: {hist_path}")
    print(f"Saved forecast CSV to: {forecast_csv_path}")
    print(f"Saved plot to: {plot_path}")
    print("Done.")


if __name__ == '__main__':
    main()
