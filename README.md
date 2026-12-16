# Punjab Weather & PM2.5 Live Forecasting Dashboard

Interactive Streamlit and Plotly dashboard for multi-horizon (+24h, +3d, and +7d) weather and PM2.5 forecasting across 20 cities in Punjab, Pakistan.

## Features

- **Live NOAA GFS Operational Forecast:** Fetches live 0.25-degree NOAA GFS weather forecasts from Open-Meteo, calibrates meteorological inputs against historical ERA5 relationships, and runs the saved V2 multi-model ensemble with 80% uncertainty bands and U.S. EPA 2024 AQI categorization (with optional user-supplied PM2.5 overrides).
- **2026 Held-Out Test Backtest Replay:** Inspect historical test-split predictions across the 20-city panel.
- **Multi-Horizon Benchmarks & Validation:** Compare model families, per-city skill, Stage-1 weather metrics, and Lahore OpenAQ reference validation.

## Run Locally

```bash
python -m pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

## Related Research Repository

Full research paper, LaTeX source, evaluation datasets, and training pipelines:
- [Evaluating_PM2.5_Forecasts](https://github.com/usman4116/Evaluating_PM2.5_Forecasts)
