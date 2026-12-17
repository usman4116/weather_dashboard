"""Live operational multi-horizon forecasting engine coupling live NWP weather
(NOAA GFS 0.25-deg via Open-Meteo primary, with automatic live MET Norway +
NASA POWER fallback when Open-Meteo rate-limits shared cloud IPs) with trained
PM2.5 Ensembles (V2 Champion Ensemble / V1 fallback) plus US EPA 2024 AQI &
conformal uncertainty bounds.
"""
import concurrent.futures
import json
import math
from pathlib import Path
import pickle
import numpy as np
import pandas as pd

from aqi_utils import pm25_to_us_epa_aqi
from phase6_build_dataset import HORIZONS, add_calendar_features
import http_client as requests

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CITY_REF = PROJECT_ROOT / "data" / "processed" / "punjab_cities_reference.csv"
WB_PM25_PATH = PROJECT_ROOT / "data" / "processed" / "punjab_pm25_daily.csv.gz"
MASTER_PATH = PROJECT_ROOT / "data" / "processed" / "punjab_daily_master.parquet"
MODELS_V1_DIR = PROJECT_ROOT / "models" / "pm25"
MODELS_V2_DIR = PROJECT_ROOT / "models" / "v2"

METNO_HEADERS = {
    "User-Agent": "PunjabPM25ForecastDashboard/1.0 (https://github.com/usman4116/weather_dashboard)"
}

ALL_10_WEATHER = [
    "temp_mean_c",
    "rh_mean_pct",
    "rain_sum_mm",
    "wind_speed_mean_ms",
    "pressure_msl_mean_hpa",
    "temp_diurnal_range_c",
    "u10_mean_ms",
    "v10_mean_ms",
    "shortwave_radiation_mean_wm2",
    "dewpoint_depression_c",
]

LIVE_WEATHER_VARS = [
    "temperature_2m",
    "dew_point_2m",
    "relative_humidity_2m",
    "precipitation",
    "wind_speed_10m",
    "wind_direction_10m",
    "pressure_msl",
    "surface_pressure",
    "shortwave_radiation",
]


def _predict_ridge_portable(npz_path: Path, X_df: pd.DataFrame) -> np.ndarray:
    d = np.load(npz_path)
    X = X_df.to_numpy(dtype=np.float64, copy=True)
    nan_mask = np.isnan(X)
    if nan_mask.any():
        X[nan_mask] = np.take(d["imputer_statistics"], np.where(nan_mask)[1])
    X = (X - d["scaler_mean"]) / d["scaler_scale"]
    return X @ d["coef"] + float(d["intercept"])


def _predict_rf_portable(npz_path: Path, X_df: pd.DataFrame) -> np.ndarray:
    d = np.load(npz_path)
    X = X_df.to_numpy(dtype=np.float64, copy=True)
    nan_mask = np.isnan(X)
    if nan_mask.any():
        X[nan_mask] = np.take(d["imputer_statistics"], np.where(nan_mask)[1])
    X = X.astype(np.float32)

    n_rows = X.shape[0]
    n_trees = int(d["n_trees"])
    offsets = d["offsets"]
    cl = d["children_left"]
    cr = d["children_right"]
    feat = d["feature"]
    thresh = d["threshold"]
    val = d["value"]

    acc = np.zeros(n_rows, dtype=np.float64)
    row_idx = np.arange(n_rows)
    for t_i in range(n_trees):
        base = int(offsets[t_i])
        nodes = np.zeros(n_rows, dtype=np.int32)
        while True:
            g = base + nodes
            f_idx = feat[g]
            internal = f_idx >= 0
            if not internal.any():
                break
            rows = row_idx[internal]
            g_int = g[internal]
            go_left = X[rows, f_idx[internal]] <= thresh[g_int]
            nodes[internal] = np.where(go_left, cl[g_int], cr[g_int])
        acc += val[base + nodes]
    return acc / n_trees


def _predict_portable_bundle(bundle_dir: Path, X_tab: pd.DataFrame) -> tuple[dict[str, float], dict[str, np.ndarray]]:
    import lightgbm as lgb
    import xgboost as xgb

    manifest = json.loads((bundle_dir / "manifest.json").read_text())
    X_ordered = X_tab[manifest["features"]]
    weights = manifest["weights"]
    model_preds = {}
    for mname, spec in manifest["models"].items():
        kind = spec["kind"]
        fpath = bundle_dir / spec["file"]
        if kind == "ridge_npz":
            raw_p = _predict_ridge_portable(fpath, X_ordered)
        elif kind == "rf_npz":
            raw_p = _predict_rf_portable(fpath, X_ordered)
        elif kind == "lgbm_txt":
            raw_p = lgb.Booster(model_file=str(fpath)).predict(X_ordered)
        elif kind == "xgb_json":
            booster = xgb.Booster()
            booster.load_model(str(fpath))
            raw_p = booster.predict(xgb.DMatrix(X_ordered))
        else:
            raise ValueError(f"Unsupported portable model kind: {kind}")

        if spec.get("log_target", False):
            model_preds[mname] = np.maximum(np.expm1(raw_p) * spec["smear"], 0.0)
        else:
            model_preds[mname] = np.maximum(raw_p, 0.0)
    return weights, model_preds


def _fetch_open_meteo_gfs(ref: pd.DataFrame) -> pd.DataFrame:
    """Fetch past 14 days + forward 9 days of NOAA GFS 0.25-deg from Open-Meteo."""
    lats = ",".join(f"{v:.6f}" for v in ref["latitude"])
    lons = ",".join(f"{v:.6f}" for v in ref["longitude"])
    resp = requests.get(
        "https://api.open-meteo.com/v1/gfs",
        params={
            "latitude": lats,
            "longitude": lons,
            "hourly": ",".join(LIVE_WEATHER_VARS),
            "past_days": 14,
            "forecast_days": 9,
            "wind_speed_unit": "ms",
            "timezone": "Asia/Karachi",
        },
        timeout=30,
    )
    resp.raise_for_status()
    payloads = resp.json()
    if isinstance(payloads, dict):
        payloads = [payloads]

    frames = []
    for idx, city_row in ref.iterrows():
        hdf = pd.DataFrame(payloads[idx]["hourly"])
        hdf["date"] = hdf["time"].str.slice(0, 10)
        for v in LIVE_WEATHER_VARS:
            hdf[v] = pd.to_numeric(hdf[v], errors="coerce")
        wd_rad = np.deg2rad(hdf["wind_direction_10m"].to_numpy())
        ws = hdf["wind_speed_10m"].to_numpy()
        hdf["u10_ms"] = -ws * np.sin(wd_rad)
        hdf["v10_ms"] = -ws * np.cos(wd_rad)

        daily = hdf.groupby("date", as_index=False).agg(
            hours_count=("time", "count"),
            temp_mean_c=("temperature_2m", "mean"),
            temp_min_c=("temperature_2m", "min"),
            temp_max_c=("temperature_2m", "max"),
            dewpoint_mean_c=("dew_point_2m", "mean"),
            rh_mean_pct=("relative_humidity_2m", "mean"),
            rain_sum_mm=("precipitation", "sum"),
            wind_speed_mean_ms=("wind_speed_10m", "mean"),
            u10_mean_ms=("u10_ms", "mean"),
            v10_mean_ms=("v10_ms", "mean"),
            pressure_msl_mean_hpa=("pressure_msl", "mean"),
            shortwave_radiation_mean_wm2=("shortwave_radiation", "mean"),
        )
        daily["temp_diurnal_range_c"] = daily["temp_max_c"] - daily["temp_min_c"]
        daily["dewpoint_depression_c"] = daily["temp_mean_c"] - daily["dewpoint_mean_c"]
        daily["location_id"] = city_row["location_id"]
        daily["city"] = city_row["city_display"]
        daily["latitude"] = float(city_row["latitude"])
        daily["longitude"] = float(city_row["longitude"])
        daily["elevation_m"] = float(payloads[idx].get("elevation", 200.0))
        daily["weather_source"] = "NOAA GFS 0.25-deg (Open-Meteo)"
        frames.append(daily)

    return pd.concat(frames, ignore_index=True).sort_values(["city", "date"]).reset_index(drop=True)


def _estimate_shortwave_wm2(lat_deg: float, lon_deg: float, ts_utc: pd.DatetimeIndex, cloud_pct: np.ndarray) -> np.ndarray:
    """Estimate hourly global horizontal irradiance (W/m2) from solar geometry and cloud cover."""
    doy = ts_utc.day_of_year.to_numpy(dtype=float)
    utc_hour = ts_utc.hour.to_numpy(dtype=float) + ts_utc.minute.to_numpy(dtype=float) / 60.0
    decl = np.deg2rad(23.44 * np.sin(np.deg2rad((360.0 / 365.0) * (doy - 81.0))))
    lat = np.deg2rad(lat_deg)
    ha = np.deg2rad(15.0 * (((utc_hour + lon_deg / 15.0) % 24.0) - 12.0))
    sin_a = np.sin(lat) * np.sin(decl) + np.cos(lat) * np.cos(decl) * np.cos(ha)
    ghi_clear = np.where(sin_a > 0.0, np.maximum(0.0, 990.0 * sin_a - 30.0), 0.0)
    return ghi_clear * (1.0 - 0.75 * np.power(np.clip(cloud_pct, 0.0, 100.0) / 100.0, 3.4))


def _fetch_nasa_power_past(lat: float, lon: float, start_ymd: str, end_ymd: str) -> tuple[pd.DataFrame, float]:
    """Fetch recent daily meteorology from NASA POWER (zero IP quota limit)."""
    resp = requests.get(
        "https://power.larc.nasa.gov/api/temporal/daily/point",
        params={
            "parameters": "T2M,T2M_MAX,T2M_MIN,RH2M,PRECTOTCORR,WS10M,ALLSKY_SFC_SW_DWN,T2MDEW,PS",
            "community": "RE",
            "longitude": f"{lon:.4f}",
            "latitude": f"{lat:.4f}",
            "start": start_ymd,
            "end": end_ymd,
            "format": "JSON",
        },
        headers=METNO_HEADERS,
        timeout=20,
    )
    resp.raise_for_status()
    payload = resp.json()
    elev = float(payload["geometry"]["coordinates"][2])
    prm = payload["properties"]["parameter"]
    rows = []
    for dk in sorted(prm["T2M"].keys()):
        if float(prm["T2M"][dk]) <= -900.0:
            continue
        tmean = float(prm["T2M"][dk])
        tmax = float(prm["T2M_MAX"][dk])
        tmin = float(prm["T2M_MIN"][dk])
        tdew = float(prm["T2MDEW"][dk])
        ws = max(0.0, float(prm["WS10M"][dk]))
        ps_hpa = float(prm["PS"][dk]) * 10.0
        pmsl = ps_hpa * math.exp((9.80665 * elev) / (287.05 * (tmean + 273.15 + 0.00325 * elev)))
        rows.append({
            "date": f"{dk[:4]}-{dk[4:6]}-{dk[6:8]}",
            "hours_count": 24,
            "temp_mean_c": tmean,
            "temp_min_c": tmin,
            "temp_max_c": tmax,
            "dewpoint_mean_c": tdew,
            "rh_mean_pct": float(prm["RH2M"][dk]),
            "rain_sum_mm": max(0.0, float(prm["PRECTOTCORR"][dk])),
            "wind_speed_mean_ms": ws,
            "u10_mean_ms": 0.0,
            "v10_mean_ms": -ws * 0.5,
            "pressure_msl_mean_hpa": pmsl,
            "shortwave_radiation_mean_wm2": max(0.0, float(prm["ALLSKY_SFC_SW_DWN"][dk])) * 11.574074,
            "temp_diurnal_range_c": max(0.0, tmax - tmin),
            "dewpoint_depression_c": tmean - tdew,
        })
    return pd.DataFrame(rows), elev


def _fetch_metno_city_daily(row, start_ymd: str, end_ymd: str, today_pkt: str) -> pd.DataFrame:
    """Fetch 9-day live forecast from MET Norway and bridge past 18 days via NASA POWER."""
    m_resp = requests.get(
        "https://api.met.no/weatherapi/locationforecast/2.0/complete",
        params={"lat": f"{row.latitude:.4f}", "lon": f"{row.longitude:.4f}"},
        headers=METNO_HEADERS,
        timeout=20,
    )
    m_resp.raise_for_status()
    m_payload = m_resp.json()
    ts_list = m_payload["properties"]["timeseries"]

    step_rows = []
    for i, it in enumerate(ts_list):
        det = it["data"]["instant"]["details"]
        dt_h = 1.0
        if i + 1 < len(ts_list):
            t0 = pd.Timestamp(it["time"])
            t1 = pd.Timestamp(ts_list[i + 1]["time"])
            dt_h = max(1.0, (t1 - t0).total_seconds() / 3600.0)
        rain_val = 0.0
        tmin_val = float(det["air_temperature"])
        tmax_val = float(det["air_temperature"])
        if dt_h <= 1.5 and "next_1_hours" in it["data"]:
            rain_val = float(it["data"]["next_1_hours"].get("details", {}).get("precipitation_amount", 0.0))
        elif "next_6_hours" in it["data"]:
            p6 = it["data"]["next_6_hours"].get("details", {})
            rain_val = float(p6.get("precipitation_amount", 0.0))
            if "air_temperature_min" in p6 and "air_temperature_max" in p6:
                tmin_val = float(p6["air_temperature_min"])
                tmax_val = float(p6["air_temperature_max"])
        step_rows.append({
            "time_utc": pd.Timestamp(it["time"]),
            "temp": float(det["air_temperature"]),
            "dew": float(det["dew_point_temperature"]),
            "rh": float(det["relative_humidity"]),
            "ws": float(det["wind_speed"]),
            "wdir": float(det["wind_from_direction"]),
            "pmsl": float(det["air_pressure_at_sea_level"]),
            "cloud": float(det.get("cloud_area_fraction", 0.0)),
            "rain": max(0.0, rain_val),
            "tmin": tmin_val,
            "tmax": tmax_val,
            "weight_h": dt_h,
        })

    mdf = pd.DataFrame(step_rows)
    ts_idx = pd.DatetimeIndex(mdf["time_utc"])
    mdf["sw"] = _estimate_shortwave_wm2(float(row.latitude), float(row.longitude), ts_idx, mdf["cloud"].to_numpy())
    wd_rad = np.deg2rad(mdf["wdir"].to_numpy())
    mdf["u10"] = -mdf["ws"] * np.sin(wd_rad)
    mdf["v10"] = -mdf["ws"] * np.cos(wd_rad)
    mdf["date"] = ts_idx.tz_convert("Asia/Karachi").strftime("%Y-%m-%d")

    fcst_rows = []
    for d_str, g in mdf.groupby("date", sort=True):
        if len(g) < 3 and d_str != today_pkt:
            continue
        w = g["weight_h"].to_numpy()
        wsum = float(w.sum())
        tmean = float(np.sum(g["temp"].to_numpy() * w) / wsum)
        tmin = float(g["tmin"].min())
        tmax = float(g["tmax"].max())
        tdew = float(np.sum(g["dew"].to_numpy() * w) / wsum)
        fcst_rows.append({
            "date": d_str,
            "hours_count": int(round(wsum)),
            "temp_mean_c": tmean,
            "temp_min_c": tmin,
            "temp_max_c": tmax,
            "dewpoint_mean_c": tdew,
            "rh_mean_pct": float(np.sum(g["rh"].to_numpy() * w) / wsum),
            "rain_sum_mm": float(g["rain"].sum()),
            "wind_speed_mean_ms": float(np.sum(g["ws"].to_numpy() * w) / wsum),
            "u10_mean_ms": float(np.sum(g["u10"].to_numpy() * w) / wsum),
            "v10_mean_ms": float(np.sum(g["v10"].to_numpy() * w) / wsum),
            "pressure_msl_mean_hpa": float(np.sum(g["pmsl"].to_numpy() * w) / wsum),
            "shortwave_radiation_mean_wm2": float(np.sum(g["sw"].to_numpy() * w) / wsum),
            "temp_diurnal_range_c": max(0.0, tmax - tmin),
            "dewpoint_depression_c": tmean - tdew,
        })
    fcst_df = pd.DataFrame(fcst_rows)

    elev = float(m_payload.get("geometry", {}).get("coordinates", [0, 0, 200.0])[2])
    try:
        past_df, elev_np = _fetch_nasa_power_past(float(row.latitude), float(row.longitude), start_ymd, end_ymd)
        if np.isfinite(elev_np) and elev_np > 0:
            elev = elev_np
        source_label = "MET Norway Global NWP + NASA POWER (GFS API fallback)"
    except Exception:
        past_df = pd.DataFrame(columns=fcst_df.columns)
        source_label = "MET Norway Global NWP (GFS API fallback)"

    start_grid = past_df["date"].min() if len(past_df) > 0 else (pd.Timestamp(today_pkt) - pd.Timedelta(days=18)).strftime("%Y-%m-%d")
    end_grid = fcst_df["date"].max()
    all_dates = pd.date_range(start_grid, end_grid, freq="D").strftime("%Y-%m-%d")
    comb = pd.DataFrame({"date": all_dates})
    merged = pd.concat([past_df, fcst_df], ignore_index=True).drop_duplicates("date", keep="last")
    comb = comb.merge(merged, on="date", how="left")
    num_cols = [c for c in comb.columns if c not in ("date", "hours_count")]
    comb[num_cols] = comb[num_cols].interpolate(method="linear").ffill().bfill()
    comb["hours_count"] = comb["hours_count"].fillna(24).astype(int)
    comb["location_id"] = row.location_id
    comb["city"] = row.city_display
    comb["latitude"] = float(row.latitude)
    comb["longitude"] = float(row.longitude)
    comb["elevation_m"] = elev
    comb["weather_source"] = source_label
    return comb


def _fetch_metno_nasa_power_panel(ref: pd.DataFrame) -> pd.DataFrame:
    """Fetch live forecasts for all 20 Punjab cities from MET Norway + NASA POWER."""
    now_pkt = pd.Timestamp.now(tz="Asia/Karachi")
    today_pkt = now_pkt.strftime("%Y-%m-%d")
    start_ymd = (now_pkt - pd.Timedelta(days=18)).strftime("%Y%m%d")
    end_ymd = (now_pkt - pd.Timedelta(days=1)).strftime("%Y%m%d")
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        city_frames = list(ex.map(lambda r: _fetch_metno_city_daily(r, start_ymd, end_ymd, today_pkt), ref.itertuples()))
    return pd.concat(city_frames, ignore_index=True).sort_values(["city", "date"]).reset_index(drop=True)


def _build_era5_climatology_panel(ref: pd.DataFrame) -> pd.DataFrame:
    """Offline seasonal ERA5 analog fallback when all live NWP APIs are unreachable."""
    master = pd.read_parquet(MASTER_PATH)
    master["doy"] = pd.to_datetime(master["date"]).dt.day_of_year
    clim_cols = [
        "temp_mean_c", "temp_min_c", "temp_max_c", "dewpoint_mean_c", "rh_mean_pct",
        "rain_sum_mm", "wind_speed_mean_ms", "u10_mean_ms", "v10_mean_ms",
        "pressure_msl_mean_hpa", "shortwave_radiation_mean_wm2", "elevation_m",
    ]
    clim = master.groupby(["city", "doy"], as_index=False)[clim_cols].mean()

    now_pkt = pd.Timestamp.now(tz="Asia/Karachi")
    dates = pd.date_range((now_pkt - pd.Timedelta(days=14)).strftime("%Y-%m-%d"), (now_pkt + pd.Timedelta(days=8)).strftime("%Y-%m-%d"), freq="D")
    date_grid = pd.DataFrame({"date": dates.strftime("%Y-%m-%d"), "doy": dates.day_of_year})

    frames = []
    for row in ref.itertuples():
        c_clim = clim[clim["city"] == row.city_display]
        sub = date_grid.merge(c_clim, on="doy", how="left").sort_values("date")
        sub[clim_cols] = sub[clim_cols].interpolate().ffill().bfill()
        sub["temp_diurnal_range_c"] = sub["temp_max_c"] - sub["temp_min_c"]
        sub["dewpoint_depression_c"] = sub["temp_mean_c"] - sub["dewpoint_mean_c"]
        sub["hours_count"] = 24
        sub["location_id"] = row.location_id
        sub["city"] = row.city_display
        sub["latitude"] = float(row.latitude)
        sub["longitude"] = float(row.longitude)
        sub["weather_source"] = "ERA5 Multi-Year Seasonal Analog (Live NWP Offline)"
        frames.append(sub.drop(columns=["doy"]))
    return pd.concat(frames, ignore_index=True).sort_values(["city", "date"]).reset_index(drop=True)


def fetch_live_gfs_with_past14() -> pd.DataFrame:
    """Fetch past 14+ days & +9d operational meteorology with resilient multi-source fallback."""
    ref = pd.read_csv(CITY_REF)
    try:
        return _fetch_open_meteo_gfs(ref)
    except Exception:
        try:
            return _fetch_metno_nasa_power_panel(ref)
        except Exception:
            return _build_era5_climatology_panel(ref)


def get_seasonal_pm25_baselines() -> dict[str, dict[int, float]]:
    wb = pd.read_csv(WB_PM25_PATH)
    wb["month"] = pd.to_datetime(wb["date"]).dt.month
    grouped = wb.groupby(["city", "month"])["pm25"].mean()
    out: dict[str, dict[int, float]] = {}
    for (c, m), val in grouped.items():
        out.setdefault(c, {})[int(m)] = round(float(val), 2)
    return out


def _resolve_hist_pm25(
    city: str,
    issue_dt: pd.Timestamp,
    baselines: dict[str, dict[int, float]],
    custom_recent_pm25_by_city: dict[str, list[float]] | None,
) -> tuple[np.ndarray, str]:
    hist_pm = np.full(14, baselines.get(city, {}).get(int(issue_dt.month), 80.0), dtype=float)
    pm_source_label = f"Historical Month-{issue_dt.month:02d} Baseline"
    if custom_recent_pm25_by_city and city in custom_recent_pm25_by_city:
        custom_vals = np.asarray(custom_recent_pm25_by_city[city], dtype=float)
        if len(custom_vals) >= 1:
            k = min(len(custom_vals), 14)
            hist_pm[-k:] = custom_vals[-k:]
            if k < 14:
                hist_pm[:-k] = custom_vals[0]
            pm_source_label = "User-Provided Recent Reading"
    return hist_pm, pm_source_label


def _predict_live_v2(
    weather_panel: pd.DataFrame,
    custom_recent_pm25_by_city: dict[str, list[float]] | None,
    issue_date_str: str,
) -> pd.DataFrame:
    issue_dt = pd.Timestamp(issue_date_str)
    baselines = get_seasonal_pm25_baselines()
    uncertainty = json.loads((MODELS_V2_DIR / "pm25" / "uncertainty_v2.json").read_text())
    calibrators = json.loads((MODELS_V2_DIR / "gfs_era5_calibrators.json").read_text())

    results = []
    for h in HORIZONS:
        portable_dir = MODELS_V2_DIR / "pm25" / f"portable_h{h}"
        if (portable_dir / "manifest.json").exists():
            feat_cols = json.loads((portable_dir / "manifest.json").read_text())["features"]
            use_portable = True
        else:
            with open(MODELS_V2_DIR / "pm25" / f"v2_champion_bundle_h{h}.pkl", "rb") as f:
                bundle = pickle.load(f)
            feat_cols = bundle["features"]
            weights = bundle["weights"]
            artifacts = bundle["models"]
            use_portable = False

        halfwidth_80 = float(uncertainty[f"h{h}"]["conformal_80pct_halfwidth"])
        target_dt = issue_dt + pd.Timedelta(days=h)
        target_str = target_dt.strftime("%Y-%m-%d")

        rows_feats = []
        meta_rows = []
        for city, g_raw in weather_panel.groupby("city", sort=False):
            g = g_raw.sort_values("date").reset_index(drop=True)
            if issue_date_str not in set(g["date"]) or target_str not in set(g["date"]):
                continue
            t_idx = int(g.index[g["date"] == issue_date_str][0])
            f_idx = int(g.index[g["date"] == target_str][0])
            if t_idx < 13:
                continue

            hist_pm, pm_source_label = _resolve_hist_pm25(city, issue_dt, baselines, custom_recent_pm25_by_city)
            s_pm = pd.Series(hist_pm)

            row_dict = {
                "pm25_t0": hist_pm[-1],
                "pm25_t1": hist_pm[-2],
                "pm25_t2": hist_pm[-3],
                "pm25_t3": hist_pm[-4],
                "pm25_t6": hist_pm[-7],
                "pm25_t7": hist_pm[-8],
                "log1p_pm25_t0": float(np.log1p(max(hist_pm[-1], 0.0))),
                "pm25_ewm_3d": float(s_pm.ewm(span=3, min_periods=2).mean().iloc[-1]),
                "pm25_ewm_7d": float(s_pm.ewm(span=7, min_periods=4).mean().iloc[-1]),
                "pm25_roll_mean_3d": float(hist_pm[-3:].mean()),
                "pm25_roll_mean_7d": float(hist_pm[-7:].mean()),
                "pm25_roll_mean_14d": float(hist_pm.mean()),
                "pm25_roll_min_7d": float(hist_pm[-7:].min()),
                "pm25_roll_std_7d": float(hist_pm[-7:].std(ddof=0)),
                "pm25_roll_max_7d": float(hist_pm[-7:].max()),
                "pm25_diff_1d": float(hist_pm[-1] - hist_pm[-2]),
                "pm25_diff_3d": float(hist_pm[-1] - hist_pm[-4]),
                "pm25_momentum_ratio": float((hist_pm[-3:].mean() + 5.0) / (hist_pm.mean() + 5.0)),
                "temp_mean_c_t0": float(g.loc[t_idx, "temp_mean_c"]),
                "rh_mean_pct_t0": float(g.loc[t_idx, "rh_mean_pct"]),
                "rain_sum_mm_t0": float(g.loc[t_idx, "rain_sum_mm"]),
                "wind_speed_mean_ms_t0": float(g.loc[t_idx, "wind_speed_mean_ms"]),
                "pressure_msl_mean_hpa_t0": float(g.loc[t_idx, "pressure_msl_mean_hpa"]),
                "shortwave_radiation_mean_wm2_t0": float(g.loc[t_idx, "shortwave_radiation_mean_wm2"]),
                "temp_diurnal_range_c_t0": float(g.loc[t_idx, "temp_diurnal_range_c"]),
                "dewpoint_depression_c_t0": float(g.loc[t_idx, "dewpoint_depression_c"]),
                "rain_roll3_sum": float(g.loc[t_idx - 2 : t_idx, "rain_sum_mm"].sum()),
                "rain_roll7_sum": float(g.loc[t_idx - 6 : t_idx, "rain_sum_mm"].sum()),
                "temp_diff_1d": float(g.loc[t_idx, "temp_mean_c"] - g.loc[t_idx - 1, "temp_mean_c"]),
                "pressure_diff_1d": float(g.loc[t_idx, "pressure_msl_mean_hpa"] - g.loc[t_idx - 1, "pressure_msl_mean_hpa"]),
                "pressure_diff_3d": float(g.loc[t_idx, "pressure_msl_mean_hpa"] - g.loc[t_idx - 3, "pressure_msl_mean_hpa"]),
                "u10_t0": float(g.loc[t_idx, "u10_mean_ms"]),
                "v10_t0": float(g.loc[t_idx, "v10_mean_ms"]),
                "latitude": float(g.loc[t_idx, "latitude"]),
                "longitude": float(g.loc[t_idx, "longitude"]),
                "elevation_m": float(g.loc[t_idx, "elevation_m"]),
            }
            cal = add_calendar_features(pd.Series([target_dt]), prefix=f"target_h{h}").iloc[0].to_dict()
            row_dict.update(cal)

            # Calibrate live NOAA GFS predictors using Train-only GFS->ERA5 slope/intercept
            for w in ALL_10_WEATHER:
                raw_val = float(g.loc[f_idx, w])
                c_cfg = calibrators[f"h{h}_{w}"]
                cal_val = c_cfg["slope"] * raw_val + c_cfg["intercept"]
                if w == "rh_mean_pct":
                    cal_val = float(np.clip(cal_val, 0.0, 100.0))
                elif w in ("rain_sum_mm", "wind_speed_mean_ms"):
                    cal_val = max(0.0, float(cal_val))
                row_dict[f"fcst_{w}"] = float(cal_val)

            row_dict["delta_fcst_temp"] = row_dict["fcst_temp_mean_c"] - row_dict["temp_mean_c_t0"]
            row_dict["delta_fcst_rh"] = row_dict["fcst_rh_mean_pct"] - row_dict["rh_mean_pct_t0"]
            row_dict["delta_fcst_wind"] = row_dict["fcst_wind_speed_mean_ms"] - row_dict["wind_speed_mean_ms_t0"]
            row_dict["delta_fcst_pressure"] = row_dict["fcst_pressure_msl_mean_hpa"] - row_dict["pressure_msl_mean_hpa_t0"]
            row_dict["delta_fcst_diurnal"] = row_dict["fcst_temp_diurnal_range_c"] - row_dict["temp_diurnal_range_c_t0"]
            row_dict["fcst_rain_washout"] = float(row_dict["fcst_rain_sum_mm"] >= 2.0)
            row_dict["fcst_stagnation_index"] = row_dict["fcst_temp_diurnal_range_c"] / (row_dict["fcst_wind_speed_mean_ms"] + 0.5)

            rows_feats.append(row_dict)
            meta_rows.append({
                "city": city,
                "latitude": row_dict["latitude"],
                "longitude": row_dict["longitude"],
                "issue_date": issue_date_str,
                "target_date": target_str,
                "horizon_days": h,
                "model_version": "v2_Archived_GFS_Weighted",
                "meteorology_source": str(g.loc[f_idx, "weather_source"]) if "weather_source" in g.columns else "NOAA GFS 0.25-deg",
                "pm25_input_source": pm_source_label,
                "baseline_pm25_t0": round(float(hist_pm[-1]), 2),
                "gfs_temp_c": round(float(g.loc[f_idx, "temp_mean_c"]), 1),
                "gfs_rh_pct": round(float(g.loc[f_idx, "rh_mean_pct"]), 1),
                "gfs_rain_mm": round(float(g.loc[f_idx, "rain_sum_mm"]), 2),
                "gfs_wind_kmh": round(float(g.loc[f_idx, "wind_speed_mean_ms"]) * 3.6, 1),
                "gfs_pressure_hpa": round(float(g.loc[f_idx, "pressure_msl_mean_hpa"]), 1),
            })

        X_tab = pd.DataFrame(rows_feats)[feat_cols]
        if use_portable:
            weights, model_preds = _predict_portable_bundle(portable_dir, X_tab)
        else:
            model_preds = {}
            for mname, art in artifacts.items():
                raw_p = art["model"].predict(X_tab)
                if art.get("log_target", False):
                    model_preds[mname] = np.maximum(np.expm1(raw_p) * art["smear"], 0.0)
                else:
                    model_preds[mname] = np.maximum(raw_p, 0.0)

        ens_pred = np.zeros(len(X_tab), dtype=float)
        for mname, wgt in weights.items():
            ens_pred += wgt * model_preds[mname]
        ens_pred = np.maximum(ens_pred, 0.0)

        for i, m in enumerate(meta_rows):
            pm_val = round(float(ens_pred[i]), 1)
            aqi_info = pm25_to_us_epa_aqi(pm_val)
            m["pred_pm25_ug_m3"] = pm_val
            m["ci80_low"] = round(max(0.0, pm_val - halfwidth_80), 1)
            m["ci80_high"] = round(pm_val + halfwidth_80, 1)
            m["aqi"] = aqi_info["aqi"]
            m["aqi_category"] = aqi_info["category"]
            m["aqi_color"] = aqi_info["color"]
            m["advisory"] = aqi_info["advisory"]
            for mname, vec in model_preds.items():
                m[f"model_{mname}"] = round(float(vec[i]), 1)
            results.append(m)

    return pd.DataFrame(results).sort_values(["horizon_days", "pred_pm25_ug_m3"], ascending=[True, False]).reset_index(drop=True)


def _predict_live_v1(
    weather_panel: pd.DataFrame,
    custom_recent_pm25_by_city: dict[str, list[float]] | None,
    issue_date_str: str,
) -> pd.DataFrame:
    import torch
    from phase7_train_models import SEQ_CHANNELS, SequenceConditionedNet, get_stage2_features

    issue_dt = pd.Timestamp(issue_date_str)
    baselines = get_seasonal_pm25_baselines()
    uncertainty = json.loads((MODELS_V1_DIR / "uncertainty_calibration.json").read_text())

    results = []
    for h in HORIZONS:
        feats, cond_cols = get_stage2_features(h, use_oracle=False)
        target_dt = issue_dt + pd.Timedelta(days=h)
        target_str = target_dt.strftime("%Y-%m-%d")

        tabular_models = {}
        for mkey in ["linearregression", "randomforest", "xgboost", "lightgbm"]:
            with open(MODELS_V1_DIR / f"{mkey}_h{h}.pkl", "rb") as f:
                tabular_models[mkey] = pickle.load(f)["model"]

        seq_models = {}
        for skey in ["lstm", "gru"]:
            ckpt = torch.load(MODELS_V1_DIR / f"{skey}_h{h}.pt", map_location="cpu", weights_only=False)
            net = SequenceConditionedNet(cell_type=ckpt["cell_type"], seq_in_dim=len(SEQ_CHANNELS), cond_dim=len(cond_cols), hidden_dim=64)
            net.load_state_dict(ckpt["state_dict"])
            net.eval()
            seq_models[skey] = (net, ckpt)

        ens_weights = json.loads((MODELS_V1_DIR / f"ensemble_weights_h{h}.json").read_text())
        halfwidth_80 = float(uncertainty[f"h{h}"]["conformal_80pct_halfwidth"])

        rows_feats, seq_arrays, cond_arrays, meta_rows = [], [], [], []
        for city, g_raw in weather_panel.groupby("city", sort=False):
            g = g_raw.sort_values("date").reset_index(drop=True)
            if issue_date_str not in set(g["date"]) or target_str not in set(g["date"]):
                continue
            t_idx = int(g.index[g["date"] == issue_date_str][0])
            f_idx = int(g.index[g["date"] == target_str][0])
            if t_idx < 13:
                continue

            hist_pm, pm_source_label = _resolve_hist_pm25(city, issue_dt, baselines, custom_recent_pm25_by_city)
            row_dict = {
                "pm25_t0": hist_pm[-1], "pm25_t1": hist_pm[-2], "pm25_t2": hist_pm[-3], "pm25_t3": hist_pm[-4],
                "pm25_t6": hist_pm[-7], "pm25_t7": hist_pm[-8], "pm25_roll_mean_3d": float(hist_pm[-3:].mean()),
                "pm25_roll_mean_7d": float(hist_pm[-7:].mean()), "pm25_roll_mean_14d": float(hist_pm.mean()),
                "pm25_roll_std_7d": float(hist_pm[-7:].std(ddof=0)), "pm25_roll_max_7d": float(hist_pm[-7:].max()),
                "pm25_diff_1d": float(hist_pm[-1] - hist_pm[-2]),
                "temp_mean_c_t0": float(g.loc[t_idx, "temp_mean_c"]), "rh_mean_pct_t0": float(g.loc[t_idx, "rh_mean_pct"]),
                "rain_sum_mm_t0": float(g.loc[t_idx, "rain_sum_mm"]), "wind_speed_mean_ms_t0": float(g.loc[t_idx, "wind_speed_mean_ms"]),
                "pressure_msl_mean_hpa_t0": float(g.loc[t_idx, "pressure_msl_mean_hpa"]),
                "shortwave_radiation_mean_wm2_t0": float(g.loc[t_idx, "shortwave_radiation_mean_wm2"]),
                "temp_diurnal_range_c_t0": float(g.loc[t_idx, "temp_diurnal_range_c"]),
                "dewpoint_depression_c_t0": float(g.loc[t_idx, "dewpoint_depression_c"]),
                "rain_roll3_sum": float(g.loc[t_idx - 2 : t_idx, "rain_sum_mm"].sum()),
                "rain_roll7_sum": float(g.loc[t_idx - 6 : t_idx, "rain_sum_mm"].sum()),
                "temp_diff_1d": float(g.loc[t_idx, "temp_mean_c"] - g.loc[t_idx - 1, "temp_mean_c"]),
                "pressure_diff_1d": float(g.loc[t_idx, "pressure_msl_mean_hpa"] - g.loc[t_idx - 1, "pressure_msl_mean_hpa"]),
                "pressure_diff_3d": float(g.loc[t_idx, "pressure_msl_mean_hpa"] - g.loc[t_idx - 3, "pressure_msl_mean_hpa"]),
                "u10_t0": float(g.loc[t_idx, "u10_mean_ms"]), "v10_t0": float(g.loc[t_idx, "v10_mean_ms"]),
                f"pred_temp_mean_c_h{h}": float(g.loc[f_idx, "temp_mean_c"]), f"pred_rh_mean_pct_h{h}": float(g.loc[f_idx, "rh_mean_pct"]),
                f"pred_rain_sum_mm_h{h}": float(g.loc[f_idx, "rain_sum_mm"]), f"pred_wind_speed_mean_ms_h{h}": float(g.loc[f_idx, "wind_speed_mean_ms"]),
                f"pred_pressure_msl_mean_hpa_h{h}": float(g.loc[f_idx, "pressure_msl_mean_hpa"]),
                "latitude": float(g.loc[t_idx, "latitude"]), "longitude": float(g.loc[t_idx, "longitude"]), "elevation_m": float(g.loc[t_idx, "elevation_m"]),
            }
            row_dict.update(add_calendar_features(pd.Series([target_dt]), prefix=f"target_h{h}").iloc[0].to_dict())
            rows_feats.append(row_dict)

            win = g.iloc[t_idx - 13 : t_idx + 1]
            seq_arrays.append(np.column_stack([
                hist_pm, np.ones(14, dtype=float), win["temp_mean_c"].to_numpy(), win["rh_mean_pct"].to_numpy(),
                win["rain_sum_mm"].to_numpy(), win["wind_speed_mean_ms"].to_numpy(), win["pressure_msl_mean_hpa"].to_numpy(),
                win["shortwave_radiation_mean_wm2"].to_numpy(), win["temp_diurnal_range_c"].to_numpy(),
            ]).astype(np.float32))
            cond_arrays.append([row_dict[c] for c in cond_cols])
            meta_rows.append({
                "city": city, "latitude": row_dict["latitude"], "longitude": row_dict["longitude"],
                "issue_date": issue_date_str, "target_date": target_str, "horizon_days": h,
                "model_version": "v1_Baseline_Ensemble", "pm25_input_source": pm_source_label,
                "baseline_pm25_t0": round(float(hist_pm[-1]), 2),
                "gfs_temp_c": round(row_dict[f"pred_temp_mean_c_h{h}"], 1),
                "gfs_rh_pct": round(row_dict[f"pred_rh_mean_pct_h{h}"], 1),
                "gfs_rain_mm": round(row_dict[f"pred_rain_sum_mm_h{h}"], 2),
                "gfs_wind_kmh": round(row_dict[f"pred_wind_speed_mean_ms_h{h}"] * 3.6, 1),
                "gfs_pressure_hpa": round(row_dict[f"pred_pressure_msl_mean_hpa_h{h}"], 1),
            })

        X_tab = pd.DataFrame(rows_feats)[feats]
        X_seq, X_cond = np.stack(seq_arrays, axis=0), np.asarray(cond_arrays, dtype=np.float32)
        model_preds = {
            "LinearRegression": np.maximum(tabular_models["linearregression"].predict(X_tab), 0.0),
            "RandomForest": np.maximum(tabular_models["randomforest"].predict(X_tab), 0.0),
            "XGBoost": np.maximum(tabular_models["xgboost"].predict(X_tab), 0.0),
            "LightGBM": np.maximum(tabular_models["lightgbm"].predict(X_tab), 0.0),
        }
        for skey, sname in [("lstm", "LSTM"), ("gru", "GRU")]:
            net, ckpt = seq_models[skey]
            xs = torch.from_numpy(((X_seq - ckpt["seq_mean"]) / ckpt["seq_std"]).astype(np.float32))
            xc = torch.from_numpy(((X_cond - ckpt["cond_mean"]) / ckpt["cond_std"]).astype(np.float32))
            with torch.no_grad():
                model_preds[sname] = np.maximum(net(xs, xc).numpy(), 0.0)

        ens_pred = np.maximum(sum(w * model_preds[m] for m, w in ens_weights.items()), 0.0)
        for i, m in enumerate(meta_rows):
            pm_val = round(float(ens_pred[i]), 1)
            aqi_info = pm25_to_us_epa_aqi(pm_val)
            m.update({"pred_pm25_ug_m3": pm_val, "ci80_low": round(max(0.0, pm_val - halfwidth_80), 1), "ci80_high": round(pm_val + halfwidth_80, 1), "aqi": aqi_info["aqi"], "aqi_category": aqi_info["category"], "aqi_color": aqi_info["color"], "advisory": aqi_info["advisory"]})
            results.append(m)

    return pd.DataFrame(results).sort_values(["horizon_days", "pred_pm25_ug_m3"], ascending=[True, False]).reset_index(drop=True)


def predict_live_all_cities(
    weather_panel: pd.DataFrame,
    custom_recent_pm25_by_city: dict[str, list[float]] | None = None,
    issue_date_str: str | None = None,
) -> pd.DataFrame:
    """Run live +1d/+3d/+7d forecasts across 20 Punjab cities using V2 Champion Bundle when available."""
    if issue_date_str is None:
        issue_date_str = pd.Timestamp.now(tz="Asia/Karachi").strftime("%Y-%m-%d")
    if (MODELS_V2_DIR / "pm25" / "portable_h1" / "manifest.json").exists() or (
        MODELS_V2_DIR / "pm25" / "v2_champion_bundle_h1.pkl"
    ).exists():
        return _predict_live_v2(weather_panel, custom_recent_pm25_by_city, issue_date_str)
    return _predict_live_v1(weather_panel, custom_recent_pm25_by_city, issue_date_str)
