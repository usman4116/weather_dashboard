"""Phase 6: Clean and combine city metadata, daily PM2.5, and daily ERA5 weather.

Builds a strict chronological, leak-free multi-horizon research dataset on a continuous
daily calendar per city (`2018-09-15` to `2026-08-30`), preserving missing World Bank
month-end PM2.5 labels as NaN (never fabricated), computing past-only lags & rolling
statistics relative to issue date `t`, and creating explicit targets for horizons
h in {1, 3, 7} days ahead for BOTH weather variables and PM2.5.

Saves:
  - data/processed/punjab_daily_master.parquet (full combined city-day master table)
  - data/processed/punjab_multihorizon_dataset.parquet (modelling table per issue date t)
  - reports/phase6_dataset_audit.json
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CITY_REF = PROJECT_ROOT / "data" / "processed" / "punjab_cities_reference.csv"
PM25_PATH = PROJECT_ROOT / "data" / "processed" / "punjab_pm25_daily.csv.gz"
ERA5_PATH = PROJECT_ROOT / "data" / "processed" / "punjab_era5_daily.csv.gz"
OUT_MASTER = PROJECT_ROOT / "data" / "processed" / "punjab_daily_master.parquet"
OUT_MODELING = PROJECT_ROOT / "data" / "processed" / "punjab_multihorizon_dataset.parquet"
AUDIT_JSON = PROJECT_ROOT / "reports" / "phase6_dataset_audit.json"

HORIZONS = [1, 3, 7]
WEATHER_TARGETS = [
    "temp_mean_c",
    "rh_mean_pct",
    "rain_sum_mm",
    "wind_speed_mean_ms",
    "pressure_msl_mean_hpa",
]


def assign_season(month: pd.Series) -> pd.Series:
    """Assign Punjab atmospheric season code:
    0 = Winter Smog / Fog (Nov-Feb)
    1 = Pre-Monsoon / Dry Heat (Mar-Jun)
    2 = Monsoon (Jul-Aug)
    3 = Post-Monsoon Transition (Sep-Oct)
    """
    return np.select(
        [
            month.isin([11, 12, 1, 2]),
            month.isin([3, 4, 5, 6]),
            month.isin([7, 8]),
        ],
        [0, 1, 2],
        default=3,
    )


def add_calendar_features(dt: pd.Series, prefix: str = "") -> pd.DataFrame:
    doy = dt.dt.dayofyear.astype(float)
    days_in_yr = np.where(dt.dt.is_leap_year, 366.0, 365.0)
    ang_doy = 2.0 * np.pi * (doy - 1.0) / days_in_yr
    dow = dt.dt.dayofweek.astype(float)
    ang_dow = 2.0 * np.pi * dow / 7.0
    mon = dt.dt.month.astype(float)
    ang_mon = 2.0 * np.pi * (mon - 1.0) / 12.0

    p = f"{prefix}_" if prefix else ""
    return pd.DataFrame(
        {
            f"{p}month": dt.dt.month.astype(int),
            f"{p}dayofyear": dt.dt.dayofyear.astype(int),
            f"{p}is_weekend": (dt.dt.dayofweek >= 5).astype(int),
            f"{p}season_id": assign_season(dt.dt.month),
            f"{p}doy_sin": np.sin(ang_doy),
            f"{p}doy_cos": np.cos(ang_doy),
            f"{p}dow_sin": np.sin(ang_dow),
            f"{p}dow_cos": np.cos(ang_dow),
            f"{p}month_sin": np.sin(ang_mon),
            f"{p}month_cos": np.cos(ang_mon),
        },
        index=dt.index,
    )


def build_city_panel(city_df: pd.DataFrame, cal_index: pd.DatetimeIndex) -> pd.DataFrame:
    """Expand a single city onto the continuous calendar and engineer leak-free features."""
    meta_cols = [
        "location_id",
        "city",
        "subregion",
        "latitude",
        "longitude",
        "elevation_m",
        "era5_grid_cell_id",
    ]
    meta = {c: city_df[c].dropna().iloc[0] for c in meta_cols}

    panel = pd.DataFrame({"dt": cal_index})
    panel["date"] = panel["dt"].dt.strftime("%Y-%m-%d")
    panel = panel.merge(city_df.drop(columns=["city", "subregion", "latitude", "longitude", "elevation_m", "era5_grid_cell_id"]), on="date", how="left")
    for k, v in meta.items():
        panel[k] = v

    # Physical weather derived indicators strictly on issue date t (and earlier)
    panel["temp_diurnal_range_c"] = panel["temp_max_c"] - panel["temp_min_c"]
    panel["dewpoint_depression_c"] = panel["temp_mean_c"] - panel["dewpoint_mean_c"]

    # Historical PM2.5 predictors strictly available at issue date <= t
    # Note: pm25[t] may be NaN on the 94 missing month-end dates; min_periods guards rolling windows.
    panel["pm25_t0"] = panel["pm25"]
    panel["pm25_t1"] = panel["pm25"].shift(1)
    panel["pm25_t2"] = panel["pm25"].shift(2)
    panel["pm25_t3"] = panel["pm25"].shift(3)
    panel["pm25_t6"] = panel["pm25"].shift(6)
    panel["pm25_t7"] = panel["pm25"].shift(7)
    panel["pm25_roll_mean_3d"] = panel["pm25"].rolling(3, min_periods=2).mean()
    panel["pm25_roll_mean_7d"] = panel["pm25"].rolling(7, min_periods=5).mean()
    panel["pm25_roll_mean_14d"] = panel["pm25"].rolling(14, min_periods=10).mean()
    panel["pm25_roll_std_7d"] = panel["pm25"].rolling(7, min_periods=5).std(ddof=0)
    panel["pm25_roll_max_7d"] = panel["pm25"].rolling(7, min_periods=5).max()
    panel["pm25_diff_1d"] = panel["pm25"] - panel["pm25"].shift(1)

    # Observed weather lags strictly <= t
    for wcol in WEATHER_TARGETS + ["shortwave_radiation_mean_wm2", "temp_diurnal_range_c", "dewpoint_depression_c"]:
        panel[f"{wcol}_t0"] = panel[wcol]
        panel[f"{wcol}_t1"] = panel[wcol].shift(1)
        panel[f"{wcol}_t3"] = panel[wcol].shift(3)
        panel[f"{wcol}_roll7_mean"] = panel[wcol].rolling(7, min_periods=6).mean()

    panel["rain_roll3_sum"] = panel["rain_sum_mm"].rolling(3, min_periods=3).sum()
    panel["rain_roll7_sum"] = panel["rain_sum_mm"].rolling(7, min_periods=6).sum()
    panel["temp_diff_1d"] = panel["temp_mean_c"] - panel["temp_mean_c"].shift(1)
    panel["pressure_diff_1d"] = panel["pressure_msl_mean_hpa"] - panel["pressure_msl_mean_hpa"].shift(1)
    panel["pressure_diff_3d"] = panel["pressure_msl_mean_hpa"] - panel["pressure_msl_mean_hpa"].shift(3)
    panel["u10_t0"] = panel["u10_mean_ms"]
    panel["v10_t0"] = panel["v10_mean_ms"]

    # Issue-date calendar features
    issue_cal = add_calendar_features(panel["dt"], prefix="issue")
    panel = pd.concat([panel, issue_cal], axis=1)

    # Multi-horizon future targets & target-date calendar descriptors for h in {1, 3, 7}
    for h in HORIZONS:
        target_dt = panel["dt"] + pd.Timedelta(days=h)
        panel[f"target_date_h{h}"] = target_dt.dt.strftime("%Y-%m-%d")
        tcal = add_calendar_features(target_dt, prefix=f"target_h{h}")
        panel = pd.concat([panel, tcal], axis=1)

        panel[f"target_pm25_h{h}"] = panel["pm25"].shift(-h)
        for wcol in WEATHER_TARGETS:
            # Explicit realized ERA5 weather at t+h (used as Stage-1 weather target and Stage-2 oracle ablation ONLY)
            panel[f"target_{wcol}_h{h}"] = panel[wcol].shift(-h)
        panel[f"target_shortwave_h{h}"] = panel["shortwave_radiation_mean_wm2"].shift(-h)

    return panel


def main():
    ref = pd.read_csv(CITY_REF)
    pm25 = pd.read_csv(PM25_PATH)
    era5 = pd.read_csv(ERA5_PATH)

    # Merge master city-day table (keeping ERA5 coverage from 2018-09-15 warm-up through 2026-08-30)
    master = era5.merge(
        pm25[["location_id", "date", "pm25"]],
        on=["location_id", "date"],
        how="left",
    ).merge(
        ref[["location_id", "subregion", "population", "latitude", "longitude"]],
        on="location_id",
        how="left",
    )

    assert len(master) == len(era5), "Row explosion after merging PM2.5 and city reference!"
    assert master.duplicated(subset=["location_id", "date"]).sum() == 0, "Duplicate city-date keys!"

    cal_index = pd.date_range("2018-09-15", "2026-08-30", freq="D")
    city_panels = []
    for loc_id, grp in master.groupby("location_id", sort=False):
        city_panels.append(build_city_panel(grp, cal_index))

    modeling = pd.concat(city_panels, ignore_index=True)

    # Chronological splits strictly by target date / issue date (keep modeling frame starting 2018-10-01)
    modeling = modeling[modeling["date"] >= "2018-10-01"].copy()

    # Define chronological partition based on issue date year so h=7 never crosses Validation->Test or Train->Validation boundaries!
    # Wait: Guard boundary purging: issue_date + h <= split_end ensures zero target bleed across split boundaries.
    def assign_split(d: str) -> str:
        if d <= "2024-12-24":
            return "train"
        if "2025-01-01" <= d <= "2025-12-24":
            return "validation"
        if "2026-01-01" <= d <= "2026-08-23":
            return "test"
        return "purge_boundary"

    modeling["split"] = modeling["date"].map(assign_split)

    master.to_parquet(OUT_MASTER, index=False)
    modeling.to_parquet(OUT_MODELING, index=False)

    # Verify zero bleed across chronological splits
    for h in HORIZONS:
        max_train_target = modeling.loc[modeling["split"] == "train", f"target_date_h{h}"].max()
        min_val_issue = modeling.loc[modeling["split"] == "validation", "date"].min()
        max_val_target = modeling.loc[modeling["split"] == "validation", f"target_date_h{h}"].max()
        min_test_issue = modeling.loc[modeling["split"] == "test", "date"].min()
        assert max_train_target < min_val_issue, f"Leakage risk at h={h}: {max_train_target} >= {min_val_issue}"
        assert max_val_target < min_test_issue, f"Leakage risk at h={h}: {max_val_target} >= {min_test_issue}"

    audit = {
        "phase": "Phase 6: Clean Combined Multi-Horizon Dataset",
        "master_rows": int(len(master)),
        "modeling_rows": int(len(modeling)),
        "cities_count": int(modeling["city"].nunique()),
        "date_range_modeling": [str(modeling["date"].min()), str(modeling["date"].max())],
        "split_counts": modeling["split"].value_counts().to_dict(),
        "valid_pm25_targets_by_horizon": {
            f"h{h}": {
                sp: int(modeling.loc[modeling["split"] == sp, f"target_pm25_h{h}"].notna().sum())
                for sp in ["train", "validation", "test"]
            }
            for h in HORIZONS
        },
        "boundary_purging_note": "7-day boundary buffer (Dec 25-31) purged between Train->Val and Val->Test so target horizons h=1,3,7 never cross split cutoffs.",
    }
    AUDIT_JSON.write_text(json.dumps(audit, indent=2) + "\n")
    print(f"Saved master dataset ({len(master):,} rows) and multi-horizon dataset ({len(modeling):,} rows).")
    print("Split counts:", audit["split_counts"])


if __name__ == "__main__":
    main()
