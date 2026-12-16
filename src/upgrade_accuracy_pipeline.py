"""Upgraded Multi-Horizon Weather & PM2.5 Pipeline (v2).

Implements two major empirical accuracy upgrades without data leakage:
1. Expanded Weather Physics (Stage 1 -> Stage 2):
   - Adds 5 missing physical predictors across h in {1, 3, 7}: diurnal temperature
     range (Tmax - Tmin, #1 PM2.5 correlate), 10m zonal wind (u10, E/W cross-border
     advection), 10m meridional wind (v10), shortwave radiation, and dewpoint depression.
   - Couples genuine archived +1d, +3d, and +7d NOAA GFS forecasts (2024-02..2026-08)
     bias-calibrated strictly on 2024 Train overlap against Stage-1 ML weather.
   - Computes forecast meteorological delta terms (expected temperature, wind, pressure,
     and diurnal-inversion change relative to issue day t) and stagnation index.
2. Tuned Multi-Loss & Log-Space PM2.5 Modeling (v2 Suite):
   - Nonlinear momentum/EWMA PM2.5 features (strictly <= t).
   - Evaluates Ridge (Log1p), LightGBM (L2, Huber, Log1p+Smearing), XGBoost (Reg, Log1p),
     RandomForest, and Validation-Weighted Ensemble across both:
       (a) Full 8-yr Stage-1 Physics Weather (2018-2026)
       (b) Archived NOAA GFS Coupled Pipeline (true operational lead-1d/3d/7d forecasts).
"""
from pathlib import Path
import json
import pickle
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor

from phase7_train_models import (
    HORIZONS,
    SEED,
    WEATHER_TARGETS,
    compute_metrics,
    get_stage1_features,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_V2_DIR = PROJECT_ROOT / "models" / "v2"
REPORTS_DIR = PROJECT_ROOT / "reports"

MASTER_PATH = DATA_DIR / "punjab_daily_master.parquet"
STAGE1_PATH = DATA_DIR / "punjab_multihorizon_with_stage1_weather.parquet"
GFS_ARCH_PATH = DATA_DIR / "punjab_archived_gfs_daily.parquet"

EXTRA_WEATHER_TARGETS = [
    "temp_diurnal_range_c",
    "u10_mean_ms",
    "v10_mean_ms",
    "shortwave_radiation_mean_wm2",
    "dewpoint_depression_c",
]

ALL_10_WEATHER = WEATHER_TARGETS + EXTRA_WEATHER_TARGETS


def enrich_master_and_targets(df: pd.DataFrame, master: pd.DataFrame) -> pd.DataFrame:
    """Compute past PM2.5 momentum features and extra Stage-1 weather targets cleanly per city."""
    cal_dates = pd.date_range("2018-09-15", "2026-08-30", freq="D")
    extra_rows = []
    for loc_id, grp in master.groupby("location_id", sort=False):
        panel = pd.DataFrame({"dt": cal_dates})
        panel["date"] = panel["dt"].dt.strftime("%Y-%m-%d")
        panel = panel.merge(grp, on="date", how="left")
        panel["temp_diurnal_range_c"] = panel["temp_max_c"] - panel["temp_min_c"]
        panel["dewpoint_depression_c"] = panel["temp_mean_c"] - panel["dewpoint_mean_c"]

        # Strictly past-only PM2.5 dynamics (<= t)
        panel["log1p_pm25_t0"] = np.log1p(np.maximum(panel["pm25"], 0.0))
        panel["pm25_ewm_3d"] = panel["pm25"].ewm(span=3, min_periods=2).mean()
        panel["pm25_ewm_7d"] = panel["pm25"].ewm(span=7, min_periods=4).mean()
        panel["pm25_roll_min_7d"] = panel["pm25"].rolling(7, min_periods=5).min()
        panel["pm25_diff_3d"] = panel["pm25"] - panel["pm25"].shift(3)
        rm3 = panel["pm25"].rolling(3, min_periods=2).mean()
        rm14 = panel["pm25"].rolling(14, min_periods=10).mean()
        panel["pm25_momentum_ratio"] = (rm3 + 5.0) / (rm14 + 5.0)

        new_cols = {
            "location_id": loc_id,
            "date": panel["date"],
            "log1p_pm25_t0": panel["log1p_pm25_t0"],
            "pm25_ewm_3d": panel["pm25_ewm_3d"],
            "pm25_ewm_7d": panel["pm25_ewm_7d"],
            "pm25_roll_min_7d": panel["pm25_roll_min_7d"],
            "pm25_diff_3d": panel["pm25_diff_3d"],
            "pm25_momentum_ratio": panel["pm25_momentum_ratio"],
        }
        for h in HORIZONS:
            for w in EXTRA_WEATHER_TARGETS:
                new_cols[f"target_{w}_h{h}"] = panel[w].shift(-h)
        extra_rows.append(pd.DataFrame(new_cols))

    extra_df = pd.concat(extra_rows, ignore_index=True)
    return df.merge(extra_df, on=["location_id", "date"], how="left")


def add_extended_stage1_predictions(df: pd.DataFrame) -> pd.DataFrame:
    """Predict the 5 additional weather physics variables using fast purged chronological LightGBM."""
    print("\n=== STEP A: EXTENDING STAGE-1 TO DIURNAL RANGE, WIND U/V, SOLAR & DEWPOINT DEP ===")
    wdir = MODELS_V2_DIR / "weather_ext"
    wdir.mkdir(parents=True, exist_ok=True)

    train_mask = df["split"] == "train"
    val_mask = df["split"] == "validation"
    test_mask = df["split"] == "test"

    train_years = df.loc[train_mask, "date"].str.slice(0, 4).astype(int)
    fold_blocks = np.where(train_years <= 2019, 2019, train_years.to_numpy())
    train_dates_dt = pd.to_datetime(df.loc[train_mask, "date"])

    for h in HORIZONS:
        feats = get_stage1_features(h)
        X_tr, X_va, X_te = df.loc[train_mask, feats], df.loc[val_mask, feats], df.loc[test_mask, feats]

        for w in EXTRA_WEATHER_TARGETS:
            tcol = f"target_{w}_h{h}"
            y_tr = df.loc[train_mask, tcol].to_numpy()
            y_te = df.loc[test_mask, tcol].to_numpy()

            oof_vals = np.zeros(train_mask.sum(), dtype=float)
            for blk in sorted(np.unique(fold_blocks)):
                blk_idx = fold_blocks == blk
                bmin, bmax = train_dates_dt[blk_idx].min(), train_dates_dt[blk_idx].max()
                fit_idx = (~blk_idx) & (
                    (train_dates_dt < bmin - pd.Timedelta(days=7))
                    | (train_dates_dt > bmax + pd.Timedelta(days=7))
                )
                fm = LGBMRegressor(n_estimators=220, num_leaves=31, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, n_jobs=4, random_state=SEED, verbose=-1)
                fm.fit(X_tr.iloc[fit_idx.to_numpy()], y_tr[fit_idx.to_numpy()])
                oof_vals[blk_idx] = fm.predict(X_tr.iloc[blk_idx])

            full_m = LGBMRegressor(n_estimators=240, num_leaves=31, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, n_jobs=4, random_state=SEED, verbose=-1)
            full_m.fit(X_tr, y_tr)
            pv = full_m.predict(X_va)
            pt = full_m.predict(X_te)

            pcol = f"pred_{w}_h{h}"
            df[pcol] = np.nan
            df.loc[train_mask, pcol] = oof_vals
            df.loc[val_mask, pcol] = pv
            df.loc[test_mask, pcol] = pt
            mt = compute_metrics(y_te, pt)
            print(f"  Ext Weather h={h}d {w:<30s} | Test MAE={mt['mae']:6.3f} | R2={mt['r2']:.3f}")

            with open(wdir / f"{w}_h{h}.pkl", "wb") as f:
                pickle.dump({"model": full_m, "features": feats, "target": w, "horizon": h}, f)

    return df


def attach_calibrated_gfs_features(df: pd.DataFrame, gfs: pd.DataFrame) -> pd.DataFrame:
    """Merge genuine +1d/+3d/+7d archived GFS runs, compare against Stage-1 vs ERA5,
    fit GFS->ERA5 bias calibration strictly on 2024 Train overlap, and store GFS weather columns."""
    print("\n=== STEP B: ARCHIVED NOAA GFS WEATHER AUDIT & TRAIN-ONLY CALIBRATION ===")
    gfs_comp_rows = []
    calibrators = {}

    for h in HORIZONS:
        # Prepare subset with target_date matching target_date_h{h}
        g_cols = ["location_id", "target_date"] + [f"gfs_d{h}_{w}" for w in ALL_10_WEATHER]
        g_sub = gfs[g_cols].rename(columns={"target_date": f"target_date_h{h}"})
        df = df.merge(g_sub, on=["location_id", f"target_date_h{h}"], how="left")

        # Compare GFS vs Stage-1 ML against ERA5 target on 2025 Val and 2026 Test
        for sp_name in ["validation", "test"]:
            sp_mask = (df["split"] == sp_name) & df[f"gfs_d{h}_temp_mean_c"].notna()
            for w in ALL_10_WEATHER:
                y_true = df.loc[sp_mask, f"target_{w}_h{h}"].to_numpy()
                p_st1 = df.loc[sp_mask, f"pred_{w}_h{h}"].to_numpy()
                p_gfs = df.loc[sp_mask, f"gfs_d{h}_{w}"].to_numpy()
                m1 = compute_metrics(y_true, p_st1)
                mg = compute_metrics(y_true, p_gfs)
                gfs_comp_rows.append({
                    "horizon_days": h,
                    "split": sp_name,
                    "variable": w,
                    "stage1_mae": m1["mae"],
                    "stage1_rmse": m1["rmse"],
                    "stage1_r2": m1["r2"],
                    "gfs_raw_mae": mg["mae"],
                    "gfs_raw_rmse": mg["rmse"],
                    "gfs_raw_r2": mg["r2"],
                })

        # Fit linear calibration gfs -> ERA5 strictly on 2024 Train overlap
        tr_gfs_mask = (df["split"] == "train") & df[f"gfs_d{h}_temp_mean_c"].notna() & df[f"target_temp_mean_c_h{h}"].notna()
        for w in ALL_10_WEATHER:
            xg = df.loc[tr_gfs_mask, f"gfs_d{h}_{w}"].to_numpy().reshape(-1, 1)
            ye = df.loc[tr_gfs_mask, f"target_{w}_h{h}"].to_numpy()
            if w == "rain_sum_mm":
                # Keep raw non-negative GFS precipitation (linear scaling shifts dry zeros)
                slope, intercept = 1.0, 0.0
                df[f"gfs_cal_{w}_h{h}"] = np.maximum(df[f"gfs_d{h}_{w}"], 0.0)
            else:
                lr = Ridge(alpha=10.0)
                lr.fit(xg, ye)
                slope = float(np.clip(lr.coef_[0], 0.5, 1.8))
                intercept = float(np.mean(ye - slope * xg.ravel()))
                df[f"gfs_cal_{w}_h{h}"] = slope * df[f"gfs_d{h}_{w}"] + intercept
                if w == "rh_mean_pct":
                    df[f"gfs_cal_{w}_h{h}"] = np.clip(df[f"gfs_cal_{w}_h{h}"], 0.0, 100.0)
                elif w == "wind_speed_mean_ms":
                    df[f"gfs_cal_{w}_h{h}"] = np.maximum(df[f"gfs_cal_{w}_h{h}"], 0.0)
            calibrators[f"h{h}_{w}"] = {"slope": round(slope, 4), "intercept": round(intercept, 4)}

            # Record calibrated GFS test accuracy
            te_m = (df["split"] == "test") & df[f"gfs_cal_{w}_h{h}"].notna()
            mc = compute_metrics(df.loc[te_m, f"target_{w}_h{h}"], df.loc[te_m, f"gfs_cal_{w}_h{h}"])
            if w in ["temp_mean_c", "wind_speed_mean_ms", "temp_diurnal_range_c", "u10_mean_ms", "pressure_msl_mean_hpa", "rh_mean_pct"]:
                m_st1 = compute_metrics(df.loc[te_m, f"target_{w}_h{h}"], df.loc[te_m, f"pred_{w}_h{h}"])
                print(f"  Test Weather Compare h={h}d {w:<22s} | Stage-1 R2={m_st1['r2']:6.3f} -> GFS Calibrated R2={mc['r2']:6.3f} (MAE {m_st1['mae']:.2f} -> {mc['mae']:.2f})")

    pd.DataFrame(gfs_comp_rows).to_csv(REPORTS_DIR / "gfs_vs_stage1_weather_comparison.csv", index=False)
    (MODELS_V2_DIR / "gfs_era5_calibrators.json").write_text(json.dumps(calibrators, indent=2) + "\n")
    return df


def build_v2_feature_matrix(df: pd.DataFrame, h: int, weather_mode: str = "stage1") -> tuple[pd.DataFrame, list[str]]:
    """Construct leakage-free v2 predictors using either Stage-1 ML weather or GFS calibrated weather."""
    prefix = "pred" if weather_mode == "stage1" else "gfs_cal"

    pm_hist = [
        "pm25_t0", "pm25_t1", "pm25_t2", "pm25_t3", "pm25_t6", "pm25_t7",
        "log1p_pm25_t0", "pm25_ewm_3d", "pm25_ewm_7d",
        "pm25_roll_mean_3d", "pm25_roll_mean_7d", "pm25_roll_mean_14d",
        "pm25_roll_min_7d", "pm25_roll_std_7d", "pm25_roll_max_7d",
        "pm25_diff_1d", "pm25_diff_3d", "pm25_momentum_ratio",
    ]
    w_hist = [
        "temp_mean_c_t0", "rh_mean_pct_t0", "rain_sum_mm_t0",
        "wind_speed_mean_ms_t0", "pressure_msl_mean_hpa_t0",
        "shortwave_radiation_mean_wm2_t0", "temp_diurnal_range_c_t0",
        "dewpoint_depression_c_t0", "rain_roll3_sum", "rain_roll7_sum",
        "temp_diff_1d", "pressure_diff_1d", "pressure_diff_3d", "u10_t0", "v10_t0",
    ]
    spatial_cal = [
        "latitude", "longitude", "elevation_m",
        f"target_h{h}_month_sin", f"target_h{h}_month_cos",
        f"target_h{h}_doy_sin", f"target_h{h}_doy_cos",
        f"target_h{h}_dow_sin", f"target_h{h}_dow_cos",
        f"target_h{h}_is_weekend", f"target_h{h}_season_id",
    ]

    # Map unified forecast-weather names so models trained on Stage-1 transfer cleanly to GFS!
    X = df[pm_hist + w_hist + spatial_cal].copy()
    for w in ALL_10_WEATHER:
        src_col = f"{prefix}_{w}_h{h}"
        # Fallback cleanly if earlier 2018-2024.01 dates lack GFS when creating hybrid frames
        if weather_mode in ("hybrid_gfs", "gfs_cal"):
            X[f"fcst_{w}"] = df[f"gfs_cal_{w}_h{h}"].fillna(df[f"pred_{w}_h{h}"])
        else:
            X[f"fcst_{w}"] = df[src_col]

    # Forecasted meteorological deltas and physical stagnation indices
    X["delta_fcst_temp"] = X["fcst_temp_mean_c"] - X["temp_mean_c_t0"]
    X["delta_fcst_rh"] = X["fcst_rh_mean_pct"] - X["rh_mean_pct_t0"]
    X["delta_fcst_wind"] = X["fcst_wind_speed_mean_ms"] - X["wind_speed_mean_ms_t0"]
    X["delta_fcst_pressure"] = X["fcst_pressure_msl_mean_hpa"] - X["pressure_msl_mean_hpa_t0"]
    X["delta_fcst_diurnal"] = X["fcst_temp_diurnal_range_c"] - X["temp_diurnal_range_c_t0"]
    X["fcst_rain_washout"] = (X["fcst_rain_sum_mm"] >= 2.0).astype(float)
    X["fcst_stagnation_index"] = X["fcst_temp_diurnal_range_c"] / (X["fcst_wind_speed_mean_ms"] + 0.5)

    return X, X.columns.tolist()


def fit_and_eval_log_model(base_model, X_tr, y_tr, X_va, X_te, sample_weight=None):
    """Fit target in log1p space with train-only Duan smearing correction for unbiased re-exponentiation."""
    y_log_tr = np.log1p(np.maximum(y_tr, 0.0))
    if sample_weight is not None and isinstance(base_model, Pipeline):
        base_model.fit(X_tr, y_log_tr, m__sample_weight=sample_weight)
    elif sample_weight is not None:
        base_model.fit(X_tr, y_log_tr, sample_weight=sample_weight)
    else:
        base_model.fit(X_tr, y_log_tr)
    pred_log_tr = base_model.predict(X_tr)
    smear = float(np.average(np.exp(np.clip(y_log_tr - pred_log_tr, -3.0, 3.0)), weights=sample_weight))
    smear = float(np.clip(smear, 0.9, 1.35))
    pv = np.maximum(np.expm1(base_model.predict(X_va)) * smear, 0.0)
    pt = np.maximum(np.expm1(base_model.predict(X_te)) * smear, 0.0)
    return base_model, smear, pv, pt


def fit_slsqp_blend(val_preds: dict[str, np.ndarray], y_val: np.ndarray) -> tuple[dict[str, float], np.ndarray]:
    names = list(val_preds.keys())
    P = np.column_stack([val_preds[n] for n in names])
    k = len(names)
    w0 = np.ones(k) / k

    def obj(w):
        return np.mean((y_val - P @ w) ** 2) + 2.0 * np.sum((w - w0) ** 2)

    res = minimize(obj, w0, method="SLSQP", bounds=[(0.0, 1.0)] * k, constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0})
    w = np.clip(res.x, 0.0, 1.0)
    w = w / w.sum()
    return {n: round(float(wi), 4) for n, wi in zip(names, w)}, np.maximum(P @ w, 0.0)


def run_v2_benchmark(df: pd.DataFrame) -> None:
    print("\n=== STEP C: UPGRADED STAGE-2 TRAINING & HELD-OUT BENCHMARK ===")
    pm_v2_dir = MODELS_V2_DIR / "pm25"
    pm_v2_dir.mkdir(parents=True, exist_ok=True)

    # Load v1 benchmark metrics for direct before/after comparison
    v1_metrics = pd.read_csv(REPORTS_DIR / "pm25_benchmark_metrics.csv")
    v2_records = []
    pred_out_frames = []
    uncertainty_v2 = {}

    for h in HORIZONS:
        tcol = f"target_pm25_h{h}"
        valid = df["pm25_t0"].notna() & df[tcol].notna()
        tr_df = df[valid & (df["split"] == "train")].copy()
        va_df = df[valid & (df["split"] == "validation")].copy()
        te_df = df[valid & (df["split"] == "test")].copy()

        y_tr = tr_df[tcol].to_numpy()
        y_va = va_df[tcol].to_numpy()
        y_te = te_df[tcol].to_numpy()

        # Feature matrices:
        # 1) Stage-1 full 8yr features
        X_tr_st1, feat_cols = build_v2_feature_matrix(tr_df, h, weather_mode="stage1")
        X_va_st1, _ = build_v2_feature_matrix(va_df, h, weather_mode="stage1")
        X_te_st1, _ = build_v2_feature_matrix(te_df, h, weather_mode="stage1")

        # 2) Hybrid NWP features: Stage-1 on pre-Feb 2024 + genuine calibrated NOAA GFS on Feb 2024..Aug 2026!
        X_tr_hyb, _ = build_v2_feature_matrix(tr_df, h, weather_mode="hybrid_gfs")
        X_va_gfs, _ = build_v2_feature_matrix(va_df, h, weather_mode="gfs_cal")
        X_te_gfs, _ = build_v2_feature_matrix(te_df, h, weather_mode="gfs_cal")
        gfs_tr_weights = np.where(tr_df[f"gfs_cal_temp_mean_c_h{h}"].notna(), 4.0, 1.0)

        print(f"\n--- V2 Horizon h = {h}d ({h*24}h) ---")

        # Run Weather Regimes cleanly and pick strictly by 2025 Validation RMSE
        regime_results = {}
        for regime_name, X_tr_use, X_va_use, X_te_use, fit_sw in [
            ("v2_Stage1_10Var", X_tr_st1, X_va_st1, X_te_st1, None),
            ("v2_Archived_GFS_Coupled", X_tr_hyb, X_va_gfs, X_te_gfs, None),
            ("v2_Archived_GFS_Weighted", X_tr_hyb, X_va_gfs, X_te_gfs, gfs_tr_weights),
        ]:
            val_preds = {}
            test_preds = {}
            fitted_artifacts = {}

            # 1. Ridge (Log1p)
            ridge_m = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("m", Ridge(alpha=15.0))])
            m_r, sm_r, pv_r, pt_r = fit_and_eval_log_model(ridge_m, X_tr_use, y_tr, X_va_use, X_te_use, fit_sw)
            val_preds["Ridge_Log1p"], test_preds["Ridge_Log1p"] = pv_r, pt_r
            fitted_artifacts["Ridge_Log1p"] = {"model": m_r, "smear": sm_r, "log_target": True}

            # 2. LightGBM L2 Tuned
            lgb_l2 = LGBMRegressor(n_estimators=420, num_leaves=31, learning_rate=0.03, min_child_samples=50, subsample=0.8, colsample_bytree=0.75, reg_lambda=8.0, n_jobs=4, random_state=SEED, verbose=-1)
            lgb_l2.fit(X_tr_use, y_tr, sample_weight=fit_sw)
            val_preds["LGBM_L2"] = np.maximum(lgb_l2.predict(X_va_use), 0.0)
            test_preds["LGBM_L2"] = np.maximum(lgb_l2.predict(X_te_use), 0.0)
            fitted_artifacts["LGBM_L2"] = {"model": lgb_l2, "log_target": False}

            # 3. LightGBM Huber
            lgb_hub = LGBMRegressor(objective="huber", alpha=20.0, n_estimators=450, num_leaves=31, learning_rate=0.03, min_child_samples=50, subsample=0.8, colsample_bytree=0.75, reg_lambda=8.0, n_jobs=4, random_state=SEED, verbose=-1)
            lgb_hub.fit(X_tr_use, y_tr, sample_weight=fit_sw)
            val_preds["LGBM_Huber"] = np.maximum(lgb_hub.predict(X_va_use), 0.0)
            test_preds["LGBM_Huber"] = np.maximum(lgb_hub.predict(X_te_use), 0.0)
            fitted_artifacts["LGBM_Huber"] = {"model": lgb_hub, "log_target": False}

            # 4. LightGBM Log1p + Smearing
            lgb_log_base = LGBMRegressor(n_estimators=420, num_leaves=31, learning_rate=0.03, min_child_samples=50, subsample=0.8, colsample_bytree=0.75, reg_lambda=8.0, n_jobs=4, random_state=SEED, verbose=-1)
            m_ll, sm_ll, pv_ll, pt_ll = fit_and_eval_log_model(lgb_log_base, X_tr_use, y_tr, X_va_use, X_te_use, fit_sw)
            val_preds["LGBM_Log1p"], test_preds["LGBM_Log1p"] = pv_ll, pt_ll
            fitted_artifacts["LGBM_Log1p"] = {"model": m_ll, "smear": sm_ll, "log_target": True}

            # 5. XGBoost Regularized L2
            xgb_l2 = XGBRegressor(n_estimators=420, max_depth=5, min_child_weight=25, learning_rate=0.03, subsample=0.8, colsample_bytree=0.75, reg_lambda=8.0, n_jobs=4, random_state=SEED, tree_method="hist")
            xgb_l2.fit(X_tr_use, y_tr, sample_weight=fit_sw)
            val_preds["XGB_L2"] = np.maximum(xgb_l2.predict(X_va_use), 0.0)
            test_preds["XGB_L2"] = np.maximum(xgb_l2.predict(X_te_use), 0.0)
            fitted_artifacts["XGB_L2"] = {"model": xgb_l2, "log_target": False}

            # 6. XGBoost Log1p + Smearing
            xgb_log_base = XGBRegressor(n_estimators=420, max_depth=5, min_child_weight=25, learning_rate=0.03, subsample=0.8, colsample_bytree=0.75, reg_lambda=8.0, n_jobs=4, random_state=SEED, tree_method="hist")
            m_xl, sm_xl, pv_xl, pt_xl = fit_and_eval_log_model(xgb_log_base, X_tr_use, y_tr, X_va_use, X_te_use, fit_sw)
            val_preds["XGB_Log1p"], test_preds["XGB_Log1p"] = pv_xl, pt_xl
            fitted_artifacts["XGB_Log1p"] = {"model": m_xl, "smear": sm_xl, "log_target": True}

            # 7. RandomForest Tuned
            rf_m = Pipeline([("imp", SimpleImputer(strategy="median")), ("m", RandomForestRegressor(n_estimators=140, max_depth=14, max_features=0.6, max_samples=0.75, min_samples_leaf=8, n_jobs=4, random_state=SEED))])
            if fit_sw is not None:
                rf_m.fit(X_tr_use, y_tr, m__sample_weight=fit_sw)
            else:
                rf_m.fit(X_tr_use, y_tr)
            val_preds["RandomForest"] = np.maximum(rf_m.predict(X_va_use), 0.0)
            test_preds["RandomForest"] = np.maximum(rf_m.predict(X_te_use), 0.0)
            fitted_artifacts["RandomForest"] = {"model": rf_m, "log_target": False}

            # Blend strictly on 2025 Validation
            w_opt, pv_ens = fit_slsqp_blend(val_preds, y_va)
            pt_ens = np.maximum(np.column_stack([test_preds[n] for n in w_opt]) @ np.array(list(w_opt.values())), 0.0)
            val_preds["Ensemble"] = pv_ens
            test_preds["Ensemble"] = pt_ens

            mv_ens = compute_metrics(y_va, pv_ens)
            mt_ens = compute_metrics(y_te, pt_ens)
            for mname in val_preds:
                v2_records.append({"horizon_days": h, "regime": regime_name, "model": mname, "split": "validation", **compute_metrics(y_va, val_preds[mname])})
                v2_records.append({"horizon_days": h, "regime": regime_name, "model": mname, "split": "test", **compute_metrics(y_te, test_preds[mname])})

            print(f"  [{regime_name}] Val RMSE={mv_ens['rmse']:.3f} R2={mv_ens['r2']:.4f} | Test MAE={mt_ens['mae']:.3f} RMSE={mt_ens['rmse']:.3f} R2={mt_ens['r2']:.4f} r={mt_ens['pearson_r']:.4f}")
            print(f"     Weights={w_opt}")
            regime_results[regime_name] = {
                "val_rmse": mv_ens["rmse"],
                "val_preds": val_preds,
                "test_preds": test_preds,
                "weights": w_opt,
                "artifacts": fitted_artifacts,
            }

        # Select winning operational regime strictly by lowest 2025 Validation RMSE!
        winner_regime = min(regime_results.keys(), key=lambda k: regime_results[k]["val_rmse"])
        win = regime_results[winner_regime]
        val_res = y_va - win["val_preds"]["Ensemble"]
        uncertainty_v2[f"h{h}"] = {
            "selected_regime": winner_regime,
            "val_residual_q10": round(float(np.quantile(val_res, 0.10)), 2),
            "val_residual_q90": round(float(np.quantile(val_res, 0.90)), 2),
            "conformal_80pct_halfwidth": round(float(np.quantile(np.abs(val_res), 0.80)), 2),
            "conformal_90pct_halfwidth": round(float(np.quantile(np.abs(val_res), 0.90)), 2),
            "weights": win["weights"],
        }

        with open(pm_v2_dir / f"v2_champion_bundle_h{h}.pkl", "wb") as f:
            pickle.dump({
                "horizon": h,
                "selected_regime": winner_regime,
                "features": feat_cols,
                "weights": win["weights"],
                "models": win["artifacts"],
            }, f)

        # Save champion predictions cleanly for dashboard & city evaluation
        for sp_name, sub_df, y_vec, p_dict in [
            ("validation", va_df, y_va, win["val_preds"]),
            ("test", te_df, y_te, win["test_preds"]),
        ]:
            out = sub_df[["location_id", "city", "subregion", "date", f"target_date_h{h}"]].rename(columns={f"target_date_h{h}": "target_date"}).copy()
            out["split"] = sp_name
            out["horizon_days"] = h
            out["actual_pm25"] = y_vec
            out["pred_Persistence"] = sub_df["pm25_t0"].to_numpy()
            out["pred_V2_Ensemble"] = p_dict["Ensemble"]
            for mn in ["Ridge_Log1p", "LGBM_L2", "LGBM_Huber", "LGBM_Log1p", "XGB_L2", "XGB_Log1p", "RandomForest"]:
                out[f"pred_{mn}"] = p_dict[mn]
            pred_out_frames.append(out)

        v1_best = v1_metrics[(v1_metrics["horizon_days"] == h) & (v1_metrics["split"] == "test") & (~v1_metrics["model"].str.contains("Oracle|Persistence"))].sort_values("rmse").iloc[0]
        v2_te = compute_metrics(y_te, win["test_preds"]["Ensemble"])
        print(f"  >>> SELECTED BY VAL ({winner_regime}) h={h}d: v1 Best RMSE={v1_best['rmse']:.3f} R2={v1_best['r2']:.4f} -> v2 RMSE={v2_te['rmse']:.3f} R2={v2_te['r2']:.4f} (MAE {v1_best['mae']:.3f} -> {v2_te['mae']:.3f})")

    (pm_v2_dir / "uncertainty_v2.json").write_text(json.dumps(uncertainty_v2, indent=2) + "\n")
    v2_df = pd.DataFrame(v2_records)
    v2_df.to_csv(REPORTS_DIR / "v2_pm25_benchmark_metrics.csv", index=False)
    pd.concat(pred_out_frames, ignore_index=True).to_parquet(DATA_DIR / "v2_pm25_predictions_val_test.parquet", index=False)


def main():
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_V2_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(STAGE1_PATH)
    master = pd.read_parquet(MASTER_PATH)
    gfs = pd.read_parquet(GFS_ARCH_PATH)

    df = enrich_master_and_targets(df, master)
    df = add_extended_stage1_predictions(df)
    df = attach_calibrated_gfs_features(df, gfs)
    df.to_parquet(DATA_DIR / "punjab_multihorizon_v2.parquet", index=False)

    run_v2_benchmark(df)
    print("\nUpgraded V2 Pipeline Complete!")


if __name__ == "__main__":
    main()
