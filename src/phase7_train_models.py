"""Phase 7: Integrated Multi-Horizon Weather & PM2.5 Machine Learning Training.

Chronological partitions (zero boundary bleed for h in {1, 3, 7}):
  - Train:      2018-10-01 .. 2024-12-24
  - Validation: 2025-01-01 .. 2025-12-24 (used strictly for selection & ensemble weights)
  - Test:       2026-01-01 .. 2026-08-23 (held out strictly until final evaluation)

Architecture:
  Stage 1 (Multi-Horizon Weather): Predicts 5 weather variables (temp, RH, rainfall,
    wind speed, MSL pressure) at horizons h in {1, 3, 7} from issue date <= t features.
    Generates 6-fold purged chronological OOF predictions across Train so Stage-2
    never sees future realized ERA5 weather.
  Stage 2 (Integrated Multi-Horizon PM2.5): Trains all 7 roadmap model families
    (Linear Regression, Random Forest, XGBoost, LightGBM, LSTM, GRU, Ensemble)
    plus Persistence baseline across h in {1, 3, 7} using strictly past PM2.5/weather
    history + Stage-1 predicted target-day weather (and benchmarks an ERA5-oracle ablation).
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
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MASTER_PATH = PROJECT_ROOT / "data" / "processed" / "punjab_daily_master.parquet"
MODELING_PATH = PROJECT_ROOT / "data" / "processed" / "punjab_multihorizon_dataset.parquet"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
DATA_DIR = PROJECT_ROOT / "data" / "processed"

HORIZONS = [1, 3, 7]
WEATHER_TARGETS = [
    "temp_mean_c",
    "rh_mean_pct",
    "rain_sum_mm",
    "wind_speed_mean_ms",
    "pressure_msl_mean_hpa",
]
WEATHER_BOUNDS = {
    "temp_mean_c": (-15.0, 55.0),
    "rh_mean_pct": (0.0, 100.0),
    "rain_sum_mm": (0.0, 500.0),
    "wind_speed_mean_ms": (0.0, 50.0),
    "pressure_msl_mean_hpa": (950.0, 1060.0),
}
SEQ_LEN = 14
SEQ_CHANNELS = [
    "pm25_seq",
    "pm25_obs_flag",
    "temp_mean_c",
    "rh_mean_pct",
    "rain_sum_mm",
    "wind_speed_mean_ms",
    "pressure_msl_mean_hpa",
    "shortwave_radiation_mean_wm2",
    "temp_diurnal_range_c",
]

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    mae = float(np.mean(np.abs(yt - yp)))
    rmse = float(np.sqrt(np.mean((yt - yp) ** 2)))
    ss_res = float(np.sum((yt - yp) ** 2))
    ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else 0.0
    r = float(np.corrcoef(yt, yp)[0, 1]) if len(yt) > 1 and np.std(yp) > 0 and np.std(yt) > 0 else 0.0
    bias = float(np.mean(yp - yt))
    return {
        "n": int(len(yt)),
        "mae": round(mae, 4),
        "rmse": round(rmse, 4),
        "r2": round(r2, 4),
        "pearson_r": round(r, 4),
        "bias": round(bias, 4),
    }


def clip_target(var_name: str, vals: np.ndarray) -> np.ndarray:
    lo, hi = WEATHER_BOUNDS.get(var_name, (0.0, None))
    out = np.maximum(vals, lo)
    if hi is not None:
        out = np.minimum(out, hi)
    return out


def get_stage1_features(h: int) -> list[str]:
    base_weather = WEATHER_TARGETS + [
        "shortwave_radiation_mean_wm2",
        "temp_diurnal_range_c",
        "dewpoint_depression_c",
    ]
    feats = ["latitude", "longitude", "elevation_m"]
    for w in base_weather:
        feats.extend([f"{w}_t0", f"{w}_t1", f"{w}_t3", f"{w}_roll7_mean"])
    feats.extend(["rain_roll3_sum", "rain_roll7_sum", "temp_diff_1d", "pressure_diff_1d", "pressure_diff_3d", "u10_t0", "v10_t0"])
    feats.extend([
        f"target_h{h}_month_sin",
        f"target_h{h}_month_cos",
        f"target_h{h}_doy_sin",
        f"target_h{h}_doy_cos",
        f"target_h{h}_dow_sin",
        f"target_h{h}_dow_cos",
        f"target_h{h}_season_id",
    ])
    return feats


def get_stage2_features(h: int, use_oracle: bool = False) -> tuple[list[str], list[str]]:
    pm_hist = [
        "pm25_t0", "pm25_t1", "pm25_t2", "pm25_t3", "pm25_t6", "pm25_t7",
        "pm25_roll_mean_3d", "pm25_roll_mean_7d", "pm25_roll_mean_14d",
        "pm25_roll_std_7d", "pm25_roll_max_7d", "pm25_diff_1d",
    ]
    w_hist = [
        "temp_mean_c_t0", "rh_mean_pct_t0", "rain_sum_mm_t0",
        "wind_speed_mean_ms_t0", "pressure_msl_mean_hpa_t0",
        "shortwave_radiation_mean_wm2_t0", "temp_diurnal_range_c_t0",
        "dewpoint_depression_c_t0", "rain_roll3_sum", "rain_roll7_sum",
        "temp_diff_1d", "pressure_diff_1d", "pressure_diff_3d", "u10_t0", "v10_t0",
    ]
    if use_oracle:
        w_target = [f"target_{w}_h{h}" for w in WEATHER_TARGETS]
    else:
        w_target = [f"pred_{w}_h{h}" for w in WEATHER_TARGETS]

    spatial_cal = [
        "latitude", "longitude", "elevation_m",
        f"target_h{h}_month_sin", f"target_h{h}_month_cos",
        f"target_h{h}_doy_sin", f"target_h{h}_doy_cos",
        f"target_h{h}_dow_sin", f"target_h{h}_dow_cos",
        f"target_h{h}_is_weekend", f"target_h{h}_season_id",
    ]
    cond_cols = w_target + spatial_cal
    return pm_hist + w_hist + cond_cols, cond_cols


def make_weather_candidates() -> dict:
    return {
        "LinearRegression": Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("m", Ridge(alpha=10.0))]),
        "RandomForest": Pipeline([("imp", SimpleImputer(strategy="median")), ("m", RandomForestRegressor(n_estimators=60, max_depth=10, max_samples=0.6, min_samples_leaf=8, n_jobs=4, random_state=SEED))]),
        "XGBoost": XGBRegressor(n_estimators=180, max_depth=5, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, n_jobs=4, random_state=SEED, tree_method="hist"),
        "LightGBM": LGBMRegressor(n_estimators=200, num_leaves=31, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, n_jobs=4, random_state=SEED, verbose=-1),
    }


def make_pm25_tabular_candidates() -> dict:
    return {
        "LinearRegression": Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("m", Ridge(alpha=10.0))]),
        "RandomForest": Pipeline([("imp", SimpleImputer(strategy="median")), ("m", RandomForestRegressor(n_estimators=120, max_depth=13, max_samples=0.75, min_samples_leaf=5, n_jobs=4, random_state=SEED))]),
        "XGBoost": XGBRegressor(n_estimators=320, max_depth=6, learning_rate=0.04, subsample=0.8, colsample_bytree=0.8, reg_lambda=2.0, n_jobs=4, random_state=SEED, tree_method="hist"),
        "LightGBM": LGBMRegressor(n_estimators=320, num_leaves=31, learning_rate=0.04, subsample=0.8, colsample_bytree=0.8, reg_lambda=2.0, n_jobs=4, random_state=SEED, verbose=-1),
    }


def run_stage1_weather(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    print("\n================ STAGE 1: MULTI-HORIZON WEATHER MODELS ================")
    weather_dir = MODELS_DIR / "weather"
    weather_dir.mkdir(parents=True, exist_ok=True)

    train_mask = df["split"] == "train"
    val_mask = df["split"] == "validation"
    test_mask = df["split"] == "test"

    # Year blocks inside Train for strictly purged OOF weather forecasts
    train_years = df.loc[train_mask, "date"].str.slice(0, 4).astype(int)
    fold_blocks = np.where(train_years <= 2019, 2019, train_years.to_numpy())
    train_dates_dt = pd.to_datetime(df.loc[train_mask, "date"])

    weather_metrics = []
    stage1_oof_df = df[["location_id", "city", "date", "split"]].copy()

    for h in HORIZONS:
        feats = get_stage1_features(h)
        X_train = df.loc[train_mask, feats]
        X_val = df.loc[val_mask, feats]
        X_test = df.loc[test_mask, feats]

        for var in WEATHER_TARGETS:
            tcol = f"target_{var}_h{h}"
            y_train = df.loc[train_mask, tcol].to_numpy()
            y_val = df.loc[val_mask, tcol].to_numpy()
            y_test = df.loc[test_mask, tcol].to_numpy()

            # Persistence baseline (W[t])
            p_val_pers = df.loc[val_mask, f"{var}_t0"].to_numpy()
            p_test_pers = df.loc[test_mask, f"{var}_t0"].to_numpy()
            weather_metrics.append({"horizon_days": h, "target": var, "model": "Persistence", "split": "validation", **compute_metrics(y_val, p_val_pers)})
            weather_metrics.append({"horizon_days": h, "target": var, "model": "Persistence", "split": "test", **compute_metrics(y_test, p_test_pers)})

            candidates = make_weather_candidates()
            best_name, best_val_mae, best_model = None, float("inf"), None
            val_preds = {}
            test_preds = {}

            for mname, model in candidates.items():
                model.fit(X_train, y_train)
                pv = clip_target(var, model.predict(X_val))
                pt = clip_target(var, model.predict(X_test))
                val_preds[mname] = pv
                test_preds[mname] = pt
                mv = compute_metrics(y_val, pv)
                mt = compute_metrics(y_test, pt)
                weather_metrics.append({"horizon_days": h, "target": var, "model": mname, "split": "validation", **mv})
                weather_metrics.append({"horizon_days": h, "target": var, "model": mname, "split": "test", **mt})
                if mv["mae"] < best_val_mae:
                    best_val_mae = mv["mae"]
                    best_name = mname
                    best_model = model

            # Equal blend of XGBoost + LightGBM as weather Ensemble
            pv_ens = clip_target(var, 0.5 * val_preds["XGBoost"] + 0.5 * val_preds["LightGBM"])
            pt_ens = clip_target(var, 0.5 * test_preds["XGBoost"] + 0.5 * test_preds["LightGBM"])
            mv_ens = compute_metrics(y_val, pv_ens)
            mt_ens = compute_metrics(y_test, pt_ens)
            weather_metrics.append({"horizon_days": h, "target": var, "model": "Ensemble", "split": "validation", **mv_ens})
            weather_metrics.append({"horizon_days": h, "target": var, "model": "Ensemble", "split": "test", **mt_ens})

            # Save best individual weather predictor (or LightGBM for fast purged OOF if best is tree)
            oof_vals = np.zeros(train_mask.sum(), dtype=float)
            unique_blocks = sorted(np.unique(fold_blocks))
            for blk in unique_blocks:
                blk_idx = fold_blocks == blk
                blk_min_dt = train_dates_dt[blk_idx].min()
                blk_max_dt = train_dates_dt[blk_idx].max()
                # Purge 7 days around block boundaries
                fit_idx = (~blk_idx) & (
                    (train_dates_dt < blk_min_dt - pd.Timedelta(days=7))
                    | (train_dates_dt > blk_max_dt + pd.Timedelta(days=7))
                )
                fold_model = make_weather_candidates()[best_name]
                fold_model.fit(X_train.iloc[fit_idx.to_numpy()], y_train[fit_idx.to_numpy()])
                oof_vals[blk_idx] = clip_target(var, fold_model.predict(X_train.iloc[blk_idx]))

            pred_col = f"pred_{var}_h{h}"
            df[pred_col] = np.nan
            df.loc[train_mask, pred_col] = oof_vals
            df.loc[val_mask, pred_col] = val_preds[best_name]
            df.loc[test_mask, pred_col] = test_preds[best_name]

            with open(weather_dir / f"{var}_h{h}.pkl", "wb") as f:
                pickle.dump({"model": best_model, "model_name": best_name, "features": feats, "target": var, "horizon": h}, f)

            print(f"  Weather h={h}d {var:<24s} | Best={best_name:<16s} | Test MAE={mt['mae']:6.3f} (Pers={compute_metrics(y_test, p_test_pers)['mae']:6.3f}) | Test R2={mt['r2']:.3f}")

    wmetrics_df = pd.DataFrame(weather_metrics)
    wmetrics_df.to_csv(REPORTS_DIR / "weather_benchmark_metrics.csv", index=False)
    return df, wmetrics_df


class SequenceConditionedNet(nn.Module):
    """PyTorch LSTM or GRU over 14-day sequence fused with future-weather/spatial context."""

    def __init__(self, cell_type: str, seq_in_dim: int, cond_dim: int, hidden_dim: int = 64):
        super().__init__()
        rnn_cls = nn.LSTM if cell_type == "LSTM" else nn.GRU
        self.rnn = rnn_cls(
            input_size=seq_in_dim,
            hidden_size=hidden_dim,
            num_layers=2,
            batch_first=True,
            dropout=0.15,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_dim + cond_dim, 64),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(64, 32),
            nn.GELU(),
            nn.Linear(32, 1),
        )

    def forward(self, x_seq: torch.Tensor, x_cond: torch.Tensor) -> torch.Tensor:
        out, _ = self.rnn(x_seq)
        h_last = out[:, -1, :]
        fused = torch.cat([h_last, x_cond], dim=-1)
        return self.head(fused).squeeze(-1)


def build_sequence_lookup(master_df: pd.DataFrame) -> dict[str, tuple[pd.Series, np.ndarray]]:
    """Prebuild contiguous daily feature arrays per city for O(1) sequence slicing."""
    lookup = {}
    for loc_id, grp in master_df.groupby("location_id", sort=False):
        g = grp.sort_values("date").copy()
        g["temp_diurnal_range_c"] = g["temp_max_c"] - g["temp_min_c"]
        g["pm25_obs_flag"] = g["pm25"].notna().astype(float)
        # Forward-fill ONLY past observed PM25 values inside the sequence; never bfill future into past
        g["pm25_seq"] = g["pm25"].ffill().fillna(0.0)
        arr = g[SEQ_CHANNELS].to_numpy(dtype=np.float32)
        date_to_pos = {d: idx for idx, d in enumerate(g["date"])}
        lookup[loc_id] = (date_to_pos, arr)
    return lookup


def extract_sequences(rows_df: pd.DataFrame, seq_lookup: dict) -> np.ndarray:
    n = len(rows_df)
    seqs = np.zeros((n, SEQ_LEN, len(SEQ_CHANNELS)), dtype=np.float32)
    offsets = np.arange(SEQ_LEN - 1, -1, -1)
    for i, (loc_id, d) in enumerate(zip(rows_df["location_id"], rows_df["date"])):
        dmap, arr = seq_lookup[loc_id]
        pos = dmap[d]
        seqs[i] = arr[pos - offsets]
    return seqs


def train_pytorch_sequence_model(
    cell_type: str,
    X_seq_tr: np.ndarray,
    X_cond_tr: np.ndarray,
    y_tr: np.ndarray,
    dates_tr: np.ndarray,
    X_seq_val: np.ndarray,
    X_cond_val: np.ndarray,
    X_seq_test: np.ndarray,
    X_cond_test: np.ndarray,
    save_path: Path,
) -> tuple[np.ndarray, np.ndarray]:
    # Fit sequence & condition scalers strictly on training rows
    seq_mean = X_seq_tr.mean(axis=(0, 1), keepdims=True)
    seq_std = np.where(X_seq_tr.std(axis=(0, 1), keepdims=True) > 1e-6, X_seq_tr.std(axis=(0, 1), keepdims=True), 1.0)
    cond_mean = X_cond_tr.mean(axis=0, keepdims=True)
    cond_std = np.where(X_cond_tr.std(axis=0, keepdims=True) > 1e-6, X_cond_tr.std(axis=0, keepdims=True), 1.0)

    def scale_seq(a): return ((a - seq_mean) / seq_std).astype(np.float32)
    def scale_cond(a): return ((a - cond_mean) / cond_std).astype(np.float32)

    # Internal chronological holdout inside Train (>= 2024-05-01) so 2025 Validation stays 100% pure
    es_mask = dates_tr >= "2024-05-01"
    fit_mask = ~es_mask

    ds_fit = TensorDataset(torch.from_numpy(scale_seq(X_seq_tr[fit_mask])), torch.from_numpy(scale_cond(X_cond_tr[fit_mask])), torch.from_numpy(y_tr[fit_mask].astype(np.float32)))
    dl_fit = DataLoader(ds_fit, batch_size=512, shuffle=True)

    x_es_s = torch.from_numpy(scale_seq(X_seq_tr[es_mask]))
    x_es_c = torch.from_numpy(scale_cond(X_cond_tr[es_mask]))
    y_es = y_tr[es_mask].astype(np.float32)

    model = SequenceConditionedNet(cell_type=cell_type, seq_in_dim=X_seq_tr.shape[-1], cond_dim=X_cond_tr.shape[-1], hidden_dim=64)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=22)
    loss_fn = nn.HuberLoss(delta=15.0)

    best_loss = float("inf")
    best_state = None
    for epoch in range(22):
        model.train()
        for bs, bc, by in dl_fit:
            opt.zero_grad()
            pred = model(bs, bc)
            loss = loss_fn(pred, by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            es_pred = model(x_es_s, x_es_c).numpy()
            es_mae = float(np.mean(np.abs(y_es - np.maximum(es_pred, 0.0))))
            if es_mae < best_loss:
                best_loss = es_mae
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    with torch.no_grad():
        val_pred = np.maximum(model(torch.from_numpy(scale_seq(X_seq_val)), torch.from_numpy(scale_cond(X_cond_val))).numpy(), 0.0)
        test_pred = np.maximum(model(torch.from_numpy(scale_seq(X_seq_test)), torch.from_numpy(scale_cond(X_cond_test))).numpy(), 0.0)

    torch.save({
        "state_dict": model.state_dict(),
        "cell_type": cell_type,
        "seq_mean": seq_mean,
        "seq_std": seq_std,
        "cond_mean": cond_mean,
        "cond_std": cond_std,
    }, save_path)
    return val_pred, test_pred


def fit_convex_ensemble(val_preds_dict: dict[str, np.ndarray], y_val: np.ndarray) -> tuple[dict[str, float], np.ndarray]:
    names = list(val_preds_dict.keys())
    P = np.column_stack([val_preds_dict[n] for n in names])
    k = len(names)
    w0 = np.ones(k) / k

    def obj(w):
        pred = P @ w
        mse = np.mean((y_val - pred) ** 2)
        reg = 1.0 * np.sum((w - w0) ** 2)
        return mse + reg

    res = minimize(
        obj,
        w0,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * k,
        constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
    )
    w_opt = np.clip(res.x, 0.0, 1.0)
    w_opt = w_opt / w_opt.sum()
    weights = {n: round(float(wi), 4) for n, wi in zip(names, w_opt)}
    return weights, np.maximum(P @ w_opt, 0.0)


def run_stage2_pm25(df: pd.DataFrame, master_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    print("\n================ STAGE 2: INTEGRATED MULTI-HORIZON PM2.5 MODELS ================")
    pm_dir = MODELS_DIR / "pm25"
    pm_dir.mkdir(parents=True, exist_ok=True)
    seq_lookup = build_sequence_lookup(master_df)

    all_metrics = []
    pred_frames = []
    uncertainty_summary = {}

    for h in HORIZONS:
        print(f"\n--- Horizon h = {h} day(s) ({h*24}h) ---")
        feats, cond_cols = get_stage2_features(h, use_oracle=False)
        oracle_feats, _ = get_stage2_features(h, use_oracle=True)
        tcol = f"target_pm25_h{h}"

        # Compare all models on exact same valid rows where persistence y[t] and target y[t+h] are observed
        valid_mask = df["pm25_t0"].notna() & df[tcol].notna()
        tr_df = df[valid_mask & (df["split"] == "train")].copy()
        va_df = df[valid_mask & (df["split"] == "validation")].copy()
        te_df = df[valid_mask & (df["split"] == "test")].copy()

        y_tr = tr_df[tcol].to_numpy()
        y_va = va_df[tcol].to_numpy()
        y_te = te_df[tcol].to_numpy()

        X_tr = tr_df[feats]
        X_va = va_df[feats]
        X_te = te_df[feats]

        # Persistence baseline: predicting tomorrow/3d/7d using issue-day observed PM2.5
        pers_va = va_df["pm25_t0"].to_numpy()
        pers_te = te_df["pm25_t0"].to_numpy()
        all_metrics.append({"horizon_days": h, "model": "Persistence", "split": "validation", **compute_metrics(y_va, pers_va)})
        m_pers_te = compute_metrics(y_te, pers_te)
        all_metrics.append({"horizon_days": h, "model": "Persistence", "split": "test", **m_pers_te})

        val_model_preds = {}
        test_model_preds = {}

        # Tabular Models: LinearRegression, RandomForest, XGBoost, LightGBM
        for mname, model in make_pm25_tabular_candidates().items():
            model.fit(X_tr, y_tr)
            pv = np.maximum(model.predict(X_va), 0.0)
            pt = np.maximum(model.predict(X_te), 0.0)
            val_model_preds[mname] = pv
            test_model_preds[mname] = pt
            all_metrics.append({"horizon_days": h, "model": mname, "split": "validation", **compute_metrics(y_va, pv)})
            mt = compute_metrics(y_te, pt)
            all_metrics.append({"horizon_days": h, "model": mname, "split": "test", **mt})
            with open(pm_dir / f"{mname.lower()}_h{h}.pkl", "wb") as f:
                pickle.dump({"model": model, "features": feats, "horizon": h}, f)
            print(f"  {mname:<18s} | Test MAE={mt['mae']:6.3f} | RMSE={mt['rmse']:6.3f} | R2={mt['r2']:.3f}")

        # Sequence Models: LSTM and GRU
        X_seq_tr = extract_sequences(tr_df, seq_lookup)
        X_seq_va = extract_sequences(va_df, seq_lookup)
        X_seq_te = extract_sequences(te_df, seq_lookup)
        X_cond_tr = tr_df[cond_cols].to_numpy(dtype=np.float32)
        X_cond_va = va_df[cond_cols].to_numpy(dtype=np.float32)
        X_cond_te = te_df[cond_cols].to_numpy(dtype=np.float32)
        dates_tr = tr_df["date"].to_numpy()

        for cell in ["LSTM", "GRU"]:
            pv, pt = train_pytorch_sequence_model(
                cell, X_seq_tr, X_cond_tr, y_tr, dates_tr,
                X_seq_va, X_cond_va, X_seq_te, X_cond_te,
                pm_dir / f"{cell.lower()}_h{h}.pt",
            )
            val_model_preds[cell] = pv
            test_model_preds[cell] = pt
            all_metrics.append({"horizon_days": h, "model": cell, "split": "validation", **compute_metrics(y_va, pv)})
            mt = compute_metrics(y_te, pt)
            all_metrics.append({"horizon_days": h, "model": cell, "split": "test", **mt})
            print(f"  {cell:<18s} | Test MAE={mt['mae']:6.3f} | RMSE={mt['rmse']:6.3f} | R2={mt['r2']:.3f}")

        # Ensemble fit ONLY on 2025 Validation
        ens_weights, pv_ens = fit_convex_ensemble(val_model_preds, y_va)
        pt_ens = np.maximum(np.column_stack([test_model_preds[n] for n in ens_weights]) @ np.array(list(ens_weights.values())), 0.0)
        val_model_preds["Ensemble"] = pv_ens
        test_model_preds["Ensemble"] = pt_ens
        all_metrics.append({"horizon_days": h, "model": "Ensemble", "split": "validation", **compute_metrics(y_va, pv_ens)})
        mt_ens = compute_metrics(y_te, pt_ens)
        all_metrics.append({"horizon_days": h, "model": "Ensemble", "split": "test", **mt_ens})
        (pm_dir / f"ensemble_weights_h{h}.json").write_text(json.dumps(ens_weights, indent=2) + "\n")
        print(f"  {'Ensemble':<18s} | Test MAE={mt_ens['mae']:6.3f} | RMSE={mt_ens['rmse']:6.3f} | R2={mt_ens['r2']:.3f} | Weights={ens_weights}")
        print(f"  {'Persistence':<18s} | Test MAE={m_pers_te['mae']:6.3f} | RMSE={m_pers_te['rmse']:6.3f} | R2={m_pers_te['r2']:.3f}")

        # Ablation: XGBoost with realized target-day ERA5 weather (Retrospective Upper Bound)
        xgb_oracle = XGBRegressor(n_estimators=350, max_depth=6, learning_rate=0.04, subsample=0.8, colsample_bytree=0.8, reg_lambda=2.0, n_jobs=-1, random_state=SEED, tree_method="hist")
        xgb_oracle.fit(tr_df[oracle_feats], y_tr)
        pv_ora = np.maximum(xgb_oracle.predict(va_df[oracle_feats]), 0.0)
        pt_ora = np.maximum(xgb_oracle.predict(te_df[oracle_feats]), 0.0)
        all_metrics.append({"horizon_days": h, "model": "XGBoost_ERA5_Oracle_Ablation", "split": "validation", **compute_metrics(y_va, pv_ora)})
        mt_ora = compute_metrics(y_te, pt_ora)
        all_metrics.append({"horizon_days": h, "model": "XGBoost_ERA5_Oracle_Ablation", "split": "test", **mt_ora})
        print(f"  {'XGBoost (ERA5 Ora)':<18s} | Test MAE={mt_ora['mae']:6.3f} | RMSE={mt_ora['rmse']:6.3f} | R2={mt_ora['r2']:.3f}")

        # Empirical conformal prediction intervals on 2025 Validation residuals for Ensemble
        val_res = y_va - pv_ens
        abs_res = np.abs(val_res)
        uncertainty_summary[f"h{h}"] = {
            "val_residual_q10": round(float(np.quantile(val_res, 0.10)), 2),
            "val_residual_q90": round(float(np.quantile(val_res, 0.90)), 2),
            "conformal_80pct_halfwidth": round(float(np.quantile(abs_res, 0.80)), 2),
            "conformal_90pct_halfwidth": round(float(np.quantile(abs_res, 0.90)), 2),
            "ensemble_weights": ens_weights,
        }

        # Store test & validation predictions for city-by-city evaluation & dashboard
        for sp_name, sub_df, y_vec, p_pers, p_dict in [
            ("validation", va_df, y_va, pers_va, val_model_preds),
            ("test", te_df, y_te, pers_te, test_model_preds),
        ]:
            out = sub_df[["location_id", "city", "subregion", "date", f"target_date_h{h}"]].rename(columns={f"target_date_h{h}": "target_date"}).copy()
            out["split"] = sp_name
            out["horizon_days"] = h
            out["actual_pm25"] = y_vec
            out["pred_Persistence"] = p_pers
            for mname, pvec in p_dict.items():
                out[f"pred_{mname}"] = pvec
            pred_frames.append(out)

    (pm_dir / "uncertainty_calibration.json").write_text(json.dumps(uncertainty_summary, indent=2) + "\n")
    metrics_df = pd.DataFrame(all_metrics)
    metrics_df.to_csv(REPORTS_DIR / "pm25_benchmark_metrics.csv", index=False)
    preds_df = pd.concat(pred_frames, ignore_index=True)
    preds_df.to_parquet(DATA_DIR / "pm25_predictions_val_test.parquet", index=False)
    return metrics_df, preds_df


def main():
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(MODELING_PATH)
    master_df = pd.read_parquet(MASTER_PATH)

    df_with_weather, _ = run_stage1_weather(df)
    df_with_weather.to_parquet(DATA_DIR / "punjab_multihorizon_with_stage1_weather.parquet", index=False)

    run_stage2_pm25(df_with_weather, master_df)
    print("\nPhase 7 Training Complete!")


if __name__ == "__main__":
    main()
