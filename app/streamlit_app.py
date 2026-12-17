"""Phase 9: Integrated Multi-Horizon Weather & PM2.5 Forecasting Dashboard (Punjab, Pakistan).

Launch with:
    .venv/bin/streamlit run app/streamlit_app.py
"""
from pathlib import Path
import importlib
import json
import sys
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from aqi_utils import pm25_to_us_epa_aqi
import live_forecast as _lf
if not hasattr(_lf, "_fetch_metno_nasa_power_panel"):
    _lf = importlib.reload(_lf)
from live_forecast import fetch_live_gfs_with_past14, get_seasonal_pm25_baselines, predict_live_all_cities

DATA_DIR = PROJECT_ROOT / "data" / "processed"
REPORTS_DIR = PROJECT_ROOT / "reports"
MODELS_DIR = PROJECT_ROOT / "models" / "pm25"
MODELS_V2_DIR = PROJECT_ROOT / "models" / "v2" / "pm25"

st.set_page_config(
    page_title="Punjab Multi-Horizon Weather & PM2.5 Forecasting",
    page_icon="🌫️",
    layout="wide",
)


@st.cache_data(ttl=3600)
def load_static_datasets():
    cities = pd.read_csv(DATA_DIR / "punjab_cities_reference.csv")
    master = pd.read_parquet(DATA_DIR / "punjab_daily_master.parquet")
    v2_preds_path = DATA_DIR / "v2_pm25_predictions_val_test.parquet"
    preds = pd.read_parquet(v2_preds_path if v2_preds_path.exists() else DATA_DIR / "pm25_predictions_val_test.parquet")
    if "pred_V2_Ensemble" in preds.columns and "pred_Ensemble" not in preds.columns:
        preds["pred_Ensemble"] = preds["pred_V2_Ensemble"]
    pm_metrics = pd.read_csv(REPORTS_DIR / "pm25_benchmark_metrics.csv")
    v2_metrics_path = REPORTS_DIR / "v2_pm25_benchmark_metrics.csv"
    v2_metrics = pd.read_csv(v2_metrics_path) if v2_metrics_path.exists() else pd.DataFrame()
    w_metrics = pd.read_csv(REPORTS_DIR / "weather_test_summary.csv")
    v2_city_path = REPORTS_DIR / "v2_city_test_metrics.csv"
    city_test = pd.read_csv(v2_city_path if v2_city_path.exists() else REPORTS_DIR / "city_test_metrics_by_horizon.csv")
    season_test = pd.read_csv(REPORTS_DIR / "seasonal_test_metrics.csv")
    openaq_comp = pd.read_csv(DATA_DIR / "lahore_wb_vs_openaq.csv")
    openaq_audit = json.loads((REPORTS_DIR / "phase4_openaq_audit.json").read_text())
    unc_v2 = MODELS_V2_DIR / "uncertainty_v2.json"
    uncertainty = json.loads((unc_v2 if unc_v2.exists() else MODELS_DIR / "uncertainty_calibration.json").read_text())
    gfs_cached = pd.read_csv(DATA_DIR / "punjab_gfs_forecast_daily.csv")
    return (
        cities,
        master,
        preds,
        pm_metrics,
        v2_metrics,
        w_metrics,
        city_test,
        season_test,
        openaq_comp,
        openaq_audit,
        uncertainty,
        gfs_cached,
    )


@st.cache_data(ttl=21600)
def get_live_gfs_panel():
    return fetch_live_gfs_with_past14()


def aqi_badge_html(pm_val: float) -> str:
    info = pm25_to_us_epa_aqi(pm_val)
    text_color = "#111" if info["aqi"] <= 100 else "#fff"
    return (
        f"<div style='background:{info['color']}; color:{text_color}; padding:8px 12px; "
        f"border-radius:8px; font-weight:700; text-align:center;'>"
        f"US EPA AQI {info['aqi']} — {info['category']}</div>"
    )


def main():
    (
        cities_df,
        master_df,
        preds_df,
        pm_metrics,
        v2_metrics,
        w_metrics,
        city_test,
        season_test,
        openaq_comp,
        openaq_audit,
        uncertainty,
        _,
    ) = load_static_datasets()

    st.title("Punjab Multi-Horizon Weather & PM2.5 Air Quality Forecasting")
    st.caption(
        "Integrated 24-hour, 3-day, and 7-day meteorological & particulate forecasting framework "
        "across 20 major cities in Punjab, Pakistan | AQI Standard: Revised US EPA 2024 PM2.5 Index + Pak-EPA PEQS (35 ug/m3)"
    )

    with st.sidebar:
        st.header("Forecast Controls")
        mode = st.radio(
            "Operating Mode",
            [
                "Live NOAA GFS Operational Forecast",
                "2026 Held-Out Test Backtest Replay",
            ],
        )
        city_list = cities_df["city_display"].tolist()
        selected_city = st.selectbox("Focus City", city_list, index=0)
        horizon_choice = st.radio("Map Forecast Horizon", [1, 3, 7], format_func=lambda h: f"{h*24} Hours (+{h}d)")

        custom_pm25_dict = None
        if mode == "Live NOAA GFS Operational Forecast":
            st.markdown("---")
            st.subheader("Optional Local PM2.5 Input")
            st.caption(
                "World Bank PM2.5 coverage ends Aug 2026. By default, live forecasts initialize from each city's "
                "historical seasonal PM2.5 baseline; optionally supply a current sensor observation for the selected city."
            )
            use_custom = st.checkbox(f"Override today's PM2.5 for {selected_city}", value=False)
            if use_custom:
                custom_val = st.number_input("Recent daily PM2.5 (ug/m3)", min_value=0.0, max_value=800.0, value=145.0, step=5.0)
                custom_pm25_dict = {selected_city: [custom_val] * 7}

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "🗺️ Punjab Forecast Map & City Outlook",
            "📈 Historical & Forecast Trends",
            "🤖 Multi-Horizon ML Benchmarks",
            "📡 OpenAQ Ground Validation & Methodology",
        ]
    )

    if mode == "Live NOAA GFS Operational Forecast":
        with st.spinner("Fetching live NOAA GFS 0.25-deg meteorology and computing multi-horizon PM2.5 ensemble..."):
            try:
                gfs_panel = get_live_gfs_panel()
                latest_issue = str(pd.Timestamp.now(tz="Asia/Karachi").strftime("%Y-%m-%d"))
                if latest_issue not in set(gfs_panel["date"]):
                    latest_issue = sorted(gfs_panel["date"].unique())[14]
                live_df = predict_live_all_cities(gfs_panel, custom_recent_pm25_by_city=custom_pm25_dict, issue_date_str=latest_issue)
            except Exception as exc:
                st.error(f"Live GFS fetch failed ({exc}). Switch to Backtest Replay mode in the sidebar.")
                live_df = pd.DataFrame()

        map_sub = live_df[live_df["horizon_days"] == horizon_choice].copy() if len(live_df) > 0 else pd.DataFrame()
        city_forecasts = live_df[live_df["city"] == selected_city].sort_values("horizon_days") if len(live_df) > 0 else pd.DataFrame()
    else:
        test_only = preds_df[preds_df["split"] == "test"].copy()
        avail_dates = sorted(test_only["date"].unique())
        issue_date = st.sidebar.select_slider("Issue Date (2026 Held-Out Test)", options=avail_dates, value=avail_dates[min(45, len(avail_dates) - 1)])
        sub_issue = test_only[test_only["date"] == issue_date].merge(
            cities_df[["city_display", "latitude", "longitude"]].rename(columns={"city_display": "city"}),
            on="city",
            how="left",
        )
        # Attach ERA5 weather on target date
        w_cols = ["city", "date", "temp_mean_c", "rh_mean_pct", "rain_sum_mm", "wind_speed_mean_ms", "pressure_msl_mean_hpa"]
        sub_issue = sub_issue.merge(
            master_df[w_cols].rename(columns={"date": "target_date"}),
            on=["city", "target_date"],
            how="left",
        )
        sub_issue["pred_pm25_ug_m3"] = sub_issue["pred_Ensemble"].round(1)
        sub_issue["ci80_low"] = sub_issue.apply(lambda r: round(max(0.0, r["pred_Ensemble"] - uncertainty[f"h{int(r['horizon_days'])}"]['conformal_80pct_halfwidth']), 1), axis=1)
        sub_issue["ci80_high"] = sub_issue.apply(lambda r: round(r["pred_Ensemble"] + uncertainty[f"h{int(r['horizon_days'])}"]['conformal_80pct_halfwidth'], 1), axis=1)
        sub_issue["aqi"] = sub_issue["pred_pm25_ug_m3"].map(lambda v: pm25_to_us_epa_aqi(v)["aqi"])
        sub_issue["aqi_category"] = sub_issue["pred_pm25_ug_m3"].map(lambda v: pm25_to_us_epa_aqi(v)["category"])
        sub_issue["gfs_temp_c"] = sub_issue["temp_mean_c"].round(1)
        sub_issue["gfs_rh_pct"] = sub_issue["rh_mean_pct"].round(1)
        sub_issue["gfs_rain_mm"] = sub_issue["rain_sum_mm"].round(2)
        sub_issue["gfs_wind_kmh"] = (sub_issue["wind_speed_mean_ms"] * 3.6).round(1)
        sub_issue["gfs_pressure_hpa"] = sub_issue["pressure_msl_mean_hpa"].round(1)
        map_sub = sub_issue[sub_issue["horizon_days"] == horizon_choice].copy()
        city_forecasts = sub_issue[sub_issue["city"] == selected_city].sort_values("horizon_days")

    with tab1:
        if len(city_forecasts) > 0:
            st.subheader(f"{selected_city} — Multi-Horizon Forecast Outlook ({mode})")
            first_row = city_forecasts.iloc[0]
            if mode == "Live NOAA GFS Operational Forecast":
                base_pm_disp = f"{first_row['baseline_pm25_t0']:.1f} ug/m3 ({first_row['pm25_input_source']})"
                issue_str = first_row["issue_date"]
                met_src = first_row.get("meteorology_source", "NOAA GFS 0.25-deg")
                info_line = f"**Issue Date:** {issue_str} | **Latest Input PM2.5:** {base_pm_disp} | **Weather Feed:** {met_src}"
            else:
                issue_str = first_row["date"]
                hist_issue = master_df[(master_df["city"] == selected_city) & (master_df["date"] == issue_str)]
                base_val = float(hist_issue["pm25"].iloc[0]) if len(hist_issue) > 0 and pd.notna(hist_issue["pm25"].iloc[0]) else np.nan
                base_pm_disp = f"{base_val:.1f} ug/m3 (Observed WB Archive)" if pd.notna(base_val) else "N/A"
                info_line = f"**Issue Date:** {issue_str} | **Latest Input PM2.5:** {base_pm_disp}"
            st.info(info_line)

            cols = st.columns(3)
            for idx, (_, row) in enumerate(city_forecasts.iterrows()):
                h = int(row["horizon_days"])
                with cols[idx]:
                    st.markdown(f"#### +{h*24}h ({h}-Day) — {row['target_date']}")
                    st.metric(
                        "Predicted PM2.5",
                        f"{row['pred_pm25_ug_m3']:.1f} ug/m3",
                        delta=f"80% CI: [{row['ci80_low']:.1f}, {row['ci80_high']:.1f}]",
                    )
                    if mode == "2026 Held-Out Test Backtest Replay" and pd.notna(row.get("actual_pm25")):
                        st.caption(f"Observed World Bank Target: **{row['actual_pm25']:.1f} ug/m3**")
                    st.markdown(aqi_badge_html(row["pred_pm25_ug_m3"]), unsafe_allow_html=True)
                    st.write(
                        f"🌡️ **{row['gfs_temp_c']}°C** | 💧 **{row['gfs_rh_pct']}%** | "
                        f"🌧️ **{row['gfs_rain_mm']} mm** | 💨 **{row['gfs_wind_kmh']} km/h** | ⏲️ **{row['gfs_pressure_hpa']} hPa**"
                    )

            # Multi-horizon uncertainty cone chart
            fig_cone = go.Figure()
            fig_cone.add_trace(
                go.Scatter(
                    x=pd.concat([city_forecasts["target_date"], city_forecasts["target_date"].iloc[::-1]]),
                    y=pd.concat([city_forecasts["ci80_high"], city_forecasts["ci80_low"].iloc[::-1]]),
                    fill="toself",
                    fillcolor="rgba(255, 126, 0, 0.18)",
                    line=dict(color="rgba(255,255,255,0)"),
                    name="80% Uncertainty Band",
                )
            )
            fig_cone.add_trace(
                go.Scatter(
                    x=city_forecasts["target_date"],
                    y=city_forecasts["pred_pm25_ug_m3"],
                    mode="lines+markers",
                    line=dict(color="#d62728", width=3),
                    name="Ensemble PM2.5 Forecast",
                )
            )
            if mode == "2026 Held-Out Test Backtest Replay" and city_forecasts["actual_pm25"].notna().any():
                fig_cone.add_trace(
                    go.Scatter(
                        x=city_forecasts["target_date"],
                        y=city_forecasts["actual_pm25"],
                        mode="markers+lines",
                        line=dict(color="#1f77b4", dash="dot"),
                        name="Observed Actual PM2.5",
                    )
                )
            fig_cone.update_layout(
                title=f"{selected_city}: +24h / +3d / +7d PM2.5 Trajectory & 80% Conformal Uncertainty",
                yaxis_title="PM2.5 (ug/m3)",
                height=310,
                margin=dict(t=40, b=20),
            )
            st.plotly_chart(fig_cone, width="stretch")

        st.markdown("---")
        col_map, col_tbl = st.columns([1.3, 1.0])
        with col_map:
            st.subheader(f"Punjab Spatial Map (+{horizon_choice*24}h PM2.5 Forecast)")
            if len(map_sub) > 0:
                fig_map = px.scatter_map(
                    map_sub,
                    lat="latitude",
                    lon="longitude",
                    color="pred_pm25_ug_m3",
                    size="pred_pm25_ug_m3",
                    hover_name="city",
                    hover_data={
                        "pred_pm25_ug_m3": ":.1f",
                        "aqi": True,
                        "aqi_category": True,
                        "gfs_temp_c": ":.1f",
                        "gfs_rh_pct": ":.1f",
                        "gfs_wind_kmh": ":.1f",
                        "latitude": False,
                        "longitude": False,
                    },
                    color_continuous_scale="YlOrRd",
                    zoom=5.7,
                    center={"lat": 31.1, "lon": 72.6},
                    map_style="carto-positron",
                    height=520,
                )
                st.plotly_chart(fig_map, width="stretch")
        with col_tbl:
            st.subheader(f"20-City Forecast Summary (+{horizon_choice*24}h)")
            if len(map_sub) > 0:
                disp_cols = ["city", "pred_pm25_ug_m3", "aqi", "aqi_category", "gfs_temp_c", "gfs_rh_pct", "gfs_rain_mm", "gfs_wind_kmh"]
                st.dataframe(map_sub[disp_cols].sort_values("pred_pm25_ug_m3", ascending=False), width="stretch", height=520)

    with tab2:
        st.subheader(f"{selected_city} — Long-Term Daily PM2.5 & Weather Dynamics (2018–2026)")
        cmaster = master_df[master_df["city"] == selected_city].sort_values("date").copy()
        cmaster_recent = cmaster[cmaster["date"] >= "2024-01-01"]
        fig_ts = px.line(
            cmaster_recent,
            x="date",
            y="pm25",
            title=f"{selected_city}: Daily PM2.5 Concentration (2024–Aug 2026, World Bank Modeled)",
            labels={"pm25": "PM2.5 (ug/m3)", "date": "Date"},
        )
        fig_ts.add_hline(y=35.0, line_dash="dash", line_color="orange", annotation_text="Pak-EPA PEQS 24h (35 ug/m3)")
        st.plotly_chart(fig_ts, width="stretch")

        w_var = st.selectbox(
            "Inspect Meteorological Driver",
            ["temp_mean_c", "rh_mean_pct", "wind_speed_mean_ms", "pressure_msl_mean_hpa", "rain_sum_mm"],
        )
        fig_w = px.line(cmaster_recent, x="date", y=w_var, title=f"{selected_city}: Historical ERA5 {w_var}")
        st.plotly_chart(fig_w, width="stretch")

    with tab3:
        st.subheader("Held-Out 2026 Test Performance Across Models & V1 vs V2 Upgrade")
        if len(v2_metrics) > 0:
            v2_champ = v2_metrics[(v2_metrics["split"] == "test") & (v2_metrics["regime"] == "v2_Archived_GFS_Weighted") & (v2_metrics["model"] == "Ensemble")].copy()
            v1_champ = pm_metrics[(pm_metrics["split"] == "test") & (pm_metrics["model"] == "Ensemble")].copy()
            pers_ref = pm_metrics[(pm_metrics["split"] == "test") & (pm_metrics["model"] == "Persistence")].copy()
            comp_rows = []
            for h in [1, 3, 7]:
                r_p = pers_ref[pers_ref["horizon_days"] == h].iloc[0]
                r_1 = v1_champ[v1_champ["horizon_days"] == h].iloc[0]
                r_2 = v2_champ[v2_champ["horizon_days"] == h].iloc[0]
                comp_rows.append({
                    "Horizon": f"+{h}d ({h*24}h)",
                    "Persistence RMSE / R2": f"{r_p['rmse']:.2f} / {r_p['r2']:.3f}",
                    "V1 Baseline Ensemble RMSE / R2": f"{r_1['rmse']:.2f} / {r_1['r2']:.3f}",
                    "V2 GFS-Coupled Ensemble RMSE / R2": f"{r_2['rmse']:.2f} / {r_2['r2']:.3f}",
                    "V2 RMSE Gain vs Persistence": f"{(1 - r_2['rmse']/r_p['rmse'])*100:+.1f}%",
                    "V2 R2 Gain vs V1": f"{r_2['r2'] - r_1['r2']:+.4f}",
                })
            st.markdown("**V1 -> V2 Accuracy Progression (2026 Held-Out Test, 20 Cities)**")
            st.dataframe(pd.DataFrame(comp_rows), width="stretch")

        test_pm = v2_metrics[(v2_metrics["split"] == "test") & (v2_metrics["regime"] == "v2_Archived_GFS_Weighted")].copy() if len(v2_metrics) > 0 else pm_metrics[pm_metrics["split"] == "test"].copy()
        fig_bench = px.bar(
            test_pm,
            x="model",
            y="rmse",
            color=test_pm["horizon_days"].astype(str) + "d Horizon",
            barmode="group",
            title="Held-Out 2026 Test RMSE by Model Family and Forecast Horizon (Lower is Better)",
            labels={"rmse": "RMSE (ug/m3)", "model": "Model"},
        )
        st.plotly_chart(fig_bench, width="stretch")

        col_b1, col_b2 = st.columns(2)
        with col_b1:
            st.markdown("**V2 PM2.5 Test Metrics Table (2026 Held-Out Test, 20 Cities)**")
            st.dataframe(test_pm[["horizon_days", "model", "n", "mae", "rmse", "r2", "pearson_r"]], width="stretch")
        with col_b2:
            st.markdown("**Stage-1 Weather Test Summary vs Persistence Baseline**")
            st.dataframe(w_metrics[["horizon_days", "target", "val_selected_model", "mae", "rmse", "r2", "rmse_skill_vs_persistence_pct"]], width="stretch")

        st.markdown("**Per-City Test Performance (V2 Ensemble vs Persistence)**")
        h_filt = st.selectbox("Filter City Metrics by Horizon", [1, 3, 7], key="city_h_filt")
        st.dataframe(city_test[city_test["horizon_days"] == h_filt], width="stretch")

    with tab4:
        st.subheader("Independent Lahore Ground Validation (OpenAQ US Diplomatic Post vs World Bank)")
        st.warning(openaq_audit["coverage_limitation_disclosure"])
        oaq = openaq_audit["wb_modeled_vs_openaq_lahore"]
        mcols = st.columns(4)
        mcols[0].metric("Overlapping Days (2019–2025)", oaq["overlapping_complete_days"])
        mcols[1].metric("OpenAQ Measured Mean", f"{oaq['openaq_mean_ug_m3']} ug/m3")
        mcols[2].metric("World Bank Modeled Mean", f"{oaq['wb_target_mean' if 'wb_target_mean' in oaq else 'wb_modeled_mean_ug_m3']} ug/m3")
        mcols[3].metric("Mean Underprediction Bias", f"{oaq['bias_wb_minus_openaq']} ug/m3")

        fig_oaq = go.Figure()
        oaq_recent = openaq_comp[openaq_comp["date"] >= "2023-01-01"]
        fig_oaq.add_trace(go.Scatter(x=oaq_recent["date"], y=oaq_recent["openaq_pm25_mean"], name="OpenAQ Ground Monitor (Lahore)", line=dict(color="crimson")))
        fig_oaq.add_trace(go.Scatter(x=oaq_recent["date"], y=oaq_recent["wb_modeled_pm25"], name="World Bank Modeled Estimate", line=dict(color="royalblue")))
        fig_oaq.update_layout(title="Lahore: Reference Ground Monitor vs Gridded World Bank PM2.5 (2023–2025)", yaxis_title="PM2.5 (ug/m3)")
        st.plotly_chart(fig_oaq, width="stretch")


if __name__ == "__main__":
    main()
