"""AQI calculation helpers for PM2.5 using:
1. Official US EPA Revised 2024 AQI Breakpoints (40 CFR Part 58, effective May 6, 2024)
2. Legacy 2012 US EPA / Punjab EPD Dashboard Breakpoints (commonly shown on regional portals)
3. Pakistan / Punjab PEQS 24-hour ambient PM2.5 standard (35 ug/m3) & WHO 2021 guideline (15 ug/m3)
"""

# Official US EPA Revised 2024 PM2.5 Breakpoints (EPA-454/B-24-002, effective May 6, 2024)
US_EPA_2024_PM25_BREAKPOINTS = [
    (0.0, 9.0, 0, 50, "Good", "#00E400", "Satisfactory air quality with minimal risk."),
    (9.1, 35.4, 51, 100, "Moderate", "#FFFF00", "Acceptable; unusually sensitive people should consider reducing prolonged outdoor exertion."),
    (35.5, 55.4, 101, 150, "Unhealthy for Sensitive Groups", "#FF7E00", "Children, older adults, and people with asthma or heart disease should reduce outdoor exertion."),
    (55.5, 125.4, 151, 200, "Unhealthy", "#FF0000", "General public may experience health effects; sensitive groups face more serious risks."),
    (125.5, 225.4, 201, 300, "Very Unhealthy", "#8F3F97", "Health alert: everyone should avoid prolonged outdoor exertion."),
    (225.5, 325.4, 301, 500, "Hazardous", "#7E0023", "Health warning of emergency conditions; remain indoors with filtration if possible."),
]

# Legacy 2012 US EPA / Regional Punjab EPD Breakpoints
LEGACY_2012_PM25_BREAKPOINTS = [
    (0.0, 12.0, 0, 50, "Good"),
    (12.1, 35.4, 51, 100, "Moderate"),
    (35.5, 55.4, 101, 150, "Unhealthy for Sensitive Groups"),
    (55.5, 150.4, 151, 200, "Unhealthy"),
    (150.5, 250.4, 201, 300, "Very Unhealthy"),
    (250.5, 350.4, 301, 400, "Hazardous"),
    (350.5, 500.4, 401, 500, "Hazardous"),
]

PAK_EPA_24H_LIMIT_UG_M3 = 35.0
WHO_2021_24H_GUIDELINE_UG_M3 = 15.0


def _interpolate_aqi(c_trunc: float, table: list[tuple]) -> tuple[int, str, str, str]:
    for row in table:
        c_low, c_high, i_low, i_high, cat = row[:5]
        color = row[5] if len(row) > 5 else "#7E0023"
        advisory = row[6] if len(row) > 6 else ""
        if c_low <= c_trunc <= c_high:
            aqi = int(round(((i_high - i_low) / (c_high - c_low)) * (c_trunc - c_low) + i_low))
            return aqi, cat, color, advisory
    # Beyond AQI (> upper table bound) using top bracket slope
    c_low, c_high, i_low, i_high = table[-1][:4]
    slope = (i_high - i_low) / (c_high - c_low)
    aqi = int(round(i_high + (c_trunc - c_high) * slope))
    return aqi, "Hazardous (Beyond AQI)", "#4C0013", "Extreme emergency air pollution (>500 Beyond AQI); remain strictly indoors."


def pm25_to_us_epa_aqi(pm25_ug_m3: float) -> dict:
    """Truncate 24h PM2.5 to 0.1 ug/m3 per EPA-454/B-24-002 and compute US EPA 2024 + Legacy AQI."""
    if pm25_ug_m3 is None:
        return {"aqi": None, "category": "Unknown", "color": "#808080", "advisory": ""}
    c = max(0.0, float(int(pm25_ug_m3 * 10.0)) / 10.0)
    aqi_2024, cat_2024, color, advisory = _interpolate_aqi(c, US_EPA_2024_PM25_BREAKPOINTS)
    aqi_legacy, cat_legacy, _, _ = _interpolate_aqi(c, LEGACY_2012_PM25_BREAKPOINTS)
    return {
        "aqi": aqi_2024,
        "category": cat_2024,
        "color": color,
        "advisory": advisory,
        "aqi_legacy_2012_punjab_portal": aqi_legacy,
        "category_legacy_2012": cat_legacy,
        "pak_peqs_ratio": round(float(pm25_ug_m3) / PAK_EPA_24H_LIMIT_UG_M3, 2),
        "who_ratio": round(float(pm25_ug_m3) / WHO_2021_24H_GUIDELINE_UG_M3, 2),
    }
