import os
import math
import sqlite3
import json
from datetime import datetime
import folium
import numpy as np
import pandas as pd
import requests
import streamlit as st
import streamlit.components.v1 as components
from streamlit_folium import st_folium

st.set_page_config(page_title="JalDrishti - Urban Lake Monitor", layout="wide")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
BOUNDARY_FILES = {
    "Durgam Cheruvu": os.path.join(BASE_DIR, "durgam_boundary.geojson"),
    "Hussain Sagar": os.path.join(BASE_DIR, "hussain_sagar_boundary.geojson"),
    "Osman Sagar": os.path.join(BASE_DIR, "osman_sagar_boundary.geojson"),
}
DB_PATH = os.path.join(BASE_DIR, "reports.db")
PHOTOS_DIR = os.path.join(BASE_DIR, "report_photos")

os.makedirs(PHOTOS_DIR, exist_ok=True)

# --- RISK MODEL SETTINGS ---
# Overall risk R = 0.30*S + 0.25*T + 0.20*W + 0.25*C   (each component is 0-100)
RISK_WEIGHTS = {"S": 0.30, "T": 0.25, "W": 0.20, "C": 0.25}
# Citizen-report risk (C) reaches 100 when the weighted report count reaches this value.
# A verified report counts 1.0 and a pending report counts 0.25.
REPORT_SATURATION = 4
PENDING_WEIGHT = 0.25
# A report must be within this multiple of the lake's reference radius to be accepted.
MAX_REPORT_DISTANCE_FACTOR = 2.5
UNASSIGNED_LAKE = "Unassigned (legacy)"

# --- MULTI-LAKE REGISTRY ---
LAKES = {
    "Durgam Cheruvu (Live Pilot - Sentinel-2)": {
        "short_name": "Durgam Cheruvu",
        "coords": [17.4311, 78.3866],
        "zoom": 15,
        "radius": 380,
        "zone": "GHMC West Zone (Serilingampally)",
        "agency": "GHMC Lake Protection Force",
        "data_mode": "Real Sentinel-2 NDWI + Digital Twin IoT + SQLite",
        "sat_csv": "sentinel2_durgam_cheruvu.csv",
        "ndwi_img": "durgam_ndwi.png",
        "peak_area_ha": 29.94,
        "current_area_ha": 24.40,
        "default_t": 18,
        "default_w": 12,
        "sample_lat": 17.4315,
        "sample_lon": 78.3880,
        "fallback_sat": {
            "Year": ["2018", "2020", "2022", "2024", "2026"],
            "Scene_Date": ["2018-03-05", "2020-03-29", "2022-04-28", "2024-04-27", "2026-04-29"],
            "Cloud_Cover_Pct": [0.01, 0.06, 0.0, 0.0, 0.0],
            "Water_Pixels_10m": [2537, 2986, 2994, 2907, 2440],
            "Water_Spread_Ha": [25.37, 29.86, 29.94, 29.07, 24.40],
            "Mean_Water_NDWI": [0.22, 0.24, 0.24, 0.23, 0.21],
        },
    },
    "Hussain Sagar (City Expansion Demo)": {
        "short_name": "Hussain Sagar",
        "coords": [17.4237, 78.4740],
        "zoom": 13,
        "radius": 1100,
        "zone": "GHMC Central Zone (Khairatabad / Tank Bund)",
        "agency": "HMDA / GHMC Lake Division",
        "data_mode": "Scalability Demo Node (Historical Baseline + Digital Twin IoT)",
        "sat_csv": "sentinel2_hussain_sagar.csv",
        "ndwi_img": "hussain_sagar_ndwi.png",
        "peak_area_ha": 440.00,
        "current_area_ha": 398.20,
        "default_t": 54,
        "default_w": 28,
        "sample_lat": 17.4250,
        "sample_lon": 78.4765,
        "fallback_sat": {
            "Year": ["2018", "2020", "2022", "2024", "2026"],
            "Scene_Date": ["2018-03-05", "2020-03-29", "2022-04-28", "2024-04-27", "2026-04-29"],
            "Cloud_Cover_Pct": [0.10, 0.05, 0.02, 0.0, 0.0],
            "Water_Pixels_10m": [43800, 44000, 42950, 41200, 39820],
            "Water_Spread_Ha": [438.00, 440.00, 429.50, 412.00, 398.20],
            "Mean_Water_NDWI": [0.19, 0.21, 0.20, 0.18, 0.17],
        },
    },
    "Osman Sagar (Reservoir Expansion Demo)": {
        "short_name": "Osman Sagar",
        "coords": [17.3747, 78.2878],
        "zoom": 12,
        "radius": 2400,
        "zone": "HMWSSB / Gandipet Catchment",
        "agency": "HMWSSB Catchment Protection Cell",
        "data_mode": "Scalability Demo Node (Catchment Baseline + Digital Twin IoT)",
        "sat_csv": "sentinel2_osman_sagar.csv",
        "ndwi_img": "osman_sagar_ndwi.png",
        "peak_area_ha": 2478.60,
        "current_area_ha": 2290.50,
        "default_t": 22,
        "default_w": 19,
        "sample_lat": 17.3760,
        "sample_lon": 78.2910,
        "fallback_sat": {
            "Year": ["2018", "2020", "2022", "2024", "2026"],
            "Scene_Date": ["2018-03-05", "2020-03-29", "2022-04-28", "2024-04-27", "2026-04-29"],
            "Cloud_Cover_Pct": [0.02, 0.04, 0.01, 0.0, 0.0],
            "Water_Pixels_10m": [241200, 247860, 245100, 236800, 229050],
            "Water_Spread_Ha": [2412.00, 2478.60, 2451.00, 2368.00, 2290.50],
            "Mean_Water_NDWI": [0.27, 0.29, 0.28, 0.26, 0.25],
        },
    },
}


def distance_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in metres between two lat/lon points."""
    r = 6371000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dphi = p2 - p1
    dlmb = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dlmb / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def lake_for_point(lat: float, lon: float):
    """Return the short name of the lake a point belongs to, or None if it is far from all of them."""
    best_name, best_ratio = None, None
    for info in LAKES.values():
        d = distance_m(lat, lon, info["coords"][0], info["coords"][1])
        ratio = d / info["radius"]
        if ratio <= MAX_REPORT_DISTANCE_FACTOR and (best_ratio is None or ratio < best_ratio):
            best_name, best_ratio = info["short_name"], ratio
    return best_name


def init_db():
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS citizen_reports (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            time_str TEXT NOT NULL,
            category TEXT NOT NULL,
            description TEXT NOT NULL,
            lat REAL NOT NULL,
            lon REAL NOT NULL,
            status TEXT NOT NULL,
            photo_path TEXT,
            lake TEXT
        )
        """
    )

    # Migration: older databases have no lake column. Add it and tag each old report
    # with the lake it is located at, so reports no longer leak across lakes.
    columns = [row[1] for row in cur.execute("PRAGMA table_info(citizen_reports)").fetchall()]
    if "lake" not in columns:
        cur.execute("ALTER TABLE citizen_reports ADD COLUMN lake TEXT")
    for report_id, rlat, rlon in cur.execute(
        "SELECT id, lat, lon FROM citizen_reports WHERE lake IS NULL OR lake = ''"
    ).fetchall():
        cur.execute(
            "UPDATE citizen_reports SET lake = ? WHERE id = ?",
            (lake_for_point(rlat, rlon) or UNASSIGNED_LAKE, report_id),
        )

    count = cur.execute("SELECT COUNT(*) FROM citizen_reports").fetchone()[0]
    if count == 0:
        seed_rows = [
            (
                "2026-12-09 09:15",
                "Waste Disposal",
                "Plastic waste accumulation near northern shoreline",
                17.4328,
                78.3872,
                "Verified",
                "",
                "Durgam Cheruvu",
            ),
            (
                "2026-12-10 07:40",
                "Suspected Pollution",
                "Foaming and murky runoff near inlet",
                17.4295,
                78.3855,
                "Pending Review",
                "",
                "Durgam Cheruvu",
            ),
        ]
        cur.executemany(
            """
            INSERT INTO citizen_reports
            (time_str, category, description, lat, lon, status, photo_path, lake)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            seed_rows,
        )
    conn.commit()
    conn.close()


def fetch_reports() -> pd.DataFrame:
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql_query(
        """
        SELECT id, time_str AS Time, lake AS Lake, category AS Category, description AS Description,
               lat AS Lat, lon AS Lon, status AS Status, photo_path AS Photo
        FROM citizen_reports
        ORDER BY id DESC
        """,
        conn,
    )
    conn.close()
    return df


def insert_report(lake_name: str, category: str, description: str, lat: float, lon: float, status: str, photo_path: str):
    time_str = datetime.now().strftime("%Y-%m-%d %H:%M")
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute(
        """
        INSERT INTO citizen_reports
        (time_str, category, description, lat, lon, status, photo_path, lake)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (time_str, category, description, lat, lon, status, photo_path, lake_name),
    )
    conn.commit()
    conn.close()


def build_esp32_telemetry(profile: str, sensor_offset: float):
    timestamps = ["06:00", "07:00", "08:00", "09:00", "10:00", "11:00"]
    rng = np.random.default_rng(101)

    if profile == "Steady Baseline":
        base_level = np.array([2.42, 2.42, 2.41, 2.41, 2.40, 2.40])
        base_turb = np.array([13.5, 14.2, 15.0, 15.8, 16.2, 15.6])
    elif profile == "Runoff Turbidity Spike":
        base_level = np.array([2.42, 2.43, 2.46, 2.48, 2.47, 2.45])
        base_turb = np.array([15.0, 22.4, 48.6, 76.2, 68.5, 59.0])
    else:  # Sudden Water Drop + Contamination
        base_level = np.array([2.40, 2.32, 2.18, 2.01, 1.88, 1.82])
        base_turb = np.array([18.0, 35.0, 64.0, 88.5, 94.0, 91.2])

    water_level_m = np.round(np.clip(base_level + rng.normal(0, 0.015, size=6) + (sensor_offset * 0.02), 0.5, 4.5), 2)
    turbidity_ntu = np.round(np.clip(base_turb + rng.normal(0, 1.5, size=6) + (sensor_offset * 3.0), 1.0, 150.0), 1)
    adc_voltage_v = np.round(np.clip(0.4 + (turbidity_ntu / 100.0) * 2.5, 0.0, 3.3), 2)

    return pd.DataFrame(
        {
            "Time": timestamps,
            "Water_Level_m": water_level_m,
            "Turbidity_NTU": turbidity_ntu,
            "SEN0189_ADC_V": adc_voltage_v,
        }
    )


def _secret(name: str) -> str:
    """Read a setting from Streamlit secrets or an environment variable ('' if missing)."""
    try:
        value = st.secrets.get(name, "")
    except Exception:
        value = ""
    return str(value or os.environ.get(name, "")).strip()


@st.cache_data(ttl=10, show_spinner=False)
def fetch_thingspeak(channel_id: str, read_key: str, results: int = 60):
    """Latest readings from the ThingSpeak channel the ESP32 (Wokwi) writes to.

    Returns (DataFrame, error_message). Field 1 = water level (m), field 2 = turbidity (NTU),
    the 'status' value carries the lake name the ESP32 reports for.
    """
    url = f"https://api.thingspeak.com/channels/{channel_id}/feeds.json"
    # status=true is required, otherwise ThingSpeak leaves the lake name (status) out of the feed.
    params = {"results": results, "status": "true"}
    if read_key:
        params["api_key"] = read_key
    try:
        response = requests.get(url, params=params, timeout=8)
        if response.status_code == 400:
            return None, "ThingSpeak rejected the request (400). Check the channel ID."
        if response.status_code == 404:
            return None, "ThingSpeak channel not found (404). Check the channel ID, and the read key if the channel is private."
        response.raise_for_status()
        feeds = response.json().get("feeds", [])
    except requests.RequestException as error:
        return None, f"Could not reach ThingSpeak: {error}"
    except ValueError:
        return None, "ThingSpeak returned an unreadable response."

    if not feeds:
        return pd.DataFrame(), None
    df = pd.DataFrame(feeds)
    out = pd.DataFrame(
        {
            "Time_UTC": pd.to_datetime(df["created_at"], utc=True),
            "Water_Level_m": pd.to_numeric(df.get("field1"), errors="coerce"),
            "Turbidity_NTU": pd.to_numeric(df.get("field2"), errors="coerce"),
            "Lake": df.get("status", pd.Series([""] * len(df))).fillna("").astype(str).str.strip(),
        }
    )
    return out.dropna(subset=["Water_Level_m", "Turbidity_NTU"]).reset_index(drop=True), None


@st.fragment(run_every="15s")
def live_esp32_panel(lake_name: str):
    """Self-refreshing panel showing the latest Wokwi / ESP32 readings for the selected lake."""
    channel_id = _secret("THINGSPEAK_CHANNEL_ID")
    read_key = _secret("THINGSPEAK_READ_KEY")
    st.subheader(f"Live ESP32 Feed (Wokwi simulation via ThingSpeak) — {lake_name}")

    if not channel_id:
        st.info(
            "Live feed not connected yet. Add `THINGSPEAK_CHANNEL_ID` (and `THINGSPEAK_READ_KEY` for a "
            "private channel) to the app's Secrets to show readings from the Wokwi ESP32 here."
        )
        return

    df, error = fetch_thingspeak(channel_id, read_key)
    if error:
        st.warning(error)
        return
    if df.empty:
        st.info("Connected to ThingSpeak, but no readings have arrived yet. Start the Wokwi simulation.")
        return

    lake_df = df[df["Lake"].str.lower() == lake_name.lower()]
    if lake_df.empty:
        seen = ", ".join(sorted({x for x in df["Lake"] if x})) or "none"
        st.info(
            f"No live readings tagged for {lake_name}. Lakes seen on this channel: {seen}. "
            "Set `LAKE_NAME` in the Wokwi sketch to this lake's name."
        )
        return

    latest = lake_df.iloc[-1]
    age_s = (pd.Timestamp.now(tz="UTC") - latest["Time_UTC"]).total_seconds()
    ist_time = latest["Time_UTC"].tz_convert("Asia/Kolkata").strftime("%d %b %Y, %H:%M:%S IST")
    fresh = age_s <= 120
    if fresh:
        st.success(f"LIVE: last reading {int(age_s)} s ago ({ist_time}). Source: Wokwi simulation, not a field sensor.")
    else:
        mins = int(age_s // 60)
        age_text = f"{mins} min" if mins < 120 else f"{mins // 60} h"
        st.warning(
            f"STALE: last reading was {age_text} ago ({ist_time}). The Wokwi simulation is probably not "
            "running. Showing the last stored values."
        )

    m1, m2, m3 = st.columns(3)
    m1.metric("Water Level (live)", f"{latest['Water_Level_m']:.2f} m")
    m2.metric("Turbidity (live)", f"{latest['Turbidity_NTU']:.1f} NTU")
    m3.metric("Readings stored", len(lake_df))

    chart_df = lake_df.set_index(lake_df["Time_UTC"].dt.tz_convert("Asia/Kolkata").dt.tz_localize(None))
    c1, c2 = st.columns(2)
    with c1:
        st.write("**Live Water Level (m)**")
        st.line_chart(chart_df["Water_Level_m"])
    with c2:
        st.write("**Live Turbidity (NTU)**")
        st.line_chart(chart_df["Turbidity_NTU"])


init_db()
all_reports_df = fetch_reports()

# --- SIDEBAR: MULTI-LAKE SWITCHER & CONTROLS ---
st.sidebar.header("Lake Registry & Controls")
selected_lake_label = st.sidebar.selectbox(
    "Select Urban Lake / Reservoir",
    list(LAKES.keys()),
    index=0,
)
lake = LAKES[selected_lake_label]

# Only reports that belong to the selected lake are used anywhere below
# (map pins, report log, KPI card, citizen-report risk C and the CSV export).
reports_df = all_reports_df[all_reports_df["Lake"] == lake["short_name"]].reset_index(drop=True)
hidden_reports_count = len(all_reports_df) - len(reports_df)

st.sidebar.caption(f"**Zone:** {lake['zone']}")
st.sidebar.divider()
st.sidebar.subheader("Digital Twin / Stress-Test Controls")

scenario = st.sidebar.selectbox(
    "Select Lake Condition Scenario",
    ["Normal Baseline", "Moderate Turbidity Spike", "Critical Encroachment & Pollution Alert"],
)

# A lake runs on real Sentinel-2 data as soon as its CSV exists in the repository
# (create it with fetch_sentinel2.py). Otherwise it shows a clearly labelled illustrative baseline.
sat_csv_path = os.path.join(BASE_DIR, lake["sat_csv"])
ndwi_img_path = os.path.join(BASE_DIR, lake["ndwi_img"])
has_real_satellite = os.path.exists(sat_csv_path)
data_mode = "Real Sentinel-2 NDWI + Digital Twin IoT + SQLite" if has_real_satellite else lake["data_mode"]
if has_real_satellite:
    sat_df = pd.read_csv(sat_csv_path)
    current_row = sat_df.iloc[-1]
    peak_ha = float(sat_df["Water_Spread_Ha"].max())
    current_ha = float(current_row["Water_Spread_Ha"])
    current_date = str(current_row["Scene_Date"])
else:
    sat_df = pd.DataFrame(lake["fallback_sat"])
    peak_ha = float(sat_df["Water_Spread_Ha"].max())
    current_ha = float(lake["current_area_ha"])
    current_date = str(sat_df.iloc[-1]["Scene_Date"])

loss_vs_peak_pct = round(max(0.0, ((peak_ha - current_ha) / max(peak_ha, 1e-6)) * 100.0), 2)
auto_s_score = min(100, max(0, round(loss_vs_peak_pct * 4)))
kpi_delta = f"-{loss_vs_peak_pct:.2f}% vs peak ({peak_ha:.2f} ha)"

if scenario == "Normal Baseline":
    default_t, default_w = lake["default_t"], lake["default_w"]
    s_default = auto_s_score
    default_iot_profile = "Steady Baseline"
elif scenario == "Moderate Turbidity Spike":
    default_t, default_w = max(62, lake["default_t"]), max(28, lake["default_w"])
    s_default = max(auto_s_score, 50)
    default_iot_profile = "Runoff Turbidity Spike"
else:
    default_t, default_w = 84, 72
    s_default = max(auto_s_score, 82)
    default_iot_profile = "Sudden Water Drop + Contamination"

s_score = st.sidebar.slider("Satellite Water-Spread Loss Risk (S)", 0, 100, s_default)
t_score = st.sidebar.slider("IoT Turbidity Risk (T)", 0, 100, default_t)
w_score = st.sidebar.slider("IoT Water-Level Anomaly Risk (W)", 0, 100, default_w)

verified_count = int((reports_df["Status"] == "Verified").sum())
unverified_count = int((reports_df["Status"] == "Pending Review").sum())
weighted_reports = verified_count + PENDING_WEIGHT * unverified_count
c_score = min(100, int(100 * weighted_reports / REPORT_SATURATION))

# Exact contribution (in risk points) of each component to the overall score.
risk_components = [
    ("Satellite water-spread loss (S)", s_score, RISK_WEIGHTS["S"]),
    ("IoT turbidity (T)", t_score, RISK_WEIGHTS["T"]),
    ("IoT water-level anomaly (W)", w_score, RISK_WEIGHTS["W"]),
    ("Citizen reports (C)", c_score, RISK_WEIGHTS["C"]),
]
risk_raw = sum(score * weight for _, score, weight in risk_components)
risk_score = round(risk_raw)
health_score = 100 - risk_score

if risk_score <= 25:
    risk_label = "Low Risk"
elif risk_score <= 50:
    risk_label = "Moderate Risk"
elif risk_score <= 75:
    risk_label = "High Risk"
else:
    risk_label = "Critical Risk"

# --- HEADER & KPI CARDS ---
st.title("JalDrishti: Smart Urban Lake Monitoring System")
st.caption(f"Active Lake: {lake['short_name']}, Hyderabad | {lake['zone']} | {data_mode}")

col1, col2, col3, col4 = st.columns(4)
col1.metric("Overall Risk Score (R)", f"{risk_score} / 100", risk_label)
col2.metric("Lake Health Score", f"{health_score} / 100")
col3.metric("Water Spread (NDWI)", f"{current_ha:.2f} ha", kpi_delta)
col4.metric(f"Citizen Reports ({lake['short_name']})", len(reports_df))

# --- RISK SCORE BREAKDOWN ---
breakdown_df = pd.DataFrame(
    [
        {
            "Component": name,
            "Score (0-100)": score,
            "Weight": f"{weight * 100:.0f}%",
            "Contribution (pts)": round(score * weight, 1),
        }
        for name, score, weight in risk_components
    ]
)
top_name, top_score, top_weight = max(risk_components, key=lambda item: item[1] * item[2])

# --- MUNICIPAL ACTION & ALERT ENGINE ---
if risk_score > 60:
    st.markdown(
        """
        <style>
        @keyframes flash-beacon {
            0%   { background-color: #ff1e1e; box-shadow: 0 0 18px #ff1e1e; }
            50%  { background-color: #7a0000; box-shadow: 0 0 4px #7a0000; }
            100% { background-color: #ff1e1e; box-shadow: 0 0 18px #ff1e1e; }
        }
        .beacon-alert {
            animation: flash-beacon 1s infinite;
            color: white;
            font-weight: bold;
            text-align: center;
            padding: 12px;
            border-radius: 8px;
            margin-bottom: 12px;
            font-size: 18px;
            letter-spacing: 0.5px;
        }
        </style>
        <div class="beacon-alert">
            CRITICAL RISK BEACON ACTIVE — DISPATCH REQUIRED
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.error(
        f"**DISPATCH REQUIRED ({risk_label} — Score: {risk_score}/100):** "
        f"Possible encroachment or inflow anomaly detected at **{lake['short_name']}**. "
        f"Recommended Action: Dispatch **{lake['agency']}** for field verification within 48 hours."
    )
    # Browsers block sound that plays by itself. This button counts as a click,
    # so the 880 Hz alert tone is allowed to play after it is pressed.
    components.html(
        """
        <style>
          body { margin: 0; font-family: sans-serif; }
          #snd {
            width: 100%; padding: 12px 16px; font-size: 16px; font-weight: bold;
            color: white; background: #b00000; border: none; border-radius: 8px;
            cursor: pointer;
          }
          #snd:hover { background: #d00000; }
        </style>
        <button id="snd">🔊 Click to sound the alert</button>
        <script>
          let ctx = null;
          let played = false;
          const btn = document.getElementById("snd");

          function beep() {
            const osc = ctx.createOscillator();
            const gain = ctx.createGain();
            osc.type = "square";
            osc.frequency.value = 880;
            gain.gain.value = 0.25;
            osc.connect(gain);
            gain.connect(ctx.destination);
            osc.start();
            osc.stop(ctx.currentTime + 0.3);
          }

          function playAlert() {
            if (played) return;
            played = true;
            let n = 0;
            beep();
            const t = setInterval(function () {
              beep();
              n += 1;
              if (n >= 5) clearInterval(t);
            }, 700);
            btn.innerText = "🔊 ALERT SOUNDING";
          }

          // 1) Try to play automatically (works if the browser allows sound for this site)
          try {
            ctx = new (window.AudioContext || window.webkitAudioContext)();
            ctx.resume();
            setTimeout(function () {
              if (ctx.state === "running") playAlert();
            }, 400);
          } catch (e) {}

          // 2) Backup: clicking the button always works
          btn.onclick = function () {
            try {
              ctx = ctx || new (window.AudioContext || window.webkitAudioContext)();
              ctx.resume();
              playAlert();
            } catch (e) {
              btn.innerText = "Sound not supported in this browser";
            }
          };
        </script>
        """,
        height=60,
    )
elif risk_score > 40:
    st.warning(
        f"**ADVISORY ({risk_label} — Score: {risk_score}/100):** "
        f"Elevated risk indicators detected at **{lake['short_name']}**. "
        f"Cross-verify with upcoming Sentinel-2 pass and **{lake['agency']}** patrol logs."
    )

# Downloadable Municipal Inspection Summary CSV
report_summary_df = pd.DataFrame(
    [
        {
            "Generated_At": datetime.now().strftime("%Y-%m-%d %H:%M"),
            "Lake_Name": lake["short_name"],
            "Municipal_Zone": lake["zone"],
            "Assigned_Agency": lake["agency"],
            "Risk_Score": risk_score,
            "Risk_Level": risk_label,
            "Health_Score": health_score,
            "Current_Area_Ha": current_ha,
            "Peak_Area_Ha": peak_ha,
            "Area_Loss_Pct": loss_vs_peak_pct,
            "Satellite_Risk_S": s_score,
            "IoT_Turbidity_Risk_T": t_score,
            "IoT_Level_Risk_W": w_score,
            "Citizen_Reports_Total": len(reports_df),
            "Verified_Reports": verified_count,
        }
    ]
)
st.download_button(
    label=f"Download {lake['short_name']} Inspection Report (CSV)",
    data=report_summary_df.to_csv(index=False).encode("utf-8"),
    file_name=f"jaldrishthi_{lake['short_name'].lower().replace(' ', '_')}_report.csv",
    mime="text/csv",
)

with st.expander("How is the Overall Risk Score calculated?", expanded=True):
    st.latex(r"R = 0.30\,S + 0.25\,T + 0.20\,W + 0.25\,C \qquad \text{Health} = 100 - R")
    bd_left, bd_right = st.columns([3, 2])
    with bd_left:
        st.dataframe(breakdown_df, hide_index=True, use_container_width=True)
        st.caption(
            f"Sum of contributions = {risk_raw:.1f}, rounded to **R = {risk_score}**. "
            f"Lake Health = 100 - {risk_score} = **{health_score}**."
        )
    with bd_right:
        st.bar_chart(breakdown_df.set_index("Component")["Contribution (pts)"])
    st.markdown(
        f"**Largest driver:** {top_name}, adding **{top_score * top_weight:.1f}** of the "
        f"{risk_raw:.1f} risk points."
    )
    st.caption(
        "**S** starts from the Sentinel-2 water-spread loss versus the peak year (loss % x 4, capped at 100), "
        "and **T** and **W** start from the digital-twin IoT scenario. All three can be adjusted with the sidebar "
        "sliders, and the sliders' current values are what is used above. "
        f"**C** is computed from this lake's citizen reports: a verified report counts as 1 and a pending "
        f"report as {PENDING_WEIGHT}, and a weighted total of {REPORT_SATURATION} gives C = 100. "
        f"For {lake['short_name']}: {verified_count} verified + {unverified_count} pending "
        f"= {weighted_reports:g} weighted, so C = {c_score}."
    )

st.divider()

tab1, tab2, tab3 = st.tabs([
    "1. Geospatial Map & Citizen Reports",
    "2. Sentinel-2 NDWI Historical Trend",
    "3. ESP32 IoT Sensor Feed",
])

with tab1:
    left, right = st.columns([2, 1])
    with left:
        st.subheader(f"{lake['short_name']} Geospatial Overview")
        m = folium.Map(
            location=lake["coords"],
            zoom_start=lake["zoom"],
            tiles="OpenStreetMap",
        )

        # Existing reference zone around the selected lake
        folium.Circle(
            location=lake["coords"],
            radius=lake["radius"],
            color="#0077b6",
            fill=True,
            fill_opacity=0.08,
            popup=f"{lake['short_name']} Reference Zone ({lake['zone']})",
        ).add_to(m)

        # --- OPENSTREETMAP LAKE BOUNDARY ---
        # Mapped shoreline is a reference layer, separate from Sentinel-2 water spread.
        boundary_path = BOUNDARY_FILES.get(lake["short_name"])

        if boundary_path and os.path.exists(boundary_path):
            try:
                with open(boundary_path, "r", encoding="utf-8") as boundary_file:
                    boundary_data = json.load(boundary_file)

                # Normalize the lake name for Folium's tooltip.
                # Some OSM relation GeoJSON stores the name under properties.tags.name.
                for feature in boundary_data.get("features", []):
                    properties = feature.setdefault("properties", {})
                    tags = properties.get("tags", {})
                    properties["name"] = properties.get("name") or tags.get(
                        "name", lake["short_name"]
                    )

                folium.GeoJson(
                    boundary_data,
                    name=f"{lake['short_name']} mapped boundary (OpenStreetMap)",
                    style_function=lambda feature: {
                        "color": "#008C95",
                        "weight": 3,
                        "fillColor": "#00A6A6",
                        "fillOpacity": 0.18,
                    },
                    highlight_function=lambda feature: {
                        "weight": 5,
                        "fillOpacity": 0.30,
                    },
                    tooltip=folium.GeoJsonTooltip(
                        fields=["name"],
                        aliases=["Mapped lake:"],
                    ),
                ).add_to(m)
            except (OSError, ValueError, KeyError) as error:
                st.warning(
                    f"Could not load the {lake['short_name']} GeoJSON boundary: {error}"
                )
        else:
            st.info(
                f"Mapped boundary is not available for {lake['short_name']} yet. "
                f"Expected file: {os.path.basename(boundary_path) if boundary_path else 'not configured'}"
            )

        # Plot citizen report pins (always stored in SQLite)
        for _, r in reports_df.iterrows():
            pin_color = "red" if r["Status"] == "Verified" else "orange"
            folium.Marker(
                [float(r["Lat"]), float(r["Lon"])],
                popup=f"{r['Category']} ({r['Status']}): {r['Description']}",
                icon=folium.Icon(color=pin_color),
            ).add_to(m)

        st_folium(m, width=700, height=420, key=f"map_{lake['short_name']}")

        # --- MAP LEGEND AND DATA SOURCES ---
        st.markdown("### Map Legend")
        legend_col1, legend_col2 = st.columns(2)
        with legend_col1:
            st.markdown("🟦 **Turquoise polygon** — OpenStreetMap mapped lake boundary")
            st.markdown("🔵 **Blue circle** — Reference monitoring zone")
        with legend_col2:
            st.markdown("🔴 **Red marker** — Verified citizen report")
            st.markdown("🟠 **Orange marker** — Pending citizen report")
        st.caption(
            "Data sources: Lake boundary — OpenStreetMap | "
            "Water spread — Sentinel-2 NDWI | "
            "Citizen observations — SQLite report database."
        )

    with right:
        st.subheader("Submit Citizen Report")
        with st.form("citizen_form", clear_on_submit=True):
            cat = st.selectbox("Issue Category", ["Pollution", "Waste Disposal", "Suspected Encroachment"])
            desc = st.text_input("Observation Description", f"Observed debris near {lake['short_name']} shoreline")
            lat = st.number_input("Latitude", value=lake["sample_lat"], format="%.4f")
            lon = st.number_input("Longitude", value=lake["sample_lon"], format="%.4f")
            status = st.selectbox("Verification Status", ["Pending Review", "Verified"])
            uploaded_photo = st.file_uploader("Attach Field Photo (Optional)", type=["png", "jpg", "jpeg"])
            submitted = st.form_submit_button("Submit Geo-Tagged Report")
            if submitted:
                max_distance_m = lake["radius"] * MAX_REPORT_DISTANCE_FACTOR
                report_distance_m = distance_m(float(lat), float(lon), lake["coords"][0], lake["coords"][1])
                if report_distance_m > max_distance_m:
                    st.error(
                        f"This location is {report_distance_m / 1000:.1f} km from {lake['short_name']}. "
                        f"Reports for this lake must be within {max_distance_m / 1000:.1f} km of it. "
                        "Pick the correct lake in the sidebar, or fix the coordinates."
                    )
                else:
                    saved_photo_rel = ""
                    if uploaded_photo is not None:
                        safe_name = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uploaded_photo.name}"
                        abs_photo = os.path.join(PHOTOS_DIR, safe_name)
                        with open(abs_photo, "wb") as f:
                            f.write(uploaded_photo.getbuffer())
                        saved_photo_rel = os.path.join("report_photos", safe_name)

                    insert_report(lake["short_name"], cat, desc, float(lat), float(lon), status, saved_photo_rel)
                    st.rerun()

    st.subheader(f"Citizen Report Log: {lake['short_name']} (Persisted in SQLite)")
    if reports_df.empty:
        st.info(f"No citizen reports have been submitted for {lake['short_name']} yet.")
    else:
        st.dataframe(reports_df.drop(columns=["Lake"]), use_container_width=True)
    if hidden_reports_count:
        st.caption(
            f"{hidden_reports_count} report(s) belonging to other lakes are hidden. "
            "Select another lake in the sidebar to see them."
        )

    recent_with_photo = reports_df[reports_df["Photo"].astype(str).str.len() > 0]
    if not recent_with_photo.empty:
        st.write("**Latest Uploaded Field Evidence**")
        photo_cols = st.columns(min(3, len(recent_with_photo)))
        for idx, (_, row) in enumerate(recent_with_photo.head(3).iterrows()):
            abs_p = os.path.join(BASE_DIR, row["Photo"])
            if os.path.exists(abs_p):
                with photo_cols[idx]:
                    st.image(abs_p, caption=f"#{row['id']} — {row['Category']} ({row['Time']})", use_container_width=True)

with tab2:
    st.subheader(f"Multi-Temporal Water-Spread Area — {lake['short_name']}")
    st.caption(
        r"Formula: $\text{NDWI} = \frac{\text{Band 3 (Green)} - \text{Band 8 (NIR)}}{\text{Band 3 (Green)} + \text{Band 8 (NIR)}}$ | "
        f"Latest Scene: {current_date} | Mode: {data_mode}"
    )
    if not has_real_satellite:
        st.warning(
            f"**Illustrative baseline, not measured data.** The water-spread values for "
            f"{lake['short_name']} below are placeholders, not Sentinel-2 measurements."
        )

    chart_col, img_col = st.columns([3, 2])
    with chart_col:
        st.bar_chart(sat_df.set_index("Year")["Water_Spread_Ha"])
        st.dataframe(
            sat_df[["Year", "Scene_Date", "Cloud_Cover_Pct", "Water_Pixels_10m", "Water_Spread_Ha", "Mean_Water_NDWI"]],
            use_container_width=True,
        )
    with img_col:
        if has_real_satellite and os.path.exists(ndwi_img_path):
            st.image(ndwi_img_path, caption=f"Real Sentinel-2 NDWI Raster ({current_date})", use_container_width=True)
        elif has_real_satellite:
            st.warning(f"Preview image `{lake['ndwi_img']}` is missing from the repository.")
        else:
            boundary_name = os.path.basename(BOUNDARY_FILES.get(lake["short_name"], "<boundary>.geojson"))
            st.info(
                f"**Real Sentinel-2 data not loaded yet for {lake['short_name']}.**\n\n"
                "Generate it once on your computer, then commit the two output files:\n\n"
                f"`python fetch_sentinel2.py --boundary {boundary_name} --slug "
                f"{lake['short_name'].lower().replace(' ', '_')} --out-csv {lake['sat_csv']} "
                f"--out-png {lake['ndwi_img']}`"
            )

    if has_real_satellite:
        st.info(
            f"Water-spread tracking for **{lake['short_name']}** ({lake['zone']}) uses real 10 m Sentinel-2 "
            "Level-2A B03 (Green) and B08 (NIR) pixels measured inside the mapped lake boundary."
        )
    else:
        st.info(
            f"Water-spread tracking for **{lake['short_name']}** ({lake['zone']}) is currently an "
            "illustrative baseline. Add its Sentinel-2 CSV to switch to measured values."
        )

with tab3:
    live_esp32_panel(lake["short_name"])
    st.divider()
    st.subheader(f"Digital Twin ESP32 Node (simulated model) — {lake['short_name']} (JSN-SR04T & SEN0189)")
    st.caption("Hardware-free digital twin modeling ultrasonic water level (JSN-SR04T) and analog optical turbidity (SEN0189)")

    iot_c1, iot_c2 = st.columns(2)
    with iot_c1:
        iot_profile = st.selectbox(
            "ESP32 Telemetry Profile",
            ["Steady Baseline", "Runoff Turbidity Spike", "Sudden Water Drop + Contamination"],
            index=["Steady Baseline", "Runoff Turbidity Spike", "Sudden Water Drop + Contamination"].index(default_iot_profile),
        )
    with iot_c2:
        sensor_offset = st.slider("Virtual Sensor Calibration / Drift Offset", -3.0, 3.0, 0.0, 0.5)

    iot_df = build_esp32_telemetry(iot_profile, sensor_offset)
    latest_iot = iot_df.iloc[-1]
    level_delta_m = round(float(latest_iot["Water_Level_m"] - iot_df.iloc[0]["Water_Level_m"]), 2)

    k1, k2, k3 = st.columns(3)
    k1.metric("Latest Water Level (JSN-SR04T)", f"{latest_iot['Water_Level_m']:.2f} m", f"{level_delta_m:+.2f} m since 06:00")
    k2.metric("Latest Turbidity (SEN0189)", f"{latest_iot['Turbidity_NTU']:.1f} NTU")
    k3.metric("ESP32 ADC Pin Voltage", f"{latest_iot['SEN0189_ADC_V']:.2f} V / 3.30 V")

    c1, c2 = st.columns(2)
    with c1:
        st.write("**Ultrasonic Water Level (m)**")
        st.line_chart(iot_df.set_index("Time")["Water_Level_m"])
    with c2:
        st.write("**Optical Turbidity (NTU)**")
        st.line_chart(iot_df.set_index("Time")["Turbidity_NTU"])

    st.dataframe(iot_df.set_index("Time"), use_container_width=True)
