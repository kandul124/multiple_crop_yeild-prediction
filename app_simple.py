"""
Crop Advisor for Jharkhand (Streamlit app)

How it works, in 5 steps:
  1. The farmer picks district, season (kharif or rabi) and optionally soil pH.
  2. The app downloads the season's weather from the free Open-Meteo API.
  3. For rice (kharif) or wheat (rabi), a trained Ridge regression model predicts the yield (t/ha).
  4. For all other crops, simple rules compare the weather with each crop's ideal range.
  5. Results are shown as cards. Text is available in Hindi and English.

Files needed next to this file: Rice.joblib and Wheat.joblib (made by step_e_multicrop.py),
either inside a "models" folder or in the same folder.
"""
import datetime as dt
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import requests
import streamlit as st

# ======================================== 1. DATA ========================================
# Approximate district HQ coordinates (lat, lon): Jharkhand
COORDS = {
    "BOKARO": (23.67, 86.15), "CHATRA": (24.21, 84.87), "DEOGHAR": (24.48, 86.70),
    "DHANBAD": (23.80, 86.43), "DUMKA": (24.27, 87.25), "EAST SINGHBUM": (22.80, 86.20),
    "GARHWA": (24.16, 83.80), "GIRIDIH": (24.19, 86.30), "GODDA": (24.83, 87.21),
    "GUMLA": (23.04, 84.54), "HAZARIBAGH": (23.99, 85.36), "JAMTARA": (23.96, 86.80),
    "KHUNTI": (23.07, 85.28), "KODERMA": (24.47, 85.59), "LATEHAR": (23.74, 84.50),
    "LOHARDAGA": (23.43, 84.68), "PAKUR": (24.64, 87.84), "PALAMU": (24.04, 84.07),
    "RAMGARH": (23.63, 85.52), "RANCHI": (23.34, 85.31), "SAHEBGANJ": (25.25, 87.65),
    "SARAIKELA KHARSAWAN": (22.70, 85.93), "SIMDEGA": (22.62, 84.50),
    "WEST SINGHBHUM": (22.55, 85.81),
}


# Models that beat the baseline in step E (error = RMSE on unseen Jharkhand years, R2 from the same test)
MODEL_FOR_SEASON = {"kharif": "Rice", "rabi": "Wheat"}
MODEL_INFO = {"Rice": {"hindi": "धान", "rmse": 0.33, "r2": 0.21},
              "Wheat": {"hindi": "गेहूं", "rmse": 0.28, "r2": 0.36}}


def crop_label(hindi, english, lang):
    return f"{hindi} ({english})" if lang == "hi" else english

# Rule-based crops (general farming ranges; rain = seasonal total in mm)
RULE_CROPS = [
    {"n": "मक्का", "e": "Maize", "t": (18, 32), "h": (55, 80), "r": (500, 900), "p": (5.8, 7.5), "s": ["kharif", "rabi"]},
    {"n": "चना", "e": "Chickpea", "t": (15, 30), "h": (30, 60), "r": (300, 700), "p": (6, 8), "s": ["rabi"]},
    {"n": "मसूर", "e": "Lentil", "t": (12, 25), "h": (40, 70), "r": (250, 500), "p": (6, 7.5), "s": ["rabi"]},
    {"n": "सरसों", "e": "Mustard", "t": (10, 25), "h": (40, 70), "r": (300, 500), "p": (6, 7.5), "s": ["rabi"]},
    {"n": "आलू", "e": "Potato", "t": (12, 25), "h": (60, 85), "r": (400, 700), "p": (5, 6.5), "s": ["rabi"]},
    {"n": "अरहर", "e": "Pigeon pea", "t": (20, 32), "h": (50, 75), "r": (600, 1000), "p": (5, 7.5), "s": ["kharif"]},
    {"n": "मूंग", "e": "Mung bean", "t": (25, 35), "h": (55, 85), "r": (400, 700), "p": (6, 7.5), "s": ["kharif"]},
    {"n": "उड़द", "e": "Black gram", "t": (25, 35), "h": (60, 85), "r": (600, 900), "p": (6.5, 7.5), "s": ["kharif"]},
    {"n": "मूंगफली", "e": "Groundnut", "t": (22, 32), "h": (50, 75), "r": (500, 1000), "p": (5.5, 7), "s": ["kharif"]},
    {"n": "मड़ुआ", "e": "Finger millet", "t": (20, 32), "h": (50, 80), "r": (500, 1000), "p": (5, 7.5), "s": ["kharif"]},
]


SEASON_MONTHS = {"kharif": [6, 7, 8, 9, 10], "rabi": [11, 12, 1, 2, 3]}
WEATHER_URL = "https://archive-api.open-meteo.com/v1/archive"


# ====================== 2. WEATHER (Open-Meteo: free, no API key) =======================
def season_dates(year, season):
    """Kharif = June to October of the year. Rabi = November of the year to March of the next year."""
    if season == "kharif":
        return dt.date(year, 6, 1), dt.date(year, 10, 31)
    return dt.date(year, 11, 1), dt.date(year + 1, 3, 31)


def latest_complete_years(season, how_many):
    """The most recent years whose season is already over (so the weather data is final)."""
    cutoff = dt.date.today() - dt.timedelta(days=7)
    years, year = [], dt.date.today().year
    while len(years) < how_many:
        if season_dates(year, season)[1] < cutoff:
            years.append(year)
        year -= 1
    return years


def longest_dry_spell(rain):
    """Longest run of days with less than 1 mm rain."""
    best = current = 0
    for is_dry in (rain < 1.0):
        current = current + 1 if is_dry else 0
        best = max(best, current)
    return best


def get_weather_features(lat, lon, year, season):
    """Download one season of daily weather and turn it into the 12 features the model was trained on."""
    start, end = season_dates(year, season)
    params = {
        "latitude": lat, "longitude": lon,
        "start_date": start.isoformat(), "end_date": end.isoformat(),
        "daily": "temperature_2m_mean,temperature_2m_max,precipitation_sum,shortwave_radiation_sum",
        "hourly": "relative_humidity_2m",
        "timezone": "Asia/Kolkata",
    }
    response = requests.get(WEATHER_URL, params=params, timeout=60)
    response.raise_for_status()
    data = response.json()

    daily = pd.DataFrame(data["daily"])
    month = pd.to_datetime(daily["time"]).dt.month
    rain = daily["precipitation_sum"].fillna(0)

    features = {
        "rain_total": float(rain.sum()),
        "temp_mean": float(daily["temperature_2m_mean"].mean()),
        "tmax_mean": float(daily["temperature_2m_max"].mean()),
        "rh_mean": float(pd.Series(data["hourly"]["relative_humidity_2m"], dtype=float).mean()),
        "solar_mean": float(daily["shortwave_radiation_sum"].mean() / 3.6),  # MJ/m2 -> kWh/m2/day
        "rainy_days": float((rain > 2.5).sum()),
        "max_dry_spell": float(longest_dry_spell(rain.values)),
    }
    for number, m in enumerate(SEASON_MONTHS[season], start=1):  # rainfall of each month of the season
        features[f"rain_m{number}"] = float(rain[month == m].sum())
    return features


def season_features(lat, lon, season, n_years):
    """Average weather features over the latest n complete seasons."""
    years = latest_complete_years(season, n_years)
    rows = [get_weather_features(lat, lon, y, season) for y in years]
    return pd.DataFrame(rows).mean().to_dict(), years


# ============================ 3. YIELD MODEL (rice and wheat) ============================
def load_model(crop):
    """Load the saved model from models/ or from the same folder as this file."""
    for path in (Path("models") / f"{crop}.joblib", Path(f"{crop}.joblib")):
        if path.exists():
            return joblib.load(path)
    raise FileNotFoundError(f"{crop}.joblib")


def predict_yield(saved, features, district, season):
    """Build one input row (weather + district + season) and ask the model for the yield."""
    columns = saved["columns"]
    row = pd.DataFrame(np.zeros((1, len(columns))), columns=columns)
    for name in saved["weather_cols"]:
        row.loc[0, name] = features[name]
    for dummy in ("State_Name_Jharkhand", f"season_group_{season}", f"District_Name_{district}"):
        if dummy in columns:                      # one-hot columns: 1 for the chosen option
            row.loc[0, dummy] = 1.0
    district_known = f"District_Name_{district}" in columns
    return float(saved["model"].predict(row)[0]), district_known


# ============================ 4. OTHER CROPS (simple rules) ==============================
# ---------------------------------- rule-based -------------------------------------
def fit(v, lo, hi):
    if lo <= v <= hi:
        return 1.0
    d = lo - v if v < lo else v - hi
    return max(0.0, 1 - d / (0.5 * (hi - lo)))


def rank_rule_crops(feats, season, ph=None, lang="hi"):
    """Score crops of this season. Rain is ignored in rabi (those crops are irrigated)."""
    W = WORDS[lang]
    vals = [(W["temp"], feats["temp_mean"], "t", 1.5), (W["hum"], feats["rh_mean"], "h", 1.0)]
    if season == "kharif":
        vals.append((W["rain"], feats["rain_total"], "r", 1.0))
    if ph is not None:
        vals.append(("pH", ph, "p", 1.0))
    out = []
    for c in RULE_CROPS:
        if season not in c["s"]:
            continue
        s = w = 0.0
        notes = []
        for name, v, k, wt in vals:
            f = fit(v, *c[k])
            s += wt * f
            w += wt
            status = "ok" if f == 1 else ("low" if v < c[k][0] else "high")
            notes.append((f"{name} {W[status]}", status))
        out.append({"fasal": crop_label(c["n"], c["e"], lang), "pct": round(100 * s / w), "notes": notes})
    return sorted(out, key=lambda r: -r["pct"])



# ================================ 5. TEXT AND 6. DESIGN ==================================
WORDS = {
    "hi": {"temp": "तापमान", "hum": "नमी", "rain": "बारिश", "ok": "सही", "low": "कम", "high": "ज़्यादा"},
    "en": {"temp": "Temperature", "hum": "Humidity", "rain": "Rainfall", "ok": "OK", "low": "low", "high": "high"},
}

T = {
    "hi": {
        "title": "🌾 फसल सलाह (Crop Advisor): झारखंड",
        "intro": "अपना ज़िला और मौसम चुनें। मौसम का डेटा मुफ़्त Open-Meteo API से अपने आप आएगा।",
        "district": "ज़िला (District)", "season": "मौसम (Season)",
        "kharif": "खरीफ (Kharif): जून से अक्टूबर", "rabi": "रबी (Rabi): नवंबर से मार्च",
        "mode": "किस मौसम के आधार पर देखें? (Weather basis)",
        "avg": "पिछले 5 साल का औसत (अगली बुवाई की योजना के लिए)", "last": "सबसे हाल का पूरा सीज़न",
        "ph": "मिट्टी का pH (Soil pH), पता हो तो", "ph_hint": "खाली छोड़ सकते हैं",
        "button": "सलाह देखें (Get advice)", "loading": "मौसम का डेटा ला रहे हैं...",
        "err_weather": "मौसम का डेटा नहीं आया ({e}). इंटरनेट जाँचकर दोबारा कोशिश करें।",
        "summary": "मौसम का सार (Weather summary)", "col_item": "चीज़ (Item)", "col_value": "मान (Value)",
        "r_rain": "कुल बारिश (mm)", "r_temp": "औसत तापमान (°C)", "r_tmax": "औसत अधिकतम तापमान (°C)", "r_rh": "नमी (%)",
        "years": "आधार वर्ष: ", "best": "सबसे अच्छा मेल", "legend_pred": "अनुमान", "legend_avg": "झारखंड औसत",
        "ic_rain": "बारिश", "ic_temp": "औसत तापमान", "ic_tmax": "अधिकतम तापमान", "ic_rh": "नमी",
        "inputs": "अपने खेत की जानकारी",
        "model_head": "{h} ({c}): मॉडल से अनुमानित पैदावार (Predicted yield)",
        "model_missing": "models/{c}.joblib नहीं मिला। पहले step_e_multicrop.py चलाएँ।",
        "metric": "अनुमानित पैदावार", "delta": "{d:+.2f} (झारखंड औसत {t:.2f})",
        "small_gap": "यह अंतर मॉडल की सामान्य गलती (±{e} t/ha) से छोटा है, इसलिए इसे पक्का न मानें।",
        "better": "इस मौसम में पैदावार औसत से बेहतर रहने का अनुमान है।",
        "worse": "इस मौसम में पैदावार औसत से कम रहने का अनुमान है।",
        "unknown": "इस ज़िले का डेटा ट्रेनिंग में नहीं था।",
        "r2cap": "टेस्ट में इस मॉडल का R² लगभग {r} रहा (मतलब मौसम पैदावार का थोड़ा ही हिस्सा समझाता है)।",
        "other_head": "दूसरी फसलें (Other crops): सामान्य खेती के नियमों पर आधारित",
        "match": "मेल", "rabi_note": "रबी में सिंचाई मानकर बारिश नहीं गिनी गई है।",
        "final": "चना और मक्का के लिए हमारा मॉडल भरोसे लायक नहीं निकला, इसलिए वे नियमों पर चलते हैं। "
                 "यह सामान्य सलाह है, पक्की गारंटी नहीं। बुवाई से पहले अपने कृषि विज्ञान केंद्र (KVK) से पूछ लें।",
    },
    "en": {
        "title": "🌾 Crop Advisor: Jharkhand",
        "intro": "Choose your district and season. Weather data comes automatically from the free Open-Meteo API.",
        "district": "District", "season": "Season",
        "kharif": "Kharif: June to October", "rabi": "Rabi: November to March",
        "mode": "Which weather should we use?",
        "avg": "Average of the last 5 years (to plan the next sowing)", "last": "Most recent complete season",
        "ph": "Soil pH (if you know it)", "ph_hint": "You can leave this empty",
        "button": "Get advice", "loading": "Fetching weather data...",
        "err_weather": "Could not get weather data ({e}). Check your internet and try again.",
        "summary": "Weather summary", "col_item": "Item", "col_value": "Value",
        "r_rain": "Total rainfall (mm)", "r_temp": "Average temperature (°C)",
        "r_tmax": "Average maximum temperature (°C)", "r_rh": "Humidity (%)",
        "years": "Years used: ", "best": "Best match", "legend_pred": "Predicted", "legend_avg": "Jharkhand average",
        "ic_rain": "Rainfall", "ic_temp": "Avg temperature", "ic_tmax": "Max temperature", "ic_rh": "Humidity",
        "inputs": "Your field details",
        "model_head": "{c}: model-predicted yield",
        "model_missing": "models/{c}.joblib not found. Run step_e_multicrop.py first.",
        "metric": "Predicted yield", "delta": "{d:+.2f} (Jharkhand average {t:.2f})",
        "small_gap": "This difference is smaller than the model’s usual error (±{e} t/ha), so do not treat it as certain.",
        "better": "Yield is expected to be better than average this season.",
        "worse": "Yield is expected to be below average this season.",
        "unknown": "This district was not in the training data.",
        "r2cap": "In testing, this model had an R² of about {r} (weather explains only a small part of yield).",
        "other_head": "Other crops: based on general farming rules",
        "match": "match", "rabi_note": "Rabi crops are assumed to be irrigated, so rainfall is not counted.",
        "final": "Our model was not reliable for gram and maize, so they use rules instead. "
                 "This is general advice, not a guarantee. Check with your local Krishi Vigyan Kendra (KVK) before sowing.",
    },
}


CSS = """
@import url('https://fonts.googleapis.com/css2?family=Noto+Sans+Devanagari:wght@400;600;800&display=swap');
:root{--forest:#17432a;--leaf:#2c7a4b;--leaf-soft:#e3f0e6;--gold:#d99a00;--gold-soft:#fbf0d2;
--rose:#a8452f;--rose-soft:#f7e3de;--ink:#1c2a21;--muted:#5b6b60;--line:#d9e2d6;--paper:#f4f7f1;}
html,body,.stApp,.stMarkdown,button,input,label,h1,h2,h3,p{font-family:'Noto Sans Devanagari','Nirmala UI',system-ui,sans-serif;}
.stApp{background:var(--paper);}
header[data-testid="stHeader"]{background:transparent;}
.block-container{max-width:760px;padding-top:1rem;padding-bottom:3rem;}
.hero{border-radius:20px;padding:30px 26px 28px;margin:6px 0 22px;color:#fff;
 background:repeating-linear-gradient(105deg,rgba(255,255,255,.06) 0 2px,transparent 2px 16px),
 linear-gradient(135deg,#17432a 0%,#2c7a4b 100%);}
.hero h1{color:#fff;font-weight:800;font-size:clamp(28px,6vw,40px);line-height:1.15;margin:0 0 8px;padding:0;}
.hero p{color:#e3f0e6;margin:0;max-width:46ch;font-size:17px;line-height:1.5;}
.sec{color:var(--forest);font-weight:800;font-size:21px;margin:30px 0 12px;line-height:1.3;}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px;}
.tile{background:#fff;border:1px solid var(--line);border-radius:16px;padding:14px 16px;}
.tile .ic{font-size:24px;line-height:1;}
.tile .v{font-size:28px;font-weight:800;color:var(--forest);line-height:1.2;margin-top:6px;}
.tile .v small{font-size:14px;font-weight:600;color:var(--muted);margin-left:3px;}
.tile .l{color:var(--muted);font-size:14px;}
.ycard{background:#fff;border:1.5px solid var(--leaf);border-radius:20px;padding:22px 22px 18px;}
.ylabel{color:var(--muted);font-size:15px;}
.ynum{font-size:56px;font-weight:800;color:var(--forest);line-height:1.1;}
.ynum span{font-size:20px;font-weight:600;color:var(--muted);}
.gauge{position:relative;height:14px;background:var(--leaf-soft);border-radius:99px;margin:14px 0 8px;}
.gfill{position:absolute;left:0;top:0;bottom:0;background:var(--leaf);border-radius:99px;}
.gavg{position:absolute;top:-5px;bottom:-5px;width:3px;background:var(--gold);border-radius:2px;}
.glegend{display:flex;gap:18px;flex-wrap:wrap;color:var(--muted);font-size:14px;}
.glegend u{display:inline-block;width:12px;height:12px;border-radius:3px;margin-right:6px;vertical-align:-1px;text-decoration:none;}
.k1{background:var(--leaf);} .k2{background:var(--gold);}
.callout{margin-top:14px;padding:11px 14px;border-radius:12px;font-weight:600;line-height:1.45;}
.callout.good{background:var(--leaf-soft);color:var(--forest);}
.callout.mid{background:var(--gold-soft);color:#6b4a00;}
.callout.bad{background:var(--rose-soft);color:#7d2f1d;}
.ymeta{margin-top:8px;color:var(--muted);font-size:14px;}
.crop{background:#fff;border:1px solid var(--line);border-radius:16px;padding:14px 16px 12px;margin-bottom:10px;}
.crop.best{border:1.5px solid var(--gold);background:linear-gradient(0deg,#fff,#fffaf0);}
.chead{display:flex;justify-content:space-between;align-items:baseline;gap:10px;}
.cname{font-weight:800;font-size:18px;color:var(--ink);}
.cpct{font-weight:800;font-size:20px;color:var(--forest);}
.badge{display:inline-block;background:var(--gold);color:#fff;font-size:12px;font-weight:600;border-radius:99px;padding:1px 10px;margin-left:8px;vertical-align:2px;}
.cbar{height:9px;background:var(--leaf-soft);border-radius:99px;margin:9px 0 10px;overflow:hidden;}
.cbar i{display:block;height:100%;border-radius:99px;}
.cbar i.hi{background:var(--leaf);} .cbar i.md{background:var(--gold);} .cbar i.lo{background:var(--rose);}
.chips{display:flex;flex-wrap:wrap;gap:6px;}
.chip{font-size:13px;padding:2px 10px;border-radius:99px;border:1px solid var(--line);}
.chip.ok{background:var(--leaf-soft);color:var(--forest);border-color:transparent;}
.chip.low,.chip.high{background:var(--gold-soft);color:#6b4a00;border-color:transparent;}
.stButton>button{border-radius:12px;font-weight:600;min-height:3rem;padding:0 1.6rem;}
.st-key-inputs,[data-testid="stVerticalBlockBorderWrapper"]:has(.panel-title){
 background:linear-gradient(160deg,#e6f3e8 0%,#fdf6e3 100%) !important;
 border:1px solid #cfe3d2 !important;border-radius:22px !important;
 box-shadow:0 10px 30px rgba(23,67,42,.08);padding:10px 8px 6px;}
.panel-title{font-weight:800;color:var(--forest);font-size:19px;margin:2px 0 8px;}
[data-testid="stWidgetLabel"] p,[data-testid="stWidgetLabel"] label,[data-testid="stWidgetLabel"] div{
 color:var(--forest) !important;font-weight:600 !important;}
div[data-baseweb="select"]>div,div[data-baseweb="input"],div[data-baseweb="base-input"],
[data-testid="stNumberInput"] input{background:#fff !important;color:var(--ink) !important;
 border-radius:12px !important;border-color:#cfe3d2 !important;}
div[data-baseweb="select"] span,div[data-baseweb="select"] div,div[data-baseweb="select"] svg{
 color:var(--ink) !important;fill:var(--ink) !important;}
div[data-baseweb="popover"] ul,div[data-baseweb="popover"] li{background:#fff !important;color:var(--ink) !important;}
div[data-baseweb="popover"] li:hover{background:var(--leaf-soft) !important;}
[data-testid="stNumberInput"] button{background:#f1f7f1 !important;color:var(--forest) !important;}
div[role="radiogroup"]{gap:8px 10px;}
div[role="radiogroup"]>label{background:#fff !important;border:1.5px solid #cfe3d2;border-radius:999px;padding:6px 14px 6px 10px;}
div[role="radiogroup"]>label p,div[role="radiogroup"]>label div{color:var(--ink) !important;}
div[role="radiogroup"]>label:has(input:checked){background:var(--leaf-soft) !important;border-color:var(--leaf);}
[data-testid="stCaptionContainer"],[data-testid="stCaptionContainer"] p{color:var(--muted) !important;}
[data-testid="stAlert"]{background:#fbf0d2 !important;border-radius:14px !important;}
[data-testid="stAlert"] *{color:#5a3d00 !important;}
[data-testid="stSpinner"] *{color:var(--forest) !important;}
[data-testid="stBaseButton-primary"],.stButton>button[kind="primary"]{
 background:linear-gradient(135deg,#2c7a4b,#43a066) !important;border:0 !important;
 box-shadow:0 8px 18px rgba(44,122,75,.28);}
[data-testid="stBaseButton-primary"] *,.stButton>button[kind="primary"] *{color:#fff !important;}
.stApp{color-scheme:light;}
"""


def inject_css():
    st.markdown("<style>" + CSS + "</style>", unsafe_allow_html=True)


def input_panel():
    """Bordered panel; the key gives it a CSS class (needs a recent Streamlit, older ones fall back)."""
    try:
        return st.container(border=True, key="inputs")
    except TypeError:
        return st.container(border=True)


def hero(title, intro):
    st.markdown(f'<div class="hero"><h1>{title}</h1><p>{intro}</p></div>', unsafe_allow_html=True)


def section(text):
    st.markdown(f'<div class="sec">{text}</div>', unsafe_allow_html=True)


def weather_tiles(x, feats):
    items = [("🌧️", x["ic_rain"], f"{feats['rain_total']:.0f}", "mm"),
             ("🌡️", x["ic_temp"], f"{feats['temp_mean']:.1f}", "°C"),
             ("☀️", x["ic_tmax"], f"{feats['tmax_mean']:.1f}", "°C"),
             ("💧", x["ic_rh"], f"{feats['rh_mean']:.0f}", "%")]
    html = "".join(f'<div class="tile"><div class="ic">{i}</div><div class="v">{v}<small>{u}</small></div>'
                   f'<div class="l">{l}</div></div>' for i, l, v, u in items)
    st.markdown(f'<div class="tiles">{html}</div>', unsafe_allow_html=True)


def yield_card(x, y_pred, typical, tone, msg):
    top = max(y_pred, typical) * 1.5
    p, a = min(100, y_pred / top * 100), min(100, typical / top * 100)
    st.markdown(
        f'<div class="ycard"><div class="ylabel">{x["metric"]}</div>'
        f'<div class="ynum">{y_pred:.2f}<span> t/ha</span></div>'
        f'<div class="gauge"><i class="gfill" style="width:{p:.0f}%"></i><b class="gavg" style="left:{a:.0f}%"></b></div>'
        f'<div class="glegend"><span><u class="k1"></u>{x["legend_pred"]} {y_pred:.2f}</span>'
        f'<span><u class="k2"></u>{x["legend_avg"]} {typical:.2f}</span></div>'
        f'<div class="callout {tone}">{msg}</div></div>',
        unsafe_allow_html=True)


def crop_card(x, r, best):
    tone = "hi" if r["pct"] >= 80 else ("md" if r["pct"] >= 60 else "lo")
    chips = "".join(f'<span class="chip {s}">{t}</span>' for t, s in r["notes"])
    badge = f'<span class="badge">{x["best"]}</span>' if best else ""
    st.markdown(
        f'<div class="crop{" best" if best else ""}"><div class="chead"><span class="cname">{r["fasal"]}{badge}</span>'
        f'<span class="cpct">{r["pct"]}%</span></div>'
        f'<div class="cbar"><i class="{tone}" style="width:{r["pct"]}%"></i></div><div class="chips">{chips}</div></div>',
        unsafe_allow_html=True)




# ==================================== 7. THE PAGE ========================================
def show_inputs(x):
    """The input panel. Returns what the farmer chose."""
    with input_panel():
        st.markdown(f'<div class="panel-title">🌿 {x["inputs"]}</div>', unsafe_allow_html=True)
        col1, col2 = st.columns(2)
        district = col1.selectbox(x["district"], sorted(COORDS), index=sorted(COORDS).index("PALAMU"))
        season = col2.radio(x["season"], ["kharif", "rabi"], format_func=lambda s: x[s])
        mode = st.radio(x["mode"], ["avg", "last"], format_func=lambda m: x[m])
        ph = st.number_input(x["ph"], min_value=3.0, max_value=10.0, value=None, step=0.1, placeholder=x["ph_hint"])
        clicked = st.button(x["button"], type="primary")
    n_years = 5 if mode == "avg" else 1
    return district, season, n_years, ph, clicked


def show_yield_prediction(x, features, district, season):
    """Rice in kharif, wheat in rabi: model prediction compared with the Jharkhand average."""
    crop = MODEL_FOR_SEASON[season]
    info = MODEL_INFO[crop]
    section("🌾 " + x["model_head"].format(h=info["hindi"], c=crop))
    try:
        saved = load_model(crop)
    except FileNotFoundError:
        st.warning(x["model_missing"].format(c=crop))
        return
    predicted, district_known = predict_yield(saved, features, district, season)
    average = saved["typical_yield"]
    if abs(predicted - average) < info["rmse"]:        # difference is smaller than the model's usual error
        tone, message = "mid", x["small_gap"].format(e=info["rmse"])
    elif predicted > average:
        tone, message = "good", x["better"]
    else:
        tone, message = "bad", x["worse"]
    yield_card(x, predicted, average, tone, message)
    if not district_known:
        st.warning(x["unknown"])
    st.caption(x["r2cap"].format(r=info["r2"]))


def show_other_crops(x, features, season, ph, lang):
    """Top 5 crops from the rule-based ranking."""
    section("🌱 " + x["other_head"])
    for position, crop in enumerate(rank_rule_crops(features, season, ph, lang)[:5]):
        crop_card(x, crop, best=(position == 0))
    if season == "rabi":
        st.caption(x["rabi_note"])
    st.caption(x["final"])


def main():
    st.set_page_config(page_title="Crop Advisor, Jharkhand", page_icon="🌾", layout="centered")
    inject_css()

    language = st.radio("भाषा / Language", ["हिन्दी", "English"], horizontal=True)
    lang = "hi" if language == "हिन्दी" else "en"
    x = T[lang]

    hero(x["title"], x["intro"])
    district, season, n_years, ph, clicked = show_inputs(x)
    if not clicked:
        return

    lat, lon = COORDS[district]
    try:
        with st.spinner(x["loading"]):
            features, years = season_features(lat, lon, season, n_years)
    except Exception as error:
        st.error(x["err_weather"].format(e=error))
        return

    section("🌦️ " + x["summary"])
    weather_tiles(x, features)
    st.caption(x["years"] + ", ".join(str(y) for y in sorted(years)))

    show_yield_prediction(x, features, district, season)
    show_other_crops(x, features, season, ph, lang)


if __name__ == "__main__":
    main()
