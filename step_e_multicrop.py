"""
Step E: multi-crop yield models for Jharkhand (with Bihar as extra training data).

It will:
 1. download NASA POWER weather for every district (first run only, then cached),
 2. build season-specific weather features (Kharif: Jun-Oct, Rabi: Nov-Mar),
 3. for each crop compare: baseline vs Jharkhand-only model vs Jharkhand+Bihar model,
    tested on Jharkhand years the model has never seen (leave-one-year-out),
 4. save one model per crop in the models/ folder and a results_summary.csv.
"""
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import requests
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# ----------------------------- settings you can change -----------------------------
CROPS = ["Rice", "Wheat", "Maize", "Gram"]      # add more crop names from the CSV later
DATA_FILE = "jharkhand_bihar_crop_yield.csv"
FEATURE_CACHE = Path("weather_features_all.csv")  # delete this file to re-download weather
ALPHA = 10                                        # Ridge strength (best value from step C)
# Season label in the CSV -> which weather window to use
SEASON_GROUP = {"Kharif": "kharif", "Autumn": "kharif", "Winter": "kharif", "Rabi": "rabi"}

# Approximate district HQ coordinates (lat, lon)
COORDS = {
    # Jharkhand
    "BOKARO": (23.67, 86.15), "CHATRA": (24.21, 84.87), "DEOGHAR": (24.48, 86.70),
    "DHANBAD": (23.80, 86.43), "DUMKA": (24.27, 87.25), "EAST SINGHBUM": (22.80, 86.20),
    "GARHWA": (24.16, 83.80), "GIRIDIH": (24.19, 86.30), "GODDA": (24.83, 87.21),
    "GUMLA": (23.04, 84.54), "HAZARIBAGH": (23.99, 85.36), "JAMTARA": (23.96, 86.80),
    "KHUNTI": (23.07, 85.28), "KODERMA": (24.47, 85.59), "LATEHAR": (23.74, 84.50),
    "LOHARDAGA": (23.43, 84.68), "PAKUR": (24.64, 87.84), "PALAMU": (24.04, 84.07),
    "RAMGARH": (23.63, 85.52), "RANCHI": (23.34, 85.31), "SAHEBGANJ": (25.25, 87.65),
    "SARAIKELA KHARSAWAN": (22.70, 85.93), "SIMDEGA": (22.62, 84.50),
    "WEST SINGHBHUM": (22.55, 85.81),
    # Bihar
    "ARARIA": (26.15, 87.52), "ARWAL": (25.25, 84.68), "AURANGABAD": (24.75, 84.37),
    "BANKA": (24.89, 87.03), "BEGUSARAI": (25.42, 86.13), "BHAGALPUR": (25.24, 87.01),
    "BHOJPUR": (25.56, 84.66), "BUXAR": (25.56, 83.98), "DARBHANGA": (26.16, 85.90),
    "GAYA": (24.80, 85.00), "GOPALGANJ": (26.47, 84.44), "JAMUI": (24.92, 86.22),
    "JEHANABAD": (25.21, 84.99), "KAIMUR (BHABUA)": (25.05, 83.61), "KATIHAR": (25.54, 87.57),
    "KHAGARIA": (25.50, 86.47), "KISHANGANJ": (26.10, 87.95), "LAKHISARAI": (25.17, 86.10),
    "MADHEPURA": (25.92, 86.79), "MADHUBANI": (26.35, 86.07), "MUNGER": (25.38, 86.47),
    "MUZAFFARPUR": (26.12, 85.39), "NALANDA": (25.20, 85.52), "NAWADA": (24.89, 85.54),
    "PASHCHIM CHAMPARAN": (26.80, 84.50), "PATNA": (25.59, 85.14),
    "PURBI CHAMPARAN": (26.65, 84.92), "PURNIA": (25.78, 87.47), "ROHTAS": (24.95, 84.03),
    "SAHARSA": (25.88, 86.60), "SAMASTIPUR": (25.86, 85.78), "SARAN": (25.78, 84.73),
    "SHEIKHPURA": (25.14, 85.84), "SHEOHAR": (26.52, 85.30), "SITAMARHI": (26.59, 85.49),
    "SIWAN": (26.22, 84.36), "SUPAUL": (26.12, 86.60), "VAISHALI": (25.69, 85.21),
}

WEATHER_COLS = ["rain_total", "temp_mean", "tmax_mean", "rh_mean", "solar_mean",
                "rainy_days", "max_dry_spell", "rain_m1", "rain_m2", "rain_m3", "rain_m4", "rain_m5"]
KHARIF_MONTHS = [6, 7, 8, 9, 10]
RABI_MONTHS = [11, 12, 1, 2, 3]


# ----------------------------------- weather ---------------------------------------
def longest_dry_spell(rain):
    best = cur = 0
    for dry in (rain < 1.0):
        cur = cur + 1 if dry else 0
        best = max(best, cur)
    return best


def get_daily_weather(name, lat, lon):
    url = ("https://power.larc.nasa.gov/api/temporal/daily/point"
           "?parameters=T2M,T2M_MAX,PRECTOTCORR,RH2M,ALLSKY_SFC_SW_DWN&community=AG"
           f"&longitude={lon}&latitude={lat}&start=19960101&end=20151231&format=JSON")
    last_error = None
    for _ in range(3):
        try:
            r = requests.get(url, timeout=240)
            r.raise_for_status()
            w = pd.DataFrame(r.json()["properties"]["parameter"]).replace(-999, np.nan)
            w.index = pd.to_datetime(w.index, format="%Y%m%d")
            return w
        except Exception as e:  # network hiccup: wait and retry
            last_error = e
            print("   retrying", name, "-", e)
            time.sleep(8)
    raise RuntimeError(f"Could not download weather for {name}: {last_error}")


def window_features(w, start, end, months):
    s = w.loc[start:end]
    if len(s) < 100:
        return None
    rain = s["PRECTOTCORR"]
    f = {"rain_total": rain.sum(), "temp_mean": s["T2M"].mean(), "tmax_mean": s["T2M_MAX"].mean(),
         "rh_mean": s["RH2M"].mean(), "solar_mean": s["ALLSKY_SFC_SW_DWN"].mean(),
         "rainy_days": int((rain > 2.5).sum()),
         "max_dry_spell": longest_dry_spell(rain.fillna(0).values)}
    by_month = rain.groupby(rain.index.month).sum()
    for i, m in enumerate(months, start=1):
        f[f"rain_m{i}"] = by_month.get(m, np.nan)
    return f


def district_features(w, district):
    """Weather features for every year and window.
    kharif : Jun-Oct of year Y
    rabiA  : Nov-Dec of Y and Jan-Mar of Y+1   (crop year = sowing year)
    rabiB  : Nov-Dec of Y-1 and Jan-Mar of Y   (crop year = harvest year)"""
    rows = []
    for y in range(1997, 2015):
        windows = {
            "kharif": (f"{y}-06-01", f"{y}-10-31", KHARIF_MONTHS),
            "rabiA": (f"{y}-11-01", f"{y + 1}-03-31", RABI_MONTHS),
            "rabiB": (f"{y - 1}-11-01", f"{y}-03-31", RABI_MONTHS),
        }
        for win, (a, b, months) in windows.items():
            f = window_features(w, a, b, months)
            if f is not None:
                rows.append({"District_Name": district, "Crop_Year": y, "window": win, **f})
    return pd.DataFrame(rows)


def load_weather_features(districts):
    if FEATURE_CACHE.exists():
        feats = pd.read_csv(FEATURE_CACHE)
        have = set(feats["District_Name"])
    else:
        feats, have = pd.DataFrame(), set()
    todo = [d for d in districts if d not in have]
    parts = [feats] if len(feats) else []
    for i, name in enumerate(todo, start=1):
        print(f"Downloading weather {i}/{len(todo)}: {name}")
        lat, lon = COORDS[name]
        parts.append(district_features(get_daily_weather(name, lat, lon), name))
        pd.concat(parts).to_csv(FEATURE_CACHE, index=False)  # save progress after every district
        time.sleep(2)
    return pd.concat(parts, ignore_index=True) if parts else feats


# ------------------------------------ data -----------------------------------------
def load_crop_data():
    df = pd.read_csv(DATA_FILE)
    for c in ["State_Name", "District_Name", "Season", "Crop"]:
        df[c] = df[c].astype(str).str.strip()
    df["District_Name"] = df["District_Name"].str.upper()
    df = df[df["Crop"].isin(CROPS)].copy()
    df["season_group"] = df["Season"].map(SEASON_GROUP)
    df = df.dropna(subset=["season_group"])
    unknown = sorted(set(df["District_Name"]) - set(COORDS))
    if unknown:
        print("Districts without coordinates (rows skipped):", unknown)
    df = df[df["District_Name"].isin(COORDS)]
    print("Rows used:", len(df))
    print(df.groupby(["Crop", "State_Name"]).size().unstack(fill_value=0))
    return df


def attach_weather(df, feats, rabi_align):
    d = df.copy()
    d["window"] = np.where(d["season_group"] == "kharif", "kharif", "rabi" + rabi_align)
    d = d.merge(feats, on=["District_Name", "Crop_Year", "window"], how="left")
    return d.dropna(subset=WEATHER_COLS).reset_index(drop=True)


def design_matrix(d):
    cat = pd.get_dummies(d[["State_Name", "season_group", "District_Name"]]).astype(float)
    return pd.concat([d[WEATHER_COLS], cat], axis=1)


def new_model():
    return make_pipeline(StandardScaler(), Ridge(alpha=ALPHA))


def scores(y, p):
    return {"RMSE": mean_squared_error(y, p) ** 0.5, "MAE": mean_absolute_error(y, p), "R2": r2_score(y, p)}


# ---------------------------------- evaluation -------------------------------------
def pick_rabi_alignment(df, feats):
    """Crop-year labels can mean sowing year or harvest year. Try both and keep the better one."""
    rabi = df[df["season_group"] == "rabi"]
    if rabi.empty:
        return "A"
    crop = rabi["Crop"].value_counts().index[0]
    out = {}
    for align in ["A", "B"]:
        d = attach_weather(df[(df["Crop"] == crop) & (df["season_group"] == "rabi")], feats, align)
        X, y, yrs = design_matrix(d), d["Yield"].values, d["Crop_Year"].values
        p = np.zeros(len(y))
        for yr in np.unique(yrs):
            te = yrs == yr
            p[te] = new_model().fit(X[~te], y[~te]).predict(X[te])
        out[align] = mean_squared_error(y, p) ** 0.5
    best = min(out, key=out.get)
    print(f"Rabi weather alignment test on {crop}: A (sowing year) RMSE={out['A']:.3f}, "
          f"B (harvest year) RMSE={out['B']:.3f} -> using {best}")
    return best


def evaluate_crop(d, crop):
    X, y = design_matrix(d), d["Yield"].values
    is_jh = (d["State_Name"] == "Jharkhand").values
    years = d["Crop_Year"].values
    jh_years = sorted(np.unique(years[is_jh]))
    yt, p_base, p_jh, p_all = [], [], [], []
    for yr in jh_years:
        te = is_jh & (years == yr)
        tr_all = years != yr
        tr_jh = tr_all & is_jh
        if tr_jh.sum() < 20:
            continue
        grp = d[tr_jh].groupby(["District_Name", "season_group"])["Yield"].mean()
        keys = zip(d.loc[te, "District_Name"], d.loc[te, "season_group"])
        p_base += [grp.get(k, y[tr_jh].mean()) for k in keys]
        p_jh += list(new_model().fit(X[tr_jh], y[tr_jh]).predict(X[te]))
        p_all += list(new_model().fit(X[tr_all], y[tr_all]).predict(X[te]))
        yt += list(y[te])
    yt = np.array(yt)
    res = {"Baseline (district mean)": scores(yt, p_base),
           "Jharkhand-only model": scores(yt, p_jh),
           "Jharkhand+Bihar model": scores(yt, p_all)}
    table = pd.DataFrame(res).T.round(3)
    table.insert(0, "Crop", crop)
    return table, X, y, is_jh


def main():
    df = load_crop_data()
    feats = load_weather_features(sorted(df["District_Name"].unique()))
    rabi_align = pick_rabi_alignment(df, feats)

    Path("models").mkdir(exist_ok=True)
    all_tables = []
    for crop in CROPS:
        sub = df[df["Crop"] == crop]
        if sub.empty:
            print(f"\n{crop}: no rows, skipped")
            continue
        d = attach_weather(sub, feats, rabi_align)
        print(f"\n===== {crop}: {int((d.State_Name == 'Jharkhand').sum())} Jharkhand rows, "
              f"{int((d.State_Name == 'Bihar').sum())} Bihar rows =====")
        table, X, y, is_jh = evaluate_crop(d, crop)
        print("Tested on Jharkhand years the model never saw:")
        print(table.drop(columns="Crop").to_string())
        all_tables.append(table.reset_index().rename(columns={"index": "Model"}))

        use_bihar = table.loc["Jharkhand+Bihar model", "RMSE"] <= table.loc["Jharkhand-only model", "RMSE"]
        train = np.ones(len(y), dtype=bool) if use_bihar else is_jh
        final = new_model().fit(X[train], y[train])
        joblib.dump({"model": final, "columns": list(X.columns), "weather_cols": WEATHER_COLS,
                     "rabi_align": rabi_align, "uses_bihar": bool(use_bihar),
                     "typical_yield": float(np.mean(y[is_jh]))},
                    f"models/{crop.replace(' ', '_')}.joblib")
        print("Saved model:", "Jharkhand+Bihar" if use_bihar else "Jharkhand-only")

    if all_tables:
        pd.concat(all_tables).to_csv("results_summary.csv", index=False)
        print("\nSaved results_summary.csv and models/*.joblib")


if __name__ == "__main__":
    main()
