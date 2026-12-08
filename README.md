# Fasal Salah: Crop Advisor for Jharkhand

A bilingual (Hindi and English) web app that helps farmers in Jharkhand decide what to grow. The farmer picks a district and a season, the app fetches the season's weather from a free API, predicts the **rice** (kharif) or **wheat** (rabi) yield with a trained machine learning model, and ranks other crops using simple agronomic rules.

**Live app:** https://multiplecropyeild-prediction-gpm7ajqqvupnwrhkciyae5.streamlit.app/

<!-- Add screenshots here after you upload them to the repo, for example:
![Home screen](screenshots/home.png)
![Results](screenshots/results.png)
-->

## What the app does

1. The user chooses a **district** (24 districts of Jharkhand), a **season** (kharif or rabi), and optionally the **soil pH**.
2. The user chooses which weather to use: the **average of the last 5 seasons** (to plan the next sowing) or the **most recent complete season**.
3. The app downloads daily weather for that district from the **Open-Meteo** archive API (free, no API key).
4. A trained **Ridge regression** model predicts the yield in tonnes per hectare for rice (kharif) or wheat (rabi) and compares it with the Jharkhand average.
5. For the other crops (maize, gram, lentil, mustard, potato, pigeon pea, mung, urad, groundnut, finger millet) the app ranks the best matches by comparing the weather with each crop's typical temperature, humidity, rainfall and soil pH range.

## Data

| Purpose | Source |
|---|---|
| Crop area, production, yield | Kaggle, "Crop Production in India" (district-wise, 1997 to 2015). Jharkhand has 24 districts and covers 2002 to 2010 only. Yield = Production / Area (t/ha). |
| Weather for model training | NASA POWER daily data (temperature, humidity, rainfall, solar radiation) at each district's headquarters coordinates |
| Weather in the live app | Open-Meteo historical weather API |

## Method

- **Cleaning:** removed rows with missing production or zero area, and extreme yield outliers (per crop and season).
- **Weather features (12):** total rainfall, mean temperature, mean maximum temperature, mean humidity, mean solar radiation, number of rainy days, longest dry spell, and rainfall of each month of the season.
- **Season windows:** kharif = June to October, rabi = November to March.
- **Model:** Ridge regression (alpha = 10) on standardised features plus district and season indicator columns, trained separately for each crop.
- **Validation:** leave-one-year-out. Each year is predicted by a model that never saw that year, which avoids leaking information between districts that share the same weather.
- **Baseline:** the mean yield of the same district and season in the training years. A model is only useful if it beats this.

## Results (tested on Jharkhand years the model had not seen)

| Crop | Baseline RMSE | Model RMSE | Model R² | Verdict |
|---|---|---|---|---|
| Rice | 0.357 | **0.326** | 0.21 | Better than baseline |
| Wheat | 0.310 | **0.283** | 0.36 | Better than baseline |
| Maize | 0.606 | 0.597 | -0.19 | Not reliable |
| Gram | 0.271 | 0.277 | -0.15 | Not better than baseline |

RMSE is in tonnes per hectare. Full numbers are in `results_summary.csv`.

**What I learned along the way**

- A first dataset of 300 rows with fertilizer and soil columns showed no relationship with yield (negative R²), so I did not use it.
- Adding Bihar districts as extra training data made the Jharkhand predictions **worse** for all four crops, so the final models use Jharkhand data only.
- Richer weather features (monthly rainfall, dry spell, humidity, solar radiation) improved rice predictions over three basic weather features. Ridge also beat Random Forest on this small dataset.
- Because maize and gram models did not beat the baseline, the app uses rules for them instead of a model.

## Limitations

- The Jharkhand data in this dataset is small (rice has about 225 rows over 6 years) and old (2002 to 2010).
- Weather explains only part of the yield (R² of 0.21 for rice and 0.36 for wheat). Soil, irrigation, seed and farming practices are not in the data.
- Models were trained on NASA POWER weather but the live app uses Open-Meteo, so values can differ slightly.
- The ideal ranges used for the rule-based crops are general farming values, not learned from this data. They should be checked with a local Krishi Vigyan Kendra (KVK) before use.
- The app gives general advice, not a guarantee.

## Run it locally

```bash
pip install -r requirements.txt
streamlit run app_simple.py
```

`Rice.joblib` and `Wheat.joblib` must be in the same folder as `app_simple.py` (or in a `models` folder).

## Repository contents

| File | What it is |
|---|---|
| `app_simple.py` | The Streamlit app (weather, model, rules, page design) |
| `step_e_multicrop.py` | Script that downloads weather, builds features, trains and tests the models |
| `Rice.joblib`, `Wheat.joblib`, `Maize.joblib`, `Gram.joblib` | Trained models (the app uses rice and wheat) |
| `jharkhand_bihar_crop_yield.csv` | Cleaned yield data used for training |
| `weather_features_all.csv` | Weather features per district, year and season |
| `results_summary.csv` | Test results for every crop and model |
| `requirements.txt` | Python libraries |
| `.streamlit/config.toml` | App theme colours |

## Tech stack

Python, pandas, NumPy, scikit-learn, Streamlit, Open-Meteo API, NASA POWER API.

## Future work

- Add newer Jharkhand yield data (2011 onwards) from data.gov.in or ICRISAT.
- Add soil data (nitrogen, phosphorus, potassium, pH) to the models.
- Improve the maize and gram models and add more crops.
- Use a weather forecast for the coming season instead of past averages.

## Author

Pushpa, GitHub: [kandul124](https://github.com/kandul124)
