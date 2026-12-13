# NASA Kepler Exoplanet Classifier

## About Dataset

This project models Kepler Objects of Interest (KOI) from the official NASA Exoplanet Archive (`cumulative` table via TAP API), containing 9,564 transit signals categorized as `CONFIRMED` exoplanets (2,748), `FALSE POSITIVE` detections (4,839), and unvetted `CANDIDATE` objects (1,977).

**Anti-Leakage Design:** Two deliberate safeguards prevent inflated, non-generalizing metrics. First, vetting-derived columns such as `koi_score` and `koi_fpflag_*` are intentionally excluded because they originate from the same vetting pipeline that assigned `koi_disposition`; feeding them to a classifier leaks the answer key. Second, because a single host star (`kepid`) can harbor multiple KOI transit signals, we split labeled data using `GroupShuffleSplit` grouped by `kepid` so no star appears in both training and test sets.

Using `StandardScaler` on the nine physical transit/stellar features and `OneHotEncoder` on a leak-free spectral class (`star_type` binned from `koi_steff`), we compare Ridge/Lasso logistic regression, Decision Tree, Random Forest, KNN, SVC, Gaussian Naive Bayes, XGBoost, and a PyTorch LSTM. Only the single best generalized pipeline is exported to `kepler_model.pkl`, paired with a 10%–100% learning curve experiment, feature importance analysis, and ranked `CANDIDATE` planet predictions in `cleaned_kepler_koi.csv`.

## Dataset Features

- **kepid:** Kepler Input Catalog star identifier (used for grouped splitting to prevent star-level leakage).
- **koi_period:** Orbital period in days.
- **koi_duration:** Transit duration in hours.
- **koi_depth:** Transit depth in parts per million (ppm).
- **koi_prad:** Estimated planetary radius in Earth radii.
- **koi_teq:** Estimated equilibrium temperature in Kelvin.
- **koi_insol:** Insolation flux in Earth flux units.
- **koi_model_snr:** Transit signal-to-noise ratio.
- **koi_steff:** Host star effective temperature in Kelvin.
- **koi_srad:** Host star radius in Solar radii.
- **star_type:** Spectral class (`M`, `K`, `G`, `F`, `A_Hot`) derived from `koi_steff` (categorical).
- **koi_disposition:** Official disposition (`CONFIRMED`, `FALSE POSITIVE`, or held-out `CANDIDATE`).

## Potential Applications

- Prioritizing unvetted Kepler `CANDIDATE` objects for spectroscopic follow-up observation.
- Studying how transit signal-to-noise ratio, orbital period, and planet radius separate real exoplanets from astrophysical false positives.
- Analyzing data-efficiency via learning curves across 10% to 100% of training stars.

## Learning Objectives

- Identify and eliminate target leakage (`koi_score`, `koi_fpflag_*`) and group leakage (`kepid`) in scientific ML pipelines.
- Compare linear regularization (Ridge/Lasso) against ensemble, kernel, probabilistic, and neural classifiers inside a unified `ColumnTransformer` pipeline.
- Interpret learning curves and feature importances beyond a single headline accuracy score.

## Dataset Characteristics

- **Source:** Official NASA Exoplanet Archive TAP Service (`https://exoplanetarchive.ipac.caltech.edu/TAP/sync`, `cumulative` table).
- **Records:** 9,564 KOIs total (7,587 labeled `CONFIRMED`/`FALSE POSITIVE` + 1,977 `CANDIDATE` targets).
- **Format:** Tabular CSV (`data/kepler_koi_raw.csv` and `cleaned_kepler_koi.csv`).
- **Domain:** Observational astronomy and exoplanet transit vetting.

This project pairs reproducible notebook-first cleaning and model selection in `EDA.ipynb` with an interactive dashboard in `app.py`.

## Live App

Explore the deployed interactive dashboard on Streamlit Community Cloud: https://nasakeplerexoplanetclassifier-8bc2jppptrhcdxagijsn4c.streamlit.app/
