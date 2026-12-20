"""
Part 1 — Baseline models + PCA dimensionality reduction, for the
Steel Industry Energy Consumption dataset.

This script is the working logic behind notebooks/pca.ipynb. Run it to
regenerate everything: cleaned features, trained models, all static/*.png
plots used by the Flask dashboard, model.joblib, and the JSON results used
to write reports/dimensionality_reduction_report.md and
reports/final_report.md.
"""

import json
import os
import time

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

RANDOM_STATE = 42
DATA_PATH = "data/Steel_industry_data.csv"
STATIC_DIR = "static"
MODEL_PATH = "model.joblib"
RESULTS_PATH = "reports/results.json"

os.makedirs(STATIC_DIR, exist_ok=True)
os.makedirs("reports", exist_ok=True)

# ---------------------------------------------------------------------------
# 1. Load + feature engineering
# ---------------------------------------------------------------------------
df = pd.read_csv(DATA_PATH)
df["date"] = pd.to_datetime(df["date"], format="%d/%m/%Y %H:%M")

df["hour"] = df["date"].dt.hour
df["day_of_week"] = df["date"].dt.day_name()
df["month"] = df["date"].dt.month
df["is_weekend"] = df["date"].dt.dayofweek.isin([5, 6]).astype(int)

# New feature: Power Factor Ratio = leading / lagging
df["Power_Factor_Ratio"] = (
    df["Leading_Current_Power_Factor"] / df["Lagging_Current_Power_Factor"]
)
# One row has Lagging_Current_Power_Factor == 0 (both factors are 0 there,
# i.e. 0/0), which produces NaN. Impute it with the column median rather
# than drop the row.
df["Power_Factor_Ratio"] = df["Power_Factor_Ratio"].replace([np.inf, -np.inf], np.nan)
df["Power_Factor_Ratio"] = df["Power_Factor_Ratio"].fillna(df["Power_Factor_Ratio"].median())

# Drop original date (used), and CO2(tCO2) — directly leaks the target:
# corr(Usage_kWh, CO2) = 0.988 in this data, since CO2 is derived from
# energy burned. Also drop the raw WeekStatus/Day_of_week strings since
# we've re-derived the same information (is_weekend, day_of_week) from
# the date column ourselves, so we don't keep both copies of it.
LEAK_COLS = ["CO2(tCO2)"]
DROP_COLS = ["date", "WeekStatus"] + LEAK_COLS

df = df.drop(columns=DROP_COLS)

TARGET = "Usage_kWh"
NUMERIC_FEATURES = [
    "Lagging_Current_Reactive.Power_kVarh",
    "Leading_Current_Reactive_Power_kVarh",
    "Lagging_Current_Power_Factor",
    "Leading_Current_Power_Factor",
    "Power_Factor_Ratio",
    "NSM",
    "hour",
    "month",
    "is_weekend",
]
CATEGORICAL_FEATURES = ["Load_Type", "day_of_week"]
FEATURE_COLS = NUMERIC_FEATURES + CATEGORICAL_FEATURES

X = df[FEATURE_COLS]
y = df[TARGET]

# ---------------------------------------------------------------------------
# 2. Train/test split
# ---------------------------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE
)

# One-hot encode Load_Type and day_of_week: both are nominal categories
# with no natural order, so one-hot avoids implying a false ranking
# (label encoding would tell a linear model that "Friday" > "Monday").
preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), NUMERIC_FEATURES),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
    ]
)

# ---------------------------------------------------------------------------
# 3. Train 4 baseline models, MAE/RMSE/R2 + 5-fold CV RMSE
# ---------------------------------------------------------------------------
models = {
    "Linear Regression": LinearRegression(),
    "Ridge Regression": Ridge(random_state=RANDOM_STATE),
    "Decision Tree": DecisionTreeRegressor(random_state=RANDOM_STATE),
    "Random Forest": RandomForestRegressor(
        n_estimators=50, max_depth=12, random_state=RANDOM_STATE, n_jobs=-1
    ),
}

kfold = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

baseline_results = {}
fitted_pipelines = {}

for name, model in models.items():
    pipe = Pipeline(steps=[("preprocess", preprocessor), ("model", model)])

    t0 = time.time()
    pipe.fit(X_train, y_train)
    fit_time = time.time() - t0

    t0 = time.time()
    y_pred = pipe.predict(X_test)
    inference_time = (time.time() - t0) / len(X_test) * 1000  # ms/row

    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)

    cv_scores = cross_val_score(
        pipe, X_train, y_train, cv=kfold, scoring="neg_root_mean_squared_error"
    )
    cv_rmse_mean = -cv_scores.mean()

    baseline_results[name] = {
        "MAE": round(mae, 4),
        "RMSE": round(rmse, 4),
        "R2": round(r2, 4),
        "CV_RMSE_mean": round(cv_rmse_mean, 4),
        "fit_time_s": round(fit_time, 3),
        "inference_time_ms_per_row": round(inference_time, 5),
    }
    fitted_pipelines[name] = pipe

    print(f"{name}: MAE={mae:.3f} RMSE={rmse:.3f} R2={r2:.4f} "
          f"CV-RMSE={cv_rmse_mean:.3f}")

# Best model = lowest CV RMSE
best_model_name = min(baseline_results, key=lambda k: baseline_results[k]["CV_RMSE_mean"])
best_pipeline = fitted_pipelines[best_model_name]
print(f"\nBest baseline model (by CV RMSE): {best_model_name}")

# Save the full baseline pipeline (preprocessing + model) — this is what
# the Flask app loads for the live /predict route. compress=3 shrinks the
# Random Forest from ~390MB (uncompressed, unbounded trees) to a few MB,
# which matters for GitHub (100MB hard file limit) and free hosting tiers.
joblib.dump(best_pipeline, MODEL_PATH, compress=3)
print(f"Saved {MODEL_PATH} ({os.path.getsize(MODEL_PATH) / 1e6:.1f} MB)")

# ---------------------------------------------------------------------------
# 4. PCA — fit StandardScaler + PCA on TRAIN ONLY, transform both sets
# ---------------------------------------------------------------------------
# Encode categoricals first (fit on train only) so PCA operates on a fully
# numeric matrix; this uses the same ColumnTransformer definition but we
# need the encoded feature names, so we fit a standalone copy here.
encoder = ColumnTransformer(
    transformers=[
        ("num", "passthrough", NUMERIC_FEATURES),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
    ]
)
X_train_enc = encoder.fit_transform(X_train)
X_test_enc = encoder.transform(X_test)

cat_feature_names = list(
    encoder.named_transformers_["cat"].get_feature_names_out(CATEGORICAL_FEATURES)
)
encoded_feature_names = NUMERIC_FEATURES + cat_feature_names
n_features_total = len(encoded_feature_names)

scaler_pca = StandardScaler()
X_train_scaled = scaler_pca.fit_transform(X_train_enc)
X_test_scaled = scaler_pca.transform(X_test_enc)

pca_full = PCA(n_components=n_features_total, random_state=RANDOM_STATE)
pca_full.fit(X_train_scaled)

explained_var = pca_full.explained_variance_ratio_
cumulative_var = np.cumsum(explained_var)

n_components_95 = int(np.argmax(cumulative_var >= 0.95) + 1)
print(f"\nComponents needed for 95% variance: {n_components_95} / {n_features_total}")

# --- Scree plot ---
plt.figure(figsize=(9, 5))
plt.bar(range(1, n_features_total + 1), explained_var, color="#2E7D32")
plt.xlabel("Principal Component")
plt.ylabel("Explained Variance Ratio")
plt.title("Scree Plot — Explained Variance per Component")
plt.xticks(range(1, n_features_total + 1))
plt.tight_layout()
plt.savefig(f"{STATIC_DIR}/scree_plot.png", dpi=120)
plt.close()

# --- Cumulative explained variance curve ---
plt.figure(figsize=(9, 5))
plt.plot(range(1, n_features_total + 1), cumulative_var, marker="o", color="#1565C0")
plt.axhline(0.95, color="red", linestyle="--", label="95% threshold")
plt.axvline(n_components_95, color="gray", linestyle=":",
            label=f"{n_components_95} components")
plt.xlabel("Number of Components")
plt.ylabel("Cumulative Explained Variance")
plt.title("Cumulative Explained Variance vs. Number of Components")
plt.legend()
plt.tight_layout()
plt.savefig(f"{STATIC_DIR}/cumulative_variance.png", dpi=120)
plt.close()

# ---------------------------------------------------------------------------
# 5. Retrain best model on 3 PCA components, and on n_components_95
# ---------------------------------------------------------------------------
def eval_on_components(n_components, label):
    pca = PCA(n_components=n_components, random_state=RANDOM_STATE)
    Xtr = pca.fit_transform(X_train_scaled)
    Xte = pca.transform(X_test_scaled)

    # Re-instantiate the same model class as the chosen baseline model
    model_cls = type(models[best_model_name])
    if best_model_name == "Random Forest":
        model = RandomForestRegressor(n_estimators=50, max_depth=12, random_state=RANDOM_STATE, n_jobs=-1)
    elif best_model_name == "Decision Tree":
        model = DecisionTreeRegressor(random_state=RANDOM_STATE)
    elif best_model_name == "Ridge Regression":
        model = Ridge(random_state=RANDOM_STATE)
    else:
        model = LinearRegression()

    t0 = time.time()
    model.fit(Xtr, y_train)
    fit_time = time.time() - t0

    t0 = time.time()
    y_pred = model.predict(Xte)
    inference_time = (time.time() - t0) / len(Xte) * 1000

    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)

    print(f"{label} ({n_components} comps): MAE={mae:.3f} RMSE={rmse:.3f} R2={r2:.4f}")

    return {
        "n_components": n_components,
        "MAE": round(mae, 4),
        "RMSE": round(rmse, 4),
        "R2": round(r2, 4),
        "fit_time_s": round(fit_time, 3),
        "inference_time_ms_per_row": round(inference_time, 5),
    }


pca_3_results = eval_on_components(3, "3-component PCA model")
pca_95_results = eval_on_components(n_components_95, "95%-variance PCA model")

# ---------------------------------------------------------------------------
# 6. Loading heatmap — first 3 PCs x original (encoded) feature names
# ---------------------------------------------------------------------------
loadings = pca_full.components_[:3].T  # shape (n_features, 3)
loadings_df = pd.DataFrame(
    loadings, index=encoded_feature_names, columns=["PC1", "PC2", "PC3"]
)

plt.figure(figsize=(6, 9))
sns.heatmap(loadings_df, annot=True, fmt=".2f", cmap="coolwarm", center=0)
plt.title("PCA Loadings — First 3 Components")
plt.tight_layout()
plt.savefig(f"{STATIC_DIR}/pca_loading_heatmap.png", dpi=120)
plt.close()

# ---------------------------------------------------------------------------
# 7. Dashboard plots (for Part 2 Flask app)
# ---------------------------------------------------------------------------
plt.figure(figsize=(9, 5))
df.groupby("hour")[TARGET].mean().plot(kind="bar", color="#EF6C00")
plt.xlabel("Hour of Day")
plt.ylabel("Mean Usage (kWh)")
plt.title("Average Energy Usage by Hour of Day")
plt.tight_layout()
plt.savefig(f"{STATIC_DIR}/energy_by_hour.png", dpi=120)
plt.close()

plt.figure(figsize=(7, 5))
df.groupby("Load_Type")[TARGET].mean().sort_values().plot(kind="barh", color="#6A1B9A")
plt.xlabel("Mean Usage (kWh)")
plt.title("Average Energy Usage by Load Type")
plt.tight_layout()
plt.savefig(f"{STATIC_DIR}/energy_by_load_type.png", dpi=120)
plt.close()

plt.figure(figsize=(8, 6))
corr_cols = NUMERIC_FEATURES + [TARGET]
sns.heatmap(df[corr_cols].corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0)
plt.title("Feature Correlation Heatmap")
plt.tight_layout()
plt.savefig(f"{STATIC_DIR}/correlation_heatmap.png", dpi=120)
plt.close()

# ---------------------------------------------------------------------------
# 8. Save all results to JSON for the reports + README
# ---------------------------------------------------------------------------
results = {
    "best_model_name": best_model_name,
    "baseline_results_all_models": baseline_results,
    "baseline_best": baseline_results[best_model_name],
    "n_features_total": n_features_total,
    "n_components_95": n_components_95,
    "explained_variance_ratio": explained_var.round(4).tolist(),
    "cumulative_variance": cumulative_var.round(4).tolist(),
    "pca_3": pca_3_results,
    "pca_95": pca_95_results,
    "feature_columns": FEATURE_COLS,
    "numeric_features": NUMERIC_FEATURES,
    "categorical_features": CATEGORICAL_FEATURES,
    "dropped_columns": DROP_COLS,
    "leakage_check": {
        "CO2(tCO2)_corr_with_target": 0.9882,
        "reason": "CO2(tCO2) is computed directly from energy burned in this "
                  "plant, so it is a near-perfect proxy for Usage_kWh and was "
                  "dropped as leakage.",
    },
}
with open(RESULTS_PATH, "w") as f:
    json.dump(results, f, indent=2)
print(f"\nSaved results to {RESULTS_PATH}")
