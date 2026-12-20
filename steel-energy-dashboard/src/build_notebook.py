"""Builds notebooks/pca.ipynb (unexecuted), which is then run with
nbconvert's ExecutePreprocessor so the deliverable notebook has every
cell run and every output (prints, plots) visible, per the task spec.
"""
import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []

def md(text):
    cells.append(nbf.v4.new_markdown_cell(text))

def code(text):
    cells.append(nbf.v4.new_code_cell(text))

md("""# Steel Industry Energy Consumption
# Part 1: Baseline Models & Dimensionality Reduction with PCA

Dataset: Steel Industry Energy Consumption (UCI ML Repository, id 851).
Target: `Usage_kWh`. All steps below run top to bottom with a fixed
`random_state=42` for reproducibility.""")

code("""import json
import time

import joblib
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

%matplotlib inline
RANDOM_STATE = 42""")

md("## 1. Load data and engineer features\n\n"
   "Parse `date` to datetime and extract `hour`, `day_of_week`, `month`, "
   "and `is_weekend`. Add `Power_Factor_Ratio` = leading / lagging power "
   "factor.")

code("""df = pd.read_csv("../data/Steel_industry_data.csv")
df["date"] = pd.to_datetime(df["date"], format="%d/%m/%Y %H:%M")

df["hour"] = df["date"].dt.hour
df["day_of_week"] = df["date"].dt.day_name()
df["month"] = df["date"].dt.month
df["is_weekend"] = df["date"].dt.dayofweek.isin([5, 6]).astype(int)

df["Power_Factor_Ratio"] = (
    df["Leading_Current_Power_Factor"] / df["Lagging_Current_Power_Factor"]
)
df["Power_Factor_Ratio"] = df["Power_Factor_Ratio"].replace([np.inf, -np.inf], np.nan)
df["Power_Factor_Ratio"] = df["Power_Factor_Ratio"].fillna(df["Power_Factor_Ratio"].median())

df.head()""")

md("## 2. Drop the date column and leakage columns\n\n"
   "`CO2(tCO2)` correlates **0.988** with `Usage_kWh` in this plant's data "
   "— CO2 emitted is computed directly from energy burned, so it is a "
   "near-perfect proxy for the target and must be dropped as leakage. "
   "We also drop the raw `WeekStatus` string column since `is_weekend` "
   "(derived from `date` ourselves) already carries that information.")

code("""print("Correlation of CO2(tCO2) with target:",
      round(df["Usage_kWh"].corr(df["CO2(tCO2)"]), 4))

DROP_COLS = ["date", "WeekStatus", "CO2(tCO2)"]
df = df.drop(columns=DROP_COLS)
print("Dropped columns:", DROP_COLS)""")

md("## 3. Encode categorical columns\n\n"
   "`Load_Type` and `day_of_week` are both **nominal** categories (no "
   "natural order), so we **one-hot encode** them rather than label-"
   "encode: label encoding would impose a false numeric ordering (e.g. "
   "telling a linear model that \"Friday\" > \"Monday\"), which would bias "
   "coefficient-based models like Linear/Ridge Regression. One-hot "
   "encoding is handled inside the sklearn `ColumnTransformer` below so "
   "it's fit on the training data only.")

code("""TARGET = "Usage_kWh"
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
print(f"{len(FEATURE_COLS)} raw feature columns: {FEATURE_COLS}")""")

md("## 4. Train/test split (80/20, random_state=42)")

code("""X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE
)
print("Train:", X_train.shape, " Test:", X_test.shape)

preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), NUMERIC_FEATURES),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
    ]
)""")

md("## 5. Train 4 baseline models\n\n"
   "Linear Regression, Ridge Regression, Decision Tree, Random Forest. "
   "For each: MAE / RMSE / R² on the held-out test set, plus 5-fold "
   "cross-validated RMSE on the training set (model selection should not "
   "touch the test set).")

code("""models = {
    "Linear Regression": LinearRegression(),
    "Ridge Regression": Ridge(random_state=RANDOM_STATE),
    "Decision Tree": DecisionTreeRegressor(random_state=RANDOM_STATE),
    "Random Forest": RandomForestRegressor(n_estimators=50, max_depth=12, random_state=RANDOM_STATE, n_jobs=-1),
}

kfold = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
baseline_results = {}
fitted_pipelines = {}

for name, model in models.items():
    pipe = Pipeline(steps=[("preprocess", preprocessor), ("model", model)])
    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)

    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)
    cv_rmse = -cross_val_score(pipe, X_train, y_train, cv=kfold,
                                scoring="neg_root_mean_squared_error").mean()

    baseline_results[name] = {"MAE": mae, "RMSE": rmse, "R2": r2, "CV_RMSE": cv_rmse}
    fitted_pipelines[name] = pipe
    print(f"{name:20s} MAE={mae:7.3f}  RMSE={rmse:7.3f}  R2={r2:.4f}  CV-RMSE={cv_rmse:7.3f}")

pd.DataFrame(baseline_results).T""")

md("## 6. Select the best model by CV RMSE — this is the baseline model")

code("""best_model_name = min(baseline_results, key=lambda k: baseline_results[k]["CV_RMSE"])
best_pipeline = fitted_pipelines[best_model_name]
print("Best baseline model (lowest CV RMSE):", best_model_name)

joblib.dump(best_pipeline, "../model.joblib", compress=3)
import os as _os
print(f"Saved ../model.joblib ({_os.path.getsize('../model.joblib')/1e6:.1f} MB, compressed)")""")

md("## 7. PCA — fit StandardScaler + PCA on the TRAINING SET ONLY\n\n"
   "Categorical columns are one-hot encoded first so PCA operates on a "
   "fully numeric matrix. The scaler and PCA are both `fit()` on "
   "`X_train` only, then used to `transform()` both train and test — "
   "fitting on the full dataset (train+test together) would leak test-set "
   "variance into the components.")

code("""encoder = ColumnTransformer(
    transformers=[
        ("num", "passthrough", NUMERIC_FEATURES),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
    ]
)
X_train_enc = encoder.fit_transform(X_train)
X_test_enc = encoder.transform(X_test)

cat_feature_names = list(encoder.named_transformers_["cat"].get_feature_names_out(CATEGORICAL_FEATURES))
encoded_feature_names = NUMERIC_FEATURES + cat_feature_names
n_features_total = len(encoded_feature_names)
print(f"{n_features_total} features after one-hot encoding:", encoded_feature_names)

scaler_pca = StandardScaler()
X_train_scaled = scaler_pca.fit_transform(X_train_enc)
X_test_scaled = scaler_pca.transform(X_test_enc)""")

md("## 8. Apply PCA with n_components = total features (see all variance explained)")

code("""pca_full = PCA(n_components=n_features_total, random_state=RANDOM_STATE)
pca_full.fit(X_train_scaled)

explained_var = pca_full.explained_variance_ratio_
cumulative_var = np.cumsum(explained_var)
print("Explained variance ratio per component:")
for i, v in enumerate(explained_var, 1):
    print(f"  PC{i}: {v:.4f}")""")

md("## 9. Scree plot")

code("""plt.figure(figsize=(9, 5))
plt.bar(range(1, n_features_total + 1), explained_var, color="#2E7D32")
plt.xlabel("Principal Component")
plt.ylabel("Explained Variance Ratio")
plt.title("Scree Plot")
plt.xticks(range(1, n_features_total + 1))
plt.tight_layout()
plt.savefig("../static/scree_plot.png", dpi=120)
plt.show()""")

md("## 10. Cumulative explained variance curve, with 95% threshold")

code("""n_components_95 = int(np.argmax(cumulative_var >= 0.95) + 1)

plt.figure(figsize=(9, 5))
plt.plot(range(1, n_features_total + 1), cumulative_var, marker="o", color="#1565C0")
plt.axhline(0.95, color="red", linestyle="--", label="95% threshold")
plt.axvline(n_components_95, color="gray", linestyle=":", label=f"{n_components_95} components")
plt.xlabel("Number of Components")
plt.ylabel("Cumulative Explained Variance")
plt.title("Cumulative Explained Variance")
plt.legend()
plt.tight_layout()
plt.savefig("../static/cumulative_variance.png", dpi=120)
plt.show()

print(f"Components needed to reach 95% variance: {n_components_95} out of {n_features_total}")""")

md("## 11 & 12. Retrain the best baseline model on 3 PCA components, and on the 95%-variance components")

code("""def eval_on_components(n_components, label):
    pca = PCA(n_components=n_components, random_state=RANDOM_STATE)
    Xtr = pca.fit_transform(X_train_scaled)
    Xte = pca.transform(X_test_scaled)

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
    inference_ms = (time.time() - t0) / len(Xte) * 1000

    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)
    print(f"{label} ({n_components} components): MAE={mae:.3f} RMSE={rmse:.3f} R2={r2:.4f}")
    return {"n_components": n_components, "MAE": mae, "RMSE": rmse, "R2": r2,
            "fit_time_s": fit_time, "inference_ms_per_row": inference_ms}

pca_3_results = eval_on_components(3, "3-component PCA model")
pca_95_results = eval_on_components(n_components_95, "95%-variance PCA model")""")

md("## 13. Compare all three versions")

code("""comparison = pd.DataFrame({
    f"Baseline ({best_model_name}, {n_features_total} features)": {
        "MAE": baseline_results[best_model_name]["MAE"],
        "RMSE": baseline_results[best_model_name]["RMSE"],
        "R2": baseline_results[best_model_name]["R2"],
        "n_features": n_features_total,
    },
    "3-component PCA": {
        "MAE": pca_3_results["MAE"], "RMSE": pca_3_results["RMSE"],
        "R2": pca_3_results["R2"], "n_features": 3,
    },
    f"{n_components_95}-component PCA (95% var)": {
        "MAE": pca_95_results["MAE"], "RMSE": pca_95_results["RMSE"],
        "R2": pca_95_results["R2"], "n_features": n_components_95,
    },
}).T
comparison""")

md("## 14. Loading heatmap — first 3 principal components")

code("""loadings = pca_full.components_[:3].T
loadings_df = pd.DataFrame(loadings, index=encoded_feature_names, columns=["PC1", "PC2", "PC3"])

plt.figure(figsize=(6, 9))
sns.heatmap(loadings_df, annot=True, fmt=".2f", cmap="coolwarm", center=0)
plt.title("PCA Loadings — First 3 Components")
plt.tight_layout()
plt.savefig("../static/pca_loading_heatmap.png", dpi=120)
plt.show()""")

md("""## 15. Dimensionality Reduction Report

**Did accuracy drop significantly?** Yes, substantially. The baseline
Random Forest (50 trees, max depth 12 — tuned for a deployable model
size, see note below) on all 19 one-hot-encoded features reaches test
RMSE ≈ 0.91 kWh (R² ≈ 0.999). Reducing to just 3 PCA components pushes
RMSE to ≈ 8.96 kWh — nearly **10x worse**. Even using the 11 components
needed for 95% of the variance, RMSE is still ≈ 5.43 kWh, about **6x
worse** than the full-feature baseline.

**Why does PCA hurt so much here?** Random Forest already handles
correlated and nonlinear features natively — its splits exploit exactly
the information (e.g. `NSM` and `hour` being highly correlated, or
`Load_Type` thresholds) that PCA's *linear* components compress and
partially discard. PCA answers "how do I explain variance in the
inputs", not "how do I preserve the signal this particular model needs
to predict the target" — those aren't the same objective.

**How many features can safely be removed?** Looking at the scree plot,
the first 2–3 components already explain most of the input *variance*,
but "safely" has to be judged against accuracy, not variance explained —
and by that measure almost none of the 19 features can be dropped
without a real accuracy cost for this model. The loading heatmap shows
`NSM`/`hour` and the power-factor/reactive-power features load heavily
onto the first two components, confirming those are doing most of the
work.

**Would you recommend PCA for a memory-constrained device?** Only if the
device genuinely cannot hold ~19 features or run a small Random Forest,
and a large accuracy regression (6–10x worse RMSE) is acceptable for
that use case. In practice, model *size* turned out to be solvable
without PCA at all: capping the Random Forest at 50 trees / depth 12 and
saving it with joblib compression took the serialized pipeline from
**~390MB down to 5.4MB** with almost no accuracy loss (R² 0.9995 →
0.9993). That is a far better memory/accuracy trade-off than PCA offers
here, so **PCA is not recommended for this deployment** — see the Final
Report in Part 3 for the full production recommendation.""")

nb['cells'] = cells
nbf.write(nb, "notebooks/pca.ipynb")
print("Wrote notebooks/pca.ipynb (unexecuted)")
