# Dimensionality Reduction Report

Dataset: Steel Industry Energy Consumption (UCI ML Repository, id 851),
35,040 rows, target `Usage_kWh`. Full working analysis is in
`notebooks/pca.ipynb` (all cells executed, outputs visible); this is the
written summary required at the end of Part 1.

## Baseline models (test set)

| Model | MAE | RMSE | R² | 5-fold CV RMSE |
|---|---|---|---|---|
| Linear Regression | 5.622 | 8.013 | 0.9435 | 7.895 |
| Ridge Regression | 5.617 | 8.013 | 0.9435 | 7.895 |
| Decision Tree | 0.512 | 1.266 | 0.9986 | 1.454 |
| **Random Forest** | **0.375** | **0.909** | **0.9993** | **1.042** |

Random Forest (50 trees, max depth 12) has the lowest cross-validated
RMSE and is the baseline model carried forward.

## Leakage check

`CO2(tCO2)` correlates **0.988** with `Usage_kWh` — in this plant, CO2
emitted is computed directly from energy burned, making it a near-perfect
proxy for the target. **Dropped as leakage.** No other column showed
anything close to that correlation.

## PCA results

19 features after one-hot encoding `Load_Type` and `day_of_week`.
**11 of 19 components** are needed to reach 95% cumulative explained
variance (see `static/cumulative_variance.png`).

| Version | Features | MAE | RMSE | R² |
|---|---|---|---|---|
| Baseline (Random Forest, full features) | 19 | 0.375 | 0.909 | 0.9993 |
| 3-component PCA | 3 | 4.416 | 8.957 | 0.9294 |
| 95%-variance PCA | 11 | 2.746 | 5.429 | 0.9741 |

## Did accuracy drop significantly?

Yes. Going from the full feature set to 3 PCA components makes RMSE
**~10x worse** (0.909 → 8.957 kWh). Even the 11-component (95%-variance)
version is **~6x worse** (0.909 → 5.429 kWh). Random Forest already
exploits correlated/nonlinear feature interactions on its own, so PCA's
linear compression throws away signal the model was already using well.

## How many features can safely be removed?

Almost none, for this model. The scree plot shows diminishing variance
contribution after the first few components, but variance explained and
*predictive* value are not the same thing here — the loading heatmap
shows `NSM`/`hour` and the power-factor/reactive-power readings load
heavily onto the first 2–3 components, and those are exactly the
features driving the Random Forest's accuracy.

## Would you recommend PCA for a memory-constrained device?

Only if the device truly cannot hold ~19 features or run a small Random
Forest, and a 6–10x worse RMSE is an acceptable trade-off for that use
case. In this project, the model-size problem PCA is usually reached for
was solved a better way: capping the Random Forest at 50 trees / depth
12 and saving it with joblib compression (`compress=3`) took the
serialized pipeline from **~390MB to 5.4MB** with almost no accuracy
loss (R² 0.9995 → 0.9993, uncapped vs. capped). That is a far better
memory/accuracy trade-off than PCA offers for this dataset and model, so
**PCA is not recommended for this deployment.**
