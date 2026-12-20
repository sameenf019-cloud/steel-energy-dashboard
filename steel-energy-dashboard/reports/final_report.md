# Final Report — Steel Industry Energy Consumption Model

## Comparison of all three versions

| Version | # Input Features | MAE | RMSE | R² | Inference time (ms/row) | Serialized size |
|---|---|---|---|---|---|---|
| **Baseline** — Random Forest, full features | 19 | 0.375 | **0.909** | **0.9993** | 0.0083 | 5.4 MB (compressed) |
| 3-component PCA | 3 | 4.416 | 8.957 | 0.9294 | 0.0061 | — |
| 95%-variance PCA (11 components) | 11 | 2.746 | 5.429 | 0.9741 | 0.0060 | — |

(Inference times are averaged per test row on the same machine; at these
sub-millisecond scales the ~0.002ms gap between versions is noise, not a
meaningful latency difference — none of the three versions would be
distinguishable by a user of the live dashboard.)

## Final recommendation

**Ship the baseline Random Forest (all 19 features, no PCA).**

Reasoning:
- **Accuracy**: It is 6–10x more accurate (by RMSE) than either PCA
  version, and the gap is consistent across MAE and R² too.
- **Latency**: All three versions predict in well under a millisecond
  per row — inference speed was never actually the bottleneck PCA is
  usually reached for.
- **Size**: The concern PCA is normally used to solve — a model too
  large to ship — was already solved directly: capping the forest at 50
  trees / max depth 12 and compressing the joblib file brought it from
  ~390MB down to **5.4MB**, with accuracy barely moving (R² 0.9995 →
  0.9993). That's a better memory/accuracy trade-off than PCA's 6–10x
  RMSE cost for 8–16 fewer input numbers.
- **Simplicity**: The full-feature model is a single pipeline (encode →
  scale → predict). Either PCA version adds a second fitted artifact
  (the PCA transform itself) that has to be versioned and deployed
  alongside the model, for a model that performs worse.

PCA was genuinely useful here as an *analysis* — the scree plot and
loading heatmap make clear which raw features (`NSM`/`hour`, the
power-factor and reactive-power readings) carry the real signal — but
not as the *production* feature representation for this dataset and
model.

## Live deployment

Deployed Flask dashboard: **[fill in after deploying — see README]**

Live `/predict` route tested with 3 different inputs:

| # | Date/time | Load type | Lagging kVarh | Leading kVarh | Lagging PF | Leading PF | Predicted Usage (kWh) |
|---|---|---|---|---|---|---|---|
| 1 | *(fill in)* | | | | | | |
| 2 | *(fill in)* | | | | | | |
| 3 | *(fill in)* | | | | | | |

> Fill this table in with 3 real inputs tried against the **live** URL
> once deployed (see "Testing the live predict route" in the README),
> and paste the live link above.
