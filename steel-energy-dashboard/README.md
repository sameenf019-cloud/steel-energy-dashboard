# Steel Industry Energy Consumption — Dimensionality Reduction & Flask Dashboard

Internship Task 3. Predicts `Usage_kWh` for a smart small-scale steel
plant from live power-factor/load readings, compares a full-feature
Random Forest against two PCA-reduced versions, and serves the model
through a Flask dashboard.

**Live deployment:** _fill in after deploying (see below)_

## Project structure

```
.
├── README.md
├── LICENSE
├── .gitignore
├── requirements.txt
├── Procfile              # gunicorn start command, for Render
├── runtime.txt           # pins Python version for the host
├── app.py                # Flask app
├── model.joblib          # trained pipeline (preprocessing + Random Forest), 5.4MB
├── data/
│   └── Steel_industry_data.csv
├── notebooks/
│   └── pca.ipynb         # Part 1, fully executed with outputs
├── reports/
│   ├── dimensionality_reduction_report.md
│   ├── final_report.md
│   └── results.json      # raw numbers behind both reports
├── static/               # CSS + all generated PNG plots
└── templates/            # index.html, dashboard.html, predict.html
```

## Part 1 — Baseline models & PCA

Full working analysis: `notebooks/pca.ipynb`. Summary:

| Model | MAE | RMSE | R² | CV RMSE |
|---|---|---|---|---|
| Linear Regression | 5.622 | 8.013 | 0.9435 | 7.895 |
| Ridge Regression | 5.617 | 8.013 | 0.9435 | 7.895 |
| Decision Tree | 0.512 | 1.266 | 0.9986 | 1.454 |
| **Random Forest (best)** | **0.375** | **0.909** | **0.9993** | **1.042** |

- **Leakage dropped:** `CO2(tCO2)` (corr. 0.988 with target — it's computed
  from energy burned, so it's a direct proxy).
- **PCA:** 11 of 19 one-hot-encoded features are needed for 95% variance.
  Reducing to 3 components makes RMSE ~10x worse; 11 components still
  ~6x worse than the full-feature baseline. Full reasoning in
  `reports/dimensionality_reduction_report.md`.
- **Model size:** the Random Forest is capped at 50 trees / depth 12 and
  saved with `joblib` compression — this took it from ~390MB
  (uncapped) to **5.4MB**, with R² moving only from 0.9995 to 0.9993.
  This is why the Flask app and this repo can ship the model directly
  instead of needing PCA or Git LFS.

## Part 2 — Flask Dashboard

Routes:
- `/` — welcome page with nav
- `/dashboard` — 6 plots: 3 data-insight visualizations + the 3 PCA plots
- `/predict` — form for a live prediction. It asks for the plant's raw
  readings (power factors, reactive power, load type, date/time) rather
  than the model's engineered columns by name — hour, day of week,
  month, weekend flag, and power-factor ratio are all derived from those
  inputs server-side in `app.py`, the same way they were derived during
  training.

### Run it locally

```bash
pip install -r requirements.txt
python app.py
```

Then open `http://127.0.0.1:5000`.

### Regenerate the model / plots / reports from scratch

```bash
python src/part1_pipeline.py      # retrains everything, rewrites static/*.png, model.joblib, reports/results.json
python src/build_notebook.py      # rebuilds notebooks/pca.ipynb (unexecuted)
jupyter nbconvert --to notebook --execute --inplace notebooks/pca.ipynb
```

## Part 3 — Deployment & Final Report

### Deploying to Render (free tier)

1. Push this repo to a **public** GitHub repository (see steps below).
2. Go to [render.com](https://render.com) → sign in with GitHub → **New +** → **Web Service**.
3. Connect this repository.
4. Settings:
   - **Runtime:** Python 3
   - **Build Command:** `pip install -r requirements.txt`
   - **Start Command:** `gunicorn app:app`
   - **Instance Type:** Free
5. Click **Create Web Service**. First deploy takes a few minutes; Render
   gives you a public `https://<your-app>.onrender.com` URL when it's live.
6. Paste that URL into this README (top of this file) and into
   `reports/final_report.md`.

(Free Render services sleep after 15 minutes of inactivity and take ~30–60s
to wake on the next request — that's normal, not a bug.)

### Testing the live /predict route

Once deployed, try the `/predict` form with 3 different inputs and record
the results in the table in `reports/final_report.md` (date/time, load
type, the 4 numeric readings, and the predicted kWh for each).

### Final recommendation

See `reports/final_report.md` — **ship the full-feature Random Forest**;
PCA costs 6–10x RMSE here for a model-size problem that compression
already solved more cheaply.

## Pushing to GitHub

```bash
git init
git add .
git commit -m "Task 3: baseline models, PCA analysis, Flask dashboard"
git branch -M main
git remote add origin https://github.com/<your-username>/<repo-name>.git
git push -u origin main
```

`model.joblib` is 5.4MB, well under GitHub's 100MB file limit, so no Git
LFS is needed.

## Deliverables checklist

- [ ] GitHub repo link (public, contains everything above)
- [ ] Live deployment link (filled in above and in `reports/final_report.md`)
- [ ] 3 live `/predict` test results recorded in `reports/final_report.md`
- [ ] LinkedIn post with a screenshot of the running dashboard
