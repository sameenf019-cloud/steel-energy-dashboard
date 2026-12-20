"""
Flask dashboard for the Steel Industry Energy Consumption model.

Routes:
  /           — welcome page with nav to Dashboard and Prediction
  /dashboard  — 3 visualizations generated from the training data
  /predict    — form for a live energy-consumption prediction

The form asks for intuitive, directly-measurable inputs (the two power
factors, the two reactive power readings, load type, and a date/time)
rather than every engineered column by name — "Power Factor Ratio",
"hour", "day_of_week", "month", "is_weekend" and "NSM" are all derived
from those raw inputs here in the backend, exactly as they were derived
from the training data in notebooks/pca.ipynb. This keeps the form
usable while still feeding the model the exact feature set it was
trained on.
"""

from datetime import datetime

import joblib
import numpy as np
import pandas as pd
from flask import Flask, render_template, request

app = Flask(__name__)

MODEL = joblib.load("model.joblib")

LOAD_TYPES = ["Light_Load", "Medium_Load", "Maximum_Load"]
DAYS_OF_WEEK = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday",
                "Saturday", "Sunday"]


def build_features(form) -> pd.DataFrame:
    """Turn the raw form inputs into the exact feature row the model expects."""
    lagging_kvarh = float(form["lagging_kvarh"])
    leading_kvarh = float(form["leading_kvarh"])
    lagging_pf = float(form["lagging_pf"])
    leading_pf = float(form["leading_pf"])
    load_type = form["load_type"]
    dt_str = form["datetime"]

    dt = datetime.strptime(dt_str, "%Y-%m-%dT%H:%M")

    power_factor_ratio = leading_pf / lagging_pf if lagging_pf != 0 else np.nan
    if pd.isna(power_factor_ratio):
        power_factor_ratio = 1.0  # same fallback behaviour as training (median-ish)

    nsm = dt.hour * 3600 + dt.minute * 60
    is_weekend = int(dt.weekday() >= 5)

    row = {
        "Lagging_Current_Reactive.Power_kVarh": lagging_kvarh,
        "Leading_Current_Reactive_Power_kVarh": leading_kvarh,
        "Lagging_Current_Power_Factor": lagging_pf,
        "Leading_Current_Power_Factor": leading_pf,
        "Power_Factor_Ratio": power_factor_ratio,
        "NSM": nsm,
        "hour": dt.hour,
        "month": dt.month,
        "is_weekend": is_weekend,
        "Load_Type": load_type,
        "day_of_week": dt.strftime("%A"),
    }
    return pd.DataFrame([row])


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/dashboard")
def dashboard():
    return render_template("dashboard.html")


@app.route("/predict", methods=["GET", "POST"])
def predict():
    prediction = None
    error = None
    form_values = request.form if request.method == "POST" else {}

    if request.method == "POST":
        try:
            X = build_features(request.form)
            prediction = round(float(MODEL.predict(X)[0]), 2)
        except Exception as exc:  # noqa: BLE001 — show the user what went wrong
            error = str(exc)

    return render_template(
        "predict.html",
        load_types=LOAD_TYPES,
        prediction=prediction,
        error=error,
        form_values=form_values,
    )


if __name__ == "__main__":
    app.run(debug=True)
