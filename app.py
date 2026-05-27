"""
app.py  —  Flask web application for Loan Default Prediction System
"""

import os
import json
import pickle
import sqlite3
import numpy as np
import pandas as pd
from datetime import datetime
from flask import Flask, render_template, request, jsonify, redirect, url_for

# ─── App Setup ───────────────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
DB_PATH    = os.path.join(BASE_DIR, "loan_data.db")

app = Flask(__name__)

# ─── Load Artifacts ──────────────────────────────────────────────────────────
def load_model():
    with open(os.path.join(MODELS_DIR, "best_model.pkl"), "rb") as f:
        model = pickle.load(f)
    with open(os.path.join(MODELS_DIR, "metadata.json")) as f:
        meta = json.load(f)
    return model, meta

try:
    MODEL, META = load_model()
    FEATURE_NAMES = META["feature_names"]
except Exception as e:
    MODEL, META, FEATURE_NAMES = None, {}, []
    print(f"[WARN] Could not load model: {e}. Run train_model.py first.")


# ─── Helpers ─────────────────────────────────────────────────────────────────
EDUCATION_MAP     = {"High School": 0, "Bachelor": 1, "Master": 2, "PhD": 3}
LOAN_PURPOSE_MAP  = {"Personal": 0, "Home": 1, "Auto": 2, "Business": 3, "Education": 4}
MARITAL_MAP       = {"Single": 0, "Married": 1, "Divorced": 2}


def preprocess_input(form):
    """Convert form data → feature vector matching training schema."""
    d = {
        "age":               float(form["age"]),
        "income":            float(form["income"]),
        "loan_amount":       float(form["loan_amount"]),
        "loan_term":         float(form["loan_term"]),
        "credit_score":      float(form["credit_score"]),
        "employment_years":  float(form["employment_years"]),
        "debt_to_income":    float(form["debt_to_income"]),
        "num_prev_loans":    float(form["num_prev_loans"]),
        "num_late_payments": float(form["num_late_payments"]),
        "has_mortgage":      float(form.get("has_mortgage", 0)),
        "num_dependents":    float(form["num_dependents"]),
    }

    # Engineered features
    d["loan_to_income"]       = d["loan_amount"] / (d["income"] + 1)
    d["credit_risk_score"]    = d["credit_score"] * (1 - d["debt_to_income"])
    d["payment_history_risk"] = d["num_late_payments"] / (d["num_prev_loans"] + 1)
    d["monthly_installment"]  = d["loan_amount"] / max(d["loan_term"], 1)
    d["income_stability"]     = d["income"] / (d["employment_years"] + 1)

    # Encoded categoricals
    d["education_enc"]     = EDUCATION_MAP.get(form.get("education", "Bachelor"), 1)
    d["loan_purpose_enc"]  = LOAN_PURPOSE_MAP.get(form.get("loan_purpose", "Personal"), 0)
    d["marital_status_enc"]= MARITAL_MAP.get(form.get("marital_status", "Single"), 0)

    # Build array in the exact order of FEATURE_NAMES
    row = [d[f] for f in FEATURE_NAMES]
    return np.array(row).reshape(1, -1)


def get_db():
    return sqlite3.connect(DB_PATH)


def save_prediction(form_data, prediction, probability):
    conn = get_db()
    conn.execute("""
        INSERT INTO predictions (age, income, loan_amount, credit_score, prediction, probability, model_used)
        VALUES (?, ?, ?, ?, ?, ?, ?)
    """, (
        form_data.get("age"), form_data.get("income"),
        form_data.get("loan_amount"), form_data.get("credit_score"),
        int(prediction), round(float(probability), 4), META.get("best_model", "RF")
    ))
    conn.commit()
    conn.close()


# ─── Routes ──────────────────────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["GET", "POST"])
def predict():
    if request.method == "POST":
        try:
            X = preprocess_input(request.form)
            prediction  = MODEL.predict(X)[0]
            probability = MODEL.predict_proba(X)[0][1]
            save_prediction(request.form, prediction, probability)

            # Risk tier
            if probability < 0.30:
                risk = "Low Risk"
                risk_color = "green"
            elif probability < 0.60:
                risk = "Medium Risk"
                risk_color = "orange"
            else:
                risk = "High Risk"
                risk_color = "red"

            result = {
                "prediction":  int(prediction),
                "probability": round(float(probability) * 100, 1),
                "risk_tier":   risk,
                "risk_color":  risk_color,
                "label":       "LIKELY TO DEFAULT" if prediction == 1 else "NOT LIKELY TO DEFAULT",
            }
            return render_template("predict.html", result=result, form=request.form)
        except Exception as e:
            return render_template("predict.html", error=str(e), form=request.form)

    return render_template("predict.html", result=None)


@app.route("/dashboard")
def dashboard():
    conn = get_db()

    # Stats from loan table
    df = pd.read_sql("SELECT * FROM loans LIMIT 2000", conn)

    stats = {
        "total_loans":    len(df),
        "default_rate":   round(df["default"].mean() * 100, 1),
        "avg_credit":     round(df["credit_score"].mean(), 0),
        "avg_loan":       round(df["loan_amount"].mean(), 0),
        "avg_income":     round(df["income"].mean(), 0),
        "avg_dti":        round(df["debt_to_income"].mean() * 100, 1),
    }

    # Recent predictions
    try:
        preds = pd.read_sql(
            "SELECT * FROM predictions ORDER BY timestamp DESC LIMIT 10", conn
        ).to_dict(orient="records")
    except Exception:
        preds = []

    conn.close()

    # Model metrics from metadata
    model_metrics = META.get("model_metrics", {})
    feature_importance = META.get("feature_importance", {})

    return render_template("dashboard.html",
                           stats=stats,
                           preds=preds,
                           model_metrics=model_metrics,
                           feature_importance=feature_importance,
                           best_model=META.get("best_model", "N/A"))


@app.route("/api/stats")
def api_stats():
    """JSON endpoint for dashboard charts."""
    conn = get_db()
    df = pd.read_sql("SELECT * FROM loans LIMIT 2000", conn)
    conn.close()

    # Default by loan purpose
    by_purpose = df.groupby("loan_purpose")["default"].mean().round(3).to_dict()

    # Credit score buckets
    df["cs_bucket"] = pd.cut(df["credit_score"], bins=[300, 500, 600, 700, 800, 850],
                              labels=["300-500", "500-600", "600-700", "700-800", "800-850"])
    by_credit = df.groupby("cs_bucket", observed=True)["default"].mean().round(3).to_dict()

    # Income distribution (non-default vs default)
    no_def = df[df["default"] == 0]["income"].dropna().describe().round(0).to_dict()
    def_   = df[df["default"] == 1]["income"].dropna().describe().round(0).to_dict()

    return jsonify({
        "default_by_purpose": by_purpose,
        "default_by_credit":  {str(k): v for k, v in by_credit.items()},
        "income_no_default":  no_def,
        "income_default":     def_,
        "model_metrics":      META.get("model_metrics", {}),
        "feature_importance": META.get("feature_importance", {}),
    })


@app.route("/api/predictions")
def api_predictions():
    conn = get_db()
    try:
        df = pd.read_sql("SELECT * FROM predictions ORDER BY timestamp DESC LIMIT 50", conn)
        data = df.to_dict(orient="records")
    except Exception:
        data = []
    conn.close()
    return jsonify(data)


@app.route("/history")
def history():
    conn = get_db()
    try:
        preds = pd.read_sql(
            "SELECT * FROM predictions ORDER BY timestamp DESC LIMIT 50", conn
        ).to_dict(orient="records")
    except Exception:
        preds = []
    conn.close()
    return render_template("history.html", preds=preds)


if __name__ == "__main__":
    if MODEL is None:
        print("Run `python train_model.py` first to generate the model.")
    app.run(debug=True, port=5000)
