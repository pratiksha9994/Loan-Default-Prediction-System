"""
train_model.py
Generates synthetic loan dataset, trains multiple ML models,
evaluates them, and saves the best model + preprocessor.
"""

import os
import sqlite3
import pickle
import json
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    roc_auc_score, roc_curve, f1_score, precision_score, recall_score
)
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
import logging

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
log = logging.getLogger(__name__)

# ─── Paths ──────────────────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
DATA_DIR   = os.path.join(BASE_DIR, "data")
MODELS_DIR = os.path.join(BASE_DIR, "models")
STATIC_DIR = os.path.join(BASE_DIR, "static")
DB_PATH    = os.path.join(BASE_DIR, "loan_data.db")

os.makedirs(DATA_DIR,   exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(os.path.join(STATIC_DIR, "plots"), exist_ok=True)


# ─── 1. Generate Synthetic Dataset ──────────────────────────────────────────
def generate_dataset(n=2000, seed=42):
    rng = np.random.default_rng(seed)

    age              = rng.integers(21, 65, n)
    income           = rng.integers(20000, 150000, n).astype(float)
    loan_amount      = rng.integers(5000, 100000, n).astype(float)
    loan_term        = rng.choice([12, 24, 36, 48, 60], n)
    credit_score     = rng.integers(300, 850, n)
    employment_years = rng.integers(0, 30, n).astype(float)
    debt_to_income   = np.round(rng.uniform(0.05, 0.60, n), 3)
    num_prev_loans   = rng.integers(0, 6, n)
    num_late_payments= rng.integers(0, 8, n)
    education        = rng.choice(["High School", "Bachelor", "Master", "PhD"], n,
                                   p=[0.30, 0.45, 0.18, 0.07])
    loan_purpose     = rng.choice(["Personal", "Home", "Auto", "Business", "Education"], n,
                                   p=[0.25, 0.30, 0.20, 0.15, 0.10])
    marital_status   = rng.choice(["Single", "Married", "Divorced"], n,
                                   p=[0.35, 0.50, 0.15])
    has_mortgage     = rng.choice([0, 1], n, p=[0.45, 0.55])
    num_dependents   = rng.integers(0, 5, n)

    # Introduce ~5% missing values
    for arr in [income, loan_amount, employment_years, debt_to_income]:
        mask = rng.random(n) < 0.05
        arr[mask] = np.nan

    # Derived default probability (logistic-style)
    # Normalise income/loan to reasonable ranges before using in log_odds
    income_safe = np.where(np.isnan(income), 60000, income)
    loan_safe   = np.where(np.isnan(loan_amount), 40000, loan_amount)
    emp_safe    = np.where(np.isnan(employment_years), 5, employment_years)
    dti_safe    = np.where(np.isnan(debt_to_income), 0.3, debt_to_income)

    log_odds = (
        -1.0
        + 0.000005 * loan_safe
        - 0.004   * credit_score
        + 0.3     * num_late_payments
        + 1.5     * dti_safe
        - 0.05    * emp_safe
        + 0.1     * num_dependents
        - 0.000003 * income_safe
        + rng.normal(0, 0.5, n)
    )
    prob_default = 1 / (1 + np.exp(-log_odds))
    default = (rng.random(n) < prob_default).astype(int)

    df = pd.DataFrame({
        "age": age, "income": income, "loan_amount": loan_amount,
        "loan_term": loan_term, "credit_score": credit_score,
        "employment_years": employment_years, "debt_to_income": debt_to_income,
        "num_prev_loans": num_prev_loans, "num_late_payments": num_late_payments,
        "education": education, "loan_purpose": loan_purpose,
        "marital_status": marital_status, "has_mortgage": has_mortgage,
        "num_dependents": num_dependents, "default": default
    })
    log.info(f"Dataset generated: {df.shape}  |  Default rate: {df['default'].mean():.2%}")
    return df


# ─── 2. SQLite Storage ───────────────────────────────────────────────────────
def save_to_sqlite(df):
    conn = sqlite3.connect(DB_PATH)
    df.to_sql("loans", conn, if_exists="replace", index=True, index_label="id")

    conn.execute("""
        CREATE TABLE IF NOT EXISTS predictions (
            id           INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp    DATETIME DEFAULT CURRENT_TIMESTAMP,
            age          INTEGER,
            income       REAL,
            loan_amount  REAL,
            credit_score INTEGER,
            prediction   INTEGER,
            probability  REAL,
            model_used   TEXT
        )
    """)
    conn.commit()
    conn.close()
    log.info(f"Data saved to SQLite: {DB_PATH}")


# ─── 3. Feature Engineering ──────────────────────────────────────────────────
FEATURES = [
    "age", "income", "loan_amount", "loan_term", "credit_score",
    "employment_years", "debt_to_income", "num_prev_loans",
    "num_late_payments", "has_mortgage", "num_dependents",
    "education", "loan_purpose", "marital_status"
]
TARGET = "default"

CAT_COLS = ["education", "loan_purpose", "marital_status"]
NUM_COLS = [c for c in FEATURES if c not in CAT_COLS]


def feature_engineer(df):
    df = df.copy()
    df["loan_to_income"]        = df["loan_amount"] / (df["income"] + 1)
    df["credit_risk_score"]     = df["credit_score"] * (1 - df["debt_to_income"])
    df["payment_history_risk"]  = df["num_late_payments"] / (df["num_prev_loans"] + 1)
    df["monthly_installment"]   = df["loan_amount"] / df["loan_term"]
    df["income_stability"]      = df["income"] / (df["employment_years"] + 1)

    le = LabelEncoder()
    for col in CAT_COLS:
        df[col + "_enc"] = le.fit_transform(df[col].astype(str))

    engineered_num = NUM_COLS + [
        "loan_to_income", "credit_risk_score", "payment_history_risk",
        "monthly_installment", "income_stability"
    ]
    enc_cat = [c + "_enc" for c in CAT_COLS]
    all_features = engineered_num + enc_cat
    return df, all_features


# ─── 4. Visualisations ───────────────────────────────────────────────────────
def generate_plots(df, models_results):
    plot_dir = os.path.join(STATIC_DIR, "plots")
    plt.style.use("seaborn-v0_8-darkgrid")
    palette = ["#2ecc71", "#e74c3c"]

    # 4a. Default distribution
    fig, ax = plt.subplots(figsize=(6, 4))
    counts = df["default"].value_counts()
    ax.bar(["No Default", "Default"], counts.values, color=palette, edgecolor="white", linewidth=1.5)
    ax.set_title("Loan Default Distribution", fontsize=14, fontweight="bold")
    ax.set_ylabel("Count")
    for i, v in enumerate(counts.values):
        ax.text(i, v + 20, str(v), ha="center", fontweight="bold")
    plt.tight_layout()
    fig.savefig(os.path.join(plot_dir, "default_dist.png"), dpi=120)
    plt.close()

    # 4b. Credit score vs default
    fig, ax = plt.subplots(figsize=(7, 4))
    for label, color, name in [(0, "#2ecc71", "No Default"), (1, "#e74c3c", "Default")]:
        ax.hist(df[df["default"] == label]["credit_score"].dropna(),
                bins=30, alpha=0.65, color=color, label=name, edgecolor="white")
    ax.set_title("Credit Score Distribution by Default Status", fontsize=13, fontweight="bold")
    ax.set_xlabel("Credit Score"); ax.legend()
    plt.tight_layout()
    fig.savefig(os.path.join(plot_dir, "credit_score_dist.png"), dpi=120)
    plt.close()

    # 4c. Feature correlation heatmap
    num_df = df.select_dtypes(include=[np.number]).dropna()
    fig, ax = plt.subplots(figsize=(10, 8))
    corr = num_df.corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, annot=False, cmap="RdYlGn", center=0,
                ax=ax, linewidths=0.3, square=True)
    ax.set_title("Feature Correlation Matrix", fontsize=13, fontweight="bold")
    plt.tight_layout()
    fig.savefig(os.path.join(plot_dir, "correlation_heatmap.png"), dpi=120)
    plt.close()

    # 4d. Model comparison bar chart
    names  = list(models_results.keys())
    accs   = [models_results[m]["accuracy"]  for m in names]
    aucs   = [models_results[m]["roc_auc"]   for m in names]
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(8, 5))
    b1 = ax.bar(x - 0.2, accs, 0.35, label="Accuracy",  color="#3498db", edgecolor="white")
    b2 = ax.bar(x + 0.2, aucs, 0.35, label="ROC-AUC",   color="#9b59b6", edgecolor="white")
    ax.set_xticks(x); ax.set_xticklabels(names, rotation=15)
    ax.set_ylim(0.5, 1.0); ax.set_title("Model Performance Comparison", fontsize=13, fontweight="bold")
    ax.legend()
    for bar in list(b1) + list(b2):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                f"{bar.get_height():.2f}", ha="center", fontsize=8)
    plt.tight_layout()
    fig.savefig(os.path.join(plot_dir, "model_comparison.png"), dpi=120)
    plt.close()

    log.info("All plots saved.")


# ─── 5. Train & Evaluate Models ──────────────────────────────────────────────
def train_all_models(X_train, X_test, y_train, y_test, feature_names):
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_train)
    X_te_s = scaler.transform(X_test)

    candidates = {
        "Logistic Regression":    LogisticRegression(max_iter=1000, random_state=42),
        "Decision Tree":          DecisionTreeClassifier(max_depth=8, random_state=42),
        "Random Forest":          RandomForestClassifier(n_estimators=150, max_depth=10,
                                                          random_state=42, n_jobs=-1),
        "Gradient Boosting":      GradientBoostingClassifier(n_estimators=150, learning_rate=0.1,
                                                              max_depth=5, random_state=42),
        "SVM":                    SVC(kernel="rbf", probability=True, random_state=42),
    }

    results = {}
    for name, clf in candidates.items():
        use_scaled = name in ("Logistic Regression", "SVM")
        Xtr = X_tr_s if use_scaled else X_train
        Xte = X_te_s if use_scaled else X_test

        clf.fit(Xtr, y_train)
        y_pred  = clf.predict(Xte)
        y_proba = clf.predict_proba(Xte)[:, 1]

        cv_scores = cross_val_score(clf, Xtr, y_train, cv=5, scoring="accuracy")

        results[name] = {
            "model":       clf,
            "scaler":      scaler if use_scaled else None,
            "accuracy":    round(accuracy_score(y_test, y_pred), 4),
            "f1":          round(f1_score(y_test, y_pred), 4),
            "precision":   round(precision_score(y_test, y_pred), 4),
            "recall":      round(recall_score(y_test, y_pred), 4),
            "roc_auc":     round(roc_auc_score(y_test, y_proba), 4),
            "cv_mean":     round(cv_scores.mean(), 4),
            "cv_std":      round(cv_scores.std(), 4),
            "conf_matrix": confusion_matrix(y_test, y_pred).tolist(),
            "report":      classification_report(y_test, y_pred, output_dict=True),
        }
        log.info(f"  {name:25s} | Acc: {results[name]['accuracy']:.4f} | AUC: {results[name]['roc_auc']:.4f}")

    # Feature importance from Random Forest
    rf = candidates["Random Forest"]
    importances = dict(zip(feature_names, rf.feature_importances_.round(4).tolist()))
    results["_feature_importance"] = dict(
        sorted(importances.items(), key=lambda x: x[1], reverse=True)[:15]
    )

    return results


# ─── 6. Hyperparameter Tuning on Best Model ──────────────────────────────────
def tune_best_model(X_train, y_train):
    log.info("Tuning Random Forest with GridSearchCV …")
    param_grid = {
        "n_estimators": [100, 200],
        "max_depth":    [8, 12],
        "min_samples_split": [2, 5],
    }
    rf  = RandomForestClassifier(random_state=42, n_jobs=-1)
    gs  = GridSearchCV(rf, param_grid, cv=3, scoring="roc_auc", n_jobs=-1, verbose=0)
    gs.fit(X_train, y_train)
    log.info(f"  Best params: {gs.best_params_}  |  Best CV AUC: {gs.best_score_:.4f}")
    return gs.best_estimator_, gs.best_params_


# ─── 7. Save Artefacts ───────────────────────────────────────────────────────
def save_artifacts(results, best_name, best_model, scaler, feature_names, best_params):
    # Save best model + scaler
    with open(os.path.join(MODELS_DIR, "best_model.pkl"), "wb") as f:
        pickle.dump(best_model, f)
    with open(os.path.join(MODELS_DIR, "scaler.pkl"), "wb") as f:
        pickle.dump(scaler, f)

    # Save all models
    for name, info in results.items():
        if name.startswith("_"):
            continue
        safe = name.replace(" ", "_").lower()
        with open(os.path.join(MODELS_DIR, f"{safe}.pkl"), "wb") as f:
            pickle.dump(info["model"], f)

    # Save metadata
    meta = {
        "best_model":      best_name,
        "best_params":     best_params,
        "feature_names":   feature_names,
        "model_metrics":   {
            k: {kk: vv for kk, vv in v.items() if kk not in ("model", "scaler", "report", "conf_matrix")}
            for k, v in results.items() if not k.startswith("_")
        },
        "feature_importance": results.get("_feature_importance", {}),
        "confusion_matrices": {
            k: v["conf_matrix"]
            for k, v in results.items() if not k.startswith("_")
        },
    }
    with open(os.path.join(MODELS_DIR, "metadata.json"), "w") as f:
        json.dump(meta, f, indent=2)

    log.info(f"Artifacts saved. Best model: {best_name}")


# ─── Entry Point ─────────────────────────────────────────────────────────────
def main():
    log.info("=" * 55)
    log.info("  Loan Default Prediction — Training Pipeline")
    log.info("=" * 55)

    df = generate_dataset(n=2000)
    df.to_csv(os.path.join(DATA_DIR, "loan_data.csv"), index=False)
    save_to_sqlite(df)

    df_eng, all_features = feature_engineer(df)
    X = df_eng[all_features].fillna(df_eng[all_features].median(numeric_only=True))
    y = df_eng[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    log.info(f"Train: {X_train.shape}  |  Test: {X_test.shape}")

    log.info("Training models …")
    results = train_all_models(X_train, X_test, y_train, y_test, all_features)

    generate_plots(df, {k: v for k, v in results.items() if not k.startswith("_")})

    # Tune best model
    best_model, best_params = tune_best_model(X_train, y_train)
    best_name = "Random Forest (Tuned)"

    scaler = StandardScaler().fit(X_train)
    save_artifacts(results, best_name, best_model, scaler, all_features, best_params)

    log.info("Training pipeline complete ✓")


if __name__ == "__main__":
    main()
