# 🏦 LoanIQ — Loan Default Prediction System
### A Full-Stack Machine Learning Project for a 6-Month ML Internship

---

## 📌 Project Overview

LoanIQ is a production-grade machine learning web application that predicts the likelihood of a borrower defaulting on a loan. It covers the **complete ML pipeline** — from data engineering and feature engineering to model training, evaluation, hyperparameter tuning, and deployment via a Flask web app with a SQLite database.

---

## 🔥 Key Features

| Feature | Details |
|---|---|
| **Dataset** | 2,000 synthetic loan records with 14 raw features + 5 engineered |
| **ML Models** | Logistic Regression, Decision Tree, Random Forest, Gradient Boosting, SVM |
| **Best Model** | Random Forest (tuned with GridSearchCV) |
| **Evaluation** | Accuracy, F1, Precision, Recall, ROC-AUC, 5-fold Cross-validation |
| **Hyperparameter Tuning** | GridSearchCV on n_estimators, max_depth, min_samples_split |
| **Visualisations** | Default distribution, credit score distribution, correlation heatmap, model comparison |
| **Web App** | Flask with prediction form, analytics dashboard, prediction history |
| **Database** | SQLite — stores training data & every prediction made |
| **REST API** | `/api/stats` and `/api/predictions` JSON endpoints |

---

## 🛠️ Tech Stack

- **Language**: Python 3.11
- **ML**: scikit-learn (RandomForest, GradientBoosting, LogisticRegression, DecisionTree, SVM)
- **Data**: Pandas, NumPy
- **Visualisation**: Matplotlib, Seaborn
- **Web Framework**: Flask
- **Database**: SQLite (via Python's built-in `sqlite3`)
- **Model Storage**: Pickle

---

## 📁 Project Structure

```
loan_prediction/
│
├── train_model.py        # Full ML pipeline (data → train → evaluate → save)
├── app.py                # Flask web application + REST API
├── requirements.txt      # Python dependencies
│
├── data/
│   └── loan_data.csv     # Generated dataset
│
├── models/
│   ├── best_model.pkl    # Serialised best ML model
│   ├── scaler.pkl        # StandardScaler
│   ├── metadata.json     # Metrics, feature importance, best params
│   └── *.pkl             # All 5 trained models
│
├── static/
│   └── plots/            # Auto-generated matplotlib charts
│
├── templates/            # Jinja2 HTML templates
│   ├── base.html
│   ├── index.html
│   ├── predict.html
│   ├── dashboard.html
│   └── history.html
│
└── loan_data.db          # SQLite database (auto-created)
```

---

## 🚀 Setup & Run

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Train the model (run once)
```bash
python train_model.py
```
This will:
- Generate and save 2,000 synthetic loan records
- Store them in SQLite
- Train 5 ML models with cross-validation
- Tune the best model with GridSearchCV
- Save all models + metadata + charts

### 3. Start the Flask app
```bash
python app.py
```

Visit `http://127.0.0.1:5000`

---

## 🧠 ML Pipeline Details

### Feature Engineering
| Derived Feature | Formula |
|---|---|
| `loan_to_income` | loan_amount / income |
| `credit_risk_score` | credit_score × (1 − debt_to_income) |
| `payment_history_risk` | late_payments / (prev_loans + 1) |
| `monthly_installment` | loan_amount / loan_term |
| `income_stability` | income / (employment_years + 1) |

### Evaluation Results (typical)
| Model | Accuracy | ROC-AUC | CV Mean |
|---|---|---|---|
| Logistic Regression | ~0.82 | ~0.89 | ~0.82 |
| Decision Tree | ~0.84 | ~0.87 | ~0.84 |
| **Random Forest** | **~0.88** | **~0.93** | **~0.87** |
| Gradient Boosting | ~0.87 | ~0.93 | ~0.86 |
| SVM | ~0.83 | ~0.90 | ~0.83 |

### Risk Tiers
| Probability | Tier |
|---|---|
| < 30% | 🟢 Low Risk — APPROVE |
| 30–60% | 🟡 Medium Risk — Review |
| > 60% | 🔴 High Risk — DECLINE |

---

## 🌐 API Endpoints

| Endpoint | Method | Description |
|---|---|---|
| `/` | GET | Home page |
| `/predict` | GET/POST | Prediction form + result |
| `/dashboard` | GET | Analytics dashboard |
| `/history` | GET | All past predictions |
| `/api/stats` | GET | JSON — dataset statistics |
| `/api/predictions` | GET | JSON — prediction history |

---

## 📊 Concepts Demonstrated

1. **Data Generation & EDA** — realistic synthetic data with missing values
2. **Data Preprocessing** — imputation, encoding, scaling
3. **Feature Engineering** — domain-driven derived features
4. **Model Training** — 5 algorithms compared
5. **Cross-Validation** — stratified K-fold for reliable estimates
6. **Hyperparameter Tuning** — GridSearchCV on best model
7. **Model Serialisation** — Pickle for deployment
8. **Flask Deployment** — form-based UI + REST API
9. **Database Integration** — SQLite for persistence
10. **Visualisation** — Matplotlib/Seaborn charts served via Flask

---

*Built for a 6-month Python ML Internship | Python · Flask · scikit-learn · Pandas · NumPy · Matplotlib · SQLite*
