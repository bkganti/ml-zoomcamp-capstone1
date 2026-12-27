# Implementation Guide — 10-Year CHD Risk Prediction

This document provides the exact technical specification for building the **ML Zoomcamp Capstone 1** repository. Follow each section in order so that the notebook, training script, web service, and Docker container all stay consistent and reproducible.

---

## 1. Repository Layout

```text
heart-disease-risk-prediction/
├── data/
│   └── framingham.csv          # Raw Kaggle Framingham Heart Study CSV (do not overwrite)
├── models/
│   └── model.bin               # Serialized sklearn Pipeline (preprocessor + best estimator)
├── features.py                 # Shared feature-engineering module imported by train.py & predict.py
├── notebook.ipynb              # EDA, feature importance, model comparison, threshold tuning
├── train.py                    # Reproducible end-to-end training & export script
├── predict.py                  # FastAPI + Pydantic web service on port 9696
├── test_service.py             # Client script verifying /health and /predict
├── requirements.txt            # Pinned Python dependencies
├── Dockerfile                  # Container image running uvicorn predict:app
├── .dockerignore
├── implementation_guide.md
└── README.md

```

---

## 2. Shared Feature Module (`features.py`)

Centralize column normalization and feature engineering in `features.py` so `notebook.ipynb`, `train.py`, and `predict.py` never drift.

### Column Normalization

Convert raw Kaggle column names to lowercase `snake_case`:

* `male`, `age`, `education`, `current_smoker`, `cigs_per_day`, `bp_meds`, `prevalent_stroke`, `prevalent_hyp`, `diabetes`, `tot_chol`, `sys_bp`, `dia_bp`, `bmi`, `heart_rate`, `glucose`, `ten_year_chd`

### `add_features(df: pd.DataFrame) -> pd.DataFrame`

Return a copy of `df` with these engineered columns added:

* `pulse_pressure`: `sys_bp - dia_bp`
* `map`: `dia_bp + (sys_bp - dia_bp) / 3.0` (Mean Arterial Pressure)
* `smoking_age_risk`: `cigs_per_day * age`
* `bmi_south_asian_tier`: Categorical string binned using **Asian-Pacific cutoffs**:
* `< 18.5` → `"underweight"`
* `18.5 <= bmi < 23.0` → `"normal"`
* `23.0 <= bmi < 25.0` → `"overweight"`
* `>= 25.0` → `"obese"`
* `NaN` → keep as `NaN` (handled by the pipeline's `SimpleImputer`)


* `metabolic_burden`: `diabetes + prevalent_hyp + current_smoker + prevalent_stroke`

### Feature Lists

* **Numerical features (`NUM_FEATURES`):**
`["age", "cigs_per_day", "tot_chol", "sys_bp", "dia_bp", "bmi", "heart_rate", "glucose", "pulse_pressure", "map", "smoking_age_risk", "metabolic_burden"]`
* **Categorical / binary features (`CAT_FEATURES`):**
`["male", "education", "current_smoker", "bp_meds", "prevalent_stroke", "prevalent_hyp", "diabetes", "bmi_south_asian_tier"]`
* **Target (`TARGET`):** `"ten_year_chd"`

---

## 3. Data Splitting & Leak-Free Pipeline (`train.py`)

1. **Load & clean:** Read `data/framingham.csv`, normalize column names, drop exact duplicates, and call `add_features(df)`.
2. **Stratified 60 / 20 / 20 split** (`random_state=42`):
* First split: `train_full` (80%) / `test` (20%), stratified on `ten_year_chd`.
* Second split: `train` (60% overall, 75% of `train_full`) / `val` (20% overall, 25% of `train_full`), stratified on `ten_year_chd`.


3. **Preprocessor (`ColumnTransformer`):**
* `num`: `Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])`
* `cat`: `Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore"))])`


4. **Full Pipeline:**
`Pipeline([("preprocessor", preprocessor), ("model", estimator)])`
Fit **only** on training data so no validation/test statistics leak.

---

## 4. Model Comparison & Hyperparameter Tuning

Use `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` and `scoring="roc_auc"`.

| Model | Imbalance Strategy | Tuning Grid |
| --- | --- | --- |
| **Logistic Regression** | `class_weight="balanced"` | `C`: `[0.01, 0.1, 1, 10]`, `penalty`: `["l1", "l2"]`, `solver`: `["liblinear"]` |
| **Decision Tree** | `class_weight="balanced"` | `max_depth`: `[3, 4, 5, 6]`, `min_samples_leaf`: `[5, 10, 20]` |
| **Random Forest** | `class_weight="balanced"` | `n_estimators`: `[200, 400]`, `max_depth`: `[4, 6, 8, 12]`, `min_samples_leaf`: `[5, 10, 20]` |
| **XGBoost** | `scale_pos_weight = neg / pos` | `learning_rate`: `[0.01, 0.05, 0.1]`, `max_depth`: `[2, 3, 4, 6]`, `n_estimators`: `[100, 200, 400]`, `subsample`: `[0.8, 1.0]` |

### Threshold Tuning & Final Export

* On the **validation set**, sweep thresholds from `0.10` to `0.60` (step `0.02`) and compute **Precision, Recall, and F1**.
* Choose a screening threshold (e.g., `0.25–0.35`) that balances strong **Recall** for high-risk patients without excessive false alarms.
* Retrain the winning pipeline on `train_full` (80%).
* Evaluate **once** on the untouched `test` set (20%) and print:
* **ROC-AUC** (primary)
* **PR-AUC** (`average_precision_score`)
* **Precision, Recall, F1, Confusion Matrix** at the selected threshold


* Save the artifact bundle with `joblib.dump`:
```python
joblib.dump({"pipeline": best_pipeline, "threshold": best_threshold, "model_name": best_name}, "models/model.bin")

```



---

## 5. Notebook Structure (`notebook.ipynb`)

Ensure the notebook executes cleanly top-to-bottom and covers:

1. Data loading, shape/dtypes, duplicate check, column normalization.
2. Target imbalance analysis (`~85% / ~15%`) and metric justification (ROC-AUC & PR-AUC over accuracy).
3. Missing value audit and check for informative missingness (especially `glucose`).
4. Univariate distributions & clinical outlier review (do not blindly drop true high-risk values).
5. Bivariate analysis, correlation heatmap, and **BMI tier × diabetes/hypertension** interaction plot (referencing Meenakshisundaram et al., 2010).
6. Feature engineering (`add_features`) and validation ablation (with vs. without engineered features).
7. Feature importance (mutual information, Logistic Regression coefficients, tree feature importances).
8. Model comparison table + hyperparameter tuning + validation threshold curve + final test confusion matrix.

---

## 6. Web Service (`predict.py`)

Use **FastAPI**, **Pydantic v2**, and **Uvicorn** on port `9696`:

* Load `models/model.bin` once at module startup (via `joblib.load`).
* **`GET /health`** → returns `{"status": "ok", "model": model_name}`.
* **`POST /predict`** → validates input JSON using a Pydantic `PatientData` schema with sensible field descriptions/ranges:
```json
{
  "male": 1,
  "age": 54,
  "education": 2,
  "current_smoker": 1,
  "cigs_per_day": 15,
  "bp_meds": 0,
  "prevalent_stroke": 0,
  "prevalent_hyp": 1,
  "diabetes": 1,
  "tot_chol": 240,
  "sys_bp": 148,
  "dia_bp": 92,
  "bmi": 22.6,
  "heart_rate": 78,
  "glucose": 135
}

```


* Convert the validated payload to a single-row `pd.DataFrame`, apply `add_features`, run `pipeline.predict_proba(df)[0, 1]`, and return:
```json
{
  "chd_probability": 0.412,
  "risk_level": "high",
  "threshold": 0.30
}

```



---

## 7. Verification Script (`test_service.py`)

Send one `GET /health` request and two `POST /predict` requests (one low-risk profile, one high-risk profile) to `http://localhost:9696`, assert HTTP `200`, and pretty-print the JSON responses.

---

## 8. Containerization (`Dockerfile` & `.dockerignore`)

* Base image: `python:3.12-slim`
* Workdir: `/app`
* Copy `requirements.txt` and run `pip install --no-cache-dir -r requirements.txt`
* Copy `features.py`, `predict.py`, and `models/model.bin`
* Expose port `9696`
* Start command:
`CMD ["uvicorn", "predict:app", "--host", "0.0.0.0", "--port", "9696"]`
* `.dockerignore`: exclude `.venv`, `.git`, `data/`, `notebook.ipynb`, `__pycache__/`, `*.pyc`.

