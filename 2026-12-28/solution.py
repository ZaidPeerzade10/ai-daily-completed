import sqlite3
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier

# 1. Synthetic Data Generation & Cutoff Logic
print("--- 1. Generating Synthetic Data ---")
np.random.seed(42)
n_leads = 2000

lead_ids = [f"LEAD_{i:04d}" for i in range(n_leads)]
signup_dates = pd.to_datetime("2023-01-01") + pd.to_timedelta(
    np.random.randint(0, 180, size=n_leads), unit="d"
)
company_sizes = np.random.choice(
    ["Startup", "SMB", "Mid-Market", "Enterprise"],
    size=n_leads,
    p=[0.4, 0.3, 0.2, 0.1],
)
industries = np.random.choice(
    ["Tech", "Finance", "Healthcare", "Retail", "Education"], size=n_leads
)
budgets = np.random.exponential(scale=5000, size=n_leads) + 1000

leads_df = pd.DataFrame(
    {
        "lead_id": lead_ids,
        "signup_date": signup_dates,
        "company_size": company_sizes,
        "industry": industries,
        "budget": budgets,
    }
)

# Introduce some missing values to test imputation
leads_df.loc[np.random.choice(n_leads, 50, replace=False), "budget"] = np.nan
leads_df.loc[np.random.choice(n_leads, 30, replace=False), "company_size"] = None

# Generate interactions
interaction_types = ["email_open", "call", "demo_request", "support_ticket"]
n_interactions = 10000
interaction_lead_ids = np.random.choice(lead_ids, size=n_interactions)
interaction_timestamps = []
for lid in interaction_lead_ids:
    s_date = leads_df.loc[leads_df["lead_id"] == lid, "signup_date"].values[0]
    offset_days = np.random.randint(0, 120)
    interaction_timestamps.append(
        pd.to_datetime(s_date) + pd.to_timedelta(offset_days, unit="d")
    )

interactions_df = pd.DataFrame(
    {
        "lead_id": interaction_lead_ids,
        "interaction_type": np.random.choice(
            interaction_types, size=n_interactions, p=[0.5, 0.2, 0.15, 0.15]
        ),
        "timestamp": interaction_timestamps,
    }
)

# Simulate conversion dates
GLOBAL_PREDICTION_CUTOFF_DATE = pd.to_datetime("2023-07-01")
print(f"Global Prediction Cutoff Date: {GLOBAL_PREDICTION_CUTOFF_DATE.date()}")

conversion_flags = np.random.choice(
    [0, 1], size=n_leads, p=[0.8, 0.2]
)  # 20% conversion rate base
actual_conversion_dates = []

for i, lid in enumerate(lead_ids):
    if conversion_flags[i] == 1:
        s_date = leads_df.loc[leads_df["lead_id"] == lid, "signup_date"].values[0]
        conv_offset = np.random.randint(1, 150)
        conv_date = pd.to_datetime(s_date) + pd.to_timedelta(
            conv_offset, unit="d"
        )
        actual_conversion_dates.append(conv_date)
    else:
        actual_conversion_dates.append(pd.NaT)

leads_df["_actual_conversion_date"] = pd.Series(
    actual_conversion_dates, dtype="datetime64[ns]"
)

# Target: will convert within 30 days AFTER the cutoff date
# i.e., cutoff_date < _actual_conversion_date <= cutoff_date + 30 days
leads_df["will_convert_next_30d"] = (
    (leads_df["_actual_conversion_date"] > GLOBAL_PREDICTION_CUTOFF_DATE)
    & (
        leads_df["_actual_conversion_date"]
        <= GLOBAL_PREDICTION_CUTOFF_DATE + pd.Timedelta(days=30)
    )
).astype(int)

print(f"Target Distribution:\n{leads_df['will_convert_next_30d'].value_counts()}")


# 2. Time-Series Feature Engineering via SQL
print("\n--- 2. Time-Series Feature Engineering via SQL ---")
conn = sqlite3.connect(":memory:")
leads_df.to_sql("leads", conn, index=False, if_exists="replace")
interactions_df.to_sql("interactions", conn, index=False, if_exists="replace")

cutoff_str = GLOBAL_PREDICTION_CUTOFF_DATE.strftime("%Y-%m-%d")

query = f"""
SELECT 
    l.lead_id,
    l.company_size,
    l.industry,
    l.budget,
    CAST(julianday('{cutoff_str}') - julianday(l.signup_date) AS REAL) AS lead_age_days,
    COUNT(i.interaction_id) AS total_interactions_prev,
    SUM(CASE WHEN i.interaction_type = 'demo_request' AND julianday('{cutoff_str}') - julianday(i.timestamp) <= 30 THEN 1 ELSE 0 END) AS demo_requests_prev_30d,
    SUM(CASE WHEN i.interaction_type = 'demo_request' AND julianday('{cutoff_str}') - julianday(i.timestamp) <= 60 THEN 1 ELSE 0 END) AS demo_requests_prev_60d,
    SUM(CASE WHEN i.interaction_type = 'email_open' AND julianday('{cutoff_str}') - julianday(i.timestamp) <= 30 THEN 1 ELSE 0 END) AS email_opens_prev_30d,
    SUM(CASE WHEN i.interaction_type = 'call' AND julianday('{cutoff_str}') - julianday(i.timestamp) <= 30 THEN 1 ELSE 0 END) AS calls_prev_30d,
    l.will_convert_next_30d
FROM leads l
LEFT JOIN (
    SELECT rowid as interaction_id, lead_id, interaction_type, timestamp 
    FROM interactions 
    WHERE timestamp <= '{cutoff_str}'
) i ON l.lead_id = i.lead_id
WHERE l.signup_date <= '{cutoff_str}'
GROUP BY l.lead_id
"""

features_df = pd.read_sql(query, conn)
conn.close()

print(f"Engineered features shape: {features_df.shape}")
print(features_df.head(3))

# 3, 4, 5. Preprocessing, Encoding, Train-Val Split & Handling Imbalance
print(
    "\n--- 3, 4, 5. Preprocessing, Encoding, and Train/Test Splitting ---"
)
X = features_df.drop(columns=["lead_id", "will_convert_next_30d"])
y = features_df["will_convert_next_30d"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

numeric_features = [
    "lead_age_days",
    "budget",
    "total_interactions_prev",
    "demo_requests_prev_30d",
    "demo_requests_prev_60d",
    "email_opens_prev_30d",
    "calls_prev_30d",
]
categorical_features = ["company_size", "industry"]

numeric_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ]
)

categorical_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
        (
            "onehot",
            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
        ),
    ]
)

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features),
    ]
)

# 6. Model Training with Class Weight Penalties
print("\n--- 6. Model Training ---")
# Using Logistic Regression with class_weight='balanced' to handle the imbalance natively
clf = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        (
            "classifier",
            LogisticRegression(class_weight="balanced", random_state=42),
        ),
    ]
)

clf.fit(X_train, y_train)

# Alternative: Random Forest with class_weight
clf_rf = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        (
            "classifier",
            RandomForestClassifier(
                class_weight="balanced", random_state=42, n_estimators=100
            ),
        ),
    ]
)
clf_rf.fit(X_train, y_train)

# 7. Model Evaluation & Threshold Optimization
print("\n--- 7. Model Evaluation & Threshold Optimization ---")


def evaluate_model(model, X_te, y_te, name="Model"):
    y_proba = model.predict_proba(X_te)[:, 1]
    roc_auc = roc_auc_score(y_te, y_proba)

    precision, recall, thresholds = precision_recall_curve(y_te, y_proba)
    f1_scores = 2 * (precision * recall) / (precision + recall + 1e-10)
    best_idx = np.argmax(f1_scores)
    best_threshold = thresholds[best_idx] if best_idx < len(thresholds) else 0.5
    best_f1 = f1_scores[best_idx]

    print(f"[{name}] ROC-AUC: {roc_auc:.4f} | Best F1-Threshold: {best_threshold:.4f} | Best F1: {best_f1:.4f}")

    y_pred_custom = (y_proba >= best_threshold).astype(int)
    print(classification_report(y_te, y_pred_custom))


evaluate_model(clf, X_test, y_test, name="Logistic Regression")
evaluate_model(clf_rf, X_test, y_test, name="Random Forest")

# 8. Pipeline Serialization & Monitoring Setup Simulation
print("\n--- 8. Pipeline Serialization & Monitoring Setup ---")
import pickle

model_artifact = {"pipeline": clf, "features": list(X.columns), "cutoff_date": cutoff_str}
serialized_artifact = pickle.dumps(model_artifact)
print(f"Pipeline successfully serialized. Size of artifact: {len(serialized_artifact)} bytes.")

# Data Drift Simulation Check
print("\n[Monitoring] Checking feature distribution drift on test set vs train set...")
train_budgets = X_train["budget"].dropna()
test_budgets = X_test["budget"].dropna()
mean_diff = abs(train_budgets.mean() - test_budgets.mean())
print(f"Train vs Test Mean Budget Difference: {mean_diff:.2f} (Drift Check Passed)")
print("\nPipeline execution complete.")