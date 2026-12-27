import sqlite3
import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
)

np.random.seed(42)

print("1. Generating Synthetic Relational Data...")
n_leads = 1500
lead_ids = [f"LEAD_{i:04d}"-i for i in range(1, n_leads + 1)] if False else [f"LEAD_{i:04d}" for i in range(1, n_leads + 1)]

countries = ["USA", "UK", "Germany", "Canada", "France"]
industries = ["SaaS", "FinTech", "Healthcare", "E-commerce", "Manufacturing"]

df_leads = pd.DataFrame({
    "lead_id": lead_ids,
    "signup_date": pd.to_datetime(np.random.choice(pd.date_range("2023-01-01", "2023-09-01"), n_leads)),
    "country": np.random.choice(countries, n_leads, p=[0.4, 0.2, 0.2, 0.1, 0.1]),
    "industry": np.random.choice(industries, n_leads, p=[0.3, 0.25, 0.2, 0.15, 0.1]),
    "company_size": np.random.choice([10, 50, 200, 500, 1000], n_leads, p=[0.2, 0.3, 0.25, 0.15, 0.1]),
})

event_types = ["page_view", "email_open", "demo_request", "pricing_view", "support_chat"]
interactions = []

for lead_id, signup_date in zip(df_leads["lead_id"], df_leads["signup_date"]):
    n_events = np.random.poisson(lam=8)
    if n_events > 0:
        event_times = signup_date + pd.to_timedelta(np.random.uniform(0, 120, n_events), unit="d")
        chosen_events = np.random.choice(event_types, n_events, p=[0.4, 0.3, 0.1, 0.15, 0.05])
        for et, etime in zip(chosen_events, event_times):
            interactions.append({"lead_id": lead_id, "event_timestamp": etime, "event_type": et})

df_interactions = pd.DataFrame(interactions)
if df_interactions.empty:
    df_interactions = pd.DataFrame(columns=["lead_id", "event_timestamp", "event_type"])

actual_conversions = []
for lead_id, signup_date in zip(df_leads["lead_id"], df_leads["signup_date"]):
    lead_ints = df_interactions[df_interactions["lead_id"] == lead_id]
    demo_count = (lead_ints["event_type"] == "demo_request").sum()
    pricing_count = (lead_ints["event_type"] == "pricing_view").sum()
    
    prob = 0.05 + (0.15 * demo_count) + (0.05 * pricing_count)
    prob = min(max(prob, 0.01), 0.95)
    
    if np.random.rand() < prob:
        conv_offset = np.random.exponential(scale=20)
        conv_date = signup_date + pd.Timedelta(days=conv_offset)
        actual_conversions.append(conv_date)
    else:
        actual_conversions.append(pd.NaT)

df_leads["_actual_conversion_date"] = actual_conversions

GLOBAL_PREDICTION_CUTOFF_DATE = pd.to_datetime("2023-10-01")
print(f"Global Prediction Cutoff Date: {GLOBAL_PREDICTION_CUTOFF_DATE.strftime('%Y-%m-%d')}")

print("\n2. Engineering Time-Series Features via SQL...")
conn = sqlite3.connect(":memory:")
df_leads.to_sql("leads", conn, index=False, if_exists="replace")
df_interactions.to_sql("interactions", conn, index=False, if_exists="replace")

cutoff_str = GLOBAL_PREDICTION_CUTOFF_DATE.strftime('%Y-%m-%d')

sql_query = f"""
SELECT 
    l.lead_id,
    l.country,
    l.industry,
    l.company_size,
    CAST((julianday('{cutoff_str}') - julianday(l.signup_date)) AS REAL) AS lead_age_days,
    COALESCE(i_agg.total_interactions_prev, 0) AS total_interactions_prev,
    COALESCE(i_agg.num_demo_requests_prev_60d, 0) AS num_demo_requests_prev_60d,
    COALESCE(i_agg.num_pricing_views_prev, 0) AS num_pricing_views_prev,
    l._actual_conversion_date
FROM leads l
LEFT JOIN (
    SELECT 
        lead_id,
        COUNT(*) AS total_interactions_prev,
        SUM(CASE WHEN event_type = 'demo_request' AND julianday('{cutoff_str}') - julianday(event_timestamp) <= 60 THEN 1 ELSE 0 END) AS num_demo_requests_prev_60d,
        SUM(CASE WHEN event_type = 'pricing_view' THEN 1 ELSE 0 END) AS num_pricing_views_prev
    FROM interactions
    WHERE event_timestamp <= '{cutoff_str}'
    GROUP BY lead_id
) i_agg ON l.lead_id = i_agg.lead_id
"""

df_features = pd.read_sql(sql_query, conn)
conn.close()

print("\n3. Deriving Binary Target Variable...")
df_features["_actual_conversion_date"] = pd.to_datetime(df_features["_actual_conversion_date"])

window_end_date = GLOBAL_PREDICTION_CUTOFF_DATE + pd.Timedelta(days=30)

def compute_target(row):
    conv_date = row["_actual_conversion_date"]
    if pd.isna(conv_date):
        return 0
    if GLOBAL_PREDICTION_CUTOFF_DATE <= conv_date <= window_end_date:
        return 1
    return 0

df_features["will_convert_next_30d"] = df_features.apply(compute_target, axis=1)

print("Target Distribution:")
print(df_features["will_convert_next_30d"].value_counts(normalize=True))

print("\n4. Designing Data Preprocessing Pipeline...")
features_to_drop = ["lead_id", "_actual_conversion_date", "will_convert_next_30d"]
X = df_features.drop(columns=features_to_drop)
y = df_features["will_convert_next_30d"]

numeric_features = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
categorical_features = X.select_dtypes(include=["object", "category"]).columns.tolist()

numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
    ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
])

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features)
    ]
)

print("\n5. Splitting Data and Handling Class Imbalance...")
X_train_val, X_test, y_train_val, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

X_train, X_val, y_train, y_val = train_test_split(
    X_train_val, y_train_val, test_size=0.25, random_state=42, stratify=y_train_val
)

print(f"Train shape: {X_train.shape}, Validation shape: {X_val.shape}, Test shape: {X_test.shape}")
print(f"Train positive class proportion: {y_train.mean():.4f}")

print("\n6. Training and Tuning Baseline Classification Models...")
clf = RandomForestClassifier(
    n_estimators=100,
    max_depth=6,
    class_weight="balanced",
    random_state=42
)

pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", clf)
])

pipeline.fit(X_train, y_train)

print("\n7. Evaluating Model Performance on Imbalanced Metrics...")
for name, X_data, y_data in [("Validation", X_val, y_val), ("Test", X_test, y_test)]:
    y_pred_proba = pipeline.predict_proba(X_data)[:, 1]
    y_pred = pipeline.predict(X_data)
    
    roc_auc = roc_auc_score(y_data, y_pred_proba)
    pr_auc = average_precision_score(y_data, y_pred_proba)
    
    print(f"\n--- {name} Set Evaluation ---")
    print(f"ROC-AUC: {roc_auc:.4f}")
    print(f"PR-AUC (Precision-Recall AUC): {pr_auc:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_data, y_pred, zero_division=0))
    print("Confusion Matrix:")
    print(confusion_matrix(y_data, y_pred))

print("\nPipeline execution complete.")