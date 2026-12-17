import sqlite3
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    classification_report,
    roc_auc_score,
    average_precision_score,
    precision_recall_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Set random seed for reproducibility
np.random.seed(42)

print("Step 1: Generating Synthetic Data and Setting Cutoff...")
GLOBAL_PREDICTION_CUTOFF_DATE = pd.Timestamp("2023-06-01")

num_leads = 2000
lead_ids = [f"LEAD_{i:04d}" for i in range(num_leads)]

# Generate lead attributes
industries = ["SaaS", "FinTech", "Healthcare", "Retail", "Manufacturing"]
company_sizes = ["1-50", "51-200", "201-1000", "1000+"]

leads_df = pd.DataFrame({
    "lead_id": lead_ids,
    "industry": np.random.choice(industries, num_leads, p=[0.4, 0.2, 0.15, 0.15, 0.1]),
    "company_size": np.random.choice(company_sizes, num_leads, p=[0.3, 0.4, 0.2, 0.1]),
    "lead_score_initial": np.random.normal(50, 15, num_leads).clip(10, 100),
})

# Generate interaction logs
interaction_types = ["website_visit", "demo_request", "email_open", "pricing_view"]
num_interactions = 10000

base_date = pd.Timestamp("2023-01-01")
random_days = np.random.randint(0, 150, num_interactions)
interaction_timestamps = [base_date + pd.Timedelta(days=int(d), hours=int(np.random.randint(0, 24))) for d in random_days]

interactions_df = pd.DataFrame({
    "lead_id": np.random.choice(lead_ids, num_interactions),
    "interaction_type": np.random.choice(interaction_types, num_interactions, p=[0.5, 0.1, 0.3, 0.1]),
    "timestamp": interaction_timestamps,
})

# Assign actual conversion dates to roughly 15% of leads
converter_ids = np.random.choice(lead_ids, size=int(num_leads * 0.15), replace=False)
conversion_offsets = np.random.randint(1, 100, len(converter_ids))
actual_conversion_dates = [
    GLOBAL_PREDICTION_CUTOFF_DATE - pd.Timedelta(days=int(offset)) 
    if lead_id in converter_ids and np.random.rand() > 0.3 
    else GLOBAL_PREDICTION_CUTOFF_DATE + pd.Timedelta(days=int(offset))
    for lead_id, offset in zip(converter_ids, conversion_offsets)
]

# Map conversions back to leads DataFrame
conversion_map = {}
for lid, cdate in zip(converter_ids, actual_conversion_dates):
    # Some convert before cutoff, some after, some NaT
    if np.random.rand() > 0.5:
        conversion_map[lid] = cdate
    else:
        conversion_map[lid] = pd.NaT

leads_df["_actual_conversion_date"] = leads_df["lead_id"].map(conversion_map)


print("Step 2: Time-Series Feature Engineering via SQL...")
conn = sqlite3.connect(":memory:")
leads_df.to_sql("leads", conn, index=False, if_exists="replace")
interactions_df.to_sql("interactions", conn, index=False, if_exists="replace")

cutoff_str = GLOBAL_PREDICTION_CUTOFF_DATE.strftime("%Y-%m-%d %H:%M:%S")

query = f"""
SELECT 
    l.lead_id,
    l.industry,
    l.company_size,
    l.lead_score_initial,
    l._actual_conversion_date,
    COUNT(i.lead_id) AS total_interactions_prev,
    SUM(CASE WHEN i.interaction_type = 'demo_request' THEN 1 ELSE 0 END) AS num_demo_requests_prev_60d,
    SUM(CASE WHEN i.interaction_type = 'pricing_view' THEN 1 ELSE 0 END) AS num_pricing_views_prev,
    SUM(CASE WHEN i.interaction_type = 'email_open' THEN 1 ELSE 0 END) AS num_email_opens_prev,
    MIN(julianday('{cutoff_str}') - julianday(i.timestamp)) AS days_since_last_interaction
FROM leads l
LEFT JOIN interactions i ON l.lead_id = i.lead_id AND i.timestamp < '{cutoff_str}'
GROUP BY l.lead_id
"""

features_df = pd.read_sql(query, conn)
conn.close()

# Fill missing values from SQL aggregation for leads with zero historical interactions
features_df["total_interactions_prev"] = features_df["total_interactions_prev"].fillna(0)
features_df["num_demo_requests_prev_60d"] = features_df["num_demo_requests_prev_60d"].fillna(0)
features_df["num_pricing_views_prev"] = features_df["num_pricing_views_prev"].fillna(0)
features_df["num_email_opens_prev"] = features_df["num_email_opens_prev"].fillna(0)
features_df["days_since_last_interaction"] = features_df["days_since_last_interaction"].fillna(999.0)


print("Step 3: Target Variable Creation and Data Split...")
features_df["_actual_conversion_date"] = pd.to_datetime(features_df["_actual_conversion_date"], errors="coerce")

# Target: Convert within 30 days AFTER the global prediction cutoff date
thirty_days_post_cutoff = GLOBAL_PREDICTION_CUTOFF_DATE + pd.Timedelta(days=30)

features_df["will_convert_next_30d"] = (
    (features_df["_actual_conversion_date"] >= GLOBAL_PREDICTION_CUTOFF_DATE) &
    (features_df["_actual_conversion_date"] <= thirty_days_post_cutoff)
).astype(int)

print(f"Conversion Base Rate: {features_df['will_convert_next_30d'].mean():.4f}")

X = features_df.drop(columns=["lead_id", "_actual_conversion_date", "will_convert_next_30d"])
y = features_df["will_convert_next_30d"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)


print("Step 4 & 5: Preprocessing Pipeline & Class Imbalance Handling...")
numeric_features = [
    "lead_score_initial", 
    "total_interactions_prev", 
    "num_demo_requests_prev_60d", 
    "num_pricing_views_prev", 
    "num_email_opens_prev", 
    "days_since_last_interaction"
]
categorical_features = ["industry", "company_size"]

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


print("Step 6: Model Training...")
# Utilizing class_weight='balanced' to handle class imbalance natively without external imbalanced-learn dependencies
classifier = RandomForestClassifier(
    n_estimators=100, 
    max_depth=6, 
    class_weight="balanced", 
    random_state=42
)

model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", classifier)
])

model.fit(X_train, y_train)


print("Step 7: Model Evaluation and Threshold Optimization...")
y_pred_proba = model.predict_proba(X_test)[:, 1]

roc_auc = roc_auc_score(y_test, y_pred_proba)
pr_auc = average_precision_score(y_test, y_pred_proba)

print(f"\n--- Evaluation Metrics ---")
print(f"ROC AUC: {roc_auc:.4f}")
print(f"PR AUC:  {pr_auc:.4f}")

# Threshold tuning to maximize business utility (e.g., maximizing F1-score or adjusting for capacity)
precisions, recalls, thresholds = precision_recall_curve(y_test, y_pred_proba)
f1_scores = 2 * (precisions * recalls) / (precisions + recalls + 1e-10)
optimal_idx = np.argmax(f1_scores)
optimal_threshold = thresholds[optimal_idx] if optimal_idx < len(thresholds) else 0.5

print(f"Optimal Decision Threshold (Max F1): {optimal_threshold:.4f}")

y_pred_custom = (y_pred_proba >= optimal_threshold).astype(int)
print("\nClassification Report at Optimal Threshold:")
print(classification_report(y_test, y_pred_custom, target_names=["Non-Converter", "Converter"]))