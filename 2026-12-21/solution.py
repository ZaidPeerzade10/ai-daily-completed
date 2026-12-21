import sqlite3
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Set random seed for reproducibility
np.random.seed(42)

# ==========================================
# 1. Data Generation and Schema Definition
# ==========================================
print("--- 1. Generating Synthetic Dataset ---")
num_leads = 2500
num_interactions = 12000

GLOBAL_PREDICTION_CUTOFF_DATE = pd.Timestamp("2023-06-01")
start_date = pd.Timestamp("2023-01-01")

lead_ids = [f"LEAD_{i:05d}" for i in range(1, num_leads + 1)]
company_sizes = ["Small", "Medium", "Enterprise"]
industries = ["Tech", "Finance", "Healthcare", "Retail", "Manufacturing"]
channels = ["Inbound", "Outbound", "Partner", "Event"]
event_types = ["email_open", "website_visit", "demo_request", "support_call"]

# Generate Leads Table
leads_data = {
    "lead_id": lead_ids,
    "company_size": np.random.choice(
        company_sizes, num_leads, p=[0.5, 0.3, 0.2]
    ),
    "industry": np.random.choice(industries, num_leads),
    "channel": np.random.choice(channels, num_leads),
    "lead_created_date": [
        start_date
        + pd.Timedelta(days=int(np.random.randint(0, 120)))
        for _ in range(num_leads)
    ],
}
leads_df = pd.DataFrame(leads_data)

# Introduce some missing values in categorical demographic columns
mask_size = np.random.rand(num_leads) < 0.05
leads_df.loc[mask_size, "company_size"] = np.nan
mask_ind = np.random.rand(num_leads) < 0.05
leads_df.loc[mask_ind, "industry"] = np.nan

# Generate Interactions Table
interaction_lead_ids = np.random.choice(lead_ids, num_interactions)
interaction_timestamps = [
    start_date + pd.Timedelta(days=int(np.random.randint(0, 180)), hours=int(np.random.randint(0, 24)))
    for _ in range(num_interactions)
]
interactions_data = {
    "lead_id": interaction_lead_ids,
    "event_timestamp": interaction_timestamps,
    "event_type": np.random.choice(event_types, num_interactions, p=[0.4, 0.4, 0.1, 0.1]),
}
interactions_df = pd.DataFrame(interactions_data)

# Assign conversion dates: ~15% convert eventually, some before cutoff, some after, some NaT
conversion_mask = np.random.rand(num_leads) < 0.18
actual_conversion_dates = []
for i, row in leads_df.iterrows():
    if conversion_mask[i]:
        # Convert anywhere from 5 days after creation up to 150 days
        days_to_convert = int(np.random.randint(5, 150))
        conv_date = row["lead_created_date"] + pd.Timedelta(days=days_to_convert)
        actual_conversion_dates.append(conv_date)
    else:
        actual_conversion_dates.append(pd.NaT)

leads_df["_actual_conversion_date"] = actual_conversion_dates

print(f"Generated {len(leads_df)} leads and {len(interactions_df)} interactions.")

# ==========================================
# 2. Time-Series Feature Engineering via SQL
# ==========================================
print("\n--- 2. Time-Series Feature Engineering via SQLite ---")
conn = sqlite3.connect(":memory:")
leads_df.to_sql("leads", conn, index=False, if_exists="replace")
interactions_df.to_sql("interactions", conn, index=False, if_exists="replace")

cutoff_str = GLOBAL_PREDICTION_CUTOFF_DATE.strftime("%Y-%m-%d")

feature_query = f"""
SELECT 
    l.lead_id,
    l.company_size,
    l.industry,
    l.channel,
    l._actual_conversion_date,
    -- Activity counts in previous 30 days before cutoff
    SUM(CASE WHEN i.event_timestamp >= datetime('{cutoff_str}', '-30 days') 
              AND i.event_timestamp < '{cutoff_str}' THEN 1 ELSE 0 END) AS total_events_prev_30d,
    SUM(CASE WHEN i.event_type = 'demo_request' 
              AND i.event_timestamp >= datetime('{cutoff_str}', '-30 days') 
              AND i.event_timestamp < '{cutoff_str}' THEN 1 ELSE 0 END) AS demo_requests_prev_30d,
    -- Activity counts in previous 60 days before cutoff
    SUM(CASE WHEN i.event_timestamp >= datetime('{cutoff_str}', '-60 days') 
              AND i.event_timestamp < '{cutoff_str}' THEN 1 ELSE 0 END) AS total_events_prev_60d,
    SUM(CASE WHEN i.event_type = 'website_visit' 
              AND i.event_timestamp >= datetime('{cutoff_str}', '-60 days') 
              AND i.event_timestamp < '{cutoff_str}' THEN 1 ELSE 0 END) AS website_visits_prev_60d,
    -- Lifetime activity prior to cutoff
    SUM(CASE WHEN i.event_timestamp < '{cutoff_str}' THEN 1 ELSE 0 END) AS lifetime_events_prior_to_cutoff
FROM leads l
LEFT JOIN interactions i ON l.lead_id = i.lead_id
GROUP BY l.lead_id
"""

processed_df = pd.read_sql(feature_query, conn)
conn.close()

# Convert _actual_conversion_date back to datetime (sqlite reads as string/None)
processed_df["_actual_conversion_date"] = pd.to_datetime(
    processed_df["_actual_conversion_date"]
)

# ==========================================
# 3. Target Variable Creation & EDA
# ==========================================
print("\n--- 3. Target Variable Creation & EDA ---")
# will_convert_next_30d: 1 if actual conversion date is between cutoff and cutoff + 30 days
window_end_date = GLOBAL_PREDICTION_CUTOFF_DATE + pd.Timedelta(days=30)

processed_df["will_convert_next_30d"] = (
    (processed_df["_actual_conversion_date"] >= GLOBAL_PREDICTION_CUTOFF_DATE)
    & (processed_df["_actual_conversion_date"] < window_end_date)
).astype(int)

target_counts = processed_df["will_convert_next_30d"].value_counts()
print(f"Target Distribution:\n{target_counts}")
print(
    f"Conversion Rate in Next 30 Days: {processed_df['will_convert_next_30d'].mean():.4f}"
)

# Define feature set and target
drop_cols = ["lead_id", "_actual_conversion_date", "will_convert_next_30d"]
X = processed_df.drop(columns=drop_cols)
y = processed_df["will_convert_next_30d"]

numeric_features = X.select_dtypes(
    include=["int64", "float64", "int32", "float32"]
).columns.tolist()
categorical_features = X.select_dtypes(
    include=["object", "category"]
).columns.tolist()

print(f"Numerical Features: {numeric_features}")
print(f"Categorical Features: {categorical_features}")

# ==========================================
# 4. Data Preprocessing & Imputation Setup
# ==========================================
print("\n--- 4. Setting up Preprocessing Pipeline ---")
numeric_transformer = Pipeline(
    steps=[
        ("imputer", SimpleMixture := SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ]
)

categorical_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ]
)

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features),
    ]
)

# ==========================================
# 5. Train-Validation Splitting
# ==========================================
print("\n--- 5. Train-Validation Split ---")
X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)
print(f"Training set shape: {X_train.shape}, Validation set shape: {X_val.shape}")
print(f"Training target distribution:\n{y_train.value_counts(normalize=True)}")

# ==========================================
# 6. Model Training with Imbalance Handling
# ==========================================
print("\n--- 6. Model Training (Random Forest with class_weight) ---")
clf = RandomForestClassifier(
    n_estimators=100,
    max_depth=6,
    class_weight="balanced",
    random_state=42,
)

model_pipeline = Pipeline(
    steps=[("preprocessor", preprocessor), ("classifier", clf)]
)

model_pipeline.fit(X_train, y_train)
print("Model training complete.")

# ==========================================
# 7. Model Evaluation and Threshold Optimization
# ==========================================
print("\n--- 7. Model Evaluation and Threshold Optimization ---")
y_val_proba = model_pipeline.predict_proba(X_val)[:, 1]

# Baseline metrics at default 0.5 threshold
y_val_pred_default = (y_val_proba >= 0.5).astype(int)
roc_auc = roc_auc_score(y_val, y_val_proba)
print(f"Validation ROC-AUC: {roc_auc:.4f}")
print("Classification Report (Threshold = 0.5):")
print(classification_report(y_val, y_val_pred_default, zero_division=0))

# Optimize threshold based on F1-score (or custom business cost matrix proxy)
precisions, recalls, thresholds = precision_recall_curve(y_val, y_val_proba)
f1_scores = np.where(
    (precisions + recalls) == 0,
    0,
    2 * (precisions * recalls) / (precisions + recalls),
)
# Exclude the last trivial threshold point
best_idx = np.argmax(f1_scores[:-1])
best_threshold = thresholds[best_idx]
best_f1 = f1_scores[best_idx]

print(f"Optimal Decision Threshold (Max F1): {best_threshold:.4f} with F1: {best_f1:.4f}")

# Evaluate with optimized threshold
y_val_pred_optimized = (y_val_proba >= best_threshold).astype(int)
print(f"\nConfusion Matrix (Optimized Threshold @ {best_threshold:.4f}):")
print(confusion_matrix(y_val, y_val_pred_optimized))
print("\nClassification Report (Optimized Threshold):")
print(classification_report(y_val, y_val_pred_optimized, zero_division=0))