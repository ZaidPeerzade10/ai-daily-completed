import sqlite3
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import (
    precision_recall_curve,
    auc,
    f1_score,
    classification_report,
    confusion_matrix
)

# 1. Define Prediction Setup and Cutoff Date
GLOBAL_PREDICTION_CUTOFF_DATE = pd.to_datetime("2023-06-01")
WINDOW_HORIZON_DAYS = 30

print("=== Step 1 & 2: Generating Synthetic Relational Dataset ===")
np.random.seed(42)
n_leads = 2500

lead_ids = [f"L_{i:05d}" for i in range(n_leads)]
signup_dates = pd.date_range(start="2023-01-01", end="2023-05-15", periods=n_leads)
countries = np.random.choice(["USA", "UK", "Germany", "Canada", "France", "Unknown"], size=n_leads, p=[0.4, 0.2, 0.15, 0.1, 0.1, 0.05])
company_sizes = np.random.choice(["Startup", "SMB", "Mid-Market", "Enterprise"], size=n_leads, p=[0.3, 0.4, 0.2, 0.1])
industry = np.random.choice(["SaaS", "FinTech", "Healthcare", "Retail", "Manufacturing"], size=n_leads)

# Conversion logic: some convert, some don't, some converted before cutoff, some after
conversion_propensity = np.random.uniform(0, 1, size=n_leads)
actual_conversion_dates = []

for i, p in enumerate(conversion_propensity):
    if p > 0.75:
        # Convert at some point after signup
        conv_offset = np.random.randint(1, 120)
        c_date = signup_dates[i] + pd.Timedelta(days=int(conv_offset))
        actual_conversion_dates.append(c_date)
    else:
        actual_conversion_dates.append(pd.NaT)

leads_df = pd.DataFrame({
    "lead_id": lead_ids,
    "signup_date": signup_dates,
    "country": countries,
    "company_size": company_sizes,
    "industry": industry,
    "_actual_conversion_date": actual_conversion_dates
})

# Generate interaction logs
interaction_types = ["website_visit", "email_open", "demo_request", "support_ticket"]
n_interactions = 15000

log_lead_ids = np.random.choice(lead_ids, size=n_interactions)
log_timestamps = []
log_types = []

for l_id in log_lead_ids:
    # Find signup date for this lead
    s_date = leads_df.loc[leads_df["lead_id"] == l_id, "signup_date"].values[0]
    # Interaction happens between signup and 150 days later
    offset = np.random.uniform(0, 150)
    t = pd.to_datetime(s_date) + pd.Timedelta(days=float(offset))
    log_timestamps.append(t)
    log_types.append(np.random.choice(interaction_types, p=[0.5, 0.3, 0.1, 0.1]))

interactions_df = pd.DataFrame({
    "lead_id": log_lead_ids,
    "timestamp": log_timestamps,
    "interaction_type": log_types
})

print(f"Generated {len(leads_df)} leads and {len(interactions_df)} interactions.")

# Load into SQLite in-memory database to demonstrate SQL time-series feature engineering
conn = sqlite3.connect(":memory:")
leads_df.to_sql("leads", conn, index=False, if_exists="replace")
interactions_df.to_sql("interactions", conn, index=False, if_exists="replace")

print("\n=== Step 3: Engineering Time-Series Features via SQL ===")
cutoff_str = GLOBAL_PREDICTION_CUTOFF_DATE.strftime("%Y-%m-%d")

sql_query = f"""
WITH base_leads AS (
    SELECT 
        lead_id,
        signup_date,
        country,
        company_size,
        industry,
        _actual_conversion_date
    FROM leads
    WHERE signup_date <= '{cutoff_str}'
),
interaction_agg AS (
    SELECT 
        l.lead_id,
        SUM(CASE WHEN i.interaction_type = 'demo_request' AND julianday('{cutoff_str}') - julianday(i.timestamp) BETWEEN 0 AND 30 THEN 1 ELSE 0 END) AS num_demo_requests_prev_30d,
        SUM(CASE WHEN i.interaction_type = 'demo_request' AND julianday('{cutoff_str}') - julianday(i.timestamp) BETWEEN 0 AND 60 THEN 1 ELSE 0 END) AS num_demo_requests_prev_60d,
        SUM(CASE WHEN i.interaction_type = 'email_open' AND julianday('{cutoff_str}') - julianday(i.timestamp) BETWEEN 0 AND 30 THEN 1 ELSE 0 END) AS num_email_opens_prev_30d,
        SUM(CASE WHEN i.interaction_type = 'website_visit' AND julianday('{cutoff_str}') - julianday(i.timestamp) BETWEEN 0 AND 30 THEN 1 ELSE 0 END) AS num_website_visits_prev_30d,
        SUM(CASE WHEN i.interaction_type = 'support_ticket' AND julianday('{cutoff_str}') - julianday(i.timestamp) BETWEEN 0 AND 30 THEN 1 ELSE 0 END) AS num_support_tickets_prev_30d,
        COUNT(i.interaction_type) AS total_historical_interactions
    FROM base_leads l
    LEFT JOIN interactions i ON l.lead_id = i.lead_id
    WHERE i.timestamp <= '{cutoff_str}'
    GROUP BY l.lead_id
)
SELECT 
    b.lead_id,
    b.country,
    b.company_size,
    b.industry,
    b._actual_conversion_date,
    COALESCE(ia.num_demo_requests_prev_30d, 0) AS num_demo_requests_prev_30d,
    COALESCE(ia.num_demo_requests_prev_60d, 0) AS num_demo_requests_prev_60d,
    COALESCE(ia.num_email_opens_prev_30d, 0) AS num_email_opens_prev_30d,
    COALESCE(ia.num_website_visits_prev_30d, 0) AS num_website_visits_prev_30d,
    COALESCE(ia.num_support_tickets_prev_30d, 0) AS num_support_tickets_prev_30d,
    COALESCE(ia.total_historical_interactions, 0) AS total_historical_interactions
FROM base_leads b
LEFT JOIN interaction_agg ia ON b.lead_id = ia.lead_id
"""

features_df = pd.read_sql_query(sql_query, conn)
conn.close()

print(f"Extracted features for {len(features_df)} leads eligible as of cutoff {cutoff_str}.")

print("\n=== Step 4: Constructing the Binary Target Variable ===")
features_df["_actual_conversion_date"] = pd.to_datetime(features_df["_actual_conversion_date"], errors='coerce')

# Convert if _actual_conversion_date is strictly between cutoff and cutoff + 30 days
conversion_window_end = GLOBAL_PREDICTION_CUTOFF_DATE + pd.Timedelta(days=WINDOW_HORIZON_DAYS)

features_df["will_convert_next_30d"] = (
    (features_df["_actual_conversion_date"] > GLOBAL_PREDICTION_CUTOFF_DATE) & 
    (features_df["_actual_conversion_date"] <= conversion_window_end)
).astype(int)

class_counts = features_df["will_convert_next_30d"].value_counts()
print(f"Target Distribution:\n{class_counts}")
print(f"Conversion Rate: {features_df['will_convert_next_30d'].mean():.4f}")

print("\n=== Step 5 & 6: Data Imputation, Preprocessing & Transformation ===")
# Separate features and target, dropping leakage columns
X = features_df.drop(columns=["lead_id", "_actual_conversion_date", "will_convert_next_30d"])
y = features_df["will_convert_next_30d"]

numeric_features = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
categorical_features = X.select_dtypes(include=["object", "category"]).columns.tolist()

print(f"Numerical features: {numeric_features}")
print(f"Categorical features: {categorical_features}")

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

print("\n=== Step 7: Training the Binary Classification Model ===")
X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

# Handle class imbalance via scale_pos_weight equivalent or adjusted probabilities / class_weight
# GradientBoostingClassifier doesn't take class_weight directly, but we can compute sample weights
neg_count = (y_train == 0).sum()
pos_count = (y_train == 1).sum()
scale_pos_weight = neg_count / pos_count if pos_count > 0 else 1.0
sample_weights = np.where(y_train == 1, scale_pos_weight, 1.0)

clf = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", GradientBoostingClassifier(n_estimators=100, learning_rate=0.05, max_depth=4, random_state=42))
])

# Fit with sample weights to address extreme class imbalance
# We can pass sample weights to the classifier step in pipeline using fit_params
clf.fit(X_train, y_train, classifier__sample_weight=sample_weights)

print("\n=== Step 8: Evaluating Model Performance ===")
y_pred_proba = clf.predict_proba(X_val)[:, 1]

precision, recall, thresholds = precision_recall_curve(y_val, y_pred_proba)
pr_auc = auc(recall, precision)
print(f"Validation PR-AUC: {pr_auc:.4f}")

# Optimize threshold based on F1-score or business constraints
f1_scores = 2 * (precision * recall) / (precision + recall + 1e-10)
best_idx = np.argmax(f1_scores)
best_threshold = thresholds[best_idx] if best_idx < len(thresholds) else 0.5
print(f"Optimal Decision Threshold (by F1): {best_threshold:.4f}")

y_pred_custom = (y_pred_proba >= best_threshold).astype(int)

print("\nClassification Report at Optimal Threshold:")
print(classification_report(y_val, y_pred_custom, target_names=["Non-Converter", "Converter"]))

print("Confusion Matrix:")
print(confusion_matrix(y_val, y_pred_custom))

# Precision@K simulation (e.g., top 50 leads flagged by the model)
top_k = 50
top_k_indices = np.argsort(y_pred_proba)[::-1][:top_k]
precision_at_k = y_val.iloc[top_k_indices].mean()
print(f"\nPrecision @ Top {top_k} Leads: {precision_at_k:.4f}")
print("Pipeline execution completed successfully.")