import sqlite3
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score, average_precision_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Set random seed for reproducibility
np.random.seed(42)

# ==========================================
# STEP 1: Synthetic Data Generation & Setup
# ==========================================
print("Step 1: Generating synthetic data...")

GLOBAL_PREDICTION_CUTOFF_DATE = pd.Timestamp("2023-06-01")
n_leads = 2000

# Lead Demographics & Company Attributes
lead_ids = [f"LEAD_{i:04d}" and f"LEAD_{i:04d}" for i in range(1, n_leads + 1)]
signup_dates = [
    GLOBAL_PREDICTION_CUTOFF_DATE - pd.Timedelta(days=int(np.random.randint(10, 365)))
    for _ in range(n_leads)
]

industries = np.random.choice(["SaaS", "FinTech", "Healthcare", "Retail", "Manufacturing"], size=n_leads, p=[0.3, 0.2, 0.2, 0.15, 0.15])
company_sizes = np.random.choice(["Startup", "SMB", "Mid-Market", "Enterprise"], size=n_leads, p=[0.4, 0.3, 0.2, 0.1])
lead_scores = np.random.normal(loc=50, scale=15, size=n_leads).clip(0, 100)
budgets = np.random.exponential(scale=5000, size=n_leads)

# Introduce some missing values intentionally
lead_scores[np.random.choice(n_leads, size=50, replace=False)] = np.nan
budgets[np.random.choice(n_leads, size=100, replace=False)] = np.nan

df_leads = pd.DataFrame({
    "lead_id": lead_ids,
    "signup_date": signup_dates,
    "industry": industries,
    "company_size": company_sizes,
    "lead_score": lead_scores,
    "budget": budgets
})

# Actual conversion dates: Some convert before cutoff, some after, some never (NaT)
# Probability of conversion linked loosely to lead_score
conversion_probs = (df_leads["lead_score"].fillna(50) / 100.0) * 0.4
converted_mask = np.random.rand(n_leads) < conversion_probs

actual_conversion_dates = []
for is_conv, signup in zip(converted_mask, signup_dates):
    if is_conv:
        # Convert anywhere from 5 days after signup up to 400 days after signup
        conv_offset = pd.Timedelta(days=int(np.random.randint(5, 400)))
        actual_conversion_dates.append(signup + conv_offset)
    else:
        actual_conversion_dates.append(pd.NaT)

df_leads["_actual_conversion_date"] = actual_conversion_dates

# Interaction logs up to various dates
interaction_types = ["email_open", "email_click", "demo_request", "pricing_view", "support_ticket"]
n_interactions = 10000

interaction_lead_ids = np.random.choice(lead_ids, size=n_interactions)
interaction_types_col = np.random.choice(interaction_types, size=n_interactions, p=[0.4, 0.2, 0.1, 0.2, 0.1])

interaction_timestamps = []
for l_id in interaction_lead_ids:
    s_date = df_leads.loc[df_leads["lead_id"] == l_id, "signup_date"].values[0]
    # Interactions happen between signup and a max date (some past cutoff, some before)
    offset_days = int(np.random.randint(0, 300))
    interaction_timestamps.append(pd.Timestamp(s_date) + pd.Timedelta(days=offset_days))

df_interactions = pd.DataFrame({
    "lead_id": interaction_lead_ids,
    "interaction_type": interaction_types_col,
    "timestamp": interaction_timestamps
})

# ==========================================
# STEP 2: Time-Series Feature Engineering via SQL
# ==========================================
print("Step 2: Performing time-series feature engineering via SQLite...")

conn = sqlite3.connect(":memory:")
df_leads.to_sql("leads", conn, index=False, if_exists="replace")
df_interactions.to_sql("interactions", conn, index=False, if_exists="replace")

cutoff_str = GLOBAL_PREDICTION_CUTOFF_DATE.strftime("%Y-%m-%d")

query = f"""
SELECT 
    l.lead_id,
    l.industry,
    l.company_size,
    l.lead_score,
    l.budget,
    l._actual_conversion_date,
    -- Historical interactions prior to cutoff
    COUNT(CASE WHEN i.timestamp < '{cutoff_str}' THEN 1 END) AS total_interactions_prev,
    COUNT(CASE WHEN i.interaction_type = 'demo_request' AND i.timestamp < '{cutoff_str}' THEN 1 END) AS num_demo_requests_prev,
    COUNT(CASE WHEN i.interaction_type = 'demo_request' AND i.timestamp >= DATETIME('{cutoff_str}', '-60 days') AND i.timestamp < '{cutoff_str}' THEN 1 END) AS num_demo_requests_prev_60d,
    COUNT(CASE WHEN i.interaction_type = 'email_click' AND i.timestamp >= DATETIME('{cutoff_str}', '-30 days') AND i.timestamp < '{cutoff_str}' THEN 1 END) AS num_email_clicks_prev_30d,
    COUNT(CASE WHEN i.interaction_type = 'pricing_view' AND i.timestamp < '{cutoff_str}' THEN 1 END) AS num_pricing_views_prev
FROM leads l
LEFT JOIN interactions i ON l.lead_id = i.lead_id
GROUP BY l.lead_id
"""

df_features = pd.read_sql(query, conn)
conn.close()

# Convert date columns back properly
df_features["_actual_conversion_date"] = pd.to_datetime(df_features["_actual_conversion_date"])

# ==========================================
# STEP 3: Target Variable Definition
# ==========================================
print("Step 3: Defining binary target (conversion within 30 days of cutoff)...")

# will_convert_next_30d = 1 if _actual_conversion_date is between CUTOFF and CUTOFF + 30 days
thirty_days_later = GLOBAL_PREDICTION_CUTOFF_DATE + pd.Timedelta(days=30)

df_features["will_convert_next_30d"] = (
    (df_features["_actual_conversion_date"] >= GLOBAL_PREDICTION_CUTOFF_DATE) &
    (df_features["_actual_conversion_date"] <= thirty_days_later)
).astype(int)

print(f"Target distribution:\n{df_features['will_convert_next_30d'].value_counts(normalize=True)}")

# Drop the raw date column to prevent data leakage
df_features = df_features.drop(columns=["_actual_conversion_date", "lead_id"])

# ==========================================
# STEP 4 & 5: Data Cleaning, Imputation, Encoding & Scaling
# ==========================================
print("Step 4 & 5: Setting up preprocessing pipelines...")

X = df_features.drop(columns=["will_convert_next_30d"])
y = df_features["will_convert_next_30d"]

numeric_features = X.select_dtypes(include=["int64", "float64", "int32", "float32"]).columns.tolist()
categorical_features = X.select_dtypes(include=["object", "category"]).columns.tolist()

numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="constant", fill_value="MISSING")),
    ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
])

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features)
    ]
)

# ==========================================
# STEP 6: Dataset Splitting & Imbalance Handling
# ==========================================
print("Step 6: Splitting dataset into train and test sets...")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ==========================================
# STEP 7: Model Training & Evaluation
# ==========================================
print("Step 7: Training model and evaluating performance...")

# Using class_weight='balanced' to handle class imbalance natively in Logistic Regression
classifier = LogisticRegression(class_weight="balanced", random_state=42, max_iter=1000)

pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", classifier)
])

pipeline.fit(X_train, y_train)

y_pred = pipeline.predict(X_test)
y_proba = pipeline.predict_proba(X_test)[:, 1]

roc_auc = roc_auc_score(y_test, y_proba)
pr_auc = average_precision_score(y_test, y_proba)

print("\n--- Model Evaluation Results ---")
print(f"ROC-AUC: {roc_auc:.4f}")
print(f"PR-AUC:  {pr_auc:.4f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred))