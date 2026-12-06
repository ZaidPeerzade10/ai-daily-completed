import sqlite3
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier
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

# -----------------------------------------------------------------------------
# 1. Define Global Parameters and Data Generation
# -----------------------------------------------------------------------------
np.random.seed(42)

GLOBAL_PREDICTION_CUTOFF_DATE = pd.Timestamp("2023-06-01")
NUM_LEADS = 2000

print("Generating synthetic dataset...")

# Generate Leads
lead_ids = [f"LEAD_{i:05d}"-1 if False else f"LEAD_{i:05d}" for i in range(NUM_LEADS)]
signup_dates = [
    GLOBAL_PREDICTION_CUTOFF_DATE - pd.Timedelta(days=int(np.random.randint(1, 180)))
    for _ in range(NUM_LEADS)
]

job_titles = ["Manager", "Director", "VP", "Individual Contributor", "C-Level", None]
industries = ["Technology", "Finance", "Healthcare", "Retail", "Manufacturing", None]
company_sizes = ["1-50", "51-200", "201-1000", "1000+", None]

df_leads = pd.DataFrame({
    "lead_id": lead_ids,
    "signup_date": signup_dates,
    "job_title": np.random.choice(job_titles, size=NUM_LEADS, p=[0.3, 0.2, 0.1, 0.2, 0.1, 0.1]),
    "industry": np.random.choice(industries, size=NUM_LEADS, p=[0.25, 0.2, 0.15, 0.15, 0.15, 0.1]),
    "company_size": np.random.choice(company_sizes, size=NUM_LEADS, p=[0.2, 0.3, 0.2, 0.2, 0.1]),
    "lead_score_initial": np.random.normal(50, 15, size=NUM_LEADS).clip(0, 100)
})

# Introduce missing values in lead_score_initial
mask = np.random.rand(NUM_LEADS) < 0.05
df_leads.loc[mask, "lead_score_initial"] = np.nan

# Generate Conversions
# Roughly 10% convert overall, some before and some after cutoff
conversion_propensity = (df_leads["lead_score_initial"].fillna(50) / 100.0) * 0.25
converted_mask = np.random.rand(NUM_LEADS) < conversion_propensity

actual_conversion_dates = []
for is_conv, signup in zip(converted_mask, df_leads["signup_date"]):
    if is_conv:
        days_to_convert = int(np.random.exponential(scale=30)) + 1
        conv_date = signup + pd.Timedelta(days=days_to_convert)
        actual_conversion_dates.append(conv_date)
    else:
        actual_conversion_dates.append(pd.NaT)

df_leads["_actual_conversion_date"] = pd.to_datetime(actual_conversion_dates)

# Generate Interactions
interaction_types = ["email_open", "website_visit", "demo_request", "support_ticket"]
interactions = []

for idx, row in df_leads.iterrows():
    lead_id = row["lead_id"]
    signup = row["signup_date"]
    
    # Number of interactions depends partly on initial score
    num_interactions = int(np.random.poisson(lam=5 + (row["lead_score_initial"] if not pd.isna(row["lead_score_initial"]) else 50)/10))
    
    for _ in range(num_interactions):
        # Interactions happen between signup and max(cutoff + 30, conversion)
        max_date = GLOBAL_PREDICTION_CUTOFF_DATE + pd.Timedelta(days=30)
        days_span = (max_date - signup).days
        if days_span < 1:
            continue
        interaction_day = int(np.random.randint(0, days_span))
        interaction_date = signup + pd.Timedelta(days=interaction_day)
        
        itype = np.random.choice(interaction_types, p=[0.5, 0.3, 0.1, 0.1])
        interactions.append({
            "lead_id": lead_id,
            "interaction_date": interaction_date,
            "interaction_type": itype
        })

df_interactions = pd.DataFrame(interactions)
if df_interactions.empty:
    df_interactions = pd.DataFrame(columns=["lead_id", "interaction_date", "interaction_type"])

# -----------------------------------------------------------------------------
# 2. Extract Time-Series Features via SQL
# -----------------------------------------------------------------------------
print("Extracting time-series features via SQLite...")

conn = sqlite3.connect(":memory:")
df_leads.to_sql("leads", conn, index=False, dtype={"signup_date": "TEXT", "_actual_conversion_date": "TEXT"})
df_interactions.to_sql("interactions", conn, index=False, dtype={"interaction_date": "TEXT"})

cutoff_str = GLOBAL_PREDICTION_CUTOFF_DATE.strftime("%Y-%m-%d")

query = f"""
SELECT 
    l.lead_id,
    l.signup_date,
    l.job_title,
    l.industry,
    l.company_size,
    l.lead_score_initial,
    l._actual_conversion_date,
    
    -- Total interactions up to cutoff
    COUNT(CASE WHEN i.interaction_date <= '{cutoff_str}' THEN 1 END) AS total_interactions_prev,
    
    -- Interactions in the previous 60 days up to cutoff
    COUNT(CASE WHEN i.interaction_date <= '{cutoff_str}' 
               AND julianday('{cutoff_str}') - julianday(i.interaction_date) <= 60 
               THEN 1 END) AS total_interactions_prev_60d,
               
    -- Demo requests in previous 60 days
    COUNT(CASE WHEN i.interaction_date <= '{cutoff_str}' 
               AND julianday('{cutoff_str}') - julianday(i.interaction_date) <= 60 
               AND i.interaction_type = 'demo_request' 
               THEN 1 END) AS num_demo_requests_prev_60d,

    -- Website visits in previous 30 days
    COUNT(CASE WHEN i.interaction_date <= '{cutoff_str}' 
               AND julianday('{cutoff_str}') - julianday(i.interaction_date) <= 30 
               AND i.interaction_type = 'website_visit' 
               THEN 1 END) AS num_website_visits_prev_30d

FROM leads l
LEFT JOIN interactions i ON l.lead_id = i.lead_id
GROUP BY l.lead_id
"""

df_features = pd.read_sql(query, conn)
conn.close()

# Convert date columns back
df_features["signup_date"] = pd.to_datetime(df_features["signup_date"])
df_features["_actual_conversion_date"] = pd.to_datetime(df_features["_actual_conversion_date"])

# -----------------------------------------------------------------------------
# 3. Define Target Variable and Preprocess Data
# -----------------------------------------------------------------------------
print("Defining target variable and setting up preprocessing pipeline...")

# Target: will convert within 30 days AFTER GLOBAL_PREDICTION_CUTOFF_DATE
# i.e., cutoff < _actual_conversion_date <= cutoff + 30 days
window_end_date = GLOBAL_PREDICTION_CUTOFF_DATE + pd.Timedelta(days=30)

df_features["will_convert_next_30d"] = (
    (df_features["_actual_conversion_date"] > GLOBAL_PREDICTION_CUTOFF_DATE) &
    (df_features["_actual_conversion_date"] <= window_end_date)
).astype(int)

print(f"Class distribution of target (will_convert_next_30d):\n{df_features['will_convert_next_30d'].value_counts(normalize=True)}")

# Define feature columns
numeric_features = [
    "lead_score_initial", 
    "total_interactions_prev", 
    "total_interactions_prev_60d", 
    "num_demo_requests_prev_60d", 
    "num_website_visits_prev_30d"
]
categorical_features = [
    "job_title", 
    "industry", 
    "company_size"
]

X = df_features[numeric_features + categorical_features]
y = df_features["will_convert_next_30d"]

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

# -----------------------------------------------------------------------------
# 4. Split Data and Train the Imbalanced Classification Model
# -----------------------------------------------------------------------------
print("Splitting data and training gradient boosting model...")

X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

# Handle severe class imbalance using sample weights or scale_pos_weight equivalent
# GradientBoostingClassifier doesn't have scale_pos_weight, but we can compute sample weights
neg_count = (y_train == 0).sum()
pos_count = (y_train == 1).sum()
scale_weight = neg_count / pos_count if pos_count > 0 else 1.0

sample_weights = y_train.apply(lambda x: scale_weight if x == 1 else 1.0)

clf = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", GradientBoostingClassifier(n_estimators=100, random_state=42))
])

# Fit using sample weights in the classifier step
# Pipeline allows passing fit parameters using step_name__parameter_name
clf.fit(X_train, y_train, classifier__sample_weight=sample_weights)

# -----------------------------------------------------------------------------
# 5. Evaluate Model Performance
# -----------------------------------------------------------------------------
print("\n--- Evaluating Model Performance ---")

y_pred_proba = clf.predict_proba(X_val)[:, 1]

# Find optimal threshold using Precision-Recall curve to maximize F1-score
precisions, recalls, thresholds = precision_recall_curve(y_val, y_pred_proba)
f1_scores = 2 * (precisions * recalls) / (precisions + recalls + 1e-10)
best_idx = np.argmax(f1_scores)
best_threshold = thresholds[best_idx] if best_idx < len(thresholds) else 0.5

print(f"Optimal Decision Threshold (Max F1): {best_threshold:.4f}")

y_pred_custom = (y_pred_proba >= best_threshold).astype(int)

roc_auc = roc_auc_score(y_val, y_pred_proba)
# PR-AUC via trapezoidal rule
pr_auc = np.trapz(recalls, precisions)
val_f1 = f1_score(y_val, y_pred_custom, zero_division=0)

print(f"ROC-AUC: {roc_auc:.4f}")
print(f"PR-AUC:  {abs(pr_auc):.4f}")
print(f"Validation F1-Score (at optimal threshold): {val_f1:.4f}\n")

print("Classification Report (at optimal threshold):")
print(classification_report(y_val, y_pred_custom, zero_division=0))

print("Confusion Matrix:")
print(confusion_matrix(y_val, y_pred_custom))