import sqlite3
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    classification_report,
    precision_recall_curve,
    auc,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Set random seed for reproducibility
np.random.seed(42)

print("=== STEP 1: Synthetic Data Generation & Cutoff Definition ===")
GLOBAL_PREDICTION_CUTOFF_DATE = pd.to_datetime("2023-06-01")

n_leads = 2500
lead_ids = [f"LEAD_{i:04d}" for i in range(n_leads)]

# Demographic & company attributes
countries = ["USA", "UK", "Germany", "Canada", "France", None]
company_sizes = ["1-10", "11-50", "51-200", "201-1000", "1000+", None]
industries = ["SaaS", "FinTech", "Healthcare", "E-commerce", "Manufacturing", None]

leads_data = {
    "lead_id": lead_ids,
    "signup_date": pd.to_datetime("2023-01-01") + pd.to_timedelta(np.random.randint(0, 150, n_leads), unit="D"),
    "country": np.random.choice(countries, n_leads, p=[0.4, 0.2, 0.15, 0.1, 0.1, 0.05]),
    "company_size": np.random.choice(company_sizes, n_leads, p=[0.2, 0.3, 0.25, 0.15, 0.05, 0.05]),
    "industry": np.random.choice(industries, n_leads, p=[0.3, 0.2, 0.15, 0.15, 0.1, 0.1]),
    "budget": np.exp(np.random.normal(9, 1, n_leads)),
}
leads_df = pd.DataFrame(leads_data)

# Introduce some missing values intentionally into budget
leads_df.loc[np.random.choice(n_leads, 50, replace=False), "budget"] = np.nan

# Generate actual conversion dates (some before cutoff, some after, some NaT)
# Conversion probability based on budget and company size
conversion_prob = 0.15 + 0.05 * (leads_df["budget"].fillna(leads_df["budget"].median()) > 10000)
is_converted = np.random.binomial(1, conversion_prob, n_leads)

actual_conversion_dates = []
for i, conv in enumerate(is_converted):
    if conv:
        # Conversion happens between signup and +180 days
        signup = leads_df.loc[i, "signup_date"]
        conv_offset = np.random.randint(1, 120)
        actual_conversion_dates.append(signup + pd.to_timedelta(conv_offset, unit="D"))
    else:
        actual_conversion_dates.append(pd.NaT)

leads_df["_actual_conversion_date"] = pd.to_datetime(actual_conversion_dates)

# Generate interaction logs
interaction_types = ["email_open", "website_visit", "demo_request", "support_ticket"]
interactions_list = []

for lead_id, signup_date in zip(leads_df["lead_id"], leads_df["signup_date"]):
    n_interactions = np.random.poisson(5)
    for _ in range(n_interactions):
        offset = np.random.randint(0, 150)
        interaction_date = signup_date + pd.to_timedelta(offset, unit="D")
        if interaction_date <= pd.to_datetime("2023-10-01"):
            itype = np.random.choice(interaction_types, p=[0.5, 0.3, 0.1, 0.1])
            interactions_list.append({
                "lead_id": lead_id,
                "interaction_date": interaction_date,
                "interaction_type": itype
            })

interactions_df = pd.DataFrame(interactions_list)

# Define Target: will_convert_next_30d
# True if _actual_conversion_date is strictly between GLOBAL_PREDICTION_CUTOFF_DATE and +30 days
cutoff_plus_30 = GLOBAL_PREDICTION_CUTOFF_DATE + pd.Timedelta(days=30)
leads_df["will_convert_next_30d"] = (
    (leads_df["_actual_conversion_date"] > GLOBAL_PREDICTION_CUTOFF_DATE) &
    (leads_df["_actual_conversion_date"] <= cutoff_plus_30)
).astype(int)

print(f"Total leads: {len(leads_df)}")
print(f"Positive conversion target rate (next 30d): {leads_df['will_convert_next_30d'].mean():.4f}")


print("\n=== STEP 2: Time-Series Feature Engineering via SQL ===")
# Load into in-memory SQLite database
conn = sqlite3.connect(":memory:")
leads_df.to_sql("leads", conn, index=False, if_exists="replace")
interactions_df.to_sql("interactions", conn, index=False, if_exists="replace")

cutoff_str = GLOBAL_PREDICTION_CUTOFF_DATE.strftime("%Y-%m-%d")

# SQL query using julianday for date arithmetic, conditional aggregation, and LEFT JOIN
# Fixed: Using COUNT(i.lead_id) or COUNT(*) instead of non-existent interaction_id
sql_query = f"""
SELECT 
    l.lead_id,
    l.country,
    l.company_size,
    l.industry,
    l.budget,
    CAST(julianday('{cutoff_str}') - julianday(l.signup_date) AS INTEGER) AS lead_age_days,
    
    -- Interactions in previous 30 days
    SUM(CASE WHEN i.interaction_date >= DATE('{cutoff_str}', '-30 day') 
              AND i.interaction_date <= '{cutoff_str}' THEN 1 ELSE 0 END) AS total_interactions_prev_30d,
    SUM(CASE WHEN i.interaction_type = 'demo_request' 
              AND i.interaction_date >= DATE('{cutoff_str}', '-30 day') 
              AND i.interaction_date <= '{cutoff_str}' THEN 1 ELSE 0 END) AS demo_requests_prev_30d,
    SUM(CASE WHEN i.interaction_type = 'email_open' 
              AND i.interaction_date >= DATE('{cutoff_str}', '-30 day') 
              AND i.interaction_date <= '{cutoff_str}' THEN 1 ELSE 0 END) AS email_opens_prev_30d,

    -- Interactions in previous 60 days
    SUM(CASE WHEN i.interaction_date >= DATE('{cutoff_str}', '-60 day') 
              AND i.interaction_date <= '{cutoff_str}' THEN 1 ELSE 0 END) AS total_interactions_prev_60d,
    SUM(CASE WHEN i.interaction_type = 'demo_request' 
              AND i.interaction_date >= DATE('{cutoff_str}', '-60 day') 
              AND i.interaction_date <= '{cutoff_str}' THEN 1 ELSE 0 END) AS demo_requests_prev_60d,

    -- Interactions in previous 90 days
    SUM(CASE WHEN i.interaction_date >= DATE('{cutoff_str}', '-90 day') 
              AND i.interaction_date <= '{cutoff_str}' THEN 1 ELSE 0 END) AS total_interactions_prev_90d,
              
    l.will_convert_next_30d
FROM leads l
LEFT JOIN interactions i ON l.lead_id = i.lead_id
GROUP BY l.lead_id
"""

features_df = pd.read_sql(sql_query, conn)
conn.close()

print(f"Engineered feature dataset shape: {features_df.shape}")
print(features_df.head(3))


print("\n=== STEP 3 & 4: Preprocessing Pipeline & Model Training ===")
X = features_df.drop(columns=["lead_id", "will_convert_next_30d"])
y = features_df["will_convert_next_30d"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

numerical_features = X_train.select_dtypes(include=["int64", "float64"]).columns.tolist()
categorical_features = X_train.select_dtypes(include=["object", "category"]).columns.tolist()

print(f"Numerical features: {numerical_features}")
print(f"Categorical features: {categorical_features}")

numerical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
])

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numerical_transformer, numerical_features),
        ("cat", categorical_transformer, categorical_features)
    ]
)

# Address class imbalance via class_weight='balanced' in GradientBoosting (or via custom weighting/thresholds)
# Gradient Boosting Classifier doesn't natively accept class_weight in scikit-learn, 
# so we handle imbalance via adjusted sample weights or decision threshold tuning.
class_counts = y_train.value_counts()
scale_pos_weight = class_counts[0] / class_counts[1]
print(f"Computed imbalance ratio (neg/pos): {scale_pos_weight:.2f}")

# Custom wrapper or direct sample weighting for GBC
sample_weights = np.where(y_train == 1, scale_pos_weight, 1.0)

model = GradientBoostingClassifier(
    n_estimators=100,
    learning_rate=0.05,
    max_depth=4,
    random_state=42
)

pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", model)
])

# Fit pipeline with sample weights
# Note: Pipeline.fit accepts sample_weights via step__sample_weight syntax in newer sklearn,
# or we can fit components directly. Let's fit preprocessor then classifier with sample_weight.
X_train_processed = pipeline.named_steps["preprocessor"].fit_transform(X_train)
pipeline.named_steps["classifier"].fit(X_train_processed, y_train, sample_weight=sample_weights)


print("\n=== STEP 5: Model Evaluation & Performance Monitoring ===")
X_test_processed = pipeline.named_steps["preprocessor"].transform(X_test)
y_pred_proba = pipeline.named_steps["classifier"].predict_proba(X_test_processed)[:, 1]

# Calculate PR-AUC and ROC-AUC
precision, recall, thresholds = precision_recall_curve(y_test, y_pred_proba)
pr_auc = auc(recall, precision)
roc_auc = roc_auc_score(y_test, y_pred_proba)

print(f"ROC-AUC: {roc_auc:.4f}")
print(f"PR-AUC:  {pr_auc:.4f}")

# Choose optimal threshold maximizing F1-score
f1_scores = 2 * (precision * recall) / (precision + recall + 1e-10)
optimal_idx = np.argmax(f1_scores)
optimal_threshold = thresholds[optimal_idx] if optimal_idx < len(thresholds) else 0.5
print(f"Optimal Decision Threshold (by F1): {optimal_threshold:.4f}")

y_pred_custom = (y_pred_proba >= optimal_threshold).astype(int)
print("\nClassification Report at Optimal Threshold:")
print(classification_report(y_test, y_pred_custom))

# Feature Importance Analysis
cat_encoder = pipeline.named_steps["preprocessor"].named_transformers_["cat"].named_steps["onehot"]
encoded_cat_features = list(cat_encoder.get_feature_names_out(categorical_features))
all_feature_names = numerical_features + encoded_cat_features

feature_importances = pipeline.named_steps["classifier"].feature_importances_
importance_df = pd.DataFrame({
    "feature": all_feature_names,
    "importance": feature_importances
}).sort_values(by="importance", ascending=False)

print("\nTop 5 Most Important Features:")
print(importance_df.head(5).to_string(index=False))