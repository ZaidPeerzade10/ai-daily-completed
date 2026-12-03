import sqlite3
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    classification_report,
    f1_score,
    precision_recall_curve,
    auc,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Set random seed for reproducibility
np.random.seed(42)

print("Step 1: Synthetic Data Generation and Cutoff Definition...")
GLOBAL_PREDICTION_CUTOFF_DATE = pd.Timestamp("2023-06-01")

n_leads = 2500

lead_ids = [f"LEAD_{i:04d}" for i in range(n_leads)]
industries = np.random.choice(
    ["SaaS", "Healthcare", "Finance", "Retail", "Manufacturing"], size=n_leads
)
lead_sources = np.random.choice(
    ["Organic", "Paid Search", "Referral", "Cold Outreach"], size=n_leads
)
company_sizes = np.random.choice(
    ["Startup", "SMB", "Mid-Market", "Enterprise"],
    size=n_leads,
    p=[0.4, 0.3, 0.2, 0.1],
)

# Generate creation dates prior to cutoff
days_before_cutoff = np.random.randint(1, 365, size=n_leads)
created_dates = GLOBAL_PREDICTION_CUTOFF_DATE - pd.to_timedelta(
    days_before_cutoff, unit="d"
)

# Introduce a strong positive signal for conversion: Higher engagement or specific sources
# Let's create an underlying probability of conversion based on features
base_prob = np.where(lead_sources == "Referral", 0.35, 0.10)
base_prob = np.where(
    company_sizes == "Enterprise", base_prob + 0.15, base_prob
)

converts = np.random.rand(n_leads) < base_prob
actual_conversion_dates = []

for i, conv in enumerate(converts):
    if conv:
        # Convert some time after creation, could be before or after cutoff
        conv_delay = np.random.randint(5, 120)
        c_date = created_dates[i] + pd.Timedelta(days=int(conv_delay))
        actual_conversion_dates.append(c_date)
    else:
        actual_conversion_dates.append(pd.NaT)

leads_df = pd.DataFrame(
    {
        "lead_id": lead_ids,
        "industry": industries,
        "lead_source": lead_sources,
        "company_size": company_sizes,
        "created_date": created_dates,
        "_actual_conversion_date": actual_conversion_dates,
    }
)

# Generate interaction logs strictly up to creation and past behavior
interactions = []
interaction_types = ["email_open", "call", "demo_request", "pricing_view"]

for idx, row in leads_df.iterrows():
    l_id = row["lead_id"]
    c_date = row["created_date"]
    # More interactions for leads that actually convert eventually
    n_interactions = (
        np.random.randint(5, 25)
        if row["_actual_conversion_date"] is not pd.NaT
        else np.random.randint(0, 8)
    )

    for _ in range(n_interactions):
        # Interaction happens between lead creation and cutoff (or actual conversion if earlier)
        max_offset = (GLOBAL_PREDICTION_CUTOFF_DATE - c_date).days
        if max_offset > 1:
            offset = np.random.randint(0, max_offset)
            i_date = c_date + pd.Timedelta(days=int(offset))
            i_type = np.random.choice(
                interaction_types, p=[0.5, 0.2, 0.15, 0.15]
            )
            interactions.append(
                {
                    "lead_id": l_id,
                    "interaction_date": i_date,
                    "interaction_type": i_type,
                }
            )

interactions_df = pd.DataFrame(interactions)
if interactions_df.empty:
    interactions_df = pd.DataFrame(
        columns=["lead_id", "interaction_date", "interaction_type"]
    )

print(f"Generated {len(leads_df)} leads and {len(interactions_df)} interactions.")

print("\nStep 2: Time-Series Feature Engineering via SQL...")
conn = sqlite3.connect(":memory:")
leads_df.to_sql("leads", conn, index=False, if_exists="replace")
interactions_df.to_sql("interactions", conn, index=False, if_exists="replace")

cutoff_str = GLOBAL_PREDICTION_CUTOFF_DATE.strftime("%Y-%m-%d")

sql_query = f"""
SELECT 
    l.lead_id,
    l.industry,
    l.lead_source,
    l.company_size,
    CAST(julianday('{cutoff_str}') - julianday(l.created_date) AS INTEGER) AS lead_age_days,
    COALESCE(i_agg.total_interactions, 0) AS total_interactions_past,
    COALESCE(i_agg.demo_requests_prev_30d, 0) AS demo_requests_prev_30d,
    COALESCE(i_agg.pricing_views_prev_30d, 0) AS pricing_views_prev_30d,
    COALESCE(i_agg.calls_prev_60d, 0) AS calls_prev_60d,
    COALESCE(i_agg.emails_prev_30d, 0) AS emails_prev_30d,
    l._actual_conversion_date
FROM leads l
LEFT JOIN (
    SELECT 
        lead_id,
        COUNT(*) AS total_interactions,
        SUM(CASE WHEN interaction_type = 'demo_request' AND julianday('{cutoff_str}') - julianday(interaction_date) <= 30 THEN 1 ELSE 0 END) AS demo_requests_prev_30d,
        SUM(CASE WHEN interaction_type = 'pricing_view' AND julianday('{cutoff_str}') - julianday(interaction_date) <= 30 THEN 1 ELSE 0 END) AS pricing_views_prev_30d,
        SUM(CASE WHEN interaction_type = 'call' AND julianday('{cutoff_str}') - julianday(interaction_date) <= 60 THEN 1 ELSE 0 END) AS calls_prev_60d,
        SUM(CASE WHEN interaction_type = 'email_open' AND julianday('{cutoff_str}') - julianday(interaction_date) <= 30 THEN 1 ELSE 0 END) AS emails_prev_30d
    FROM interactions
    WHERE interaction_date <= '{cutoff_str}'
    GROUP BY lead_id
) i_agg ON l.lead_id = i_agg.lead_id
WHERE l.created_date <= '{cutoff_str}'
"""

feature_df = pd.read_sql(sql_query, conn)
conn.close()

print(f"Engineered features for {len(feature_df)} leads.")

print("\nStep 3: Target Variable Construction...")
# Target: converted within 30 days AFTER the GLOBAL_PREDICTION_CUTOFF_DATE
# i.e., cutoff_date < _actual_conversion_date <= cutoff_date + 30 days
feature_df["_actual_conversion_date"] = pd.to_datetime(
    feature_df["_actual_conversion_date"], errors="coerce"
)

conversion_window_end = GLOBAL_PREDICTION_CUTOFF_DATE + pd.Timedelta(days=30)

feature_df["will_convert_next_30d"] = (
    (feature_df["_actual_conversion_date"] > GLOBAL_PREDICTION_CUTOFF_DATE)
    & (feature_df["_actual_conversion_date"] <= conversion_window_end)
).astype(int)

print(
    "Target distribution:\n",
    feature_df["will_convert_next_30d"].value_counts(normalize=True),
)

# Drop helper column
X = feature_df.drop(
    columns=["lead_id", "_actual_conversion_date", "will_convert_next_30d"]
)
y = feature_df["will_convert_next_30d"]

print("\nStep 4 & 5: Data Preprocessing, Imputation, Encoding & Scaling...")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

numeric_features = X_train.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()
categorical_features = X_train.select_dtypes(
    include=["object", "category"]
).columns.tolist()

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

print("\nStep 6: Model Training with Imbalanced Data Handling...")
# Using class_weight='balanced' to handle class imbalance natively in Random Forest
classifier = RandomForestClassifier(
    n_estimators=100, class_weight="balanced", random_state=42, max_depth=6
)

pipeline = Pipeline(
    steps=[("preprocessor", preprocessor), ("classifier", classifier)]
)

pipeline.fit(X_train, y_train)

print("\nStep 7: Comprehensive Model Evaluation...")
y_pred_proba = pipeline.predict_proba(X_test)[:, 1]

roc_auc = roc_auc_score(y_test, y_pred_proba)
precision, recall, thresholds = precision_recall_curve(y_test, y_pred_proba)
pr_auc = auc(recall, precision)

# Choose optimal threshold based on F1 score
f1_scores = 2 * (precision * recall) / (precision + recall + 1e-10)
best_threshold_idx = np.argmax(f1_scores)
best_threshold = (
    thresholds[best_threshold_idx] if best_threshold_idx < len(thresholds) else 0.5
)

y_pred_custom = (y_pred_proba >= best_threshold).astype(int)

print(f"ROC-AUC Score: {roc_auc:.4f}")
print(f"PR-AUC Score:  {pr_auc:.4f}")
print(f"Optimal Threshold (Max F1): {best_threshold:.4f}")
print("\nClassification Report at Optimal Threshold:")
print(classification_report(y_test, y_pred_custom))

print("Pipeline execution completed successfully.")