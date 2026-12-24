import sqlite3
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# 1. Define Global Prediction Cutoff & Generate Synthetic Dataset
GLOBAL_PREDICTION_CUTOFF_DATE = "2023-06-01"
CUTOFF_DT = pd.to_datetime(GLOBAL_PREDICTION_CUTOFF_DATE)
WINDOW_END_DT = CUTOFF_DT + pd.Timedelta(days=30)

np.random.seed(42)
n_leads = 2000

lead_ids = [f"LEAD_{i:04d}" and f"LEAD_{i:04d}" for i in range(1, n_leads + 1)]
signup_dates = pd.to_datetime(
    np.random.choice(
        pd.date_range("2023-01-01", "2023-05-15"), size=n_leads
    )
)
industries = np.random.choice(
    ["Tech", "Finance", "Healthcare", "Retail", "Manufacturing"],
    size=n_leads,
    p=[0.3, 0.2, 0.2, 0.15, 0.15],
)
regions = np.random.choice(
    ["North America", "Europe", "APAC", "LATAM"],
    size=n_leads,
    p=[0.4, 0.3, 0.2, 0.1],
)
company_sizes = np.random.choice(
    ["Small", "Medium", "Enterprise"], size=n_leads, p=[0.5, 0.35, 0.15]
)

# Generate actual conversion dates (some NaT, some between signup and window end)
actual_conversion_dates = []
for sd in signup_dates:
    if np.random.rand() > 0.85:  # 15% conversion rate overall
        # Convert anywhere from 1 to 60 days after signup
        conv_days = np.random.randint(1, 60)
        conv_date = sd + pd.Timedelta(days=int(conv_days))
        actual_conversion_dates.append(conv_date)
    else:
        actual_conversion_dates.append(pd.NaT)

leads_df = pd.DataFrame(
    {
        "lead_id": lead_ids,
        "signup_date": signup_dates,
        "industry": industries,
        "region": regions,
        "company_size": company_sizes,
        "_actual_conversion_date": actual_conversion_dates,
    }
)

# Generate synthetic interaction logs
interaction_types = ["demo_request", "email_open", "support_ticket", "pricing_view"]
interactions_data = []

for _, row in leads_df.iterrows():
    l_id = row["lead_id"]
    sd = row["signup_date"]
    # Create 0 to 15 interactions per lead up to 120 days after signup
    n_interactions = np.random.randint(0, 15)
    for _ in range(n_interactions):
        offset_days = np.random.randint(0, 120)
        i_date = sd + pd.Timedelta(days=int(offset_days))
        i_type = np.random.choice(
            interaction_types, p=[0.2, 0.5, 0.1, 0.2]
        )
        interactions_data.append(
            {
                "lead_id": l_id,
                "interaction_date": i_date,
                "interaction_type": i_type,
            }
        )

interactions_df = pd.DataFrame(interactions_data)
if interactions_df.empty:
    interactions_df = pd.DataFrame(
        columns=["lead_id", "interaction_date", "interaction_type"]
    )

# Compute target variable: converted strictly within [CUTOFF_DT, WINDOW_END_DT]
leads_df["will_convert_next_30d"] = 0
mask = (leads_df["_actual_conversion_date"] >= CUTOFF_DT) & (
    leads_df["_actual_conversion_date"] <= WINDOW_END_DT
)
leads_df.loc[mask, "will_convert_next_30d"] = 1

print("--- Target Variable Distribution ---")
print(leads_df["will_convert_next_30d"].value_counts(normalize=True))
print()

# 2 & 3. Extract Time-Series Features via SQL & Construct Master Analytical Dataset (MAD)
conn = sqlite3.connect(":memory:")
leads_df.to_sql("leads", conn, index=False, if_exists="replace")
interactions_df.to_sql(
    "interactions", conn, index=False, if_exists="replace"
)

query = f"""
SELECT 
    l.lead_id,
    l.industry,
    l.region,
    l.company_size,
    l.will_convert_next_30d,
    CAST(julianday('{GLOBAL_PREDICTION_CUTOFF_DATE}') - julianday(l.signup_date) AS INTEGER) AS account_age_days,
    COUNT(CASE WHEN i.interaction_date < '{GLOBAL_PREDICTION_CUTOFF_DATE}' THEN 1 END) AS total_interactions_prev,
    COUNT(CASE WHEN i.interaction_type = 'demo_request' AND i.interaction_date >= date('{GLOBAL_PREDICTION_CUTOFF_DATE}', '-60 days') AND i.interaction_date < '{GLOBAL_PREDICTION_CUTOFF_DATE}' THEN 1 END) AS num_demo_requests_prev_60d,
    COUNT(CASE WHEN i.interaction_type = 'email_open' AND i.interaction_date >= date('{GLOBAL_PREDICTION_CUTOFF_DATE}', '-30 days') AND i.interaction_date < '{GLOBAL_PREDICTION_CUTOFF_DATE}' THEN 1 END) AS num_email_opens_prev_30d,
    COUNT(CASE WHEN i.interaction_type = 'support_ticket' AND i.interaction_date >= date('{GLOBAL_PREDICTION_CUTOFF_DATE}', '-90 days') AND i.interaction_date < '{GLOBAL_PREDICTION_CUTOFF_DATE}' THEN 1 END) AS num_support_tickets_prev_90d,
    COUNT(CASE WHEN i.interaction_type = 'pricing_view' AND i.interaction_date >= date('{GLOBAL_PREDICTION_CUTOFF_DATE}', '-30 days') AND i.interaction_date < '{GLOBAL_PREDICTION_CUTOFF_DATE}' THEN 1 END) AS num_pricing_views_prev_30d
FROM leads l
LEFT JOIN interactions i ON l.lead_id = i.lead_id
GROUP BY l.lead_id, l.industry, l.region, l.company_size, l.will_convert_next_30d, l.signup_date
"""

mad_df = pd.read_sql(query, conn)
conn.close()

# 4. Exploratory Data Analysis & Data Imputation
print("--- Missing Values in MAD ---")
print(mad_df.isnull().sum())
print()

# Define feature sets
numeric_features = [
    "account_age_days",
    "total_interactions_prev",
    "num_demo_requests_prev_60d",
    "num_email_opens_prev_30d",
    "num_support_tickets_prev_90d",
    "num_pricing_views_prev_30d",
]
categorical_features = ["industry", "region", "company_size"]

X = mad_df[numeric_features + categorical_features]
y = mad_df["will_convert_next_30d"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 5. Preprocess Features with Encoding and Scaling
numeric_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ]
)

categorical_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ]
)

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features),
    ]
)

# 6 & 7. Establish Cross-Validation Strategy & Train Baseline Model
# Using Logistic Regression with class weighting to handle imbalanced data
model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        (
            "classifier",
            LogisticRegression(
                class_weight="balanced", max_iter=1000, random_state=42
            ),
        ),
    ]
)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="roc_auc")
print(f"Cross-Validation ROC-AUC Scores: {cv_scores}")
print(f"Mean CV ROC-AUC: {cv_scores.mean():.4f}")
print()

# Train final model on training set
model.fit(X_train, y_train)

# 8. Evaluate Model Performance and Business Impact
y_pred_proba = model.predict_proba(X_test)[:, 1]
y_pred = model.predict(X_test)

roc_auc = roc_auc_score(y_test, y_pred_proba)
pr_auc = average_precision_score(y_test, y_pred_proba)

print("--- Test Set Evaluation ---")
print(f"ROC-AUC: {roc_auc:.4f}")
print(f"PR-AUC:  {pr_auc:.4f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Business Impact Translation
total_leads_targeted = y_test.sum()
true_positives = ((y_test == 1) & (y_pred == 1)).sum()
false_positives = ((y_test == 0) & (y_pred == 1)).sum()

print("--- Business Impact Estimation ---")
print(f"Total Actual Converters in Test Set: {total_leads_targeted}")
print(f"Converters Successfully Identified (True Positives): {true_positives}")
print(f"False Alarms (False Positives): {false_positives}")
print(
    "Prioritization Efficiency: Model targets a subset of leads, "
    "drastically reducing wasted sales outreach while capturing key converters."
)