import sqlite3
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import classification_report, roc_auc_score, precision_recall_curve, auc
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# 1. Define Global Parameters and Synthetic Data Generation
GLOBAL_PREDICTION_CUTOFF_DATE = pd.Timestamp("2023-06-01")
np.random.seed(42)

n_leads = 2000

lead_ids = [f"LEAD_{i:04d}" for i in range(n_leads)]
signup_dates = [
    pd.Timestamp("2023-01-01") + pd.Timedelta(days=int(np.random.randint(0, 150)))
    for _ in range(n_leads)
]

countries = np.random.choice(["USA", "UK", "Germany", "Canada", "France", np.nan], size=n_leads, p=[0.4, 0.2, 0.15, 0.1, 0.05, 0.1])
company_sizes = np.random.choice(["Startup", "SMB", "Mid-Market", "Enterprise", np.nan], size=n_leads, p=[0.3, 0.3, 0.2, 0.1, 0.1])
lead_scores = np.random.normal(50, 15, size=n_leads)
lead_scores = np.clip(lead_scores, 0, 100)
lead_scores[np.random.choice(n_leads, size=50, replace=False)] = np.nan

df_leads = pd.DataFrame({
    "lead_id": lead_ids,
    "signup_date": signup_dates,
    "country": countries,
    "company_size": company_sizes,
    "lead_score": lead_scores
})

# Generate actual conversion dates (some convert before cutoff, some after, some never)
# Non-converters have pd.NaT
conversion_prob = np.random.rand(n_leads)
actual_conversion_dates = []

for i, p in enumerate(conversion_prob):
    if p < 0.25: # 25% convert eventually
        # Convert anywhere from 10 days after signup to 180 days after
        delta_days = int(np.random.randint(5, 180))
        conv_date = df_leads.loc[i, "signup_date"] + pd.Timedelta(days=delta_days)
        actual_conversion_dates.append(conv_date)
    else:
        actual_conversion_dates.append(pd.NaT)

df_leads["_actual_conversion_date"] = pd.to_datetime(actual_conversion_dates)

# Generate interactions
interaction_types = ["email_open", "website_visit", "demo_request", "pricing_view"]
interaction_rows = []

for lead_id, signup_dt, conv_dt in zip(df_leads["lead_id"], df_leads["signup_date"], df_leads["_actual_conversion_date"]):
    # Number of interactions depends roughly on whether they convert and their lifespan
    max_date = conv_dt if pd.notna(conv_dt) else GLOBAL_PREDICTION_CUTOFF_DATE + pd.Timedelta(days=30)
    days_span = (max_date - signup_dt).days
    if days_span < 1:
        days_span = 1
        
    n_interactions = int(np.random.poisson(lam=max(2, days_span / 15)))
    for _ in range(n_interactions):
        offset_days = int(np.random.randint(0, max(1, days_span)))
        inter_date = signup_dt + pd.Timedelta(days=offset_days)
        # Only keep interactions up to the prediction cutoff date for historical features
        itype = np.random.choice(interaction_types, p=[0.4, 0.4, 0.1, 0.1])
        interaction_rows.append({
            "lead_id": lead_id,
            "interaction_date": inter_date,
            "interaction_type": itype
        })

df_interactions = pd.DataFrame(interaction_rows)
if df_interactions.empty:
    df_interactions = pd.DataFrame(columns=["lead_id", "interaction_date", "interaction_type"])

print(f"Generated {len(df_leads)} leads and {len(df_interactions)} interactions.")

# 2. Extract Historical Features via SQL Aggregation
conn = sqlite3.connect(":memory:")
df_leads.to_sql("leads", conn, index=False, if_exists="replace")
df_interactions.to_sql("interactions", conn, index=False, if_exists="replace")

cutoff_str = GLOBAL_PREDICTION_CUTOFF_DATE.strftime("%Y-%m-%d")

query = f"""
SELECT 
    l.lead_id,
    l.country,
    l.company_size,
    l.lead_score,
    CAST((julianday('{cutoff_str}') - julianday(l.signup_date)) AS REAL) AS lead_age_days,
    COUNT(i.lead_id) AS total_interactions_prev,
    SUM(CASE WHEN i.interaction_type = 'demo_request' THEN 1 ELSE 0 END) AS num_demo_requests_prev,
    SUM(CASE WHEN i.interaction_type = 'pricing_view' THEN 1 ELSE 0 END) AS num_pricing_views_prev,
    SUM(CASE WHEN i.interaction_type = 'email_open' THEN 1 ELSE 0 END) AS num_email_opens_prev,
    SUM(CASE WHEN i.interaction_date >= date('{cutoff_str}', '-60 days') THEN 1 ELSE 0 END) AS interactions_prev_60d
FROM leads l
LEFT JOIN interactions i ON l.lead_id = i.lead_id AND i.interaction_date <= '{cutoff_str}'
WHERE l.signup_date <= '{cutoff_str}'
GROUP BY l.lead_id
"""

df_features = pd.read_sql(query, conn)
conn.close()

# Merge back the actual conversion date for target construction
df_features = df_features.merge(df_leads[["lead_id", "_actual_conversion_date"]], on="lead_id", how="inner")

# 3. Construct the Binary Target Variable
# Target: will convert within 30 days strictly after GLOBAL_PREDICTION_CUTOFF_DATE
window_end_date = GLOBAL_PREDICTION_CUTOFF_DATE + pd.Timedelta(days=30)

def compute_target(row):
    conv_date = row["_actual_conversion_date"]
    if pd.isna(conv_date):
        return 0
    if GLOBAL_PREDICTION_CUTOFF_DATE < conv_date <= window_end_date:
        return 1
    return 0

df_features["will_convert_next_30d"] = df_features.apply(compute_target, axis=1)

print("\nTarget Class Distribution:")
print(df_features["will_convert_next_30d"].value_counts(normalize=True))

# Prepare X and y
drop_cols = ["lead_id", "_actual_conversion_date", "will_convert_next_30d"]
X = df_features.drop(columns=drop_cols)
y = df_features["will_convert_next_30d"]

# 4. Exploratory Data Analysis & Imputation setup
numeric_features = X.select_dtypes(include=[np.number]).columns.tolist()
categorical_features = X.select_dtypes(include=["object", "category"]).columns.tolist()

print(f"\nNumerical features ({len(numeric_features)}): {numeric_features}")
print(f"Categorical features ({len(categorical_features)}): {categorical_features}")

# 5. Execute Feature Encoding and Scaling Pipelines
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

# 6. Build and Train the Classification Model
# Using HistGradientBoostingClassifier which natively handles missing values and is robust
clf = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", HistGradientBoostingClassifier(random_state=42, class_weight="balanced"))
])

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)

clf.fit(X_train, y_train)

# 7. Evaluate Model Performance
y_pred = clf.predict(X_test)
y_proba = clf.predict_proba(X_test)[:, 1]

roc_auc = roc_auc_score(y_test, y_proba)
precision, recall, _ = precision_recall_curve(y_test, y_proba)
pr_auc = auc(recall, precision)

print("\n--- Model Evaluation Results ---")
print(f"ROC-AUC Score: {roc_auc:.4f}")
print(f"PR-AUC Score:  {pr_auc:.4f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred, zero_division=0))