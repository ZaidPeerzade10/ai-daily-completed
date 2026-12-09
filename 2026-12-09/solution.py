import sqlite3
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    auc,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Set random seed for reproducibility
np.random.seed(42)

# --- 1. GENERATE SYNTHETIC DATASET & DEFINE PREDICTION HORIZON ---
print("--- Step 1: Generating Synthetic Dataset ---")
num_leads = 2000
global_cutoff_str = "2023-06-01"
global_cutoff_date = pd.to_datetime(global_cutoff_str)

# Generate Leads Table
lead_ids = [f"LEAD_{i:04d}" and f"LEAD_{i}" for i in range(1, num_leads + 1)]
lead_ids = [f"LEAD_{i:04d}" for i in range(1, num_leads + 1)]
created_days_ago = np.random.randint(10, 365, size=num_leads)
created_dates = global_cutoff_date - pd.to_timedelta(created_days_ago, unit="D")

countries = np.random.choice(["USA", "UK", "Germany", "Canada", "France"], size=num_leads, p=[0.5, 0.2, 0.15, 0.1, 0.05])
company_sizes = np.random.choice(["Startup", "SMB", "Mid-Market", "Enterprise"], size=num_leads, p=[0.3, 0.4, 0.2, 0.1])
industries = np.random.choice(["Tech", "Finance", "Healthcare", "Retail"], size=num_leads)

leads_df = pd.DataFrame({
    "lead_id": lead_ids,
    "created_date": created_dates,
    "country": countries,
    "company_size": company_sizes,
    "industry": industries,
})

# Assign actual conversions (some convert before cutoff, some after, some never)
# Conversion probability based on company size and random chance
conversion_prob = leads_df["company_size"].map({"Startup": 0.05, "SMB": 0.10, "Mid-Market": 0.20, "Enterprise": 0.30})
is_converted = np.random.rand(num_leads) < conversion_prob

actual_conversion_dates = []
for converted, created in zip(is_converted, leads_df["created_date"]):
    if converted:
        # Convert anywhere from 5 to 120 days after creation
        conv_delay = np.random.randint(5, 120)
        conv_date = created + pd.Timedelta(days=int(conv_delay))
        actual_conversion_dates.append(conv_date)
    else:
        actual_conversion_dates.append(pd.NaT)

leads_df["_actual_conversion_date"] = actual_conversion_dates

# Generate Interactions Table
interaction_types = ["email_open", "email_click", "call", "demo_request"]
interactions = []

for lead_id, created, conv_date in zip(leads_df["lead_id"], leads_df["created_date"], leads_df["_actual_conversion_date"]):
    # Number of interactions scales with whether they eventually convert and company size
    num_interactions = np.random.poisson(lam=15 if pd.notna(conv_date) else 5)
    for _ in range(num_interactions):
        # Interaction happens between creation and min(cutoff or conversion, or slightly past)
        max_possible_days = (global_cutoff_date - created).days + 30
        if max_possible_days < 1:
            continue
        int_day = np.random.randint(0, max_possible_days)
        int_date = created + pd.Timedelta(days=int(int_day))
        
        itype = np.random.choice(interaction_types, p=[0.5, 0.2, 0.2, 0.1])
        interactions.append({
            "lead_id": lead_id,
            "interaction_date": int_date,
            "interaction_type": itype
        })

interactions_df = pd.DataFrame(interactions)
if interactions_df.empty:
    interactions_df = pd.DataFrame(columns=["lead_id", "interaction_date", "interaction_type"])

print(f"Generated {len(leads_df)} leads and {len(interactions_df)} interactions.")


# --- 2. TIME-SERIES FEATURE ENGINEERING VIA SQL ---
print("\n--- Step 2: Time-Series Feature Engineering via SQL ---")
conn = sqlite3.connect(":memory:")
leads_df.to_sql("leads", conn, index=False, if_exists="replace")
interactions_df.to_sql("interactions", conn, index=False, if_exists="replace")

sql_query = f"""
SELECT 
    l.lead_id,
    l.country,
    l.company_size,
    l.industry,
    l._actual_conversion_date,
    -- Historical features relative to global cutoff: {global_cutoff_str}
    CAST(julianday('{global_cutoff_str}') - julianday(l.created_date) AS INTEGER) AS lead_age_days,
    
    SUM(CASE WHEN i.interaction_type = 'email_open' 
             AND julianday('{global_cutoff_str}') - julianday(i.interaction_date) <= 60 
             AND julianday('{global_cutoff_str}') - julianday(i.interaction_date) >= 0 
             THEN 1 ELSE 0 END) AS email_opens_prev_60d,
             
    SUM(CASE WHEN i.interaction_type = 'email_click' 
             AND julianday('{global_cutoff_str}') - julianday(i.interaction_date) <= 60 
             AND julianday('{global_cutoff_str}') - julianday(i.interaction_date) >= 0 
             THEN 1 ELSE 0 END) AS email_clicks_prev_60d,
             
    SUM(CASE WHEN i.interaction_type = 'call' 
             AND julianday('{global_cutoff_str}') - julianday(i.interaction_date) <= 30 
             AND julianday('{global_cutoff_str}') - julianday(i.interaction_date) >= 0 
             THEN 1 ELSE 0 END) AS calls_prev_30d,
             
    SUM(CASE WHEN i.interaction_type = 'demo_request' 
             AND julianday('{global_cutoff_str}') - julianday(i.interaction_date) <= 60 
             AND julianday('{global_cutoff_str}') - julianday(i.interaction_date) >= 0 
             THEN 1 ELSE 0 END) AS demo_requests_prev_60d,

    COUNT(i.interaction_id) AS total_historical_interactions
    
FROM leads l
LEFT JOIN (
    SELECT rowid as interaction_id, lead_id, interaction_date, interaction_type 
    FROM interactions
) i ON l.lead_id = i.lead_id
GROUP BY l.lead_id
"""

features_df = pd.read_sql(sql_query, conn)
conn.close()

# Introduce some missing values randomly to test imputation
mask = np.random.rand(*features_df[['email_opens_prev_60d']].shape) < 0.05
features_df.loc[mask[:, 0], 'email_opens_prev_60d'] = np.nan

print("Engineered features shape:", features_df.shape)


# --- 3. DEFINE THE TARGET VARIABLE & CONSTRUCT BASE DATASET ---
print("\n--- Step 3: Defining Target Variable ---")
# will_convert_next_30d: 1 if actual_conversion_date is between cutoff and cutoff + 30 days
cutoff_dt = pd.to_datetime(global_cutoff_str)
horizon_dt = cutoff_dt + pd.Timedelta(days=30)

features_df["_actual_conversion_date"] = pd.to_datetime(features_df["_actual_conversion_date"], errors="coerce")

cond_converted_in_window = (
    (features_df["_actual_conversion_date"] >= cutoff_dt) & 
    (features_df["_actual_conversion_date"] <= horizon_dt)
)
features_df["will_convert_next_30d"] = cond_converted_in_window.astype(int)

print("Target distribution:\n", features_df["will_convert_next_30d"].value_counts(normalize=True))

# Drop identifier and raw date columns not needed for ML
X = features_df.drop(columns=["lead_id", "_actual_conversion_date", "will_convert_next_30d"])
y = features_df["will_convert_next_30d"]


# --- 4 & 5. DATA IMPUTATION, PREPROCESSING, FEATURE ENCODING & SCALING ---
print("\n--- Steps 4 & 5: Preprocessing, Imputation, Encoding, and Scaling ---")
numeric_features = X.select_dtypes(include=["int64", "float64", "int32"]).columns.tolist()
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


# --- 6. MODEL TRAINING & IMBALANCED DATA HANDLING ---
print("\n--- Step 6: Model Training (with Class Imbalance Handling) ---")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

# Use Logistic Regression with class_weight='balanced' to handle class imbalance
clf = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(class_weight="balanced", random_state=42, max_iter=1000))
])

clf.fit(X_train, y_train)


# --- 7. COMPREHENSIVE MODEL EVALUATION ---
print("\n--- Step 7: Comprehensive Model Evaluation ---")
y_pred_proba = clf.predict_proba(X_test)[:, 1]

# Metrics
roc_auc = roc_auc_score(y_test, y_pred_proba)
precision, recall, thresholds = precision_recall_curve(y_test, y_pred_proba)
pr_auc = auc(recall, precision)

print(f"ROC-AUC: {roc_auc:.4f}")
print(f"PR-AUC:  {pr_auc:.4f}")

# Find threshold that optimizes F1-score
f1_scores = 2 * (precision * recall) / (precision + recall + 1e-10)
best_idx = np.argmax(f1_scores)
best_threshold = thresholds[best_idx] if best_idx < len(thresholds) else 0.5
print(f"Optimal Decision Threshold (Max F1): {best_threshold:.4f}")

y_pred_custom = (y_pred_proba >= best_threshold).astype(int)

print("\nClassification Report (at optimal threshold):")
print(classification_report(y_test, y_pred_custom))

print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred_custom))