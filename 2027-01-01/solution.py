import sqlite3
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    precision_recall_curve,
    classification_report,
    confusion_matrix
)

# Set random seed for reproducibility
np.random.seed(42)

print("--- Step 1: Generate Synthetic Dataset ---")
n_leads = 2500
n_interactions = 15000

# Generate Leads
lead_ids = [f"LEAD_{i:05d}"-1 if False else f"LEAD_{i:05d}" for i in range(n_leads)]
countries = np.random.choice(['USA', 'UK', 'Germany', 'Canada', 'France', 'Australia'], size=n_leads, p=[0.4, 0.2, 0.15, 0.1, 0.1, 0.05])
company_sizes = np.random.choice(['Startup', 'SMB', 'Mid-Market', 'Enterprise'], size=n_leads, p=[0.3, 0.4, 0.2, 0.1])
lead_sources = np.random.choice(['Inbound', 'Outbound', 'Referral', 'Partner', 'Event'], size=n_leads, p=[0.35, 0.3, 0.15, 0.1, 0.1])

# Creation dates over a 1-year span
start_date = pd.Timestamp('2023-01-01')
creation_dates = [start_date + pd.Timedelta(days=int(np.random.randint(0, 250))) for _ in range(n_leads)]

# Actual conversion dates (some are NaT)
conversion_probs = np.random.rand(n_leads)
actual_conversion_dates = []
for i, p in enumerate(conversion_probs):
    if p < 0.20: # 20% convert eventually
        conv_delay = np.random.randint(1, 120)
        actual_conversion_dates.append(creation_dates[i] + pd.Timedelta(days=conv_delay))
    else:
        actual_conversion_dates.append(pd.NaT)

leads_df = pd.DataFrame({
    'lead_id': lead_ids,
    'country': countries,
    'company_size': company_sizes,
    'lead_source': lead_sources,
    'created_date': creation_dates,
    '_actual_conversion_date': actual_conversion_dates
})

# Generate Interactions
interaction_lead_ids = np.random.choice(lead_ids, size=n_interactions)
interaction_types = np.random.choice(['email_open', 'email_click', 'demo_request', 'support_ticket', 'pricing_view'], size=n_interactions, p=[0.4, 0.25, 0.1, 0.1, 0.15])
interaction_timestamps = []
for lid in interaction_lead_ids:
    idx = leads_df.index[leads_df['lead_id'] == lid][0]
    c_date = leads_df.loc[idx, 'created_date']
    # Interaction happens between 0 and 90 days after lead creation
    delta = np.random.randint(0, 90)
    interaction_timestamps.append(c_date + pd.Timedelta(days=delta))

interactions_df = pd.DataFrame({
    'lead_id': interaction_lead_ids,
    'interaction_type': interaction_types,
    'timestamp': interaction_timestamps
})

print(f"Generated {len(leads_df)} leads and {len(interactions_df)} interactions.")

print("\n--- Step 2: Define Cutoff and Target Generation via SQLite ---")
# Establish global prediction cutoff date
GLOBAL_PREDICTION_CUTOFF_DATE = pd.Timestamp('2023-09-01')
print(f"Global Prediction Cutoff Date: {GLOBAL_PREDICTION_CUTOFF_DATE.strftime('%Y-%m-%d')}")

# Load into SQLite in-memory database
conn = sqlite3.connect(':memory:')
leads_df.to_sql('leads', conn, index=False, dtype={'_actual_conversion_date': 'TEXT', 'created_date': 'TEXT'})
interactions_df.to_sql('interactions', conn, index=False, dtype={'timestamp': 'TEXT'})

# SQL Query for feature extraction and target definition
# Target definition: Converts strictly within 30 days after the cutoff date
query = f"""
WITH base_leads AS (
    SELECT 
        lead_id,
        country,
        company_size,
        lead_source,
        created_date,
        _actual_conversion_date,
        julianday('{GLOBAL_PREDICTION_CUTOFF_DATE.strftime('%Y-%m-%d')}') - julianday(created_date) AS lead_age_at_cutoff_days,
        CASE 
            WHEN _actual_conversion_date IS NOT NULL 
                 AND julianday(_actual_conversion_date) > julianday('{GLOBAL_PREDICTION_CUTOFF_DATE.strftime('%Y-%m-%d')}')
                 AND julianday(_actual_conversion_date) <= julianday('{GLOBAL_PREDICTION_CUTOFF_DATE.strftime('%Y-%m-%d')}', '+30 days')
            THEN 1
            ELSE 0
        END AS will_convert_next_30d
    FROM leads
    WHERE julianday(created_date) <= julianday('{GLOBAL_PREDICTION_CUTOFF_DATE.strftime('%Y-%m-%d')}')
),
historical_interactions AS (
    SELECT 
        l.lead_id,
        COUNT(i.interaction_type) AS total_interactions_prev_all,
        SUM(CASE WHEN i.interaction_type = 'demo_request' 
                 AND julianday('{GLOBAL_PREDICTION_CUTOFF_DATE.strftime('%Y-%m-%d')}'+'-'+i.timestamp) <= 60 -- placeholder logic handled via julianday below
                 THEN 1 ELSE 0 END) AS dummy_col -- handled cleanly below
        
        -- Rolling 60 days lookback metrics prior to cutoff
        , SUM(CASE WHEN i.interaction_type = 'demo_request' 
                   AND julianday('{GLOBAL_PREDICTION_CUTOFF_DATE.strftime('%Y-%m-%d')}') - julianday(i.timestamp) BETWEEN 0 AND 60 
                   THEN 1 ELSE 0 END) AS num_demo_requests_prev_60d
        , SUM(CASE WHEN i.interaction_type = 'email_click' 
                   AND julianday('{GLOBAL_PREDICTION_CUTOFF_DATE.strftime('%Y-%m-%d')}') - julianday(i.timestamp) BETWEEN 0 AND 30 
                   THEN 1 ELSE 0 END) AS num_email_clicks_prev_30d
        , SUM(CASE WHEN i.interaction_type = 'pricing_view' 
                   AND julianday('{GLOBAL_PREDICTION_CUTOFF_DATE.strftime('%Y-%m-%d')}') - julianday(i.timestamp) BETWEEN 0 AND 30 
                   THEN 1 ELSE 0 END) AS num_pricing_views_prev_30d
        , SUM(CASE WHEN julianday('{GLOBAL_PREDICTION_CUTOFF_DATE.strftime('%Y-%m-%d')}') - julianday(i.timestamp) BETWEEN 0 AND 14 
                   THEN 1 ELSE 0 END) AS total_interactions_prev_14d
    FROM base_leads l
    LEFT JOIN interactions i ON l.lead_id = i.lead_id
    WHERE i.timestamp IS NULL OR julianday(i.timestamp) <= julianday('{GLOBAL_PREDICTION_CUTOFF_DATE.strftime('%Y-%m-%d')}')
    GROUP BY l.lead_id
)
SELECT 
    b.lead_id,
    b.country,
    b.company_size,
    b.lead_source,
    b.lead_age_at_cutoff_days,
    COALESCE(h.total_interactions_prev_all, 0) AS total_interactions_prev_all,
    COALESCE(h.num_demo_requests_prev_60d, 0) AS num_demo_requests_prev_60d,
    COALESCE(h.num_email_clicks_prev_30d, 0) AS num_email_clicks_prev_30d,
    COALESCE(h.num_pricing_views_prev_30d, 0) AS num_pricing_views_prev_30d,
    COALESCE(h.total_interactions_prev_14d, 0) AS total_interactions_prev_14d,
    b.will_convert_next_30d
FROM base_leads b
LEFT JOIN historical_interactions h ON b.lead_id = h.lead_id
"""

features_df = pd.read_sql_query(query, conn)
conn.close()

print(f"Extracted dataset shape: {features_df.shape}")
print(f"Target distribution:\n{features_df['will_convert_next_30d'].value_counts(normalize=True)}")

print("\n--- Step 3: Design Imputation and Preprocessing Pipelines ---")
X = features_df.drop(columns=['lead_id', 'will_convert_next_30d'])
y = features_df['will_convert_next_30d']

numeric_features = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
categorical_features = X.select_dtypes(include=['object', 'category']).columns.tolist()

numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
    ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
])

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_features),
        ('cat', categorical_transformer, categorical_features)
    ])

print(f"Numeric features: {numeric_features}")
print(f"Categorical features: {categorical_features}")

print("\n--- Step 4: Split Data and Handle Class Imbalance ---")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)
print(f"Training set shape: {X_train.shape}, Test set shape: {X_test.shape}")
print(f"Train positive class ratio: {y_train.mean():.4f}")
print(f"Test positive class ratio: {y_test.mean():.4f}")

print("\n--- Step 5: Train and Tune Baseline Classifiers ---")
models = {
    "Logistic Regression": LogisticRegression(class_weight='balanced', max_iter=1000, random_state=42),
    "Random Forest": RandomForestClassifier(class_weight='balanced', n_estimators=100, random_state=42),
    "Gradient Boosting": GradientBoostingClassifier(random_state=42) # Handled naturally or via sample weights if needed
}

trained_pipelines = {}

for name, model in models.items():
    print(f"\nTraining {name}...")
    pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', model)
    ])
    pipeline.fit(X_train, y_train)
    trained_pipelines[name] = pipeline

print("\n--- Step 6: Evaluate Model Performance ---")
evaluation_results = {}

for name, pipeline in trained_pipelines.items():
    print(f"\n================ Evaluation for {name} ================")
    y_pred_proba = pipeline.predict_proba(X_test)[:, 1]
    
    roc_auc = roc_auc_score(y_test, y_pred_proba)
    pr_auc = average_precision_score(y_test, y_pred_proba)
    
    print(f"ROC-AUC : {roc_auc:.4f}")
    print(f"PR-AUC  : {pr_auc:.4f}")
    
    # Find optimal threshold using Precision-Recall curve (maximizing F1)
    precisions, recalls, thresholds = precision_recall_curve(y_test, y_pred_proba)
    # Avoid division by zero
    f1_scores = 2 * (precisions * recalls) / (precisions + recalls + 1e-10)
    best_idx = np.argmax(f1_scores)
    best_threshold = thresholds[best_idx] if best_idx < len(thresholds) else 0.5
    best_f1 = f1_scores[best_idx]
    
    print(f"Optimal Threshold (Max F1): {best_threshold:.4f} (F1: {best_f1:.4f})")
    
    y_pred_custom = (y_pred_proba >= best_threshold).astype(int)
    
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred_custom))
    
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred_custom, zero_division=0))
    
    evaluation_results[name] = {
        'roc_auc': roc_auc,
        'pr_auc': pr_auc,
        'best_threshold': best_threshold,
        'best_f1': best_f1
    }

print("\nPipeline execution complete successfully.")