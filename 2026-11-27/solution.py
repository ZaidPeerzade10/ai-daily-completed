import pandas as pd
import numpy as np
import sqlite3
from datetime import datetime, timedelta
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier
from sklearn.metrics import classification_report, roc_auc_score, average_precision_score, confusion_matrix

# --- 1. Data Generation and Initial Setup ---
print("1. Data Generation and Initial Setup...")

# Define global cutoff date
GLOBAL_PREDICTION_CUTOFF_DATE_STR = '2023-01-01'
GLOBAL_PREDICTION_CUTOFF_DATE = pd.to_datetime(GLOBAL_PREDICTION_CUTOFF_DATE_STR)

# Generate synthetic leads data
np.random.seed(42)
num_leads = 1000

leads_data = {
    'lead_id': [f'L{i:04d}' for i in range(num_leads)],
    'age': np.random.randint(20, 60, num_leads),
    'region': np.random.choice(['North', 'South', 'East', 'West'], num_leads),
    'company_size': np.random.choice(['Small', 'Medium', 'Large', 'Enterprise'], num_leads, p=[0.4, 0.3, 0.2, 0.1]),
    'industry': np.random.choice(['Tech', 'Finance', 'Retail', 'Healthcare', 'Manufacturing'], num_leads),
    'signup_date': pd.to_datetime(GLOBAL_PREDICTION_CUTOFF_DATE - pd.to_timedelta(np.random.randint(30, 365, num_leads), unit='D'))
}
leads = pd.DataFrame(leads_data)

# Simulate conversion dates
# ~10% conversion rate overall, some before cutoff, some after
conversion_rate = 0.15
actual_conversion_dates = []
for _ in range(num_leads):
    if np.random.rand() < conversion_rate:
        # Convert either before cutoff or within a window after
        if np.random.rand() < 0.5: # 50% convert before, 50% convert after, if they convert at all
            conversion_date = GLOBAL_PREDICTION_CUTOFF_DATE - pd.to_timedelta(np.random.randint(1, 180), unit='D')
        else:
            conversion_date = GLOBAL_PREDICTION_CUTOFF_DATE + pd.to_timedelta(np.random.randint(1, 90), unit='D') # Convert within 90 days after cutoff
        actual_conversion_dates.append(conversion_date)
    else:
        actual_conversion_dates.append(pd.NaT) # No conversion

leads['_actual_conversion_date'] = actual_conversion_dates

# Generate synthetic interactions data
num_interactions = 15000
interaction_data = {
    'lead_id': np.random.choice(leads['lead_id'], num_interactions, p=np.full(num_leads, 1/num_leads)),
    'interaction_date': pd.to_datetime(GLOBAL_PREDICTION_CUTOFF_DATE - pd.to_timedelta(np.random.randint(1, 365, num_interactions), unit='D')),
    'interaction_type': np.random.choice(['email_open', 'demo_request', 'website_visit', 'content_download', 'ad_click'], num_interactions, p=[0.4, 0.15, 0.3, 0.1, 0.05])
}
interactions = pd.DataFrame(interaction_data)

# Ensure interaction dates are always before the cutoff for feature engineering
interactions = interactions[interactions['interaction_date'] < GLOBAL_PREDICTION_CUTOFF_DATE].copy()

# Introduce some missing values
leads.loc[np.random.choice(leads.index, 50, replace=False), 'age'] = np.nan
leads.loc[np.random.choice(leads.index, 20, replace=False), 'region'] = np.nan
leads.loc[np.random.choice(leads.index, 30, replace=False), 'company_size'] = np.nan


# --- 2. SQL-based Time-Series Feature Engineering ---
print("\n2. SQL-based Time-Series Feature Engineering...")

# Create an in-memory SQLite database
conn = sqlite3.connect(':memory:')

# Write DataFrames to SQL tables
leads.to_sql('leads', conn, index=False, if_exists='replace')
interactions.to_sql('interactions', conn, index=False, if_exists='replace')

# SQL query for feature engineering
# Corrected `time_since_last_interaction_days` as per feedback:
# MIN(julianday('{GLOBAL_PREDICTION_CUTOFF_DATE_STR}') - julianday(i.interaction_date))
# correctly calculates the days since the MOST RECENT interaction before cutoff.
sql_query = f"""
SELECT
    l.lead_id,
    l.age,
    l.region,
    l.company_size,
    l.industry,
    julianday('{GLOBAL_PREDICTION_CUTOFF_DATE_STR}') - julianday(l.signup_date) AS days_since_signup,
    COUNT(i.interaction_date) AS total_interactions_prev_year,
    COUNT(DISTINCT i.interaction_type) AS num_unique_interaction_types_prev_year,
    -- Time since last interaction (most recent interaction BEFORE cutoff)
    MIN(julianday('{GLOBAL_PREDICTION_CUTOFF_DATE_STR}') - julianday(i.interaction_date)) AS time_since_last_interaction_days,
    -- Interaction counts in various lookback windows
    SUM(CASE WHEN julianday('{GLOBAL_PREDICTION_CUTOFF_DATE_STR}') - julianday(i.interaction_date) <= 7 THEN 1 ELSE 0 END) AS num_interactions_prev_7d,
    SUM(CASE WHEN julianday('{GLOBAL_PREDICTION_CUTOFF_DATE_STR}') - julianday(i.interaction_date) <= 30 THEN 1 ELSE 0 END) AS num_interactions_prev_30d,
    SUM(CASE WHEN julianday('{GLOBAL_PREDICTION_CUTOFF_DATE_STR}') - julianday(i.interaction_date) <= 60 THEN 1 ELSE 0 END) AS num_interactions_prev_60d,
    -- Specific interaction type counts
    SUM(CASE WHEN i.interaction_type = 'demo_request' AND julianday('{GLOBAL_PREDICTION_CUTOFF_DATE_STR}') - julianday(i.interaction_date) <= 60 THEN 1 ELSE 0 END) AS num_demo_requests_prev_60d,
    SUM(CASE WHEN i.interaction_type = 'email_open' AND julianday('{GLOBAL_PREDICTION_CUTOFF_DATE_STR}') - julianday(i.interaction_date) <= 30 THEN 1 ELSE 0 END) AS num_email_opens_prev_30d,
    SUM(CASE WHEN i.interaction_type = 'website_visit' AND julianday('{GLOBAL_PREDICTION_CUTOFF_DATE_STR}') - julianday(i.interaction_date) <= 7 THEN 1 ELSE 0 END) AS num_website_visits_prev_7d
FROM
    leads l
LEFT JOIN
    interactions i ON l.lead_id = i.lead_id
WHERE
    i.interaction_date IS NULL OR julianday(i.interaction_date) < julianday('{GLOBAL_PREDICTION_CUTOFF_DATE_STR}')
GROUP BY
    l.lead_id, l.age, l.region, l.company_size, l.industry, l.signup_date
"""

engineered_features_df = pd.read_sql_query(sql_query, conn)
conn.close()

# Merge with actual conversion dates to prepare for target variable creation
engineered_features_df = pd.merge(engineered_features_df, leads[['lead_id', '_actual_conversion_date']], on='lead_id', how='left')

# Fill NaN for interaction *count* features (e.g., total_interactions, num_demo_requests) with 0
# `time_since_last_interaction_days` should remain NaN if no interactions, to be handled by imputer.
count_features = [
    'total_interactions_prev_year', 'num_unique_interaction_types_prev_year',
    'num_interactions_prev_7d', 'num_interactions_prev_30d', 'num_interactions_prev_60d',
    'num_demo_requests_prev_60d', 'num_email_opens_prev_30d', 'num_website_visits_prev_7d'
]
for col in count_features:
    if col in engineered_features_df.columns:
        engineered_features_df[col] = engineered_features_df[col].fillna(0)

print(f"Engineered features head:\n{engineered_features_df.head()}")
print(f"Shape after feature engineering: {engineered_features_df.shape}")
print(f"Columns: {engineered_features_df.columns.tolist()}")


# --- 3. Target Variable Definition ---
print("\n3. Target Variable Definition...")

# Convert _actual_conversion_date to datetime for comparison
engineered_features_df['_actual_conversion_date'] = pd.to_datetime(engineered_features_df['_actual_conversion_date'])

# Define the 30-day window after cutoff
conversion_window_start = GLOBAL_PREDICTION_CUTOFF_DATE
conversion_window_end = GLOBAL_PREDICTION_CUTOFF_DATE + timedelta(days=30)

# Create the target variable
engineered_features_df['will_convert_next_30d'] = 0
converted_mask = (engineered_features_df['_actual_conversion_date'].notna()) & \
                 (engineered_features_df['_actual_conversion_date'] >= conversion_window_start) & \
                 (engineered_features_df['_actual_conversion_date'] < conversion_window_end)
engineered_features_df.loc[converted_mask, 'will_convert_next_30d'] = 1

y = engineered_features_df['will_convert_next_30d']
X = engineered_features_df.drop(columns=['lead_id', '_actual_conversion_date', 'will_convert_next_30d'])

print(f"Target variable distribution:\n{y.value_counts()}")
print(f"Conversion rate: {y.mean():.2%}")


# --- 4. Data Preprocessing for Machine Learning ---
print("\n4. Data Preprocessing for Machine Learning...")

# Identify feature types
numerical_features = X.select_dtypes(include=np.number).columns.tolist()
categorical_features = X.select_dtypes(include='object').columns.tolist()

# Create preprocessing pipelines for numerical and categorical features
numerical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='mean')),
    ('scaler', StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('onehot', OneHotEncoder(handle_unknown='ignore'))
])

# Create a preprocessor using ColumnTransformer
preprocessor = ColumnTransformer(
    transformers=[
        ('num', numerical_transformer, numerical_features),
        ('cat', categorical_transformer, categorical_features)
    ])

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

print(f"X_train shape: {X_train.shape}, y_train shape: {y_train.shape}")
print(f"X_test shape: {X_test.shape}, y_test shape: {y_test.shape}")


# --- 5. Model Selection, Training, and Imbalance Handling ---
print("\n5. Model Selection, Training, and Imbalance Handling...")

# Create the full pipeline with preprocessor and XGBoost classifier
model_pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', XGBClassifier(objective='binary:logistic', eval_metric='logloss', use_label_encoder=False, random_state=42))
])

# Set up Stratified K-Fold for cross-validation
n_splits = 5
skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

cv_roc_auc_scores = []
cv_avg_precision_scores = []

print(f"Performing {n_splits}-fold stratified cross-validation...")
for fold, (train_idx, val_idx) in enumerate(skf.split(X_train, y_train)):
    X_train_fold, X_val_fold = X_train.iloc[train_idx], X_train.iloc[val_idx]
    y_train_fold, y_val_fold = y_train.iloc[train_idx], y_train.iloc[val_idx]

    # Dynamically calculate scale_pos_weight for the current fold's training data
    current_scale_pos_weight = (y_train_fold == 0).sum() / (y_train_fold == 1).sum()
    model_pipeline.set_params(classifier__scale_pos_weight=current_scale_pos_weight)

    # Train the model
    model_pipeline.fit(X_train_fold, y_train_fold)

    # Predict probabilities on the validation set
    y_pred_proba_val = model_pipeline.predict_proba(X_val_fold)[:, 1]

    # Evaluate
    roc_auc = roc_auc_score(y_val_fold, y_pred_proba_val)
    avg_precision = average_precision_score(y_val_fold, y_pred_proba_val)

    cv_roc_auc_scores.append(roc_auc)
    cv_avg_precision_scores.append(avg_precision)

    print(f"  Fold {fold+1} - ROC AUC: {roc_auc:.4f}, Avg Precision: {avg_precision:.4f}")

print(f"\nMean CV ROC AUC: {np.mean(cv_roc_auc_scores):.4f} (+/- {np.std(cv_roc_auc_scores):.4f})")
print(f"Mean CV Avg Precision: {np.mean(cv_avg_precision_scores):.4f} (+/- {np.std(cv_avg_precision_scores):.4f})")

# Train the final model on the entire training data with a single scale_pos_weight
final_scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
model_pipeline.set_params(classifier__scale_pos_weight=final_scale_pos_weight)
model_pipeline.fit(X_train, y_train)


# --- 6. Model Evaluation and Performance Metrics ---
print("\n6. Model Evaluation and Performance Metrics on Test Set...")

# Predict probabilities and classes on the test set
y_pred_proba = model_pipeline.predict_proba(X_test)[:, 1]
# Use a default threshold of 0.5 for binary predictions for the classification report
y_pred = (y_pred_proba > 0.5).astype(int)

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
print("\nConfusion Matrix (Test Set):")
print(cm)
print(f"True Negatives (Correctly predicted non-converters): {cm[0,0]}")
print(f"False Positives (Incorrectly predicted converters): {cm[0,1]}")
print(f"False Negatives (Incorrectly predicted non-converters): {cm[1,0]}")
print(f"True Positives (Correctly predicted converters): {cm[1,1]}")

# Classification Report
print("\nClassification Report (Test Set):")
print(classification_report(y_test, y_pred))

# AUC-ROC and AUC-PR
roc_auc = roc_auc_score(y_test, y_pred_proba)
avg_precision = average_precision_score(y_test, y_pred_proba) # PR AUC

print(f"Test Set ROC AUC: {roc_auc:.4f}")
print(f"Test Set Average Precision (PR AUC): {avg_precision:.4f}")

print("\nPipeline execution complete.")