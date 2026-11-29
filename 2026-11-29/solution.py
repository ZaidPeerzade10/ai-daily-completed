import pandas as pd
import numpy as np
import sqlite3
from datetime import timedelta
import warnings

from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score,
    average_precision_score, f1_score, precision_score, recall_score
)

import lightgbm as lgb

# Suppress all warnings for cleaner output
warnings.filterwarnings("ignore")

print("--- Sales Lead Conversion Prediction Pipeline ---")

# 1. Data Generation and Initial Setup
print("\n1. Data Generation and Initial Setup...")

# Define global prediction cutoff date
GLOBAL_PREDICTION_CUTOFF_DATE = pd.Timestamp('2023-10-01')

# Set random seed for reproducibility
np.random.seed(42)

num_leads = 1000

# Synthetic Leads Data
lead_data = {
    'lead_id': [f'L{i:04d}' for i in range(num_leads)],
    'lead_creation_date': pd.to_datetime(GLOBAL_PREDICTION_CUTOFF_DATE - pd.to_timedelta(np.random.randint(30, 365, num_leads), unit='D')),
    'industry': np.random.choice(['Tech', 'Finance', 'Healthcare', 'Retail', 'Manufacturing', 'Other'], num_leads),
    'company_size': np.random.choice(['Small', 'Medium', 'Large', 'Enterprise'], num_leads, p=[0.4, 0.3, 0.2, 0.1]),
    'region': np.random.choice(['North', 'South', 'East', 'West'], num_leads, p=[0.3, 0.25, 0.25, 0.2]),
    'initial_score': np.random.randint(10, 100, num_leads),
    '_actual_conversion_date': [pd.NaT] * num_leads # Initialize with NaT
}
leads_df = pd.DataFrame(lead_data)

# Simulate conversions: ~10% conversion rate, some within the 30-day window, some outside
num_converters = int(num_leads * 0.15) # Total potential converters
converter_indices = np.random.choice(leads_df.index, num_converters, replace=False)
for idx in converter_indices:
    # 60% convert within 30 days of cutoff, 40% convert later
    if np.random.rand() < 0.6:
        conversion_delta_days = np.random.randint(1, 30) # Convert within 30 days post-cutoff
    else:
        conversion_delta_days = np.random.randint(31, 120) # Convert between 31-120 days post-cutoff
    leads_df.loc[idx, '_actual_conversion_date'] = GLOBAL_PREDICTION_CUTOFF_DATE + pd.Timedelta(days=conversion_delta_days)

# Introduce some missing values for imputation demo
leads_df.loc[np.random.choice(leads_df.index, 50, replace=False), 'industry'] = np.nan
leads_df.loc[np.random.choice(leads_df.index, 30, replace=False), 'company_size'] = np.nan
leads_df.loc[np.random.choice(leads_df.index, 20, replace=False), 'initial_score'] = np.nan


# Synthetic Interactions Data
num_interactions = 50000
interaction_data = {
    'lead_id': np.random.choice(leads_df['lead_id'], num_interactions),
    # Interaction timestamps up to 180 days before cutoff
    'timestamp': pd.to_datetime(GLOBAL_PREDICTION_CUTOFF_DATE - pd.to_timedelta(np.random.randint(1, 180, num_interactions), unit='D') + pd.to_timedelta(np.random.randint(0, 24, num_interactions), unit='H')),
    'interaction_type': np.random.choice(['email_open', 'web_visit', 'demo_request', 'content_download', 'ad_click'], num_interactions, p=[0.3, 0.3, 0.1, 0.2, 0.1])
}
interactions_df = pd.DataFrame(interaction_data)

print(f"Generated {len(leads_df)} leads and {len(interactions_df)} interactions.")
print(f"Prediction cutoff date: {GLOBAL_PREDICTION_CUTOFF_DATE.strftime('%Y-%m-%d')}")
print(f"Number of leads with a recorded conversion date (potential converters): {leads_df['_actual_conversion_date'].notna().sum()}")

# 2. SQL-Based Time-Series Feature Engineering
print("\n2. SQL-Based Time-Series Feature Engineering...")

# Create an in-memory SQLite database
conn = sqlite3.connect(':memory:')

# Write DataFrames to SQL tables
leads_df.to_sql('leads', conn, index=False, if_exists='replace')
interactions_df.to_sql('interactions', conn, index=False, if_exists='replace')

# SQL query to aggregate historical interaction data and engineer time-series features
# Uses julianday for date arithmetic and CASE WHEN for conditional counts.
# LEFT JOIN ensures all leads are present, even those with no interactions.
sql_query = f"""
WITH RelevantInteractions AS (
    SELECT
        lead_id,
        timestamp,
        interaction_type
    FROM
        interactions
    WHERE
        timestamp <= '{GLOBAL_PREDICTION_CUTOFF_DATE.strftime('%Y-%m-%d %H:%M:%S')}'
),
AggregatedInteractions AS (
    SELECT
        lead_id,
        COUNT(*) AS num_total_interactions_all_time,
        SUM(CASE WHEN julianday('{GLOBAL_PREDICTION_CUTOFF_DATE.strftime('%Y-%m-%d %H:%M:%S')}') - julianday(timestamp) <= 7 THEN 1 ELSE 0 END) AS num_interactions_prev_7d,
        SUM(CASE WHEN julianday('{GLOBAL_PREDICTION_CUTOFF_DATE.strftime('%Y-%m-%d %H:%M:%S')}') - julianday(timestamp) <= 30 THEN 1 ELSE 0 END) AS num_interactions_prev_30d,
        SUM(CASE WHEN julianday('{GLOBAL_PREDICTION_CUTOFF_DATE.strftime('%Y-%m-%d %H:%M:%S')}') - julianday(timestamp) <= 60 THEN 1 ELSE 0 END) AS num_interactions_prev_60d,

        SUM(CASE WHEN julianday('{GLOBAL_PREDICTION_CUTOFF_DATE.strftime('%Y-%m-%d %H:%M:%S')}') - julianday(timestamp) <= 30 AND interaction_type = 'demo_request' THEN 1 ELSE 0 END) AS num_demo_requests_prev_30d,
        MAX(CASE WHEN julianday('{GLOBAL_PREDICTION_CUTOFF_DATE.strftime('%Y-%m-%d %H:%M:%S')}') - julianday(timestamp) <= 30 AND interaction_type = 'demo_request' THEN 1 ELSE 0 END) AS has_demo_request_prev_30d,
        SUM(CASE WHEN julianday('{GLOBAL_PREDICTION_CUTOFF_DATE.strftime('%Y-%m-%d %H:%M:%S')}') - julianday(timestamp) <= 30 AND interaction_type = 'email_open' THEN 1 ELSE 0 END) AS num_email_opens_prev_30d,
        SUM(CASE WHEN julianday('{GLOBAL_PREDICTION_CUTOFF_DATE.strftime('%Y-%m-%d %H:%M:%S')}') - julianday(timestamp) <= 30 AND interaction_type = 'web_visit' THEN 1 ELSE 0 END) AS num_web_visits_prev_30d,
        
        CAST(julianday('{GLOBAL_PREDICTION_CUTOFF_DATE.strftime('%Y-%m-%d %H:%M:%S')}') - MAX(julianday(timestamp)) AS INTEGER) AS days_since_last_interaction
    FROM
        RelevantInteractions
    GROUP BY
        lead_id
)
SELECT
    l.lead_id,
    l.lead_creation_date,
    l.industry,
    l.company_size,
    l.region,
    l.initial_score,
    l._actual_conversion_date,
    COALESCE(ai.num_total_interactions_all_time, 0) AS num_total_interactions_all_time,
    COALESCE(ai.num_interactions_prev_7d, 0) AS num_interactions_prev_7d,
    COALESCE(ai.num_interactions_prev_30d, 0) AS num_interactions_prev_30d,
    COALESCE(ai.num_interactions_prev_60d, 0) AS num_interactions_prev_60d,
    COALESCE(ai.num_demo_requests_prev_30d, 0) AS num_demo_requests_prev_30d,
    COALESCE(ai.has_demo_request_prev_30d, 0) AS has_demo_request_prev_30d,
    COALESCE(ai.num_email_opens_prev_30d, 0) AS num_email_opens_prev_30d,
    COALESCE(ai.num_web_visits_prev_30d, 0) AS num_web_visits_prev_30d,
    -- Use a large number (e.g., 10 years in days) for leads with no prior interactions
    COALESCE(ai.days_since_last_interaction, 365 * 10) AS days_since_last_interaction
FROM
    leads l
LEFT JOIN
    AggregatedInteractions ai ON l.lead_id = ai.lead_id
ORDER BY
    l.lead_id;
"""

engineered_features_df = pd.read_sql_query(sql_query, conn)
conn.close() # Close the database connection

# Post-processing engineered features (convert date columns back to datetime)
engineered_features_df['lead_creation_date'] = pd.to_datetime(engineered_features_df['lead_creation_date'])
engineered_features_df['_actual_conversion_date'] = pd.to_datetime(engineered_features_df['_actual_conversion_date'])

# Calculate days since lead creation relative to cutoff date
engineered_features_df['days_since_lead_creation'] = (GLOBAL_PREDICTION_CUTOFF_DATE - engineered_features_df['lead_creation_date']).dt.days

print(f"Engineered features for {len(engineered_features_df)} leads.")
print("Sample of engineered features:")
print(engineered_features_df[['lead_id', 'num_interactions_prev_30d', 'days_since_last_interaction', 'has_demo_request_prev_30d']].head())


# 3. Target Variable Creation and Dataset Assembly
print("\n3. Target Variable Creation and Dataset Assembly...")

# Define the conversion window: between GLOBAL_PREDICTION_CUTOFF_DATE (inclusive)
# and GLOBAL_PREDICTION_CUTOFF_DATE + 30 days (exclusive of the 30th day, as "within the next 30 days" typically means day 1 to day 29, or day 1 to day 30 inclusive if specified.)
# Here, we'll interpret "within the next 30 days" as [cutoff, cutoff + 30 days)
conversion_window_start = GLOBAL_PREDICTION_CUTOFF_DATE
conversion_window_end = GLOBAL_PREDICTION_CUTOFF_DATE + timedelta(days=30) # Exclusive

engineered_features_df['will_convert_next_30d'] = (
    (engineered_features_df['_actual_conversion_date'] >= conversion_window_start) &
    (engineered_features_df['_actual_conversion_date'] < conversion_window_end)
).astype(int)

# Drop _actual_conversion_date and lead_creation_date as they are not features for prediction.
# Also drop lead_id as it's an identifier.
final_df = engineered_features_df.drop(columns=['_actual_conversion_date', 'lead_creation_date', 'lead_id'])

# Check target balance
target_counts = final_df['will_convert_next_30d'].value_counts()
print(f"Target variable distribution:\n{target_counts}")
print(f"Conversion rate (positive class): {target_counts[1] / len(final_df) * 100:.2f}%")

# Separate features (X) and target (y)
X = final_df.drop('will_convert_next_30d', axis=1)
y = final_df['will_convert_next_30d']

print(f"Final feature set shape: {X.shape}")


# 4. Data Preprocessing (Splitting, Imputation, Encoding, Scaling)
print("\n4. Data Preprocessing (Splitting, Imputation, Encoding, Scaling)...")

# Stratified split into training and testing sets to maintain class proportions
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
print(f"Train set shape: {X_train.shape}, Test set shape: {X_test.shape}")

# Identify numerical and categorical features
numerical_features = X.select_dtypes(include=np.number).columns.tolist()
categorical_features = X.select_dtypes(include='object').columns.tolist()

# Define preprocessing steps using ColumnTransformer
# Numerical pipeline: impute with mean, then scale
numerical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='mean')),
    ('scaler', StandardScaler())
])

# Categorical pipeline: impute with mode, then one-hot encode
categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('onehot', OneHotEncoder(handle_unknown='ignore'))
])

# Create preprocessor with ColumnTransformer
preprocessor = ColumnTransformer(
    transformers=[
        ('num', numerical_transformer, numerical_features),
        ('cat', categorical_transformer, categorical_features)
    ],
    remainder='passthrough' # In case any columns were not explicitly handled
)

print("Preprocessing pipelines defined for numerical and categorical features.")

# 5. Model Selection, Training, and Hyperparameter Tuning
print("\n5. Model Selection, Training, and Hyperparameter Tuning...")

# LightGBM Classifier for binary classification
# Handle class imbalance using scale_pos_weight
neg_count = y_train.value_counts()[0]
pos_count = y_train.value_counts()[1]
# scale_pos_weight = count(negative examples) / count(positive examples)
scale_pos_weight_value = neg_count / pos_count if pos_count > 0 else 1

print(f"Class imbalance on training set: Negative samples = {neg_count}, Positive samples = {pos_count}")
print(f"Calculated LightGBM scale_pos_weight: {scale_pos_weight_value:.2f}")

lgbm = lgb.LGBMClassifier(random_state=42, scale_pos_weight=scale_pos_weight_value, n_jobs=-1, objective='binary')

# Create the full pipeline that includes preprocessing and the classifier
model_pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', lgbm)
])

# Hyperparameter tuning using GridSearchCV with StratifiedKFold for robust evaluation on imbalanced data
# A small grid for demonstration purposes to limit execution time.
param_grid = {
    'classifier__n_estimators': [100, 200], # Number of boosting rounds
    'classifier__learning_rate': [0.05, 0.1],
    'classifier__num_leaves': [20, 31],    # Max number of leaves in one tree
    'classifier__max_depth': [-1, 10]      # Max tree depth, -1 means no limit
}

print("Starting GridSearchCV for hyperparameter tuning (this may take a moment)...")
cv_strategy = StratifiedKFold(n_splits=3, shuffle=True, random_state=42) # Using 3 folds for quicker demo
grid_search = GridSearchCV(model_pipeline, param_grid, cv=cv_strategy, scoring='roc_auc', verbose=1, n_jobs=-1)
grid_search.fit(X_train, y_train)

best_model = grid_search.best_estimator_
print(f"\nBest model parameters: {grid_search.best_params_}")
print(f"Best ROC AUC score on training data from GridSearchCV: {grid_search.best_score_:.4f}")

print("Model training and hyperparameter tuning complete.")

# 6. Model Evaluation and Interpretation
print("\n6. Model Evaluation and Interpretation...")

# Predict probabilities on the unseen test set
y_pred_proba = best_model.predict_proba(X_test)[:, 1]

# Predict classes on the test set using the default threshold (0.5)
y_pred = best_model.predict(X_test)

print("\n--- Model Performance on Test Set ---")

# ROC AUC Score
roc_auc = roc_auc_score(y_test, y_pred_proba)
print(f"ROC AUC Score: {roc_auc:.4f}")

# AUPRC (Average Precision Score) - particularly useful for imbalanced datasets
auprc = average_precision_score(y_test, y_pred_proba)
print(f"Average Precision (AUPRC) Score: {auprc:.4f}")

# Classification Report
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
print("\nConfusion Matrix:")
print(f"True Negatives (TN): {cm[0, 0]} (Correctly predicted non-converters)")
print(f"False Positives (FP): {cm[0, 1]} (Incorrectly predicted converters)")
print(f"False Negatives (FN): {cm[1, 0]} (Incorrectly predicted non-converters - Missed conversions!)")
print(f"True Positives (TP): {cm[1, 1]} (Correctly predicted converters)")
print(cm)

# Custom metrics for the positive class (converters)
precision_pos = precision_score(y_test, y_pred, zero_division=0)
recall_pos = recall_score(y_test, y_pred, zero_division=0)
f1_pos = f1_score(y_test, y_pred, zero_division=0)
print(f"\nPositive Class (Conversion) Metrics:")
print(f"  Precision: {precision_pos:.4f} (Of all predicted converters, how many actually converted)")
print(f"  Recall: {recall_pos:.4f} (Of all actual converters, how many were correctly identified)")
print(f"  F1-Score: {f1_pos:.4f} (Harmonic mean of Precision and Recall)")


# Feature Importance
print("\n--- Feature Importance (Top 10) ---")

# Get feature names after one-hot encoding for categorical features
# The ColumnTransformer applies one-hot encoding, so we need to get the names from its transformer.
ohe_feature_names = best_model.named_steps['preprocessor'].named_transformers_['cat']['onehot'].get_feature_names_out(categorical_features)
# Combine numerical features and one-hot encoded categorical features
final_feature_names = numerical_features + ohe_feature_names.tolist()

# The LightGBM classifier provides feature importances.
feature_importances = best_model.named_steps['classifier'].feature_importances_

# Create a DataFrame for better readability and sorting
feature_importance_df = pd.DataFrame({
    'feature': final_feature_names,
    'importance': feature_importances
})

feature_importance_df = feature_importance_df.sort_values(by='importance', ascending=False)
print(feature_importance_df.head(10).to_string(index=False))

print("\n--- Pipeline execution complete ---")