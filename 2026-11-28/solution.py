import pandas as pd
import numpy as np
import sqlite3
import datetime
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder, OrdinalEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix, precision_recall_curve, auc

# Suppress warnings for cleaner output
import warnings
warnings.filterwarnings('ignore')

# --- 1. Synthetic Data Generation and Target Variable Definition ---

# Define global prediction cutoff date
GLOBAL_PREDICTION_CUTOFF_DATE = pd.to_datetime('2023-01-01')

# Generate synthetic leads data
np.random.seed(42)
num_leads = 1000

leads_data = {
    'lead_id': [f'L{i:04d}' for i in range(num_leads)],
    'region': np.random.choice(['North', 'South', 'East', 'West'], num_leads),
    'industry': np.random.choice(['Tech', 'Finance', 'Healthcare', 'Retail', 'Manufacturing'], num_leads),
    'company_size': np.random.choice(['Small', 'Medium', 'Large', 'Enterprise'], num_leads, p=[0.4, 0.3, 0.2, 0.1]),
    'lead_creation_date': pd.to_datetime(GLOBAL_PREDICTION_CUTOFF_DATE - pd.to_timedelta(np.random.randint(30, 730, num_leads), unit='D'))
}
leads = pd.DataFrame(leads_data)

# Generate synthetic interactions data
num_interactions = 15000
interaction_data = {
    'interaction_id': [f'I{i:05d}' for i in range(num_interactions)],
    'lead_id': np.random.choice(leads['lead_id'], num_interactions, p=np.random.dirichlet(np.ones(num_leads), size=1)[0]),
    'interaction_type': np.random.choice(['email_open', 'website_visit', 'demo_request', 'download_asset'], num_interactions, p=[0.4, 0.3, 0.2, 0.1]),
    'timestamp': pd.to_datetime(GLOBAL_PREDICTION_CUTOFF_DATE - pd.to_timedelta(np.random.randint(0, 365, num_interactions), unit='D')) # Interactions up to cutoff date
}
interactions = pd.DataFrame(interaction_data)

# Introduce some interactions for a few leads AFTER the cutoff to ensure filtering works.
# These will be ignored by feature engineering.
num_post_cutoff_interactions = 100
post_cutoff_interaction_data = {
    'interaction_id': [f'I_post{i:03d}' for i in range(num_post_cutoff_interactions)],
    'lead_id': np.random.choice(leads['lead_id'], num_post_cutoff_interactions),
    'interaction_type': np.random.choice(['email_open', 'website_visit'], num_post_cutoff_interactions),
    'timestamp': pd.to_datetime(GLOBAL_PREDICTION_CUTOFF_DATE + pd.to_timedelta(np.random.randint(1, 60, num_post_cutoff_interactions), unit='D'))
}
interactions = pd.concat([interactions, pd.DataFrame(post_cutoff_interaction_data)], ignore_index=True)


# Generate _actual_conversion_date
# Simulate conversion rates, ensuring some leads convert, and some don't.
conversion_rate = 0.15 # 15% conversion overall
converters = np.random.choice(leads['lead_id'], int(num_leads * conversion_rate), replace=False)

leads['_actual_conversion_date'] = pd.NaT # Initialize all as non-converters
for lead_id in converters:
    # Ensure conversion date is after lead creation date
    lead_creation = leads.loc[leads['lead_id'] == lead_id, 'lead_creation_date'].iloc[0]
    # Conversion happens between 1 day and 120 days after lead creation
    conversion_offset = np.random.randint(1, 121)
    leads.loc[leads['lead_id'] == lead_id, '_actual_conversion_date'] = lead_creation + pd.to_timedelta(conversion_offset, unit='D')

# Define target variable: will_convert_next_30d
prediction_window_start = GLOBAL_PREDICTION_CUTOFF_DATE
prediction_window_end = GLOBAL_PREDICTION_CUTOFF_DATE + pd.to_timedelta(30, unit='D')

leads['will_convert_next_30d'] = ((leads['_actual_conversion_date'] >= prediction_window_start) &
                                  (leads['_actual_conversion_date'] < prediction_window_end)).astype(int)

# Print initial dataset info
print("--- 1. Synthetic Data Generation and Target Variable Definition ---")
print(f"Number of leads: {len(leads)}")
print(f"Number of interactions: {len(interactions)}")
print(f"Prediction Cutoff Date: {GLOBAL_PREDICTION_CUTOFF_DATE.strftime('%Y-%m-%d')}")
print(f"Target variable distribution (will_convert_next_30d):\n{leads['will_convert_next_30d'].value_counts(normalize=True)}")
print("\nSample leads data:")
print(leads.head())
print("\nSample interactions data:")
print(interactions.head())


# --- 2. SQL-based Time-Series Feature Engineering ---

# Convert pandas DataFrames to SQLite in-memory tables
conn = sqlite3.connect(':memory:')
leads_sql = leads[['lead_id', 'lead_creation_date']].copy() # Only necessary columns for SQL feature engineering
leads_sql['lead_creation_date'] = leads_sql['lead_creation_date'].dt.strftime('%Y-%m-%d %H:%M:%S') # Convert to string for SQL
leads_sql.to_sql('leads_temp', conn, index=False, if_exists='replace')

interactions_sql = interactions.copy()
interactions_sql['timestamp'] = interactions_sql['timestamp'].dt.strftime('%Y-%m-%d %H:%M:%S') # Convert to string for SQL
interactions_sql.to_sql('interactions_temp', conn, index=False, if_exists='replace')

# Convert GLOBAL_PREDICTION_CUTOFF_DATE to string for SQL query
cutoff_date_str = GLOBAL_PREDICTION_CUTOFF_DATE.strftime('%Y-%m-%d %H:%M:%S')

# SQL query for feature engineering
# Use julianday() for date arithmetic, and CASE WHEN for conditional counts.
# LEFT JOIN is crucial to keep all leads, even those with no interactions before cutoff.
sql_features_query = f"""
SELECT
    l.lead_id,
    julianday('{cutoff_date_str}') - julianday(l.lead_creation_date) AS lead_age_at_cutoff,
    COALESCE(SUM(CASE WHEN julianday(i.timestamp) <= julianday('{cutoff_date_str}') THEN 1 ELSE 0 END), 0) AS total_interactions_ever,
    COALESCE(SUM(CASE WHEN julianday(i.timestamp) <= julianday('{cutoff_date_str}') AND julianday(i.timestamp) >= julianday('{cutoff_date_str}') - 7 THEN 1 ELSE 0 END), 0) AS num_interactions_prev_7d,
    COALESCE(SUM(CASE WHEN julianday(i.timestamp) <= julianday('{cutoff_date_str}') AND julianday(i.timestamp) >= julianday('{cutoff_date_str}') - 30 THEN 1 ELSE 0 END), 0) AS num_interactions_prev_30d,
    COALESCE(SUM(CASE WHEN julianday(i.timestamp) <= julianday('{cutoff_date_str}') AND julianday(i.timestamp) >= julianday('{cutoff_date_str}') - 60 AND i.interaction_type = 'demo_request' THEN 1 ELSE 0 END), 0) AS num_demo_requests_prev_60d,
    MAX(CASE WHEN julianday(i.timestamp) <= julianday('{cutoff_date_str}') THEN julianday('{cutoff_date_str}') - julianday(i.timestamp) ELSE NULL END) AS days_since_last_interaction
FROM
    leads_temp AS l
LEFT JOIN
    interactions_temp AS i ON l.lead_id = i.lead_id
GROUP BY
    l.lead_id, l.lead_creation_date;
"""

engineered_features_df = pd.read_sql_query(sql_features_query, conn)
conn.close()

# Merge features back to the main leads DataFrame
full_data = leads.merge(engineered_features_df, on='lead_id', how='left')

# Print engineered features info
print("\n--- 2. SQL-based Time-Series Feature Engineering ---")
print("Engineered features sample:")
print(full_data[['lead_id', 'lead_creation_date', 'lead_age_at_cutoff', 'total_interactions_ever',
                 'num_interactions_prev_7d', 'days_since_last_interaction', 'company_size']].head())
print(f"Data shape after feature engineering: {full_data.shape}")
print(f"Missing values in engineered features before imputation:\n{full_data[['lead_age_at_cutoff', 'total_interactions_ever', 'days_since_last_interaction']].isnull().sum()}")


# --- 3. Data Preprocessing Pipeline ---

# Define features and target
# Drop raw columns that are either IDs, target, or will be replaced by engineered features
X = full_data.drop(columns=['lead_id', '_actual_conversion_date', 'will_convert_next_30d', 'lead_creation_date'])
y = full_data['will_convert_next_30d']

# Identify numerical, categorical, and ordinal features
numerical_features = ['lead_age_at_cutoff', 'total_interactions_ever', 'num_interactions_prev_7d',
                      'num_interactions_prev_30d', 'num_demo_requests_prev_60d', 'days_since_last_interaction']
categorical_features = ['region', 'industry']
ordinal_features = ['company_size']

# Preprocessing steps
# Numerical pipeline: impute with median, then scale
numerical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

# Categorical pipeline: impute with 'missing', then one-hot encode
categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='constant', fill_value='Missing')),
    ('onehot', OneHotEncoder(handle_unknown='ignore'))
])

# Ordinal pipeline: impute with mode, then ordinal encode with specified categories
company_size_categories = ['Small', 'Medium', 'Large', 'Enterprise']
ordinal_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='constant', fill_value='Small')), # Impute with 'Small' or relevant mode
    ('ordinal', OrdinalEncoder(categories=[company_size_categories], handle_unknown='use_encoded_value', unknown_value=-1))
])

# Create a preprocessor using ColumnTransformer
preprocessor = ColumnTransformer(
    transformers=[
        ('num', numerical_transformer, numerical_features),
        ('cat', categorical_transformer, categorical_features),
        ('ord', ordinal_transformer, ordinal_features)
    ],
    remainder='passthrough' # Keep other columns if any, though none are expected here
)

# Print preprocessing info
print("\n--- 3. Data Preprocessing Pipeline ---")
print(f"Numerical features: {numerical_features}")
print(f"Categorical features: {categorical_features}")
print(f"Ordinal features: {ordinal_features}")


# --- 4. Model Selection, Training, and Evaluation with Imbalanced Data ---

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

print(f"\nTraining set size: {len(X_train)} samples")
print(f"Test set size: {len(X_test)} samples")
print(f"Training target distribution:\n{y_train.value_counts(normalize=True)}")
print(f"Test target distribution:\n{y_test.value_counts(normalize=True)}")

# Define the model pipeline
# Use RandomForestClassifier with class_weight='balanced' for imbalanced data
model_pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', RandomForestClassifier(random_state=42, class_weight='balanced'))
])

# Train the model
print("\nTraining the model...")
model_pipeline.fit(X_train, y_train)
print("Model training complete.")

# Make predictions on the test set
y_pred = model_pipeline.predict(X_test)
y_pred_proba = model_pipeline.predict_proba(X_test)[:, 1] # Probability of the positive class

# Evaluate the model
print("\n--- 4. Model Evaluation on Test Set ---")

# Classification Report
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# AUC-ROC Score
auc_roc = roc_auc_score(y_test, y_pred_proba)
print(f"AUC-ROC Score: {auc_roc:.4f}")

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
print("\nConfusion Matrix:")
print(cm)
print(f"True Positives (actual=1, pred=1): {cm[1, 1]}")
print(f"False Positives (actual=0, pred=1): {cm[0, 1]}")
print(f"True Negatives (actual=0, pred=0): {cm[0, 0]}")
print(f"False Negatives (actual=1, pred=0): {cm[1, 0]}")

# Precision-Recall Curve (calculate and print AUC-PR score)
precision, recall, _ = precision_recall_curve(y_test, y_pred_proba)
auc_pr = auc(recall, precision)
print(f"\nArea Under the Precision-Recall Curve (AUC-PR): {auc_pr:.4f}")

print("\n--- Pipeline Execution Complete ---")