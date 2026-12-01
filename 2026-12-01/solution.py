import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random
import sqlite3
from io import StringIO

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix, precision_recall_curve, auc

# Suppress warnings for cleaner output
import warnings
warnings.filterwarnings('ignore')

# 1. Data Generation and Initial Setup
print("--- 1. Data Generation and Initial Setup ---")

N_LEADS = 5000
N_INTERACTIONS = 50000

# Define a consistent start date for data generation
START_DATE = datetime(2022, 1, 1)
END_DATE = datetime(2023, 10, 31) # Data up to this date
GLOBAL_PREDICTION_CUTOFF_DATE = datetime(2023, 9, 30) # "Present" for feature engineering and target creation

# Generate synthetic leads data
lead_ids = [f'lead_{i:04d}' for i in range(N_LEADS)]
creation_dates = [START_DATE + timedelta(days=random.randint(0, (END_DATE - START_DATE).days)) for _ in range(N_LEADS)]

leads_data = {
    'lead_id': lead_ids,
    'creation_date': creation_dates,
    'region': np.random.choice(['North', 'South', 'East', 'West', None], N_LEADS, p=[0.24, 0.24, 0.24, 0.24, 0.04]), # Adding None for missing values
    'industry': np.random.choice(['Tech', 'Finance', 'Retail', 'Healthcare', 'Manufacturing', 'Other', None], N_LEADS, p=[0.15, 0.15, 0.15, 0.15, 0.15, 0.15, 0.1]),
    'company_size': np.random.choice(['Small', 'Medium', 'Large', 'Enterprise', None], N_LEADS, p=[0.38, 0.28, 0.19, 0.10, 0.05]),
    'lead_source': np.random.choice(['Website', 'Referral', 'Paid Ad', 'Event', 'Partner', None], N_LEADS, p=[0.38, 0.19, 0.19, 0.09, 0.09, 0.06]),
    'annual_revenue_usd': np.random.normal(loc=1_000_000, scale=500_000, size=N_LEADS),
    'num_employees': np.random.randint(5, 5000, N_LEADS),
}
leads_df = pd.DataFrame(leads_data)

# Add some NaNs to numerical features
leads_df.loc[leads_df.sample(frac=0.05).index, 'annual_revenue_usd'] = np.nan
leads_df.loc[leads_df.sample(frac=0.03).index, 'num_employees'] = np.nan
# Convert None to NaN for categorical columns for consistency with SimpleImputer
for col in ['region', 'industry', 'company_size', 'lead_source']:
    leads_df[col] = leads_df[col].replace({None: np.nan})


# Simulate _actual_conversion_date
conversion_prob = 0.15 # 15% of leads convert
conversion_dates = []
for i, row in leads_df.iterrows():
    if random.random() < conversion_prob:
        # Convert some time after creation, up to 180 days later
        # Ensure conversion happens after creation_date
        convert_offset = random.randint(1, 180)
        conversion_date = row['creation_date'] + timedelta(days=convert_offset)
        conversion_dates.append(conversion_date)
    else:
        conversion_dates.append(pd.NaT) # No conversion

leads_df['_actual_conversion_date'] = conversion_dates
leads_df['_actual_conversion_date'] = pd.to_datetime(leads_df['_actual_conversion_date'])

# Generate synthetic interactions data
interaction_types = ['page_view', 'email_open', 'form_submit', 'demo_request', 'webinar_attend', 'call_made']
interaction_data = {
    'lead_id': np.random.choice(lead_ids, N_INTERACTIONS, p=[1/N_LEADS]*N_LEADS), # Distribute interactions somewhat evenly
    'interaction_date': [START_DATE + timedelta(days=random.randint(0, (END_DATE - START_DATE).days)) for _ in range(N_INTERACTIONS)],
    'interaction_type': np.random.choice(interaction_types, N_INTERACTIONS, p=[0.3, 0.25, 0.15, 0.1, 0.1, 0.1])
}
interactions_df = pd.DataFrame(interaction_data)
interactions_df['interaction_date'] = pd.to_datetime(interactions_df['interaction_date'])

# Ensure interaction_date is not before lead creation_date
interactions_df = interactions_df.merge(
    leads_df[['lead_id', 'creation_date']],
    on='lead_id',
    how='left'
)
interactions_df = interactions_df[interactions_df['interaction_date'] >= interactions_df['creation_date']]
interactions_df.drop(columns=['creation_date'], inplace=True)


print(f"Generated {len(leads_df)} leads and {len(interactions_df)} interactions.")
print(f"Prediction Cutoff Date: {GLOBAL_PREDICTION_CUTOFF_DATE.strftime('%Y-%m-%d')}")
print(f"Leads head:\n{leads_df.head()}")
print(f"Interactions head:\n{interactions_df.head()}")

# 2. Target Variable Creation
print("\n--- 2. Target Variable Creation ---")
conversion_window_start = GLOBAL_PREDICTION_CUTOFF_DATE
conversion_window_end = GLOBAL_PREDICTION_CUTOFF_DATE + timedelta(days=30)

leads_df['will_convert_next_30d'] = (
    (leads_df['_actual_conversion_date'] > conversion_window_start) &
    (leads_df['_actual_conversion_date'] <= conversion_window_end)
)

print(f"Target variable created. Conversion window: {conversion_window_start.strftime('%Y-%m-%d')} to {conversion_window_end.strftime('%Y-%m-%d')}")
print(f"Number of converters in next 30 days: {leads_df['will_convert_next_30d'].sum()}")
print(f"Conversion rate in window: {leads_df['will_convert_next_30d'].mean():.2%}")


# 3. Time-Series Feature Engineering (SQL)
print("\n--- 3. Time-Series Feature Engineering (SQL) ---")

# Filter interactions up to the cutoff date for feature engineering
interactions_filtered_df = interactions_df[
    interactions_df['interaction_date'] <= GLOBAL_PREDICTION_CUTOFF_DATE
].copy()

# Prepare DataFrames for pandasql by converting dates to string format suitable for julianday
leads_df['creation_date_str'] = leads_df['creation_date'].dt.strftime('%Y-%m-%d %H:%M:%S')
interactions_filtered_df['interaction_date_str'] = interactions_filtered_df['interaction_date'].dt.strftime('%Y-%m-%d %H:%M:%S')
global_cutoff_date_str = GLOBAL_PREDICTION_CUTOFF_DATE.strftime('%Y-%m-%d %H:%M:%S')

from pandasql import sqldf

sql_query = f"""
WITH aggregated_interactions AS (
    SELECT
        lead_id,
        COUNT(interaction_date) AS total_interactions_all_time,
        julianday('{global_cutoff_date_str}') - MAX(julianday(interaction_date)) AS days_since_last_interaction,

        SUM(CASE WHEN julianday('{global_cutoff_date_str}') - julianday(interaction_date) <= 7 AND julianday('{global_cutoff_date_str}') - julianday(interaction_date) >= 0 THEN 1 ELSE 0 END) AS num_interactions_prev_7d,
        SUM(CASE WHEN julianday('{global_cutoff_date_str}') - julianday(interaction_date) <= 30 AND julianday('{global_cutoff_date_str}') - julianday(interaction_date) >= 0 THEN 1 ELSE 0 END) AS num_interactions_prev_30d,
        SUM(CASE WHEN julianday('{global_cutoff_date_str}') - julianday(interaction_date) <= 60 AND julianday('{global_cutoff_date_str}') - julianday(interaction_date) >= 0 THEN 1 ELSE 0 END) AS num_interactions_prev_60d,

        SUM(CASE WHEN interaction_type = 'demo_request' AND julianday('{global_cutoff_date_str}') - julianday(interaction_date) <= 60 AND julianday('{global_cutoff_date_str}') - julianday(interaction_date) >= 0 THEN 1 ELSE 0 END) AS num_demo_requests_prev_60d,
        SUM(CASE WHEN interaction_type = 'email_open' AND julianday('{global_cutoff_date_str}') - julianday(interaction_date) <= 60 AND julianday('{global_cutoff_date_str}') - julianday(interaction_date) >= 0 THEN 1 ELSE 0 END) AS num_email_opens_prev_60d,
        SUM(CASE WHEN interaction_type = 'page_view' AND julianday('{global_cutoff_date_str}') - julianday(interaction_date) <= 60 AND julianday('{global_cutoff_date_str}') - julianday(interaction_date) >= 0 THEN 1 ELSE 0 END) AS num_page_views_prev_60d,
        SUM(CASE WHEN interaction_type = 'form_submit' AND julianday('{global_cutoff_date_str}') - julianday(interaction_date) <= 60 AND julianday('{global_cutoff_date_str}') - julianday(interaction_date) >= 0 THEN 1 ELSE 0 END) AS num_form_submits_prev_60d
    FROM
        interactions_filtered_df
    GROUP BY
        lead_id
)
SELECT
    l.lead_id,
    COALESCE(ai.total_interactions_all_time, 0) AS total_interactions_all_time,
    COALESCE(ai.days_since_last_interaction, (julianday('{global_cutoff_date_str}') - julianday(l.creation_date_str))) AS days_since_last_interaction,
    COALESCE(ai.num_interactions_prev_7d, 0) AS num_interactions_prev_7d,
    COALESCE(ai.num_interactions_prev_30d, 0) AS num_interactions_prev_30d,
    COALESCE(ai.num_interactions_prev_60d, 0) AS num_interactions_prev_60d,
    COALESCE(ai.num_demo_requests_prev_60d, 0) AS num_demo_requests_prev_60d,
    COALESCE(ai.num_email_opens_prev_60d, 0) AS num_email_opens_prev_60d,
    COALESCE(ai.num_page_views_prev_60d, 0) AS num_page_views_prev_60d,
    COALESCE(ai.num_form_submits_prev_60d, 0) AS num_form_submits_prev_60d
FROM
    leads_df AS l
LEFT JOIN
    aggregated_interactions AS ai
ON
    l.lead_id = ai.lead_id
"""
features_df = sqldf(sql_query, locals())

print(f"Engineered features head:\n{features_df.head()}")
print(f"Features DataFrame shape: {features_df.shape}")
print(f"Nulls in engineered features:\n{features_df.isnull().sum()[features_df.isnull().sum() > 0]}")


# 4. Dataset Integration and Feature Identification
print("\n--- 4. Dataset Integration and Feature Identification ---")

# Merge leads_df (demographics, company attributes, target) with engineered features
master_df = leads_df.drop(columns=['_actual_conversion_date', 'creation_date_str']).merge(
    features_df, on='lead_id', how='left'
)

# Calculate days since creation at cutoff (lead age at time of prediction)
master_df['days_since_creation_at_cutoff'] = (GLOBAL_PREDICTION_CUTOFF_DATE - master_df['creation_date']).dt.days.replace(0, 1) # Replace 0 with 1 to avoid division by zero
master_df['avg_interaction_freq_60d'] = master_df['num_interactions_prev_60d'] / np.minimum(60, master_df['days_since_creation_at_cutoff'])
master_df.loc[master_df['total_interactions_all_time'] == 0, 'avg_interaction_freq_60d'] = 0 # If no interactions at all, frequency is 0

# Drop original creation_date as its info is captured by days_since_creation_at_cutoff
master_df.drop(columns=['creation_date'], inplace=True)

# Identify features and target
TARGET = 'will_convert_next_30d'
ID_COL = 'lead_id'

# Drop ID column and original date columns for training
X = master_df.drop(columns=[ID_COL, TARGET])
y = master_df[TARGET]

# Separate features into numerical and categorical
numerical_features = X.select_dtypes(include=np.number).columns.tolist()
categorical_features = X.select_dtypes(include='object').columns.tolist()

print(f"Master DataFrame shape: {master_df.shape}")
print(f"Numerical features: {numerical_features}")
print(f"Categorical features: {categorical_features}")
print(f"Target distribution:\n{y.value_counts()}")


# 5. Data Preprocessing: Imputation, Encoding, and Scaling
print("\n--- 5. Data Preprocessing: Imputation, Encoding, and Scaling ---")

# Preprocessing pipelines for numerical and categorical features
numerical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='mean')),
    ('scaler', StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')), # Impute NaNs in categorical columns
    ('onehot', OneHotEncoder(handle_unknown='ignore'))
])

# Create a preprocessor using ColumnTransformer
preprocessor = ColumnTransformer(
    transformers=[
        ('num', numerical_transformer, numerical_features),
        ('cat', categorical_transformer, categorical_features)
    ])

print("Preprocessing pipeline created.")


# 6. Model Training, Prediction, and Evaluation for Imbalanced Data
print("\n--- 6. Model Training, Prediction, and Evaluation for Imbalanced Data ---")

# Data Splitting
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
print(f"Training data shape: {X_train.shape}, Test data shape: {X_test.shape}")
print(f"Train target distribution:\n{y_train.value_counts(normalize=True)}")
print(f"Test target distribution:\n{y_test.value_counts(normalize=True)}")

# Model Selection and Training (RandomForestClassifier with class_weight for imbalance)
model = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', RandomForestClassifier(random_state=42, class_weight='balanced', n_estimators=100)) # 'balanced' handles imbalance
])

print("Training model...")
model.fit(X_train, y_train)
print("Model training complete.")

# Prediction
y_pred = model.predict(X_test)
y_pred_proba = model.predict_proba(X_test)[:, 1] # Probability of the positive class (conversion)

# Evaluation
print("\n--- Model Evaluation ---")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
cm = confusion_matrix(y_test, y_pred)
print(cm)
tn, fp, fn, tp = cm.ravel()
print(f"True Negatives (Correctly predicted non-converters): {tn}")
print(f"False Positives (Incorrectly predicted converters): {fp}")
print(f"False Negatives (Incorrectly predicted non-converters): {fn}")
print(f"True Positives (Correctly predicted converters): {tp}")

roc_auc = roc_auc_score(y_test, y_pred_proba)
print(f"\nROC AUC Score: {roc_auc:.4f}")

# Precision-Recall Curve (for imbalanced data, this is often more informative than ROC)
precision, recall, _ = precision_recall_curve(y_test, y_pred_proba)
pr_auc = auc(recall, precision)
print(f"Precision-Recall AUC: {pr_auc:.4f}")

print("\n--- Pipeline Execution Complete ---")