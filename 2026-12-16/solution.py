import sqlite3
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    roc_auc_score,
    average_precision_score,
    precision_recall_curve
)

def generate_synthetic_data(num_leads=2000, num_interactions=10000, random_state=42):
    np.random.seed(random_state)
    
    print("Generating synthetic leads dataset...")
    lead_ids = [f"LEAD_{i:05d}"-int(i==0) for i in range(1, num_leads + 1)] # Wait, let's keep it clean
    lead_ids = [f"LEAD_{i:05d}" for i in range(1, num_leads + 1)]
    
    countries = ['USA', 'UK', 'Germany', 'Canada', 'France', 'Australia', None]
    industries = ['SaaS', 'Fintech', 'Healthcare', 'Retail', 'Manufacturing', None]
    company_sizes = ['1-10', '11-50', '51-200', '201-1000', '1000+', None]
    
    lead_created_dates = pd.date_range(start='2023-01-01', end='2023-09-01', periods=num_leads)
    
    leads_df = pd.DataFrame({
        'lead_id': lead_ids,
        'country': np.random.choice(countries, size=num_leads, p=[0.4, 0.2, 0.15, 0.1, 0.05, 0.05, 0.05]),
        'industry': np.random.choice(industries, size=num_leads, p=[0.3, 0.25, 0.15, 0.15, 0.1, 0.05]),
        'company_size': np.random.choice(company_sizes, size=num_leads, p=[0.2, 0.3, 0.25, 0.15, 0.05, 0.05]),
        'lead_created_date': lead_created_dates
    })
    
    # Introduce some missing values randomly in demographics
    mask = np.random.rand(*leads_df.shape) < 0.05
    # Keep lead_id and lead_created_date intact
    mask[:, 0] = False
    mask[:, 4] = False
    leads_df = leads_df.mask(mask)
    
    print("Generating synthetic interactions dataset...")
    interaction_types = ['email_open', 'email_click', 'demo_request', 'pricing_page_view', 'support_call']
    
    sampled_lead_ids = np.random.choice(lead_ids, size=num_interactions)
    interaction_dates = pd.to_datetime(np.random.choice(pd.date_range(start='2023-01-01', end='2023-11-01', periods=10000), size=num_interactions))
    
    interactions_df = pd.DataFrame({
        'lead_id': sampled_lead_ids,
        'interaction_type': np.random.choice(interaction_types, size=num_interactions, p=[0.4, 0.2, 0.1, 0.25, 0.05]),
        'interaction_date': interaction_dates
    })
    
    # Generate actual conversion dates (some will be NaT)
    # Let's say ~20% convert eventually
    conversion_mask = np.random.rand(num_leads) < 0.20
    actual_conversion_dates = []
    
    for i, is_conv in enumerate(conversion_mask):
        if is_conv:
            created = leads_df.loc[i, 'lead_created_date']
            # Convert anywhere from 1 to 90 days after creation
            conv_delta = np.random.randint(1, 90)
            actual_conversion_dates.append(created + pd.Timedelta(days=int(conv_delta)))
        else:
            actual_conversion_dates.append(pd.NaT)
            
    leads_df['_actual_conversion_date'] = actual_conversion_dates
    
    return leads_df, interactions_df

def main():
    GLOBAL_PREDICTION_CUTOFF_DATE = '2023-10-01'
    
    leads_df, interactions_df = generate_synthetic_data()
    
    print("Loading data into SQLite for SQL feature engineering...")
    conn = sqlite3.connect(':memory:')
    leads_df.to_sql('leads', conn, index=False, if_exists='replace')
    interactions_df.to_sql('interactions', conn, index=False, if_exists='replace')
    
    # SQL Feature Engineering
    # We use LEFT JOIN to ensure all leads are preserved.
    # We use julianday() to compute time differences relative to GLOBAL_PREDICTION_CUTOFF_DATE.
    # We compute rolling-window aggregates (e.g., prev 60 days, prev 30 days) using conditional aggregation.
    sql_query = f"""
    SELECT 
        l.lead_id,
        l.country,
        l.industry,
        l.company_size,
        l.lead_created_date,
        l._actual_conversion_date,
        
        -- Total interactions up to cutoff
        COUNT(i.interaction_date) AS total_interactions_prior,
        
        -- Interactions in previous 30 days
        SUM(CASE WHEN i.interaction_date >= DATE('{GLOBAL_PREDICTION_CUTOFF_DATE}', '-30 days') 
                  AND i.interaction_date < '{GLOBAL_PREDICTION_CUTOFF_DATE}' THEN 1 ELSE 0 END) AS interactions_prev_30d,
                  
        -- Interactions in previous 60 days
        SUM(CASE WHEN i.interaction_date >= DATE('{GLOBAL_PREDICTION_CUTOFF_DATE}', '-60 days') 
                  AND i.interaction_date < '{GLOBAL_PREDICTION_CUTOFF_DATE}' THEN 1 ELSE 0 END) AS interactions_prev_60d,

        -- Demo requests in previous 60 days
        SUM(CASE WHEN i.interaction_type = 'demo_request' 
                  AND i.interaction_date >= DATE('{GLOBAL_PREDICTION_CUTOFF_DATE}', '-60 days') 
                  AND i.interaction_date < '{GLOBAL_PREDICTION_CUTOFF_DATE}' THEN 1 ELSE 0 END) AS num_demo_requests_prev_60d,

        -- Pricing page views in previous 30 days
        SUM(CASE WHEN i.interaction_type = 'pricing_page_view' 
                  AND i.interaction_date >= DATE('{GLOBAL_PREDICTION_CUTOFF_DATE}', '-30 days') 
                  AND i.interaction_date < '{GLOBAL_PREDICTION_CUTOFF_DATE}' THEN 1 ELSE 0 END) AS num_pricing_views_prev_30d

    FROM leads l
    LEFT JOIN interactions i ON l.lead_id = i.lead_id 
         AND i.interaction_date < '{GLOBAL_PREDICTION_CUTOFF_DATE}'
    GROUP BY l.lead_id
    """
    
    print("Executing SQL feature engineering query...")
    featured_df = pd.read_sql(sql_query, conn)
    conn.close()
    
    # Convert date columns back to datetime
    featured_df['lead_created_date'] = pd.to_datetime(featured_df['lead_created_date'])
    featured_df['_actual_conversion_date'] = pd.to_datetime(featured_df['_actual_conversion_date'])
    
    print("Deriving binary target variable (will_convert_next_30d)...")
    cutoff = pd.to_datetime(GLOBAL_PREDICTION_CUTOFF_DATE)
    cutoff_plus_30 = cutoff + pd.Timedelta(days=30)
    
    # Target definition: conversion date falls strictly between cutoff and cutoff + 30 days
    featured_df['will_convert_next_30d'] = (
        (featured_df['_actual_conversion_date'] > cutoff) & 
        (featured_df['_actual_conversion_date'] <= cutoff_plus_30)
    ).astype(int)
    
    print(f"Target Distribution:\n{featured_df['will_convert_next_30d'].value_counts(normalize=True)}")
    
    # Prepare features and target
    drop_cols = ['lead_id', 'lead_created_date', '_actual_conversion_date', 'will_convert_next_30d']
    X = featured_df.drop(columns=drop_cols)
    y = featured_df['will_convert_next_30d']
    
    numeric_features = X.select_dtypes(include=['int64', 'float64', 'int32', 'float32']).columns.tolist()
    categorical_features = X.select_dtypes(include=['object', 'category']).columns.tolist()
    
    print(f"Numerical features: {numeric_features}")
    print(f"Categorical features: {categorical_features}")
    
    # Train/Test Split temporally or randomly (doing random split here for simplicity, maintaining stratify)
    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print("Building Data Preprocessing and Imputation Pipeline...")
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
        ]
    )
    
    print("Setting up Binary Classification Model with Imbalance Handling...")
    # Using class_weight='balanced' to handle class imbalance natively in Random Forest
    classifier = RandomForestClassifier(
        n_estimators=100,
        class_weight='balanced',
        random_state=42
    )
    
    pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', classifier)
    ])
    
    print("Training pipeline...")
    pipeline.fit(X_train, y_train)
    
    print("Evaluating Model Performance...")
    y_pred_proba = pipeline.predict_proba(X_test)[:, 1]
    
    # Threshold tuning via Precision-Recall curve to optimize F1-score for minority class
    precision, recall, thresholds = precision_recall_curve(y_test, y_pred_proba)
    # Handle edge cases where thresholds array can be shorter
    f1_scores = 2 * (precision * recall) / (precision + recall + 1e-10)
    best_idx = np.argmax(f1_scores)
    best_threshold = thresholds[best_idx] if best_idx < len(thresholds) else 0.5
    
    print(f"Optimal Decision Threshold based on F1-score: {best_threshold:.4f}")
    
    y_pred_custom = (y_pred_proba >= best_threshold).astype(int)
    
    roc_auc = roc_auc_score(y_test, y_pred_proba)
    pr_auc = average_precision_score(y_test, y_pred_proba)
    
    print(f"\n--- Model Evaluation Metrics ---")
    print(f"ROC-AUC: {roc_auc:.4f}")
    print(f"PR-AUC:  {pr_auc:.4f}")
    print("\nClassification Report (at optimal threshold):")
    print(classification_report(y_test, y_pred_custom))

if __name__ == '__main__':
    main()