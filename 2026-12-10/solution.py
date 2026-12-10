import sqlite3
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    f1_score,
    classification_report,
    precision_recall_curve
)

def run_pipeline():
    np.random.seed(42)
    
    # ---------------------------------------------------------
    # 1. Synthetic Data Generation & Cutoff Definition
    # ---------------------------------------------------------
    print("--- Step 1: Generating Synthetic Data ---")
    n_leads = 2000
    
    global_cutoff_dt = datetime(2023, 6, 1)
    
    lead_ids = [f"LEAD_{i:04d}" for i in range(n_leads)]
    
    # Demographics & Company Attributes
    countries = ['USA', 'UK', 'Germany', 'Canada', 'France', 'Australia']
    company_sizes = ['Startup', 'SMB', 'Mid-Market', 'Enterprise']
    industries = ['SaaS', 'Fintech', 'Healthcare', 'E-commerce', 'Manufacturing']
    
    df_leads = pd.DataFrame({
        'lead_id': lead_ids,
        'signup_date': [global_cutoff_dt - timedelta(days=int(np.random.randint(10, 200))) for _ in range(n_leads)],
        'country': np.random.choice(countries, n_leads, p=[0.4, 0.2, 0.15, 0.1, 0.1, 0.05]),
        'company_size': np.random.choice(company_sizes, n_leads, p=[0.3, 0.4, 0.2, 0.1]),
        'industry': np.random.choice(industries, n_leads),
        'employee_count': np.random.exponential(scale=100, size=n_leads).astype(int) + 1
    })
    
    # Inject some missingness into demographics
    mask_missing = np.random.rand(n_leads) < 0.05
    df_leads.loc[mask_missing, 'country'] = np.nan
    mask_missing_size = np.random.rand(n_leads) < 0.08
    df_leads.loc[mask_missing_size, 'company_size'] = np.nan

    # Generate Interaction Logs
    interaction_types = ['website_visit', 'demo_request', 'email_open', 'pricing_page_view', 'support_ticket']
    interactions = []
    
    for lead_id, signup_dt in zip(df_leads['lead_id'], df_leads['signup_date']):
        n_interactions = np.random.poisson(lam=12)
        for _ in range(n_interactions):
            # Interactions happen between signup and a bit past cutoff
            days_after_signup = np.random.exponential(scale=45)
            interaction_dt = signup_dt + timedelta(days=days_after_signup)
            itype = np.random.choice(interaction_types, p=[0.5, 0.1, 0.25, 0.1, 0.05])
            interactions.append({
                'lead_id': lead_id,
                'interaction_timestamp': interaction_dt.strftime('%Y-%m-%d %H:%M:%S'),
                'interaction_type': itype
            })
            
    df_interactions = pd.DataFrame(interactions)
    
    # Assign actual conversion dates (Some convert before cutoff, some after, some never)
    # Converters will have _actual_conversion_date set, non-converters will be NaT
    actual_conversion_dates = []
    for i, lead_id in enumerate(lead_ids):
        # 25% base conversion probability
        if np.random.rand() < 0.25:
            # Conversion happens anywhere from signup to 150 days later
            signup_dt = df_leads.loc[df_leads['lead_id'] == lead_id, 'signup_date'].values[0]
            conv_delay = np.random.gamma(shape=2, scale=20)
            conv_dt = pd.to_datetime(signup_dt) + timedelta(days=conv_delay)
            actual_conversion_dates.append(conv_dt)
        else:
            actual_conversion_dates.append(pd.NaT)
            
    df_leads['_actual_conversion_date'] = actual_conversion_dates

    # ---------------------------------------------------------
    # 2. Time-Series Feature Engineering via SQL
    # ---------------------------------------------------------
    print("--- Step 2: Time-Series Feature Engineering via SQLite ---")
    conn = sqlite3.connect(':memory:')
    df_leads.to_sql('leads', conn, index=False, dtype={'signup_date': 'TEXT', '_actual_conversion_date': 'TEXT'})
    df_interactions.to_sql('interactions', conn, index=False, dtype={'interaction_timestamp': 'TEXT'})

    cutoff_str = global_cutoff_dt.strftime('%Y-%m-%d')

    query = f"""
    WITH lead_base AS (
        SELECT 
            lead_id,
            signup_date,
            country,
            company_size,
            industry,
            employee_count,
            _actual_conversion_date
        FROM leads
    ),
    agg_interactions AS (
        SELECT 
            l.lead_id,
            -- Previous 30 days
            SUM(CASE WHEN i.interaction_timestamp >= DATETIME('{cutoff_str}', '-30 days') 
                      AND i.interaction_timestamp < '{cutoff_str}' THEN 1 ELSE 0 END) AS num_interactions_prev_30d,
            SUM(CASE WHEN i.interaction_timestamp >= DATETIME('{cutoff_str}', '-30 days') 
                      AND i.interaction_timestamp < '{cutoff_str}' 
                      AND i.interaction_type = 'demo_request' THEN 1 ELSE 0 END) AS num_demo_requests_prev_30d,
            SUM(CASE WHEN i.interaction_timestamp >= DATETIME('{cutoff_str}', '-30 days') 
                      AND i.interaction_timestamp < '{cutoff_str}' 
                      AND i.interaction_type = 'pricing_page_view' THEN 1 ELSE 0 END) AS num_pricing_views_prev_30d,
            
            -- Previous 60 days
            SUM(CASE WHEN i.interaction_timestamp >= DATETIME('{cutoff_str}', '-60 days') 
                      AND i.interaction_timestamp < '{cutoff_str}' THEN 1 ELSE 0 END) AS num_interactions_prev_60d,
            
            -- Previous 90 days
            SUM(CASE WHEN i.interaction_timestamp >= DATETIME('{cutoff_str}', '-90 days') 
                      AND i.interaction_timestamp < '{cutoff_str}' THEN 1 ELSE 0 END) AS num_interactions_prev_90d,
            
            -- Lifetime up to cutoff
            SUM(CASE WHEN i.interaction_timestamp < '{cutoff_str}' THEN 1 ELSE 0 END) AS num_interactions_total_to_date,
            
            -- Recency: Days since last interaction before cutoff
            MIN(julianday('{cutoff_str}') - julianday(i.interaction_timestamp)) AS days_since_last_interaction
            
        FROM lead_base l
        LEFT JOIN interactions i ON l.lead_id = i.lead_id
        GROUP BY l.lead_id
    )
    SELECT 
        lb.*,
        COALESCE(ai.num_interactions_prev_30d, 0) AS num_interactions_prev_30d,
        COALESCE(ai.num_demo_requests_prev_30d, 0) AS num_demo_requests_prev_30d,
        COALESCE(ai.num_pricing_views_prev_30d, 0) AS num_pricing_views_prev_30d,
        COALESCE(ai.num_interactions_prev_60d, 0) AS num_interactions_prev_60d,
        COALESCE(ai.num_interactions_prev_90d, 0) AS num_interactions_prev_90d,
        COALESCE(ai.num_interactions_total_to_date, 0) AS num_interactions_total_to_date,
        COALESCE(ai.days_since_last_interaction, 999.0) AS days_since_last_interaction
    FROM lead_base lb
    LEFT JOIN agg_interactions ai ON lb.lead_id = ai.lead_id
    """

    df_features = pd.read_sql(query, conn)
    conn.close()

    # ---------------------------------------------------------
    # 3. Target Variable Creation & EDA
    # ---------------------------------------------------------
    print("--- Step 3: Target Variable Creation & EDA ---")
    
    # Convert dates back
    df_features['_actual_conversion_date'] = pd.to_datetime(df_features['_actual_conversion_date'])
    
    # Target: converts within 30 days AFTER the global cutoff date
    # i.e., global_cutoff_dt <= _actual_conversion_date < global_cutoff_dt + 30 days
    window_end_dt = global_cutoff_dt + timedelta(days=30)
    
    cond_converted_in_window = (
        (df_features['_actual_conversion_date'] >= global_cutoff_dt) & 
        (df_features['_actual_conversion_date'] < window_end_dt)
    )
    
    df_features['will_convert_next_30d'] = cond_converted_in_window.astype(int)
    
    print(f"Global Prediction Cutoff Date: {global_cutoff_dt.date()}")
    print(f"Target Definition Window: [{global_cutoff_dt.date()} to {window_end_dt.date()})")
    
    class_counts = df_features['will_convert_next_30d'].value_counts()
    print("Class Distribution:\n", class_counts)
    print(f"Conversion Rate: {df_features['will_convert_next_30d'].mean():.4f}")

    # ---------------------------------------------------------
    # 4. Data Preprocessing & Imputation Strategy
    # ---------------------------------------------------------
    print("--- Step 4 & 5: Preprocessing, Imputation, Encoding & Scaling ---")
    
    feature_cols = [
        'country', 'company_size', 'industry', 'employee_count',
        'num_interactions_prev_30d', 'num_demo_requests_prev_30d', 
        'num_pricing_views_prev_30d', 'num_interactions_prev_60d', 
        'num_interactions_prev_90d', 'num_interactions_total_to_date', 
        'days_since_last_interaction'
    ]
    
    X = df_features[feature_cols]
    y = df_features['will_convert_next_30d']
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    numeric_features = [
        'employee_count', 'num_interactions_prev_30d', 'num_demo_requests_prev_30d',
        'num_pricing_views_prev_30d', 'num_interactions_prev_60d', 
        'num_interactions_prev_90d', 'num_interactions_total_to_date', 
        'days_since_last_interaction'
    ]
    categorical_features = ['country', 'company_size', 'industry']
    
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

    # ---------------------------------------------------------
    # 6. Model Training with Imbalanced Data Handling
    # ---------------------------------------------------------
    print("--- Step 6: Model Training (Logistic Regression & Random Forest) ---")
    
    # Model 1: Logistic Regression with balanced class weights
    lr_pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', LogisticRegression(class_weight='balanced', max_iter=1000, random_state=42))
    ])
    
    lr_pipeline.fit(X_train, y_train)
    
    # Model 2: Random Forest with balanced class weights
    rf_pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', RandomForestClassifier(class_weight='balanced', n_estimators=100, random_state=42))
    ])
    
    rf_pipeline.fit(X_train, y_train)

    # ---------------------------------------------------------
    # 7. Model Evaluation & Threshold Tuning
    # ---------------------------------------------------------
    print("--- Step 7: Model Evaluation & Threshold Tuning ---")
    
    models = {
        "Logistic Regression": lr_pipeline,
        "Random Forest": rf_pipeline
    }
    
    for name, model in models.items():
        print(f"\nEvaluating {name}:")
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        
        roc_auc = roc_auc_score(y_test, y_pred_proba)
        pr_auc = average_precision_score(y_test, y_pred_proba)
        print(f"  ROC-AUC: {roc_auc:.4f}")
        print(f"  PR-AUC (AP): {pr_auc:.4f}")
        
        # Precision-Recall threshold tuning for optimal F1
        precision, recall, thresholds = precision_recall_curve(y_test, y_pred_proba)
        # Avoid division by zero
        f1_scores = 2 * (precision * recall) / (precision + recall + 1e-10)
        best_idx = np.argmax(f1_scores)
        best_threshold = thresholds[best_idx] if best_idx < len(thresholds) else 0.5
        best_f1 = f1_scores[best_idx]
        
        print(f"  Optimal Decision Threshold (Max F1): {best_threshold:.4f} (F1: {best_f1:.4f})")
        
        y_pred_tuned = (y_pred_proba >= best_threshold).astype(int)
        print("  Classification Report at Optimal Threshold:")
        print(classification_report(y_test, y_pred_tuned, zero_division=0))

    # ---------------------------------------------------------
    # 8. Pipeline Serialization & Monitoring Setup Simulation
    # ---------------------------------------------------------
    print("--- Step 8: Pipeline Ready for Production Inference ---")
    production_model = rf_pipeline
    
    # Simulate inference on a fresh batch of leads
    sample_inference_data = X_test.iloc[:3].copy()
    sample_preds = production_model.predict_proba(sample_inference_data)[:, 1]
    
    print("Sample Batch Inference Probabilities (will convert in next 30 days):")
    for lead_id, prob in zip(sample_inference_data.index, sample_preds):
        print(f"  Lead Index {lead_id}: Conversion Probability = {prob:.4f}")
        
    print("\nPipeline execution complete successfully!")

if __name__ == '__main__':
    run_pipeline()