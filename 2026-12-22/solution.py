import sqlite3
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    roc_auc_score,
    average_precision_score,
    precision_recall_curve,
    f1_score
)

def generate_synthetic_data(num_leads=2000, seed=42):
    np.random.seed(seed)
    
    start_date = pd.to_datetime('2023-01-01')
    end_date = pd.to_datetime('2023-10-01')
    
    lead_ids = [f"L_{i:05d}" for i in range(num_leads)]
    
    # 1. Leads Table
    countries = ['USA', 'UK', 'Germany', 'Canada', 'France', 'Unknown']
    lead_sources = ['Inbound', 'Outbound', 'Referral', 'Partner', 'Organic']
    
    signup_dates = start_date + pd.to_timedelta(np.random.randint(0, (end_date - start_date).days, num_leads), unit='D')
    
    # Conversion dates: ~20% convert at some point
    converter_mask = np.random.rand(num_leads) < 0.20
    conversion_delays = np.random.randint(1, 90, num_leads)
    
    actual_conversion_dates = []
    for is_conv, signup, delay in zip(converter_mask, signup_dates, conversion_delays):
        if is_conv:
            conv_date = signup + pd.Timedelta(days=int(delay))
            if conv_date <= end_date + pd.Timedelta(days=60):
                actual_conversion_dates.append(conv_date.strftime('%Y-%m-%d'))
            else:
                actual_conversion_dates.append(None)
        else:
            actual_conversion_dates.append(None)
            
    leads_df = pd.DataFrame({
        'lead_id': lead_ids,
        'signup_date': signup_dates.strftime('%Y-%m-%d'),
        'country': np.random.choice(countries, num_leads, p=[0.4, 0.2, 0.15, 0.1, 0.05, 0.1]),
        'lead_source': np.random.choice(lead_sources, num_leads, p=[0.3, 0.25, 0.15, 0.15, 0.15]),
        '_actual_conversion_date': actual_conversion_dates
    })
    
    # Introduce some missing values in demographics
    leads_df.loc[leads_df.sample(frac=0.05, random_state=seed).index, 'country'] = None

    # 2. Company Attributes Table
    company_sizes = ['1-10', '11-50', '51-200', '201-1000', '1000+', 'Unknown']
    industries = ['SaaS', 'FinTech', 'Healthcare', 'Retail', 'Manufacturing', 'Other']
    
    company_df = pd.DataFrame({
        'lead_id': lead_ids,
        'company_size': np.random.choice(company_sizes, num_leads, p=[0.2, 0.3, 0.2, 0.15, 0.05, 0.1]),
        'industry': np.random.choice(industries, num_leads, p=[0.3, 0.2, 0.15, 0.15, 0.1, 0.1]),
        'estimated_budget': np.exp(np.random.normal(10, 1, num_leads))
    })
    company_df.loc[company_df.sample(frac=0.08, random_state=seed).index, 'estimated_budget'] = np.nan

    # 3. Interactions Table
    interaction_types = ['email_open', 'demo_request', 'support_ticket', 'pricing_page_view']
    interactions_list = []
    
    for lead_id, signup_str in zip(lead_ids, leads_df['signup_date']):
        signup_dt = pd.to_datetime(signup_str)
        num_interactions = np.random.poisson(lam=5)
        if num_interactions > 0:
            offsets = np.random.randint(0, 120, num_interactions)
            int_dates = signup_dt + pd.to_timedelta(offsets, unit='D')
            types = np.random.choice(interaction_types, num_interactions, p=[0.5, 0.1, 0.15, 0.25])
            
            for idt, itype in zip(int_dates, types):
                if idt <= end_date + pd.Timedelta(days=60):
                    interactions_list.append({
                        'lead_id': lead_id,
                        'interaction_type': itype,
                        'interaction_date': idt.strftime('%Y-%m-%d')
                    })
                    
    interactions_df = pd.DataFrame(interactions_list)
    
    return leads_df, company_df, interactions_df

def main():
    print("--- 1. Setup and Database Initialization ---")
    leads_df, company_df, interactions_df = generate_synthetic_data()
    
    conn = sqlite3.connect(':memory:')
    leads_df.to_sql('leads', conn, index=False, if_exists='replace')
    company_df.to_sql('company_attributes', conn, index=False, if_exists='replace')
    interactions_df.to_sql('interactions', conn, index=False, if_exists='replace')
    
    GLOBAL_PREDICTION_CUTOFF_DATE = '2023-07-01'
    print(f"Global Prediction Cutoff Date: {GLOBAL_PREDICTION_CUTOFF_DATE}")
    
    print("\n--- 2. Time-Series Feature Engineering via SQL ---")
    query = f"""
    WITH base AS (
        SELECT 
            l.lead_id,
            l.signup_date,
            l.country,
            l.lead_source,
            l._actual_conversion_date,
            c.company_size,
            c.industry,
            c.estimated_budget,
            julianday('{GLOBAL_PREDICTION_CUTOFF_DATE}') - julianday(l.signup_date) AS lead_age_days
        FROM leads l
        LEFT JOIN company_attributes c ON l.lead_id = c.lead_id
        WHERE l.signup_date <= '{GLOBAL_PREDICTION_CUTOFF_DATE}'
    ),
    historical_interactions AS (
        SELECT
            b.lead_id,
            SUM(CASE WHEN i.interaction_date >= date('{GLOBAL_PREDICTION_CUTOFF_DATE}', '-30 days') 
                      AND i.interaction_date <= '{GLOBAL_PREDICTION_CUTOFF_DATE}' THEN 1 ELSE 0 END) AS total_interactions_prev_30d,
            SUM(CASE WHEN i.interaction_date >= date('{GLOBAL_PREDICTION_CUTOFF_DATE}', '-60 days') 
                      AND i.interaction_date <= '{GLOBAL_PREDICTION_CUTOFF_DATE}' THEN 1 ELSE 0 END) AS total_interactions_prev_60d,
            SUM(CASE WHEN i.interaction_type = 'demo_request' 
                      AND i.interaction_date >= date('{GLOBAL_PREDICTION_CUTOFF_DATE}', '-60 days') 
                      AND i.interaction_date <= '{GLOBAL_PREDICTION_CUTOFF_DATE}' THEN 1 ELSE 0 END) AS num_demo_requests_prev_60d,
            SUM(CASE WHEN i.interaction_type = 'email_open' 
                      AND i.interaction_date >= date('{GLOBAL_PREDICTION_CUTOFF_DATE}', '-30 days') 
                      AND i.interaction_date <= '{GLOBAL_PREDICTION_CUTOFF_DATE}' THEN 1 ELSE 0 END) AS num_email_opens_prev_30d,
            SUM(CASE WHEN i.interaction_type = 'support_ticket' 
                      AND i.interaction_date >= date('{GLOBAL_PREDICTION_CUTOFF_DATE}', '-60 days') 
                      AND i.interaction_date <= '{GLOBAL_PREDICTION_CUTOFF_DATE}' THEN 1 ELSE 0 END) AS num_support_tickets_prev_60d
        FROM base b
        LEFT JOIN interactions i ON b.lead_id = i.lead_id
        GROUP BY b.lead_id
    )
    SELECT 
        b.*,
        COALESCE(h.total_interactions_prev_30d, 0) AS total_interactions_prev_30d,
        COALESCE(h.total_interactions_prev_60d, 0) AS total_interactions_prev_60d,
        COALESCE(h.num_demo_requests_prev_60d, 0) AS num_demo_requests_prev_60d,
        COALESCE(h.num_email_opens_prev_30d, 0) AS num_email_opens_prev_30d,
        COALESCE(h.num_support_tickets_prev_60d, 0) AS num_support_tickets_prev_60d
    FROM base b
    LEFT JOIN historical_interactions h ON b.lead_id = h.lead_id
    """
    
    features_df = pd.read_sql_query(query, conn)
    conn.close()
    print(f"Extracted dataset shape: {features_df.shape}")
    
    print("\n--- 3. Target Variable Generation and Train-Test Splitting ---")
    cutoff_dt = pd.to_datetime(GLOBAL_PREDICTION_CUTOFF_DATE)
    actual_conv_dt = pd.to_datetime(features_df['_actual_conversion_date'])
    
    # Target: converted within 30 days after the cutoff date
    converted_mask = (actual_conv_dt >= cutoff_dt) & (actual_conv_dt <= cutoff_dt + pd.Timedelta(days=30))
    features_df['will_convert_next_30d'] = converted_mask.astype(int)
    
    print("Target Class Distribution:")
    print(features_df['will_convert_next_30d'].value_counts(normalize=True))
    
    drop_cols = ['lead_id', 'signup_date', '_actual_conversion_date', 'will_convert_next_30d']
    X = features_df.drop(columns=drop_cols)
    y = features_df['will_convert_next_30d']
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )
    print(f"Training set shape: {X_train.shape}, Testing set shape: {X_test.shape}")
    
    print("\n--- 4. Data Imputation and Preprocessing Strategy ---")
    numeric_features = X_train.select_dtypes(include=['int64', 'float64']).columns.tolist()
    categorical_features = X_train.select_dtypes(include=['object', 'category']).columns.tolist()
    
    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])
    
    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='constant', fill_value='Unknown')),
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])
    
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_features),
            ('cat', categorical_transformer, categorical_features)
        ]
    )
    
    print(f"Numeric features ({len(numeric_features)}): {numeric_features}")
    print(f"Categorical features ({len(categorical_features)}): {categorical_features}")
    
    print("\n--- 5. Model Training with Imbalanced Data Handling ---")
    # Handling severe class imbalance using class_weight='balanced' in RandomForest
    classifier = RandomForestClassifier(
        n_estimators=150,
        max_depth=8,
        class_weight='balanced',
        random_state=42
    )
    
    pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', classifier)
    ])
    
    pipeline.fit(X_train, y_train)
    print("Model training completed successfully.")
    
    print("\n--- 6. Model Evaluation and Threshold Tuning ---")
    y_pred_proba = pipeline.predict_proba(X_test)[:, 1]
    
    roc_auc = roc_auc_score(y_test, y_pred_proba)
    avg_precision = average_precision_score(y_test, y_pred_proba)
    
    print(f"ROC-AUC Score: {roc_auc:.4f}")
    print(f"PR-AUC (Average Precision) Score: {avg_precision:.4f}")
    
    # Threshold Tuning to optimize F1-score for minority class
    precisions, recalls, thresholds = precision_recall_curve(y_test, y_pred_proba)
    f1_scores = 2 * (precisions * recalls) / (precisions + recalls + 1e-10)
    best_threshold_idx = np.argmax(f1_scores)
    best_threshold = thresholds[best_threshold_idx] if best_threshold_idx < len(thresholds) else 0.5
    best_f1 = f1_scores[best_threshold_idx]
    
    print(f"Optimal Decision Threshold (maximizing F1): {best_threshold:.4f}")
    print(f"Best F1-Score at optimal threshold: {best_f1:.4f}")
    
    y_pred_tuned = (y_pred_proba >= best_threshold).astype(int)
    print("\nClassification Report at Optimal Threshold:")
    print(classification_report(y_test, y_pred_tuned, target_names=['Not Convert', 'Convert']))

if __name__ == '__main__':
    main()