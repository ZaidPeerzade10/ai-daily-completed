import sqlite3
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import classification_report, f1_score, precision_recall_curve, roc_auc_score, average_precision_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

def main():
    print("=== 1. Data Generation and Schema Definition ===")
    np.random.seed(42)
    n_leads = 2000
    n_interactions = 15000

    # Fix industry probability sum to 1.0 (0.3 + 0.2 + 0.2 + 0.15 + 0.15 = 1.0)
    industries = ['SaaS', 'Fintech', 'Healthcare', 'Retail', 'Manufacturing']
    industry_probs = [0.3, 0.2, 0.2, 0.15, 0.15]

    lead_ids = [f"LEAD_{i:04d}" for i in range(n_leads)]
    
    leads_df = pd.DataFrame({
        'lead_id': lead_ids,
        'company_size': np.random.choice(['Startup', 'SMB', 'Enterprise'], size=n_leads, p=[0.5, 0.3, 0.2]),
        'industry': np.random.choice(industries, size=n_leads, p=industry_probs),
        'region': np.random.choice(['NA', 'EMEA', 'APAC', 'LATAM'], size=n_leads, p=[0.4, 0.3, 0.2, 0.1]),
        'budget': np.random.exponential(scale=50000, size=n_leads) + 5000
    })

    # Introduce some missing values to test imputation
    mask_size = np.random.rand(n_leads) < 0.05
    leads_df.loc[mask_size, 'company_size'] = np.nan
    mask_budget = np.random.rand(n_leads) < 0.05
    leads_df.loc[mask_budget, 'budget'] = np.nan

    # Generate interaction logs
    interaction_types = ['email_open', 'email_click', 'demo_request', 'pricing_page_view', 'support_call']
    
    start_date = pd.Timestamp('2023-01-01')
    end_date = pd.Timestamp('2023-12-31')
    
    random_days = np.random.uniform(0, (end_date - start_date).days, size=n_interactions)
    interaction_timestamps = start_date + pd.to_timedelta(random_days, unit='d')
    
    interactions_df = pd.DataFrame({
        'lead_id': np.random.choice(lead_ids, size=n_interactions),
        'interaction_type': np.random.choice(interaction_types, size=n_interactions, p=[0.4, 0.2, 0.1, 0.2, 0.1]),
        'timestamp': interaction_timestamps
    })

    # Generate ground-truth conversion dates
    # Let's say ~15% convert
    global_cutoff = pd.Timestamp('2023-09-01')
    conversion_records = []
    
    for lid in lead_ids:
        # Probability of conversion influenced by demo requests or budget
        if np.random.rand() < 0.15:
            # Convert within the year
            conv_days = np.random.uniform(0, 365)
            conv_date = start_date + pd.to_timedelta(conv_days, unit='d')
            conversion_records.append({'lead_id': lid, '_actual_conversion_date': conv_date})
        else:
            conversion_records.append({'lead_id': lid, '_actual_conversion_date': pd.NaT})

    conversions_df = pd.DataFrame(conversion_records)

    print(f"Generated {len(leads_df)} leads and {len(interactions_df)} interactions.")

    print("\n=== 2. Time-Series Feature Engineering via SQL ===")
    conn = sqlite3.connect(':memory:')
    leads_df.to_sql('leads', conn, index=False, if_exists='replace')
    interactions_df.to_sql('interactions', conn, index=False, if_exists='replace')

    # Global prediction cutoff date string for SQLite
    cutoff_str = global_cutoff.strftime('%Y-%m-%d')

    sql_query = f"""
    SELECT 
        l.lead_id,
        l.company_size,
        l.industry,
        l.region,
        l.budget,
        -- Historical metrics up to cutoff (julianday comparison)
        SUM(CASE WHEN i.interaction_type = 'email_open' AND julianday(i.timestamp) <= julianday('{cutoff_str}') THEN 1 ELSE 0 END) AS num_email_opens_prev,
        SUM(CASE WHEN i.interaction_type = 'email_click' AND julianday(i.timestamp) <= julianday('{cutoff_str}') THEN 1 ELSE 0 END) AS num_email_clicks_prev,
        SUM(CASE WHEN i.interaction_type = 'demo_request' AND julianday(i.timestamp) <= julianday('{cutoff_str}') AND julianday(i.timestamp) >= julianday('{cutoff_str}') - 60 THEN 1 ELSE 0 END) AS num_demo_requests_prev_60d,
        SUM(CASE WHEN i.interaction_type = 'pricing_page_view' AND julianday(i.timestamp) <= julianday('{cutoff_str}') THEN 1 ELSE 0 END) AS num_pricing_views_prev,
        SUM(CASE WHEN i.interaction_type = 'support_call' AND julianday(i.timestamp) <= julianday('{cutoff_str}') THEN 1 ELSE 0 END) AS num_support_calls_prev
    FROM leads l
    LEFT JOIN interactions i ON l.lead_id = i.lead_id
    GROUP BY l.lead_id, l.company_size, l.industry, l.region, l.budget
    """

    features_df = pd.read_sql(sql_query, conn)
    conn.close()

    print("SQL Feature engineering completed. Feature matrix shape:", features_df.shape)

    print("\n=== 3. Target Labeling and EDA ===")
    # Merge actual conversion date back
    features_df = features_df.merge(conversions_df, on='lead_id', how='left')

    # Binary target: converted within 30 days AFTER the global cutoff date
    # i.e., cutoff < _actual_conversion_date <= cutoff + 30 days
    cutoff_num = global_cutoff.value_of_timestamp if hasattr(global_cutoff, 'value_of_timestamp') else global_cutoff.timestamp()
    
    def compute_target(row):
        conv_date = row['_actual_conversion_date']
        if pd.isna(conv_date):
            return 0
        delta_days = (conv_date - global_cutoff).days
        if 0 < delta_days <= 30:
            return 1
        return 0

    features_df['will_convert_next_30d'] = features_df.apply(compute_target, axis=1)

    print("Target class distribution:")
    print(features_df['will_convert_next_30d'].value_counts(normalize=True))

    # Drop lead_id and raw date column as they are not features
    X = features_df.drop(columns=['lead_id', '_actual_conversion_date', 'will_convert_next_30d'])
    y = features_df['will_convert_next_30d']

    print("\n=== 4 & 5. Preprocessing, Imputation, Encoding, and Scaling ===")
    numerical_features = X.select_dtypes(include=['int64', 'float64', 'int32', 'float32']).columns.tolist()
    categorical_features = X.select_dtypes(include=['object', 'category']).columns.tolist()

    print(f"Numerical features: {numerical_features}")
    print(f"Categorical features: {categorical_features}")

    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
        ('onehot', OneFoundEncoder := OneHotEncoder(drop='first', handle_unknown='ignore'))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numerical_features),
            ('cat', categorical_transformer, categorical_features)
        ]
    )

    print("\n=== 6 & 7. Model Selection, Handling Imbalance, and Training ===")
    # Handle class imbalance using scale_pos_weight or class_weight equivalent in GradientBoosting
    # Since GradientBoostingClassifier doesn't take class_weight directly, we can use sample weights or balanced subsample via RandomForest, 
    # OR adjust probability thresholds. Let's use RandomForestClassifier for easy class_weight='balanced', 
    # or GradientBoosting with balanced approach. Let's switch to RandomForest for robust handling of imbalance out-of-the-box.
    from sklearn.ensemble import RandomForestClassifier

    clf = RandomForestClassifier(
        n_estimators=100,
        class_weight='balanced',
        random_state=42,
        max_depth=6
    )

    pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', clf)
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    pipeline.fit(X_train, y_train)

    print("\n=== 8. Model Evaluation and Threshold Tuning ===")
    y_pred_proba = pipeline.predict_proba(X_test)[:, 1]

    roc_auc = roc_auc_score(y_test, y_pred_proba)
    pr_auc = average_precision_score(y_test, y_pred_proba)
    print(f"ROC-AUC Score: {roc_auc:.4f}")
    print(f"PR-AUC (Average Precision) Score: {pr_auc:.4f}")

    # Precision-Recall curve threshold optimization
    precisions, recalls, thresholds = precision_recall_curve(y_test, y_pred_proba)
    
    # Avoid division by zero by filtering out empty or invalid combinations, find threshold maximizing F1 score
    f1_scores = 2 * (precisions * recalls) / (precisions + recalls + 1e-10)
    best_idx = np.argmax(f1_scores)
    best_threshold = thresholds[best_idx] if best_idx < len(thresholds) else 0.5
    best_f1 = f1_scores[best_idx]

    print(f"Optimal Decision Threshold (maximizing F1): {best_threshold:.4f}")
    print(f"Best F1-Score at optimal threshold: {best_f1:.4f}")

    y_pred_custom = (y_pred_proba >= best_threshold).astype(int)
    print("\nClassification Report at Optimal Threshold:")
    print(classification_report(y_test, y_pred_custom, zero_division=0))

if __name__ == '__main__':
    main()