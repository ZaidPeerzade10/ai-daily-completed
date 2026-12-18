import sqlite3
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import classification_report, confusion_matrix, precision_recall_curve, roc_auc_score, average_precision_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

def main():
    np.random.seed(42)
    GLOBAL_PREDICTION_CUTOFF_DATE = pd.to_datetime('2023-06-01')
    
    print("=== Step 1: Generating Synthetic Dataset ===")
    n_leads = 2000
    
    lead_ids = [f"LEAD_{i:04d}" for i in range(1, n_leads + 1)]
    countries = np.random.choice(['USA', 'UK', 'Canada', 'Germany', 'France'], size=n_leads, p=[0.5, 0.2, 0.1, 0.1, 0.1])
    company_sizes = np.random.choice(['Startup', 'SMB', 'Mid-Market', 'Enterprise'], size=n_leads, p=[0.3, 0.4, 0.2, 0.1])
    lead_sources = np.random.choice(['Organic', 'Paid Search', 'Referral', 'Social', 'Direct'], size=n_leads)
    
    # Generate conversion dates (some NaT for non-converters)
    # Conversion window around cutoff
    converter_mask = np.random.rand(n_leads) < 0.15 # ~15% conversion rate overall
    actual_conversion_dates = []
    
    for is_conv in converter_mask:
        if is_conv:
            # Convert anywhere from 60 days before cutoff to 60 days after
            days_offset = np.random.randint(-60, 60)
            conv_date = GLOBAL_PREDICTION_CUTOFF_DATE + pd.Timedelta(days=int(days_offset))
            actual_conversion_dates.append(conv_date)
        else:
            actual_conversion_dates.append(pd.NaT)
            
    leads_df = pd.DataFrame({
        'lead_id': lead_ids,
        'country': countries,
        'company_size': company_sizes,
        'lead_source': lead_sources,
        '_actual_conversion_date': actual_conversion_dates
    })
    
    # Generate interactions
    interaction_types = ['demo_request', 'email_open', 'pricing_page_view', 'support_ticket']
    interaction_rows = []
    
    for lead_id in lead_ids:
        n_interactions = np.random.poisson(lam=5)
        for _ in range(n_interactions):
            i_type = np.random.choice(interaction_types, p=[0.2, 0.4, 0.3, 0.1])
            # Interaction timestamp anywhere between 180 days before cutoff and cutoff
            days_ago = np.random.randint(0, 180)
            i_date = GLOBAL_PREDICTION_CUTOFF_DATE - pd.Timedelta(days=int(days_ago))
            interaction_rows.append({
                'lead_id': lead_id,
                'interaction_type': i_type,
                'interaction_timestamp': i_date
            })
            
    interactions_df = pd.DataFrame(interaction_rows)
    
    print(f"Generated {len(leads_df)} leads and {len(interactions_df)} interactions.")

    print("\n=== Step 2: Extracting Time-Series Features Using SQL ===")
    conn = sqlite3.connect(':memory:')
    leads_df.to_sql('leads', conn, index=False, dtype={'_actual_conversion_date': 'TEXT'})
    interactions_df.to_sql('interactions', conn, index=False, dtype={'interaction_timestamp': 'TEXT'})
    
    cutoff_str = GLOBAL_PREDICTION_CUTOFF_DATE.strftime('%Y-%m-%d')
    
    sql_query = f"""
    SELECT 
        l.lead_id,
        l.country,
        l.company_size,
        l.lead_source,
        l._actual_conversion_date,
        COUNT(i.lead_id) AS total_interactions_all_time,
        SUM(CASE WHEN i.interaction_timestamp >= DATE('{cutoff_str}', '-60 days') 
                  AND i.interaction_timestamp <= '{cutoff_str}' THEN 1 ELSE 0 END) AS interactions_prev_60d,
        SUM(CASE WHEN i.interaction_type = 'demo_request' 
                  AND i.interaction_timestamp >= DATE('{cutoff_str}', '-60 days') 
                  AND i.interaction_timestamp <= '{cutoff_str}' THEN 1 ELSE 0 END) AS num_demo_requests_prev_60d,
        SUM(CASE WHEN i.interaction_type = 'pricing_page_view' 
                  AND i.interaction_timestamp >= DATE('{cutoff_str}', '-30 days') 
                  AND i.interaction_timestamp <= '{cutoff_str}' THEN 1 ELSE 0 END) AS num_pricing_views_prev_30d,
        SUM(CASE WHEN i.interaction_type = 'email_open' 
                  AND i.interaction_timestamp >= DATE('{cutoff_str}', '-14 days') 
                  AND i.interaction_timestamp <= '{cutoff_str}' THEN 1 ELSE 0 END) AS num_email_opens_prev_14d
    FROM leads l
    LEFT JOIN interactions i ON l.lead_id = i.lead_id
    GROUP BY l.lead_id, l.country, l.company_size, l.lead_source, l._actual_conversion_date
    """
    
    features_df = pd.read_sql(sql_query, conn)
    conn.close()
    
    # Parse dates back
    features_df['_actual_conversion_date'] = pd.to_datetime(features_df['_actual_conversion_date'])
    
    # Define binary target: converted within [cutoff, cutoff + 30 days]
    target_end_date = GLOBAL_PREDICTION_CUTOFF_DATE + pd.Timedelta(days=30)
    
    features_df['will_convert_next_30d'] = (
        (features_df['_actual_conversion_date'] >= GLOBAL_PREDICTION_CUTOFF_DATE) & 
        (features_df['_actual_conversion_date'] <= target_end_date)
    ).astype(int)
    
    print(f"Target distribution:\n{features_df['will_convert_next_30d'].value_counts(normalize=True)}")

    print("\n=== Step 3 & 4: Preprocessing & Train-Test Split ===")
    drop_cols = ['lead_id', '_actual_conversion_date', 'will_convert_next_30d']
    X = features_df.drop(columns=drop_cols)
    y = features_df['will_convert_next_30d']
    
    numerical_features = X.select_dtypes(include=['int64', 'float64', 'int32']).columns.tolist()
    categorical_features = X.select_dtypes(include=['object', 'category']).columns.tolist()
    
    print(f"Numerical features: {numerical_features}")
    print(f"Categorical features: {categorical_features}")
    
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )
    
    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])
    
    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
        ('onehot', OneExpertEncoderIfAvailable := OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])
    
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numerical_features),
            ('cat', categorical_transformer, categorical_features)
        ]
    )

    print("\n=== Step 5: Model Training with Imbalance Handling ===")
    # Handling class imbalance using scale_pos_weight or adjusting threshold later.
    # For GradientBoosting, we can use sample weights or rely on threshold tuning, 
    # but let's compute scale_pos_weight explicitly.
    neg_count = (y_train == 0).sum()
    pos_count = (y_train == 1).sum()
    scale_pos_weight = neg_count / pos_count if pos_count > 0 else 1.0
    
    # Scikit-learn GradientBoostingClassifier doesn't have scale_pos_weight natively,
    # but we can pass sample weights or use a balanced algorithm. Alternatively, let's 
    # use class weights via subsampling / probability threshold tuning, or switch to 
    # HistGradientBoostingClassifier which supports class_weight if needed, 
    # or just use standard GBC with optimal threshold tuning via PR curve.
    
    model = GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, max_depth=4, random_state=42)
    
    pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', model)
    ])
    
    pipeline.fit(X_train, y_train)

    print("\n=== Step 6: Model Evaluation and Threshold Tuning ===")
    y_val_proba = pipeline.predict_proba(X_val)[:, 1]
    
    roc_auc = roc_auc_score(y_val, y_val_proba)
    pr_auc = average_precision_score(y_val, y_val_proba)
    
    print(f"Validation ROC-AUC: {roc_auc:.4f}")
    print(f"Validation PR-AUC:  {pr_auc:.4f}")
    
    # Find optimal threshold using Precision-Recall curve to maximize F1-score
    precision, recall, thresholds = precision_recall_curve(y_val, y_val_proba)
    f1_scores = 2 * (precision * recall) / (precision + recall + 1e-10)
    best_idx = np.argmax(f1_scores)
    best_threshold = thresholds[best_idx] if best_idx < len(thresholds) else 0.5
    best_f1 = f1_scores[best_idx]
    
    print(f"Optimal Decision Threshold (maximizing F1): {best_threshold:.4f}")
    print(f"Best F1-Score: {best_f1:.4f}")
    
    y_val_pred_custom = (y_val_proba >= best_threshold).astype(int)
    
    print("\nConfusion Matrix (at optimal threshold):")
    print(confusion_matrix(y_val, y_val_pred_custom))
    
    print("\nClassification Report:")
    print(classification_report(y_val, y_val_pred_custom))

if __name__ == '__main__':
    main()