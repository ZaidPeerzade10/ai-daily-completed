import sqlite3
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    precision_score, recall_score, f1_score, roc_auc_score, 
    average_precision_score, precision_recall_curve
)

def generate_synthetic_data(num_leads=2000, num_interactions=10000, random_state=42):
    np.random.seed(random_state)
    
    # 1. Lead Demographics & Attributes
    lead_ids = [f"LEAD_{i:05d}" for i in range(num_leads)]
    countries = np.random.choice(['USA', 'UK', 'Germany', 'Canada', 'France', 'India'], size=num_leads, p=[0.4, 0.2, 0.1, 0.1, 0.1, 0.1])
    company_sizes = np.random.choice(['Startup', 'SMB', 'Mid-Market', 'Enterprise'], size=num_leads, p=[0.3, 0.4, 0.2, 0.1])
    channels = np.random.choice(['Organic', 'Paid Search', 'Referral', 'Social', 'Direct'], size=num_leads)
    
    # Creation dates spanning 1 year
    start_date = pd.to_datetime('2023-01-01')
    creation_days = np.random.randint(0, 300, size=num_leads)
    created_at = [start_date + pd.Timedelta(days=int(d)) for d in creation_days]
    
    # Conversion dates (some NaT for non-converters)
    # Let's say ~20% convert eventually
    conversion_offsets = np.random.exponential(scale=45, size=num_leads)
    will_actually_convert = np.random.rand(num_leads) < 0.25
    
    actual_conversion_dates = []
    for i in range(num_leads):
        if will_actually_convert[i]:
            conv_date = created_at[i] + pd.Timedelta(days=int(conversion_offsets[i]))
            actual_conversion_dates.append(conv_date)
        else:
            actual_conversion_dates.append(pd.NaT)
            
    leads_df = pd.DataFrame({
        'lead_id': lead_ids,
        'country': countries,
        'company_size': company_sizes,
        'acquisition_channel': channels,
        'created_at': created_at,
        '_actual_conversion_date': actual_conversion_dates
    })
    
    # 2. Interaction Logs
    interaction_lead_ids = np.random.choice(lead_ids, size=num_interactions)
    interaction_types = np.random.choice(['email_open', 'demo_request', 'support_ticket', 'pricing_page_view'], size=num_interactions, p=[0.5, 0.1, 0.1, 0.3])
    
    interaction_timestamps = []
    for l_id in interaction_lead_ids:
        lead_row = leads_df[leads_df['lead_id'] == l_id].iloc[0]
        l_created = lead_row['created_at']
        # Interactions happen after creation up to 350 days later
        offset = np.random.randint(0, 350)
        interaction_timestamps.append(l_created + pd.Timedelta(days=int(offset)))
        
    interactions_df = pd.DataFrame({
        'lead_id': interaction_lead_ids,
        'interaction_type': interaction_types,
        'timestamp': interaction_timestamps
    })
    
    return leads_df, interactions_df

def main():
    print("--- 1. Generating Synthetic Dataset & Setting Prediction Horizon ---")
    leads_df, interactions_df = generate_synthetic_data(num_leads=3000, num_interactions=15000)
    
    GLOBAL_PREDICTION_CUTOFF_DATE = pd.to_datetime('2023-10-01')
    print(f"Global Prediction Cutoff Date: {GLOBAL_PREDICTION_CUTOFF_DATE.strftime('%Y-%m-%d')}")
    
    # Filter leads created before cutoff date
    leads_df = leads_df[leads_df['created_at'] <= GLOBAL_PREDICTION_CUTOFF_DATE].copy()
    
    # Define binary target: converted within 30 days AFTER the cutoff date
    # i.e., _actual_conversion_date is NOT NULL and <= cutoff + 30 days
    horizon_end_date = GLOBAL_PREDICTION_CUTOFF_DATE + pd.Timedelta(days=30)
    
    def compute_target(row):
        conv_date = row['_actual_conversion_date']
        if pd.isna(conv_date):
            return 0
        if GLOBAL_PREDICTION_CUTOFF_DATE < conv_date <= horizon_end_date:
            return 1
        return 0

    leads_df['will_convert_next_30d'] = leads_df.apply(compute_target, axis=1)
    print(f"Target Distribution:\n{leads_df['will_convert_next_30d'].value_counts(normalize=True)}")

    print("\n--- 2. Time-Series Feature Engineering via SQL ---")
    # Load into SQLite in-memory database
    conn = sqlite3.connect(':memory:')
    leads_df.to_sql('leads', conn, index=False, if_exists='replace')
    interactions_df.to_sql('interactions', conn, index=False, if_exists='replace')
    
    cutoff_str = GLOBAL_PREDICTION_CUTOFF_DATE.strftime('%Y-%m-%d %H:%M:%S')
    
    sql_query = f"""
    SELECT 
        l.lead_id,
        l.country,
        l.company_size,
        l.acquisition_channel,
        l.will_convert_next_30d,
        -- Static demographic derived features
        julianday('{cutoff_str}') - julianday(l.created_at) AS lead_age_days,
        
        -- Interaction features up to cutoff date using conditional aggregation
        COUNT(i.interaction_type) AS total_interactions_all_time,
        
        SUM(CASE WHEN i.interaction_type = 'email_open' 
                  AND julianday('{cutoff_str}') - julianday(i.timestamp) <= 30 
                 THEN 1 ELSE 0 END) AS email_opens_prev_30d,
                 
        SUM(CASE WHEN i.interaction_type = 'demo_request' 
                  AND julianday('{cutoff_str}') - julianday(i.timestamp) <= 60 
                 THEN 1 ELSE 0 END) AS demo_requests_prev_60d,
                 
        SUM(CASE WHEN i.interaction_type = 'pricing_page_view' 
                  AND julianday('{cutoff_str}') - julianday(i.timestamp) <= 30 
                 THEN 1 ELSE 0 END) AS pricing_views_prev_30d,
                 
        SUM(CASE WHEN i.interaction_type = 'support_ticket' 
                  AND julianday('{cutoff_str}') - julianday(i.timestamp) <= 90 
                 THEN 1 ELSE 0 END) AS support_tickets_prev_90d
                 
    FROM leads l
    LEFT JOIN interactions i ON l.lead_id = i.lead_id AND i.timestamp <= '{cutoff_str}'
    GROUP BY l.lead_id
    """
    
    engineered_df = pd.read_sql(sql_query, conn)
    conn.close()
    
    # Introduce intentional missing values to test imputation strategy
    np.random.seed(42)
    mask = np.random.rand(*engineered_df[['email_opens_prev_30d']].shape) < 0.05
    engineered_df.loc[mask[:, 0], 'email_opens_prev_30d'] = np.nan
    
    print(f"Engineered dataset shape: {engineered_df.shape}")
    print("Missing values per column:\n", engineered_df.isnull().sum())

    print("\n--- 3. & 4. Data Preprocessing, Imputation, Encoding & Scaling ---")
    X = engineered_df.drop(columns=['lead_id', 'will_convert_next_30d'])
    y = engineered_df['will_convert_next_30d']
    
    numeric_features = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
    categorical_features = X.select_dtypes(include=['object', 'category']).columns.tolist()
    
    print(f"Numerical features: {numeric_features}")
    print(f"Categorical features: {categorical_features}")
    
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

    print("\n--- 5. Train-Test Split & Class Imbalance Mitigation ---")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )
    print(f"Training set shape: {X_train.shape}, Positive class proportion: {y_train.mean():.4f}")
    print(f"Test set shape: {X_test.shape}, Positive class proportion: {y_test.mean():.4f}")

    print("\n--- 6. Model Training ---")
    # Using class_weight='balanced' to handle severe class imbalance natively
    models = {
        'Logistic Regression': Pipeline(steps=[
            ('preprocessor', preprocessor),
            ('classifier', LogisticRegression(class_weight='balanced', random_state=42))
        ]),
        'Random Forest': Pipeline(steps=[
            ('preprocessor', preprocessor),
            ('classifier', RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=42, max_depth=6))
        ])
    }
    
    trained_models = {}
    for name, model in models.items():
        print(f"Training {name}...")
        model.fit(X_train, y_train)
        trained_models[name] = model

    print("\n--- 7. Model Evaluation & Threshold Optimization ---")
    for name, model in trained_models.items():
        print(f"\nEvaluating {name}:")
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        
        roc_auc = roc_auc_score(y_test, y_pred_proba)
        pr_auc = average_precision_score(y_test, y_pred_proba)
        print(f"  ROC-AUC: {roc_auc:.4f}")
        print(f"  PR-AUC : {pr_auc:.4f}")
        
        # Optimize threshold using Precision-Recall curve to balance False Positives / False Negatives
        precisions, recalls, thresholds = precision_recall_curve(y_test, y_pred_proba)
        # Find threshold that maximizes F1-score
        f1_scores = 2 * (precisions * recalls) / (precisions + recalls + 1e-10)
        best_idx = np.argmax(f1_scores)
        best_threshold = thresholds[best_idx] if best_idx < len(thresholds) else 0.5
        best_f1 = f1_scores[best_idx]
        
        y_pred_custom = (y_pred_proba >= best_threshold).astype(int)
        print(f"  Optimal Threshold: {best_threshold:.4f}")
        print(f"  Precision (at optimal threshold): {precision_score(y_test, y_pred_custom, zero_division=0):.4f}")
        print(f"  Recall    (at optimal threshold): {recall_score(y_test, y_pred_custom, zero_division=0):.4f}")
        print(f"  F1-Score  (at optimal threshold): {best_f1:.4f}")

    print("\nPipeline execution completed successfully.")

if __name__ == '__main__':
    main()