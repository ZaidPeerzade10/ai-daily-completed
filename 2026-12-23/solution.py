import sqlite3
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score, precision_recall_curve, auc, confusion_matrix

def main():
    np.random.seed(42)
    
    # 1. Define Global Parameters and Generate Synthetic Data
    GLOBAL_PREDICTION_CUTOFF_DATE = pd.to_datetime('2023-06-01')
    n_leads = 2000
    
    print("--- 1. Generating Synthetic Relational Datasets ---")
    
    lead_ids = [f"L_{i:04d}" for i in range(n_leads)]
    company_sizes = ['Startup', 'SMB', 'Mid-Market', 'Enterprise']
    industries = ['SaaS', 'FinTech', 'Healthcare', 'Retail', 'Manufacturing']
    countries = ['USA', 'UK', 'Canada', 'Germany', 'Australia']
    
    leads_data = {
        'lead_id': lead_ids,
        'company_size': np.random.choice(company_sizes, n_leads, p=[0.3, 0.4, 0.2, 0.1]),
        'industry': np.random.choice(industries, n_leads),
        'country': np.random.choice(countries, n_leads),
        'lead_score_initial': np.random.normal(50, 15, n_leads).clip(10, 100)
    }
    df_leads = pd.DataFrame(leads_data)
    
    # Generate interactions
    interaction_types = ['email_open', 'email_click', 'website_visit', 'demo_request', 'pricing_page_view']
    interactions = []
    
    for lead_id in lead_ids:
        # Number of interactions per lead
        n_inter = np.random.poisson(lam=5)
        for _ in range(n_inter):
            # Interactions span from 120 days before cutoff to 30 days after
            days_offset = np.random.randint(-120, 35)
            inter_date = GLOBAL_PREDICTION_CUTOFF_DATE + pd.Timedelta(days=int(days_offset))
            itype = np.random.choice(interaction_types, p=[0.4, 0.2, 0.2, 0.1, 0.1])
            interactions.append({
                'lead_id': lead_id,
                'interaction_date': inter_date.strftime('%Y-%m-%d %H:%M:%S'),
                'interaction_type': itype
            })
            
    df_interactions = pd.DataFrame(interactions)
    
    # Generate actual conversions
    # Let's say about 15% convert eventually
    converter_mask = np.random.rand(n_leads) < 0.15
    conversion_dates = []
    
    for i, is_conv in enumerate(converter_mask):
        if is_conv:
            # Conversion happens anywhere from 10 days before cutoff to 60 days after
            # (If it happened before cutoff, it's already a customer, but for target window, we check the 30d window post-cutoff)
            days_offset = np.random.randint(-30, 60)
            c_date = GLOBAL_PREDICTION_CUTOFF_DATE + pd.Timedelta(days=int(days_offset))
            conversion_dates.append(c_date.strftime('%Y-%m-%d'))
        else:
            conversion_dates.append(None)
            
    df_conversions = pd.DataFrame({
        'lead_id': lead_ids,
        '_actual_conversion_date': conversion_dates
    })
    
    # Load into SQLite database
    conn = sqlite3.connect(':memory:')
    df_leads.to_sql('leads', conn, index=False, if_exists='replace')
    df_interactions.to_sql('interactions', conn, index=False, if_exists='replace')
    df_conversions.to_sql('conversions', conn, index=False, if_exists='replace')
    
    print(f"Generated {n_leads} leads and {len(df_interactions)} interaction records.")

    # 2. Execute Time-Series Feature Engineering via SQL
    print("\n--- 2. Executing Time-Series Feature Engineering via SQL ---")
    
    cutoff_str = GLOBAL_PREDICTION_CUTOFF_DATE.strftime('%Y-%m-%d')
    
    sql_query = f"""
    SELECT 
        l.lead_id,
        l.company_size,
        l.industry,
        l.country,
        l.lead_score_initial,
        COALESCE(SUM(CASE WHEN i.interaction_type = 'email_open' AND julianday('{cutoff_str}') - julianday(i.interaction_date) <= 60 THEN 1 ELSE 0 END), 0) AS emails_opened_prev_60d,
        COALESCE(SUM(CASE WHEN i.interaction_type = 'demo_request' AND julianday('{cutoff_str}') - julianday(i.interaction_date) <= 60 THEN 1 ELSE 0 END), 0) AS demo_requests_prev_60d,
        COALESCE(SUM(CASE WHEN i.interaction_type = 'pricing_page_view' AND julianday('{cutoff_str}') - julianday(i.interaction_date) <= 30 THEN 1 ELSE 0 END), 0) AS pricing_views_prev_30d,
        COALESCE(COUNT(i.interaction_id), 0) AS total_interactions_all_time
    FROM leads l
    LEFT JOIN (
        SELECT rowid as interaction_id, lead_id, interaction_date, interaction_type 
        FROM interactions 
        WHERE interaction_date <= '{cutoff_str}'
    ) i ON l.lead_id = i.lead_id
    GROUP BY l.lead_id
    """
    
    df_features = pd.read_sql(sql_query, conn)
    
    # Merge conversion info back
    df_features = df_features.merge(df_conversions, on='lead_id')
    
    # 3. Construct the Binary Target Variable
    print("\n--- 3. Constructing Binary Target Variable ---")
    # Convert actual conversion date to datetime
    df_features['_actual_conversion_date'] = pd.to_datetime(df_features['_actual_conversion_date'])
    
    window_end_date = GLOBAL_PREDICTION_CUTOFF_DATE + pd.Timedelta(days=30)
    
    # will_convert_next_30d: 1 if conversion date is >= cutoff and < cutoff + 30 days
    df_features['will_convert_next_30d'] = (
        (df_features['_actual_conversion_date'] >= GLOBAL_PREDICTION_CUTOFF_DATE) & 
        (df_features['_actual_conversion_date'] < window_end_date)
    ).astype(int)
    
    print("Class distribution of target variable:")
    print(df_features['will_convert_next_30d'].value_counts(normalize=True))
    
    # Drop identifier and raw date columns for modeling
    X = df_features.drop(columns=['lead_id', '_actual_conversion_date', 'will_convert_next_30d'])
    y = df_features['will_convert_next_30d']
    
    # 4. Perform Exploratory Data Analysis and Train-Test Splitting
    print("\n--- 4. Train-Test Splitting ---")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )
    print(f"Training set shape: {X_train.shape}, Test set shape: {X_test.shape}")
    
    # 5. Execute Data Imputation and Feature Preprocessing
    print("\n--- 5. Setting up Preprocessing Pipeline ---")
    numeric_features = X_train.select_dtypes(include=['int64', 'float64']).columns.tolist()
    categorical_features = X_train.select_dtypes(include=['object', 'category']).columns.tolist()
    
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
    
    # 6. Train and Tune the Binary Classification Model
    print("\n--- 6. Training Imbalance-Aware Classification Model ---")
    # Using Logistic Regression with class_weight='balanced' to handle class imbalance
    model = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', LogisticRegression(class_weight='balanced', max_iter=1000, random_state=42))
    ])
    
    model.fit(X_train, y_train)
    
    # 7. Evaluate Model Performance Using Imbalance-Aware Metrics
    print("\n--- 7. Model Evaluation ---")
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    roc_auc = roc_auc_score(y_test, y_prob)
    precision, recall, _ = precision_recall_curve(y_test, y_prob)
    pr_auc = auc(recall, precision)
    
    print(f"ROC-AUC Score: {roc_auc:.4f}")
    print(f"PR-AUC Score: {pr_auc:.4f}")
    
    conn.close()

if __name__ == '__main__':
    main()