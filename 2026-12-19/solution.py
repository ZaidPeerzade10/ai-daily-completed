import sqlite3
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import classification_report, f1_score, precision_recall_curve, auc, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import HistGradientBoostingClassifier

def main():
    # 1. Define Global Parameters and Establish SQLite Database Setup
    GLOBAL_PREDICTION_CUTOFF_DATE = pd.to_datetime('2023-06-01')
    print(f"Global Prediction Cutoff Date: {GLOBAL_PREDICTION_CUTOFF_DATE.date()}")

    conn = sqlite3.connect(':memory:')
    cursor = conn.cursor()

    # Create tables
    cursor.execute('''
        CREATE TABLE leads (
            lead_id TEXT PRIMARY KEY,
            signup_date TEXT,
            country TEXT,
            source TEXT
        )
    ''')

    cursor.execute('''
        CREATE TABLE companies (
            company_id TEXT PRIMARY KEY,
            lead_id TEXT,
            industry TEXT,
            company_size TEXT,
            annual_revenue REAL
        )
    ''')

    cursor.execute('''
        CREATE TABLE interactions (
            interaction_id TEXT PRIMARY KEY,
            lead_id TEXT,
            interaction_date TEXT,
            interaction_type TEXT
        )
    ''')

    # 2. Generate Synthetic Relational Data
    np.random.seed(42)
    n_leads = 2500

    countries = ['USA', 'UK', 'Germany', 'Canada', 'France', 'Australia', None]
    sources = ['Google Ads', 'Organic Search', 'LinkedIn', 'Referral', 'Email Campaign']
    industries = ['SaaS', 'FinTech', 'Healthcare', 'Retail', 'Manufacturing', None]
    company_sizes = ['1-50', '51-200', '201-1000', '1000+', None]
    interaction_types = ['email_open', 'email_click', 'whitepaper_download', 'demo_request', 'pricing_page_visit']

    leads_data = []
    companies_data = []
    interactions_data = []

    for i in range(n_leads):
        lead_id = f'LEAD_{i:04d}'
        signup_dt = GLOBAL_PREDICTION_CUTOFF_DATE - pd.to_timedelta(np.random.randint(1, 365), unit='D')
        signup_date = signup_dt.strftime('%Y-%m-%d')
        country = np.random.choice(countries, p=[0.4, 0.2, 0.1, 0.1, 0.1, 0.05, 0.05])
        source = np.random.choice(sources)

        leads_data.append((lead_id, signup_date, country, source))

        # Company attributes
        company_id = f'COMP_{i:04d}'
        industry = np.random.choice(industries, p=[0.3, 0.2, 0.15, 0.15, 0.1, 0.1])
        company_size = np.random.choice(company_sizes, p=[0.3, 0.3, 0.2, 0.1, 0.1])
        annual_revenue = np.exp(np.random.normal(12, 1.5)) if np.random.rand() > 0.1 else None
        if annual_revenue is not None:
            annual_revenue = round(annual_revenue, 2)

        companies_data.append((company_id, lead_id, industry, company_size, annual_revenue))

        # Interactions
        n_interactions = np.random.poisson(8)
        for j in range(n_interactions):
            interaction_id = f'INT_{i:04d}_{j:03d}'
            # Interactions can happen before or after cutoff, but we only aggregate history up to cutoff
            days_offset = np.random.randint(-300, 60)
            int_dt = GLOBAL_PREDICTION_CUTOFF_DATE + pd.to_timedelta(days_offset, unit='D')
            interaction_date = int_dt.strftime('%Y-%m-%d %H:%M:%S')
            interaction_type = np.random.choice(interaction_types, p=[0.4, 0.2, 0.15, 0.1, 0.15])

            interactions_data.append((interaction_id, lead_id, interaction_date, interaction_type))

    cursor.executemany('INSERT INTO leads VALUES (?, ?, ?, ?)', leads_data)
    cursor.executemany('INSERT INTO companies VALUES (?, ?, ?, ?, ?)', companies_data)
    cursor.executemany('INSERT INTO interactions VALUES (?, ?, ?, ?)', interactions_data)
    conn.commit()

    # Generate actual conversions for target construction
    # Conversion happens between cutoff and cutoff + 30 days for some leads
    conversion_records = []
    for lead_id, signup_date, _, _ in leads_data:
        # Determine conversion status based on some hidden logic
        if np.random.rand() < 0.18:
            conv_days = np.random.randint(0, 30)
            conv_dt = GLOBAL_PREDICTION_CUTOFF_DATE + pd.to_timedelta(conv_days, unit='D')
            conversion_records.append((lead_id, conv_dt.strftime('%Y-%m-%d')))
        else:
            conversion_records.append((lead_id, None))

    df_conversions = pd.DataFrame(conversion_records, columns=['lead_id', '_actual_conversion_date'])

    # 3. Engineer Time-Series Features via SQL
    cutoff_str = GLOBAL_PREDICTION_CUTOFF_DATE.strftime('%Y-%m-%d')
    
    query = f"""
    SELECT 
        l.lead_id,
        l.country,
        l.source,
        c.industry,
        c.company_size,
        c.annual_revenue,
        julianday('{cutoff_str}') - julianday(l.signup_date) AS lead_age_days,
        SUM(CASE WHEN i.interaction_date <= '{cutoff_str}' THEN 1 ELSE 0 END) AS total_interactions_prev,
        SUM(CASE WHEN i.interaction_date <= '{cutoff_str}' AND julianday('{cutoff_str}') - julianday(i.interaction_date) <= 60 THEN 1 ELSE 0 END) AS interactions_prev_60d,
        SUM(CASE WHEN i.interaction_date <= '{cutoff_str}' AND i.interaction_type = 'demo_request' THEN 1 ELSE 0 END) AS total_demo_requests,
        SUM(CASE WHEN i.interaction_date <= '{cutoff_str}' AND i.interaction_type = 'demo_request' AND julianday('{cutoff_str}') - julianday(i.interaction_date) <= 60 THEN 1 ELSE 0 END) AS demo_requests_prev_60d,
        SUM(CASE WHEN i.interaction_date <= '{cutoff_str}' AND i.interaction_type = 'pricing_page_visit' THEN 1 ELSE 0 END) AS total_pricing_visits,
        SUM(CASE WHEN i.interaction_date <= '{cutoff_str}' AND i.interaction_type = 'pricing_page_visit' AND julianday('{cutoff_str}') - julianday(i.interaction_date) <= 30 THEN 1 ELSE 0 END) AS pricing_visits_prev_30d
    FROM leads l
    LEFT JOIN companies c ON l.lead_id = c.lead_id
    LEFT JOIN interactions i ON l.lead_id = i.lead_id
    GROUP BY l.lead_id
    """

    df_features = pd.read_sql(query, conn)
    conn.close()

    # 4. Construct the Binary Target Variable
    df_features = df_features.merge(df_conversions, on='lead_id', how='left')
    df_features['_actual_conversion_date'] = pd.to_datetime(df_features['_actual_conversion_date'])

    # Target: converts strictly within 30 days after GLOBAL_PREDICTION_CUTOFF_DATE
    end_window = GLOBAL_PREDICTION_CUTOFF_DATE + pd.Timedelta(days=30)
    df_features['will_convert_next_30d'] = (
        (df_features['_actual_conversion_date'] >= GLOBAL_PREDICTION_CUTOFF_DATE) & 
        (df_features['_actual_conversion_date'] <= end_window)
    ).astype(int)

    print(f"\nDataset Shape: {df_features.shape}")
    print(f"Class Distribution:\n{df_features['will_convert_next_30d'].value_counts(normalize=True)}")

    # 5. Exploratory Data Analysis & Data Preparation
    features_to_drop = ['lead_id', '_actual_conversion_date', 'will_convert_next_30d']
    X = df_features.drop(columns=features_to_drop)
    y = df_features['will_convert_next_30d']

    categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()
    numerical_cols = X.select_dtypes(include=['int64', 'float64']).columns.tolist()

    print(f"\nNumerical Features ({len(numerical_cols)}): {numerical_cols}")
    print(f"Categorical Features ({len(categorical_cols)}): {categorical_cols}")

    # Train/Test Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # 6. Execute Feature Preprocessing and Transformation
    numerical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='constant', fill_value='MISSING')),
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numerical_transformer, numerical_cols),
            ('cat', categorical_transformer, categorical_cols)
        ]
    )

    # 7. Train and Validate the Binary Classification Model
    # Using HistGradientBoostingClassifier which handles missing values well and is robust
    model = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', HistGradientBoostingClassifier(random_state=42, class_weight='balanced'))
    ])

    print("\nTraining HistGradientBoostingClassifier...")
    model.fit(X_train, y_train)

    # 8. Evaluate Model Performance
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    y_pred = model.predict(X_test)

    roc_auc = roc_auc_score(y_test, y_pred_proba)
    precision, recall, _ = precision_recall_curve(y_test, y_pred_proba)
    pr_auc = auc(recall, precision)
    f1 = f1_score(y_test, y_pred)

    print("\n--- Model Evaluation Metrics ---")
    print(f"ROC-AUC: {roc_auc:.4f}")
    print(f"PR-AUC:  {pr_auc:.4f}")
    print(f"F1-Score: {f1:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

if __name__ == '__main__':
    main()