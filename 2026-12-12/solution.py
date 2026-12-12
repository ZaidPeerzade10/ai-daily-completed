import sqlite3
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import classification_report, roc_auc_score, average_precision_score, confusion_matrix

def generate_synthetic_data(conn):
    np.random.seed(42)
    n_leads = 2000
    n_interactions = 10000

    cursor = conn.cursor()
    cursor.executescript("""
        CREATE TABLE leads (
            lead_id INTEGER PRIMARY KEY,
            signup_date TEXT,
            demographic_score REAL,
            company_size INTEGER,
            industry TEXT,
            _actual_conversion_date TEXT
        );

        CREATE TABLE interactions (
            interaction_id INTEGER PRIMARY KEY,
            lead_id INTEGER,
            interaction_date TEXT,
            interaction_type TEXT,
            FOREIGN KEY(lead_id) REFERENCES leads(lead_id)
        );
    """)

    start_date = pd.to_datetime('2023-01-01')
    
    industries = ['SaaS', 'Fintech', 'Healthcare', 'Retail', 'Manufacturing']
    interaction_types = ['demo_request', 'email_open', 'pricing_page_view', 'support_ticket']

    lead_rows = []
    for i in range(1, n_leads + 1):
        signup_dt = start_date + pd.Timedelta(days=int(np.random.randint(0, 150)))
        demo_score = float(np.random.beta(2, 5))
        comp_size = int(np.random.choice([10, 50, 200, 500, 1000, 5000], p=[0.3, 0.3, 0.2, 0.1, 0.05, 0.05]))
        ind = str(np.random.choice(industries))

        # Convert roughly 20% of leads
        will_conv = np.random.rand() < 0.2
        if will_conv:
            conv_delay = int(np.random.exponential(scale=30) + 1)
            conv_dt = signup_dt + pd.Timedelta(days=conv_delay)
            conv_str = conv_dt.strftime('%Y-%m-%d')
        else:
            conv_str = None

        lead_rows.append((i, signup_date.strftime('%Y-%m-%d') if False else signup_dt.strftime('%Y-%m-%d'), demo_score, comp_size, ind, conv_str))

    cursor.executemany("INSERT INTO leads VALUES (?, ?, ?, ?, ?, ?)", lead_rows)

    interaction_rows = []
    for j in range(1, n_interactions + 1):
        l_id = int(np.random.randint(1, n_leads + 1))
        # Fetch lead signup date to generate interactions after signup
        cursor.execute("SELECT signup_date, _actual_conversion_date FROM leads WHERE lead_id = ?", (l_id,))
        res = cursor.fetchone()
        s_dt = pd.to_datetime(res[0])
        c_dt = pd.to_datetime(res[1]) if res[1] else s_dt + pd.Timedelta(days=200)

        # Interaction happens between signup and min(conversion, max_date)
        max_limit = min(c_dt, pd.to_datetime('2023-09-30'))
        delta_days = (max_limit - s_dt).days
        if delta_days > 0:
            int_day = int(np.random.randint(0, delta_days + 1))
            int_dt = s_dt + pd.Timedelta(days=int_day)
        else:
            int_dt = s_dt

        i_type = str(np.random.choice(interaction_types, p=[0.1, 0.5, 0.3, 0.1]))
        interaction_rows.append((j, l_id, int_dt.strftime('%Y-%m-%d'), i_type))

    cursor.executemany("INSERT INTO interactions VALUES (?, ?, ?, ?)", interaction_rows)
    conn.commit()

def main():
    conn = sqlite3.connect(':memory:')
    generate_synthetic_data(conn)

    GLOBAL_PREDICTION_CUTOFF_DATE = '2023-06-01'
    print(f"Global Prediction Cutoff Date: {GLOBAL_PREDICTION_CUTOFF_DATE}")

    query = f"""
    WITH base_leads AS (
        SELECT 
            lead_id,
            signup_date,
            demographic_score,
            company_size,
            industry,
            _actual_conversion_date,
            CASE 
                WHEN _actual_conversion_date IS NOT NULL 
                     AND julianday(_actual_conversion_date) > julianday('{GLOBAL_PREDICTION_CUTOFF_DATE}')
                     AND julianday(_actual_conversion_date) <= julianday('{GLOBAL_PREDICTION_CUTOFF_DATE}') + 30 
                THEN 1 
                ELSE 0 
            END AS will_convert_next_30d
        FROM leads
        WHERE julianday(signup_date) <= julianday('{GLOBAL_PREDICTION_CUTOFF_DATE}')
    ),
    historical_interactions AS (
        SELECT 
            l.lead_id,
            SUM(CASE WHEN i.interaction_type = 'demo_request' 
                      AND julianday(i.interaction_date) >= julianday('{GLOBAL_PREDICTION_CUTOFF_DATE}') - 60
                      AND julianday(i.interaction_date) <= julianday('{GLOBAL_PREDICTION_CUTOFF_DATE}') THEN 1 ELSE 0 END) as num_demo_requests_prev_60d,
            SUM(CASE WHEN i.interaction_type = 'email_open' 
                      AND julianday(i.interaction_date) >= julianday('{GLOBAL_PREDICTION_CUTOFF_DATE}') - 30
                      AND julianday(i.interaction_date) <= julianday('{GLOBAL_PREDICTION_CUTOFF_DATE}') THEN 1 ELSE 0 END) as num_email_opens_prev_30d,
            SUM(CASE WHEN i.interaction_type = 'pricing_page_view' 
                      AND julianday(i.interaction_date) >= julianday('{GLOBAL_PREDICTION_CUTOFF_DATE}') - 30
                      AND julianday(i.interaction_date) <= julianday('{GLOBAL_PREDICTION_CUTOFF_DATE}') THEN 1 ELSE 0 END) as num_pricing_views_prev_30d,
            COUNT(i.interaction_id) as total_interactions_all_time
        FROM base_leads l
        LEFT JOIN interactions i ON l.lead_id = i.lead_id 
             AND julianday(i.interaction_date) <= julianday('{GLOBAL_PREDICTION_CUTOFF_DATE}')
        GROUP BY l.lead_id
    )
    SELECT 
        b.lead_id,
        b.demographic_score,
        b.company_size,
        b.industry,
        COALESCE(h.num_demo_requests_prev_60d, 0) AS num_demo_requests_prev_60d,
        COALESCE(h.num_email_opens_prev_30d, 0) AS num_email_opens_prev_30d,
        COALESCE(h.num_pricing_views_prev_30d, 0) AS num_pricing_views_prev_30d,
        COALESCE(h.total_interactions_all_time, 0) AS total_interactions_all_time,
        b.will_convert_next_30d
    FROM base_leads b
    LEFT JOIN historical_interactions h ON b.lead_id = h.lead_id;
    """

    df = pd.read_sql(query, conn)
    conn.close()

    print(f"\nDataset Extracted. Shape: {df.shape}")
    print("Target Distribution:")
    print(df['will_convert_next_30d'].value_counts(normalize=True))

    # Features and Target
    X = df.drop(columns=['lead_id', 'will_convert_next_30d'])
    y = df['will_convert_next_30d']

    numeric_features = ['demographic_score', 'company_size', 'num_demo_requests_prev_60d', 
                        'num_email_opens_prev_30d', 'num_pricing_views_prev_30d', 'total_interactions_all_time']
    categorical_features = ['industry']

    # Train/Validation/Test Split with Stratification
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print(f"\nTraining set shape: {X_train.shape}, Test set shape: {X_test.shape}")

    # Preprocessing Pipeline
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

    # Model Pipeline with class weight handling for imbalance
    # HistGradientBoostingClassifier supports class_weight='balanced'
    clf = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', HistGradientBoostingClassifier(
            class_weight='balanced',
            random_state=42
        ))
    ])

    print("\nTraining Model...")
    clf.fit(X_train, y_train)

    print("\nEvaluating Model on Test Set:")
    y_pred = clf.predict(X_test)
    y_prob = clf.predict_proba(X_test)[:, 1]

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    roc_auc = roc_auc_score(y_test, y_prob)
    pr_auc = average_precision_score(y_test, y_prob)

    print(f"ROC-AUC Score: {roc_auc:.4f}")
    print(f"PR-AUC Score (Imbalance-Aware): {pr_auc:.4f}")

if __name__ == '__main__':
    main()