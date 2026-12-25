import sqlite3
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import classification_report, confusion_matrix, precision_recall_curve, auc, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import HistGradientBoostingClassifier


def generate_synthetic_data():
    np.random.seed(42)
    n_leads = 1000
    
    # 1. Generate Leads
    lead_ids = [f"LEAD_{i:04d}" for i in range(n_leads)]
    global_cutoff = pd.to_datetime("2023-06-01")
    
    countries = ["USA", "GBR", "CAN", "DEU", "FRA", np.nan]
    company_sizes = ["Startup", "SMB", "Mid-Market", "Enterprise", np.nan]
    
    lead_data = []
    for lead_id in lead_ids:
        country = np.random.choice(countries, p=[0.5, 0.2, 0.1, 0.1, 0.05, 0.05])
        company_size = np.random.choice(company_sizes, p=[0.3, 0.4, 0.2, 0.05, 0.05])
        budget = np.random.exponential(scale=50000) if np.random.rand() > 0.1 else np.nan
        
        # Conversion date logic
        # 15% convert eventually
        will_eventually_convert = np.random.rand() < 0.15
        if will_eventually_convert:
            # Conversion happens sometime between 2023-01-01 and 2023-07-01
            days_offset = np.random.randint(0, 180)
            conv_date = pd.to_datetime("2023-01-01") + pd.Timedelta(days=int(days_offset))
        else:
            conv_date = pd.NaT
            
        lead_data.append({
            "lead_id": lead_id,
            "country": country,
            "company_size": company_size,
            "budget": budget,
            "_actual_conversion_date": conv_date
        })
        
    df_leads = pd.DataFrame(lead_data)
    
    # 2. Generate Interactions
    interaction_types = ["email_open", "website_visit", "demo_request", "pricing_download"]
    interaction_data = []
    
    for lead_id in lead_ids:
        # Number of interactions per lead
        n_interactions = np.random.poisson(lam=5)
        for _ in range(n_interactions):
            itype = np.random.choice(interaction_types, p=[0.4, 0.4, 0.1, 0.1])
            # Interaction timestamp between 2023-01-01 and 2023-06-01
            days_offset = np.random.randint(0, 151)
            timestamp = pd.to_datetime("2023-01-01") + pd.Timedelta(days=int(days_offset), hours=int(np.random.randint(0, 24)))
            
            interaction_data.append({
                "lead_id": lead_id,
                "interaction_type": itype,
                "timestamp": timestamp
            })
            
    df_interactions = pd.DataFrame(interaction_data)
    return df_leads, df_interactions, global_cutoff


def extract_features_via_sql(df_leads, df_interactions, global_cutoff):
    conn = sqlite3.connect(":memory:")
    df_leads.to_sql("leads", conn, index=False, if_exists="replace")
    df_interactions.to_sql("interactions", conn, index=False, if_exists="replace")
    
    cutoff_str = global_cutoff.strftime("%Y-%m-%d %H:%M:%S")
    
    query = f"""
    WITH filtered_interactions AS (
        SELECT lead_id, interaction_type, timestamp
        FROM interactions
        WHERE timestamp <= '{cutoff_str}'
    ),
    agg_interactions AS (
        SELECT 
            lead_id,
            COUNT(*) AS total_interactions_prev,
            SUM(CASE WHEN interaction_type = 'demo_request' THEN 1 ELSE 0 END) AS num_demo_requests_prev,
            SUM(CASE WHEN interaction_type = 'pricing_download' THEN 1 ELSE 0 END) AS num_pricing_downloads_prev,
            SUM(CASE WHEN interaction_type = 'email_open' THEN 1 ELSE 0 END) AS num_email_opens_prev,
            SUM(CASE WHEN interaction_type = 'website_visit' THEN 1 ELSE 0 END) AS num_website_visits_prev,
            MAX(CASE WHEN interaction_type = 'demo_request' THEN julianday('{cutoff_str}') - julianday(timestamp) ELSE NULL END) AS days_since_last_demo
        FROM filtered_interactions
        GROUP BY lead_id
    )
    SELECT 
        l.lead_id,
        l.country,
        l.company_size,
        l.budget,
        l._actual_conversion_date,
        COALESCE(a.total_interactions_prev, 0) AS total_interactions_prev,
        COALESCE(a.num_demo_requests_prev, 0) AS num_demo_requests_prev,
        COALESCE(a.num_pricing_downloads_prev, 0) AS num_pricing_downloads_prev,
        COALESCE(a.num_email_opens_prev, 0) AS num_email_opens_prev,
        COALESCE(a.num_website_visits_prev, 0) AS num_website_visits_prev,
        COALESCE(a.days_since_last_demo, 999.0) AS days_since_last_demo
    FROM leads l
    LEFT JOIN agg_interactions a ON l.lead_id = a.lead_id
    """
    
    df_features = pd.read_sql(query, conn)
    conn.close()
    
    # Convert _actual_conversion_date back to datetime
    df_features["_actual_conversion_date"] = pd.to_datetime(df_features["_actual_conversion_date"])
    return df_features


def construct_target(df_features, global_cutoff):
    cutoff_plus_30 = global_cutoff + pd.Timedelta(days=30)
    
    # Target: converts strictly after global_cutoff and on or before cutoff_plus_30
    conditions = (
        (df_features["_actual_conversion_date"] > global_cutoff) & 
        (df_features["_actual_conversion_date"] <= cutoff_plus_30)
    )
    df_features["will_convert_next_30d"] = conditions.astype(int)
    return df_features


def main():
    print("1. Generating synthetic data...")
    df_leads, df_interactions, global_cutoff = generate_synthetic_data()
    
    print("2. Extracting time-series features via SQLite...")
    df_features = extract_features_via_sql(df_leads, df_interactions, global_cutoff)
    
    print("3. Constructing binary target variable...")
    df_model = construct_target(df_features, global_cutoff)
    
    print(f"Dataset shape: {df_model.shape}")
    print(f"Target distribution:\n{df_model['will_convert_next_30d'].value_counts(normalize=True)}")
    
    # Separate features and target
    drop_cols = ["lead_id", "_actual_conversion_date", "will_convert_next_30d"]
    X = df_model.drop(columns=drop_cols)
    y = df_model["will_convert_next_30d"]
    
    numeric_features = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
    categorical_features = X.select_dtypes(include=["object", "category"]).columns.tolist()
    
    print(f"Numeric features: {numeric_features}")
    print(f"Categorical features: {categorical_features}")
    
    print("4. Setting up preprocessing pipeline...")
    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    
    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])
    
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features)
        ]
    )
    
    print("5. Splitting data into stratified train/test sets...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print("6. Training HistGradientBoostingClassifier...")
    # HistGradientBoosting handles class weights automatically via class_weight='balanced' or we can just train natively
    model = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", HistGradientBoostingClassifier(random_state=42, class_weight="balanced"))
    ])
    
    model.fit(X_train, y_train)
    
    print("7. Evaluating model performance...")
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    
    roc_auc = roc_auc_score(y_test, y_proba)
    precision, recall, _ = precision_recall_curve(y_test, y_proba)
    pr_auc = auc(recall, precision)
    
    print(f"\n--- Evaluation Metrics ---")
    print(f"ROC-AUC: {roc_auc:.4f}")
    print(f"PR-AUC:  {pr_auc:.4f}")
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, zero_division=0))


if __name__ == "__main__":
    main()