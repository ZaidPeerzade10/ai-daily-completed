import sqlite3
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, average_precision_score, classification_report, f1_score, precision_recall_curve

def generate_synthetic_data(num_leads=2000, num_interactions=10000, seed=42):
    np.random.seed(seed)
    
    print("Generating synthetic leads and interaction logs...")
    
    # Generate leads
    lead_ids = [f"LEAD_{i:05d}" for i in range(num_leads)]
    signup_dates = pd.date_range(start="2023-01-01", end="2023-10-01", periods=num_leads)
    
    countries = np.random.choice(["USA", "UK", "Canada", "Germany", "France", "Other"], size=num_leads, p=[0.4, 0.2, 0.1, 0.1, 0.1, 0.1])
    company_sizes = np.random.choice(["Startup", "SMB", "Mid-Market", "Enterprise"], size=num_leads, p=[0.3, 0.4, 0.2, 0.1])
    budgets = np.random.exponential(scale=5000, size=num_leads) + 500
    
    # Introduce some missing values
    budgets[np.random.choice(num_leads, size=100, replace=False)] = np.nan
    countries[np.random.choice(num_leads, size=50, replace=False)] = None
    
    # Actual conversion dates (some NaT)
    # Let's assign conversion probability based on budget and company size
    conversion_prob = np.clip(budgets / 20000.0, 0.05, 0.8)
    converted_mask = np.random.rand(num_leads) < conversion_prob
    
    actual_conversion_dates = []
    for i, is_conv in enumerate(converted_mask):
        if is_conv:
            # Conversion happens within 1 to 120 days after signup
            conv_delta = np.random.randint(1, 120)
            actual_conversion_dates.append(signup_dates[i] + pd.Timedelta(days=int(conv_delta)))
        else:
            actual_conversion_dates.append(pd.NaT)
            
    leads_df = pd.DataFrame({
        "lead_id": lead_ids,
        "signup_date": signup_dates,
        "country": countries,
        "company_size": company_sizes,
        "budget": budgets,
        "_actual_conversion_date": actual_conversion_dates
    })
    
    # Generate interactions
    interaction_types = ["email_open", "email_click", "demo_request", "support_ticket", "pricing_view"]
    sampled_lead_ids = np.random.choice(lead_ids, size=num_interactions)
    
    interaction_rows = []
    for lid in sampled_lead_ids:
        lead_row = leads_df[leads_df["lead_id"] == lid].iloc[0]
        s_date = lead_row["signup_date"]
        # Interaction happens between signup and +150 days
        int_delta = np.random.randint(0, 150)
        int_date = s_date + pd.Timedelta(days=int(int_delta))
        itype = np.random.choice(interaction_types, p=[0.4, 0.2, 0.15, 0.1, 0.15])
        
        interaction_rows.append({
            "lead_id": lid,
            "interaction_date": int_date,
            "interaction_type": itype
        })
        
    interactions_df = pd.DataFrame(interaction_rows)
    
    return leads_df, interactions_df

def run_sql_feature_engineering(leads_df, interactions_df, cutoff_date_str):
    print(f"Executing SQL Feature Engineering with Cutoff Date: {cutoff_date_str}...")
    
    conn = sqlite3.connect(":memory:")
    leads_df.to_sql("leads", conn, index=False, dtype={"_actual_conversion_date": "TEXT", "signup_date": "TEXT"})
    interactions_df.to_sql("interactions", conn, index=False, dtype={"interaction_date": "TEXT"})
    
    query = f"""
    WITH cutoff AS (
        SELECT DATE('{cutoff_date_str}') as cutoff_dt
    ),
    historical_interactions AS (
        SELECT 
            i.lead_id,
            i.interaction_date,
            i.interaction_type,
            c.cutoff_dt,
            julianday(c.cutoff_dt) - julianday(i.interaction_date) as days_before_cutoff
        FROM interactions i
        CROSS JOIN cutoff c
        WHERE i.interaction_date <= c.cutoff_dt
    )
    SELECT 
        l.lead_id,
        l.country,
        l.company_size,
        l.budget,
        l.signup_date,
        l._actual_conversion_date,
        -- Interaction counts over previous 30, 60, 90 days
        SUM(CASE WHEN h.days_before_cutoff BETWEEN 0 AND 30 THEN 1 ELSE 0 END) as total_interactions_prev_30d,
        SUM(CASE WHEN h.days_before_cutoff BETWEEN 0 AND 60 THEN 1 ELSE 0 END) as total_interactions_prev_60d,
        SUM(CASE WHEN h.days_before_cutoff BETWEEN 0 AND 90 THEN 1 ELSE 0 END) as total_interactions_prev_90d,
        
        -- Demo requests
        SUM(CASE WHEN h.interaction_type = 'demo_request' AND h.days_before_cutoff BETWEEN 0 AND 30 THEN 1 ELSE 0 END) as demo_requests_prev_30d,
        SUM(CASE WHEN h.interaction_type = 'demo_request' AND h.days_before_cutoff BETWEEN 0 AND 60 THEN 1 ELSE 0 END) as demo_requests_prev_60d,
        
        -- Pricing views
        SUM(CASE WHEN h.interaction_type = 'pricing_view' AND h.days_before_cutoff BETWEEN 0 AND 30 THEN 1 ELSE 0 END) as pricing_views_prev_30d,
        SUM(CASE WHEN h.interaction_type = 'pricing_view' AND h.days_before_cutoff BETWEEN 0 AND 90 THEN 1 ELSE 0 END) as pricing_views_prev_90d,
        
        -- Support tickets
        SUM(CASE WHEN h.interaction_type = 'support_ticket' AND h.days_before_cutoff BETWEEN 0 AND 60 THEN 1 ELSE 0 END) as support_tickets_prev_60d
        
    FROM leads l
    CROSS JOIN cutoff c
    LEFT JOIN historical_interactions h ON l.lead_id = h.lead_id
    WHERE l.signup_date <= c.cutoff_dt
    GROUP BY l.lead_id
    """
    
    features_df = pd.read_sql_query(query, conn)
    conn.close()
    
    # Define target variable in Python using dates
    cutoff_dt = pd.to_datetime(cutoff_date_str)
    window_end_dt = cutoff_dt + pd.Timedelta(days=30)
    
    actual_conv = pd.to_datetime(features_df["_actual_conversion_date"])
    
    # Will convert if actual conversion date is strictly between cutoff_dt and window_end_dt
    features_df["will_convert_next_30d"] = (
        (actual_conv > cutoff_dt) & (actual_conv <= window_end_dt)
    ).astype(int)
    
    # Exclude leads who converted BEFORE the cutoff date (prevent leakage / valid historical population)
    # If a lead converted before cutoff, they are already customers, not active leads at cutoff.
    features_df = features_df[~(actual_conv <= cutoff_dt)].copy()
    
    return features_df

def main():
    # 1. Generate Synthetic Data
    leads_df, interactions_df = generate_synthetic_data(num_leads=3000, num_interactions=15000)
    
    GLOBAL_PREDICTION_CUTOFF_DATE = "2023-07-01"
    
    # 2. SQL Feature Engineering & Target Definition
    model_df = run_sql_feature_engineering(leads_df, interactions_df, GLOBAL_PREDICTION_CUTOFF_DATE)
    
    print(f"Dataset shape after SQL aggregation & cutoff filtering: {model_df.shape}")
    print(f"Target distribution:\n{model_df['will_convert_next_30d'].value_counts(normalize=True)}")
    
    # 3. Prepare Feature Matrix (X) and Target (y)
    drop_cols = ["lead_id", "signup_date", "_actual_conversion_date", "will_convert_next_30d"]
    X = model_df.drop(columns=[c for c in drop_cols if c in model_df.columns])
    y = model_df["will_convert_next_30d"]
    
    # Identify numeric and categorical columns
    numeric_features = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_features = X.select_dtypes(include=["object", "category"]).columns.tolist()
    
    print(f"Numeric features ({len(numeric_features)}): {numeric_features}")
    print(f"Categorical features ({len(categorical_features)}): {categorical_features}")
    
    # 4. Dataset Splitting
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # 5. Preprocessing Pipelines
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
    
    # 6. Model Training (Handling Class Imbalance via class_weight='balanced')
    classifiers = {
        "Logistic Regression": LogisticRegression(class_weight='balanced', max_iter=1000, random_state=42),
        "Random Forest": RandomForestClassifier(class_weight='balanced', n_estimators=100, random_state=42)
    }
    
    best_model = None
    best_score = -1.0
    best_name = ""
    
    print("\n--- Training and Evaluating Models ---")
    for name, clf in classifiers.items():
        pipeline = Pipeline(steps=[
            ('preprocessor', preprocessor),
            ('classifier', clf)
        ])
        
        pipeline.fit(X_train, y_train)
        
        # Predict probabilities
        y_pred_proba = pipeline.predict_proba(X_test)[:, 1]
        
        roc_auc = roc_auc_score(y_test, y_pred_proba)
        pr_auc = average_precision_score(y_test, y_pred_proba)
        
        print(f"Model: {name}")
        print(f"  ROC-AUC: {roc_auc:.4f}")
        print(f"  PR-AUC:  {pr_auc:.4f}")
        
        if pr_auc > best_score:
            best_score = pr_auc
            best_model = pipeline
            best_name = name

    print(f"\nBest Model selected based on PR-AUC: {best_name}")
    
    # 7. Threshold Optimization for Business Needs
    y_test_proba = best_model.predict_proba(X_test)[:, 1]
    precisions, recalls, thresholds = precision_recall_curve(y_test, y_test_proba)
    
    # Find threshold that maximizes F1-score
    f1_scores = 2 * (precisions * recalls) / (precisions + recalls + 1e-10)
    best_idx = np.argmax(f1_scores)
    optimal_threshold = thresholds[best_idx] if best_idx < len(thresholds) else 0.5
    
    print(f"\nOptimal Decision Threshold for F1: {optimal_threshold:.4f}")
    
    y_pred_custom = (y_test_proba >= optimal_threshold).astype(int)
    
    print("\nClassification Report at Optimal Threshold:")
    print(classification_report(y_test, y_pred_custom))
    print(f"Final Test PR-AUC: {average_precision_score(y_test, y_test_proba):.4f}")
    print(f"Final Test ROC-AUC: {roc_auc_score(y_test, y_test_proba):.4f}")

if __name__ == "__main__":
    main()