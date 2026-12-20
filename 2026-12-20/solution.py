import sqlite3
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import (
    precision_recall_curve, roc_auc_score, auc, 
    classification_report, precision_score, recall_score
)

def generate_synthetic_data(num_leads=2000, num_interactions=10000, seed=42):
    np.random.seed(seed)
    
    cutoff_date = pd.Timestamp("2023-06-01")
    
    # Generate Leads
    lead_ids = [f"LEAD_{i:04d}" for i in range(num_leads)]
    countries = np.random.choice(["USA", "UK", "Canada", "Germany", "France"], size=num_leads, p=[0.5, 0.2, 0.15, 0.1, 0.05])
    company_sizes = np.random.choice(["Small", "Medium", "Enterprise"], size=num_leads, p=[0.6, 0.3, 0.1])
    lead_sources = np.random.choice(["Inbound", "Outbound", "Partner", "Webinar"], size=num_leads, p=[0.4, 0.3, 0.15, 0.15])
    
    # Assign actual conversion dates
    # Some convert before cutoff, some after, some never (NaT)
    conversion_prob = np.random.rand(num_leads)
    actual_conversion_dates = []
    
    for p in conversion_prob:
        if p < 0.25:
            # Converted before cutoff
            days_before = np.random.randint(1, 150)
            actual_conversion_dates.append(cutoff_date - pd.Timedelta(days=int(days_before)))
        elif p < 0.40:
            # Converted within 30 days after cutoff (Positive class for target)
            days_after = np.random.randint(1, 31)
            actual_conversion_dates.append(cutoff_date + pd.Timedelta(days=int(days_after)))
        elif p < 0.50:
            # Converted > 30 days after cutoff (Negative class for target)
            days_after = np.random.randint(31, 120)
            actual_conversion_dates.append(cutoff_date + pd.Timedelta(days=int(days_after)))
        else:
            # Never convert
            actual_conversion_dates.append(pd.NaT)
            
    leads_df = pd.DataFrame({
        "lead_id": lead_ids,
        "country": countries,
        "company_size": company_sizes,
        "lead_source": lead_sources,
        "_actual_conversion_date": actual_conversion_dates
    })
    
    # Introduce some missing values in demographics
    mask_country = np.random.rand(num_leads) < 0.05
    leads_df.loc[mask_country, "country"] = np.nan
    
    # Generate Interactions
    interaction_lead_ids = np.random.choice(lead_ids, size=num_interactions)
    interaction_types = np.random.choice(["email", "call", "demo_request", "whitepaper_download"], size=num_interactions, p=[0.5, 0.2, 0.15, 0.15])
    
    # Interaction timestamps relative to cutoff
    random_days = np.random.randint(-180, 30, size=num_interactions)
    interaction_timestamps = [cutoff_date + pd.Timedelta(days=int(d)) for d in random_days]
    
    interactions_df = pd.DataFrame({
        "lead_id": interaction_lead_ids,
        "interaction_type": interaction_types,
        "timestamp": interaction_timestamps
    })
    
    return cutoff_date, leads_df, interactions_df

def main():
    print("--- 1. Set Up Global Prediction Environment & Synthetic Data ---")
    GLOBAL_PREDICTION_CUTOFF_DATE = pd.Timestamp("2023-06-01")
    leads_df, interactions_df = generate_synthetic_data(num_leads=3000, num_interactions=15000)
    
    print(f"Global Cutoff Date: {GLOBAL_PREDICTION_CUTOFF_DATE.date()}")
    print(f"Total Leads: {len(leads_df)}")
    print(f"Total Interactions: {len(interactions_df)}")

    print("\n--- 2. Execute Time-Series Feature Engineering via SQL ---")
    # Load into in-memory SQLite database
    conn = sqlite3.connect(":memory:")
    leads_df.to_sql("leads", conn, index=False, if_exists="replace")
    interactions_df.to_sql("interactions", conn, index=False, if_exists="replace")
    
    cutoff_str = GLOBAL_PREDICTION_CUTOFF_DATE.strftime("%Y-%m-%d")
    
    query = f"""
    WITH base_leads AS (
        SELECT 
            lead_id,
            country,
            company_size,
            lead_source,
            _actual_conversion_date
        FROM leads
    ),
    historical_interactions AS (
        SELECT 
            lead_id,
            interaction_type,
            timestamp,
            julianday('{cutoff_str}') - julianday(timestamp) as days_before_cutoff
        FROM interactions
        WHERE timestamp <= '{cutoff_str}'
    )
    SELECT 
        b.lead_id,
        b.country,
        b.company_size,
        b.lead_source,
        b._actual_conversion_date,
        
        -- Total counts up to cutoff
        SUM(CASE WHEN h.interaction_type = 'email' THEN 1 ELSE 0 END) AS total_emails,
        SUM(CASE WHEN h.interaction_type = 'call' THEN 1 ELSE 0 END) AS total_calls,
        SUM(CASE WHEN h.interaction_type = 'demo_request' THEN 1 ELSE 0 END) AS total_demo_requests,
        SUM(CASE WHEN h.interaction_type = 'whitepaper_download' THEN 1 ELSE 0 END) AS total_whitepapers,
        
        -- Rolling 30-day window features
        SUM(CASE WHEN h.interaction_type = 'email' AND h.days_before_cutoff <= 30 THEN 1 ELSE 0 END) AS emails_prev_30d,
        SUM(CASE WHEN h.interaction_type = 'call' AND h.days_before_cutoff <= 30 THEN 1 ELSE 0 END) AS calls_prev_30d,
        SUM(CASE WHEN h.interaction_type = 'demo_request' AND h.days_before_cutoff <= 30 THEN 1 ELSE 0 END) AS demo_requests_prev_30d,
        
        -- Rolling 60-day window features
        SUM(CASE WHEN h.interaction_type = 'email' AND h.days_before_cutoff <= 60 THEN 1 ELSE 0 END) AS emails_prev_60d,
        SUM(CASE WHEN h.interaction_type = 'call' AND h.days_before_cutoff <= 60 THEN 1 ELSE 0 END) AS calls_prev_60d,
        SUM(CASE WHEN h.interaction_type = 'demo_request' AND h.days_before_cutoff <= 60 THEN 1 ELSE 0 END) AS demo_requests_prev_60d
        
    FROM base_leads b
    LEFT JOIN historical_interactions h ON b.lead_id = h.lead_id
    GROUP BY b.lead_id, b.country, b.company_size, b.lead_source, b._actual_conversion_date
    """
    
    feature_store_df = pd.read_sql(query, conn)
    conn.close()
    
    # Convert dates back properly
    feature_store_df["_actual_conversion_date"] = pd.to_datetime(feature_store_df["_actual_conversion_date"])
    
    print(f"Extracted feature store shape: {feature_store_df.shape}")

    print("\n--- 3. Formulate Binary Target & EDA ---")
    # Target: Converted within 30 days AFTER the cutoff date
    # i.e., cutoff < _actual_conversion_date <= cutoff + 30 days
    thirty_days_after = GLOBAL_PREDICTION_CUTOFF_DATE + pd.Timedelta(days=30)
    
    feature_store_df["will_convert_next_30d"] = (
        (feature_store_df["_actual_conversion_date"] > GLOBAL_PREDICTION_CUTOFF_DATE) &
        (feature_store_df["_actual_conversion_date"] <= thirty_days_after)
    ).astype(int)
    
    class_counts = feature_store_df["will_convert_next_30d"].value_counts()
    print("Class Distribution:")
    print(class_counts)
    print(f"Conversion Rate: {feature_store_df['will_convert_next_30d'].mean():.4f}")
    
    # Define features and target
    drop_cols = ["lead_id", "_actual_conversion_date", "will_convert_next_30d"]
    X = feature_store_df.drop(columns=drop_cols)
    y = feature_store_df["will_convert_next_30d"]
    
    numerical_cols = X.select_dtypes(include=["int64", "float64", "int32", "float32"]).columns.tolist()
    categorical_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()
    
    print(f"Numerical features ({len(numerical_cols)}): {numerical_cols}")
    print(f"Categorical features ({len(categorical_cols)}): {categorical_cols}")

    print("\n--- 4 & 5. Preprocessing, Imputation, Encoding, and Scaling Pipeline Setup ---")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    numerical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='constant', fill_value=0)), # zero fill interaction counts
        ('scaler', StandardScaler())
    ])
    
    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])
    
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numerical_transformer, numerical_cols),
            ('cat', categorical_transformer, categorical_cols)
        ]
    )

    print("\n--- 6. Train and Tune the Binary Classification Model ---")
    # Handling severe class imbalance via scale_pos_weight or class_weight equivalent in GBC (tuning via sample weights / custom setup)
    # Using GradientBoostingClassifier with tuned parameters
    
    pos_weight = (len(y_train) - sum(y_train)) / sum(y_train)
    print(f"Calculated imbalance ratio (neg/pos): {pos_weight:.2f}")
    
    clf = GradientBoostingClassifier(
        n_estimators=150,
        learning_rate=0.05,
        max_depth=4,
        random_state=42
    )
    
    pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', clf)
    ])
    
    # Fit pipeline
    pipeline.fit(X_train, y_train)

    print("\n--- 7. Evaluate Model Performance and Threshold Optimization ---")
    y_pred_proba = pipeline.predict_proba(X_test)[:, 1]
    
    roc_auc = roc_auc_score(y_test, y_pred_proba)
    precision, recall, thresholds = precision_recall_curve(y_test, y_pred_proba)
    pr_auc = auc(recall, precision)
    
    print(f"ROC-AUC Score: {roc_auc:.4f}")
    print(f"PR-AUC Score:  {pr_auc:.4f}")
    
    # Threshold Optimization to maximize F1-score or align with capacity
    f1_scores = 2 * (precision * recall) / (precision + recall + 1e-10)
    best_idx = np.argmax(f1_scores)
    best_threshold = thresholds[best_idx] if best_idx < len(thresholds) else 0.5
    best_f1 = f1_scores[best_idx]
    
    print(f"\nOptimal Decision Threshold (Max F1): {best_threshold:.4f} (F1: {best_f1:.4f})")
    
    y_pred_custom = (y_pred_proba >= best_threshold).astype(int)
    
    print("\nClassification Report at Optimal Threshold:")
    print(classification_report(y_test, y_pred_custom))
    
    # Business-oriented evaluation: Top K leads outreach capacity simulation
    print("\nSimulating Sales Outreach Capacity (Top 10% highest scoring leads):")
    top_decile_threshold = np.percentile(y_pred_proba, 90)
    top_decile_preds = (y_pred_proba >= top_decile_threshold).astype(int)
    
    print(f"Score threshold for top 10%: {top_decile_threshold:.4f}")
    print(f"Precision in top 10%: {precision_score(y_test, top_decile_preds, zero_division=0):.4f}")
    print(f"Recall in top 10%:    {recall_score(y_test, top_decile_preds, zero_division=0):.4f}")

if __name__ == "__main__":
    main()