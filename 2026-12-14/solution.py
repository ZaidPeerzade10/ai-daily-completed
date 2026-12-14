import sqlite3
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    f1_score,
    classification_report,
    precision_recall_curve
)

def main():
    print("=== 1. Synthetic Data Generation and Cutoff Definition ===")
    np.random.seed(42)
    n_leads = 2500

    cutoff_date = pd.Timestamp("2023-06-01")
    print(f"Global Prediction Cutoff Date: {cutoff_date.strftime('%Y-%m-%d')}")

    # Generate leads
    lead_ids = [f"LEAD_{i:04d}" for i in range(n_leads)]
    company_sizes = np.random.choice(["Startup", "SMB", "Mid-Market", "Enterprise"], size=n_leads, p=[0.4, 0.3, 0.2, 0.1])
    industries = np.random.choice(["Tech", "Finance", "Healthcare", "Retail", "Manufacturing"], size=n_leads, p=[0.35, 0.2, 0.15, 0.15, 0.15])
    budgets = np.random.exponential(scale=5000, size=n_leads) + 500

    # Generate actual conversion dates
    # Some convert before cutoff, some after, some never (NaT)
    # 30-day window after cutoff is [2023-06-01, 2023-07-01]
    conv_probs = np.random.rand(n_leads)
    actual_conversion_dates = []
    
    start_date = pd.Timestamp("2023-01-01")
    end_date = pd.Timestamp("2023-12-31")
    
    for i in range(n_leads):
        p = conv_probs[i]
        if p < 0.15:
            # Converted before cutoff
            days_offset = np.random.randint(0, (cutoff_date - start_date).days)
            actual_conversion_dates.append(start_date + pd.Timedelta(days=int(days_offset)))
        elif 0.15 <= p < 0.25:
            # Converted within 30 days after cutoff (Target = 1)
            days_offset = np.random.randint(0, 30)
            actual_conversion_dates.append(cutoff_date + pd.Timedelta(days=int(days_offset)))
        elif 0.25 <= p < 0.35:
            # Converted > 30 days after cutoff (Target = 0)
            days_offset = np.random.randint(31, (end_date - cutoff_date).days)
            actual_conversion_dates.append(cutoff_date + pd.Timedelta(days=int(days_offset)))
        else:
            # Never converts
            actual_conversion_dates.append(pd.NaT)

    leads_df = pd.DataFrame({
        "lead_id": lead_ids,
        "company_size": company_sizes,
        "industry": industries,
        "estimated_budget": budgets,
        "_actual_conversion_date": actual_conversion_dates
    })

    # Introduce some missing values in demographics
    leads_df.loc[np.random.choice(n_leads, 50, replace=False), "company_size"] = np.nan
    leads_df.loc[np.random.choice(n_leads, 75, replace=False), "estimated_budget"] = np.nan

    # Generate interaction logs
    interaction_types = ["email_open", "email_click", "call", "demo_request", "pricing_page_view"]
    interactions = []
    
    for lead_id in lead_ids:
        n_interactions = np.random.poisson(lam=5)
        for _ in range(n_interactions):
            # Interactions spread across 2023
            rand_days = np.random.randint(-150, 150)
            inter_date = cutoff_date + pd.Timedelta(days=int(rand_days))
            itype = np.random.choice(interaction_types, p=[0.4, 0.2, 0.2, 0.1, 0.1])
            interactions.append({
                "lead_id": lead_id,
                "interaction_date": inter_date,
                "interaction_type": itype
            })

    interactions_df = pd.DataFrame(interactions)

    print(f"Generated {len(leads_df)} leads and {len(interactions_df)} interactions.")

    print("\n=== 2. Time-Series Feature Engineering via SQL ===")
    # Load into SQLite in-memory database
    conn = sqlite3.connect(":memory:")
    leads_df.to_sql("leads", conn, index=False, dtype={"_actual_conversion_date": "TEXT"})
    interactions_df.to_sql("interactions", conn, index=False, dtype={"interaction_date": "TEXT"})

    # SQL query for feature extraction and target definition
    cutoff_str = cutoff_date.strftime('%Y-%m-%d')
    
    query = f"""
    WITH lead_base AS (
        SELECT 
            lead_id,
            company_size,
            industry,
            estimated_budget,
            _actual_conversion_date,
            -- Define target: converts within 30 days after cutoff
            CASE 
                WHEN _actual_conversion_date IS NOT NULL 
                     AND julianday(_actual_conversion_date) >= julianday('{cutoff_str}')
                     AND julianday(_actual_conversion_date) <= julianday('{cutoff_str}', '+30 days')
                THEN 1 
                ELSE 0 
            END AS will_convert_next_30d
        FROM leads
    ),
    historical_interactions AS (
        SELECT 
            l.lead_id,
            -- Interaction counts prior to cutoff across windows
            SUM(CASE WHEN julianday('{cutoff_str}') - julianday(i.interaction_date) BETWEEN 0 AND 30 THEN 1 ELSE 0 END) AS interactions_prev_30d,
            SUM(CASE WHEN julianday('{cutoff_str}') - julianday(i.interaction_date) BETWEEN 0 AND 60 THEN 1 ELSE 0 END) AS interactions_prev_60d,
            SUM(CASE WHEN julianday('{cutoff_str}') - julianday(i.interaction_date) BETWEEN 0 AND 90 THEN 1 ELSE 0 END) AS interactions_prev_90d,
            
            -- Specific action counts (e.g., demo requests) prior to cutoff
            SUM(CASE WHEN i.interaction_type = 'demo_request' AND julianday('{cutoff_str}') - julianday(i.interaction_date) BETWEEN 0 AND 60 THEN 1 ELSE 0 END) AS demo_requests_prev_60d,
            SUM(CASE WHEN i.interaction_type = 'pricing_page_view' AND julianday('{cutoff_str}') - julianday(i.interaction_date) BETWEEN 0 AND 30 THEN 1 ELSE 0 END) AS pricing_views_prev_30d,
            
            -- Recency: minimum days from cutoff for past interactions
            MIN(CASE WHEN julianday('{cutoff_str}') >= julianday(i.interaction_date) THEN julianday('{cutoff_str}') - julianday(i.interaction_date) ELSE NULL END) AS days_since_last_interaction
        FROM lead_base l
        LEFT JOIN interactions i ON l.lead_id = i.lead_id
        GROUP BY l.lead_id
    )
    SELECT 
        lb.*,
        COALESCE(hi.interactions_prev_30d, 0) AS interactions_prev_30d,
        COALESCE(hi.interactions_prev_60d, 0) AS interactions_prev_60d,
        COALESCE(hi.interactions_prev_90d, 0) AS interactions_prev_90d,
        COALESCE(hi.demo_requests_prev_60d, 0) AS demo_requests_prev_60d,
        COALESCE(hi.pricing_views_prev_30d, 0) AS pricing_views_prev_30d,
        COALESCE(hi.days_since_last_interaction, 999.0) AS days_since_last_interaction
    FROM lead_base lb
    LEFT JOIN historical_interactions hi ON lb.lead_id = hi.lead_id
    """

    model_df = pd.read_sql(query, conn)
    conn.close()

    print(f"Engineered dataset shape: {model_df.shape}")
    print("Target distribution:\n", model_df['will_convert_next_30d'].value_counts(normalize=True))

    print("\n=== 3, 4. Preprocessing, Imputation, Encoding, and Scaling ===")
    X = model_df.drop(columns=["lead_id", "_actual_conversion_date", "will_convert_next_30d"])
    y = model_df["will_convert_next_30d"]

    numerical_features = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_features = X.select_dtypes(include=[object, "category"]).columns.tolist()

    print(f"Numerical features: {numerical_features}")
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
            ('num', numeric_transformer, numerical_features),
            ('cat', categorical_transformer, categorical_features)
        ]
    )

    print("\n=== 5. Handling Class Imbalance and Data Splitting ===")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"Training set shape: {X_train.shape}, Test set shape: {X_test.shape}")
    print(f"Training positive rate: {y_train.mean():.4f}")
    print(f"Test positive rate: {y_test.mean():.4f}")

    print("\n=== 6. Model Training and Hyperparameter Tuning ===")
    # Using class_weight='balanced' to handle severe class imbalance
    lr_pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', LogisticRegression(class_weight='balanced', max_iter=1000, random_state=42))
    ])

    rf_pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=42))
    ])

    lr_pipeline.fit(X_train, y_train)
    rf_pipeline.fit(X_train, y_train)

    print("Models trained successfully.")

    print("\n=== 7. Model Evaluation and Threshold Optimization ===")
    for name, model in [("Logistic Regression", lr_pipeline), ("Random Forest", rf_pipeline)]:
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        
        roc_auc = roc_auc_score(y_test, y_pred_proba)
        pr_auc = average_precision_score(y_test, y_pred_proba)
        
        print(f"\n--- {name} ---")
        print(f"ROC-AUC: {roc_auc:.4f}")
        print(f"PR-AUC:  {pr_auc:.4f}")

        # Precision-Recall trade-off optimization for business needs
        precisions, recalls, thresholds = precision_recall_curve(y_test, y_pred_proba)
        # Find threshold that yields an acceptable balance or target precision (e.g., >= 0.3)
        valid_indices = np.where(precisions >= 0.25)
        if len(valid_indices[0]) > 0:
            best_idx = valid_indices[0][0]
            best_threshold = thresholds[best_idx] if best_idx < len(thresholds) else 0.5
        else:
            best_threshold = 0.5

        y_pred_custom = (y_pred_proba >= best_threshold).astype(int)
        print(f"Optimized Threshold (Target Precision >= 0.25): {best_threshold:.4f}")
        print("Classification Report at Optimized Threshold:")
        print(classification_report(y_test, y_pred_custom, zero_division=0))

if __name__ == "__main__":
    main()