import sqlite3
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    classification_report,
    precision_recall_curve
)

def main():
    print("=== 1. Defining Global Parameters & Generating Synthetic Data ==N")
    np.random.seed(42)
    GLOBAL_PREDICTION_CUTOFF_DATE = pd.to_datetime("2023-06-01")
    n_leads = 2000

    lead_ids = [f"LEAD_{i:04d}" for i in range(1, n_leads + 1)]
    
    # Lead demographics & company attributes
    countries = ["USA", "UK", "Canada", "Germany", "France", "Australia", None]
    company_sizes = ["1-10", "11-50", "51-200", "201-500", "500+", None]
    industries = ["SaaS", "FinTech", "Healthcare", "E-commerce", "Manufacturing", None]

    leads_df = pd.DataFrame({
        "lead_id": lead_ids,
        "signup_date": pd.to_datetime("2023-01-01") + pd.to_timedelta(np.random.randint(0, 150, n_leads), unit="D"),
        "country": np.random.choice(countries, n_leads, p=[0.4, 0.2, 0.1, 0.1, 0.1, 0.05, 0.05]),
        "company_size": np.random.choice(company_sizes, n_leads, p=[0.25, 0.3, 0.2, 0.1, 0.1, 0.05]),
        "industry": np.random.choice(industries, n_leads, p=[0.3, 0.2, 0.15, 0.15, 0.1, 0.1]),
        "lead_score_initial": np.random.normal(50, 15, n_leads).clip(10, 100)
    })

    # Generate actual conversion dates (some convert, some don't)
    # Conversion happens between signup and +120 days. Non-converters get NaT.
    conversion_prob = 0.15
    is_converted = np.random.rand(n_leads) < conversion_prob
    
    actual_conversion_dates = []
    for i, converted in enumerate(is_converted):
        if converted:
            signup = leads_df.loc[i, "signup_date"]
            conv_delay = np.random.randint(1, 90)
            actual_conversion_dates.append(signup + pd.Timedelta(days=int(conv_delay)))
        else:
            actual_conversion_dates.append(pd.NaT)
            
    leads_df["_actual_conversion_date"] = actual_conversion_dates

    # Generate interaction logs (historical events up to and past cutoff)
    interaction_types = ["email_open", "email_click", "website_visit", "demo_request", "support_ticket"]
    interaction_rows = []

    for idx, row in leads_df.iterrows():
        lead_id = row["lead_id"]
        signup = row["signup_date"]
        # Number of interactions per lead
        n_interactions = np.random.poisson(lam=8)
        for _ in range(n_interactions):
            # Interactions happen between signup and 150 days later
            offset_days = np.random.randint(0, 150)
            interaction_date = signup + pd.Timedelta(days=int(offset_days))
            itype = np.random.choice(interaction_types, p=[0.4, 0.2, 0.3, 0.05, 0.05])
            interaction_rows.append({
                "lead_id": lead_id,
                "interaction_date": interaction_date,
                "interaction_type": itype
            })

    interactions_df = pd.DataFrame(interaction_rows)
    if interactions_df.empty:
        interactions_df = pd.DataFrame(columns=["lead_id", "interaction_date", "interaction_type"])

    print(f"Generated {len(leads_df)} leads and {len(interactions_df)} interaction events.")

    print("\n=== 2. Extracting Features via Time-Aware SQL Aggregations ===")
    conn = sqlite3.connect(":memory:")
    leads_df.to_sql("leads", conn, index=False, if_exists="replace")
    interactions_df.to_sql("interactions", conn, index=False, if_exists="replace")

    cutoff_str = GLOBAL_PREDICTION_CUTOFF_DATE.strftime("%Y-%m-%d")

    # SQL query to compute windowed features relative to GLOBAL_PREDICTION_CUTOFF_DATE
    sql_query = f"""
    SELECT 
        l.lead_id,
        l.country,
        l.company_size,
        l.industry,
        l.lead_score_initial,
        CAST(julianday('{cutoff_str}') - julianday(l.signup_date) AS INTEGER) AS lead_age_days,
        
        -- Total interactions strictly before cutoff
        SUM(CASE WHEN i.interaction_date < '{cutoff_str}' THEN 1 ELSE 0 END) AS total_interactions_prev,
        
        -- Interactions in prev 30 days
        SUM(CASE WHEN i.interaction_date < '{cutoff_str}' AND julianday('{cutoff_str}') - julianday(i.interaction_date) <= 30 THEN 1 ELSE 0 END) AS num_interactions_prev_30d,
        
        -- Interactions in prev 60 days
        SUM(CASE WHEN i.interaction_date < '{cutoff_str}' AND julianday('{cutoff_str}') - julianday(i.interaction_date) <= 60 THEN 1 ELSE 0 END) AS num_interactions_prev_60d,
        
        -- Specific event counts (Demo requests in prev 60 days)
        SUM(CASE WHEN i.interaction_date < '{cutoff_str}' AND julianday('{cutoff_str}') - julianday(i.interaction_date) <= 60 AND i.interaction_type = 'demo_request' THEN 1 ELSE 0 END) AS num_demo_requests_prev_60d,
        
        -- Email opens in prev 30 days
        SUM(CASE WHEN i.interaction_date < '{cutoff_str}' AND julianday('{cutoff_str}') - julianday(i.interaction_date) <= 30 AND i.interaction_type = 'email_open' THEN 1 ELSE 0 END) AS num_email_opens_prev_30d,

        l._actual_conversion_date

    FROM leads l
    LEFT JOIN interactions i ON l.lead_id = i.lead_id
    GROUP BY l.lead_id
    """

    features_df = pd.read_sql(sql_query, conn)
    conn.close()

    print(f"Extracted feature table shape: {features_df.shape}")

    print("\n=== 3. Constructing the Binary Target Variable ===")
    # Target definition: Converted strictly within [cutoff_date, cutoff_date + 30 days]
    cutoff_dt = pd.to_datetime(GLOBAL_PREDICTION_CUTOFF_DATE)
    window_end_dt = cutoff_dt + pd.Timedelta(days=30)

    conv_dt = pd.to_datetime(features_df["_actual_conversion_date"])
    
    # 1 if conversion date is between cutoff and cutoff+30d, else 0
    features_df["will_convert_next_30d"] = (
        (conv_dt >= cutoff_dt) & (conv_dt < window_end_dt)
    ).astype(int)

    print("Class distribution of target variable:")
    print(features_df["will_convert_next_30d"].value_counts(normalize=True))

    # Drop leak/meta columns
    X = features_df.drop(columns=["lead_id", "_actual_conversion_date", "will_convert_next_30d"])
    y = features_df["will_convert_next_30d"]

    print("\n=== 4. Data Imputation & Feature Preprocessing Setup ===")
    numeric_features = X.select_dtypes(include=["int64", "float64", "int32", "float32"]).columns.tolist()
    categorical_features = X.select_dtypes(include=["object", "category"]).columns.tolist()

    print(f"Numeric features ({len(numeric_features)}): {numeric_features}")
    print(f"Categorical features ({len(categorical_features)}): {categorical_features}")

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

    print("\n=== 5. Splitting Data & Establishing Validation Strategy ===")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )
    print(f"Training set shape: {X_train.shape}, Test set shape: {X_test.shape}")
    print(f"Train positive rate: {y_train.mean():.4f}, Test positive rate: {y_test.mean():.4f}")

    print("\n=== 6. Training the Binary Classification Model ===")
    # Handling severe class imbalance with gradient boosting
    # We can compute scale_pos_weight or adjust via probabilities/thresholds
    neg_count = (y_train == 0).sum()
    pos_count = (y_train == 1).sum()
    scale_pos_weight = neg_count / max(pos_count, 1)

    classifier = GradientBoostingClassifier(
        n_estimators=150,
        learning_rate=0.05,
        max_depth=4,
        random_state=42
    )

    model_pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", classifier)
    ])

    model_pipeline.fit(X_train, y_train)
    print("Model training complete.")

    print("\n=== 7. Evaluating Model Performance ===")
    y_pred_proba = model_pipeline.predict_proba(X_test)[:, 1]

    roc_auc = roc_auc_score(y_test, y_pred_proba)
    pr_auc = average_precision_score(y_test, y_pred_proba)

    print(f"ROC-AUC: {roc_auc:.4f}")
    print(f"PR-AUC (Average Precision): {pr_auc:.4f}")

    # Find optimal threshold using Precision-Recall curve
    precisions, recalls, thresholds = precision_recall_curve(y_test, y_pred_proba)
    # F1 score optimization
    f1_scores = 2 * (precisions * recalls) / (precisions + recalls + 1e-10)
    best_idx = np.argmax(f1_scores)
    best_threshold = thresholds[best_idx] if best_idx < len(thresholds) else 0.5
    print(f"Optimal Decision Threshold (by F1): {best_threshold:.4f}")

    y_pred_custom = (y_pred_proba >= best_threshold).astype(int)

    print("\nClassification Report at Optimal Threshold:")
    print(classification_report(y_test, y_pred_custom, target_names=["Not Convert", "Convert"]))

if __name__ == "__main__":
    main()