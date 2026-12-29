import sqlite3
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import classification_report, precision_recall_curve, auc
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def main():
    print("--- 1. Generating Synthetic Sales Lead Data ---")
    np.random.seed(42)
    n_leads = 2000

    GLOBAL_PREDICTION_CUTOFF_DATE = pd.to_datetime("2023-06-01")

    # Lead demographics and company attributes
    lead_ids = [f"LEAD_{i:05d}" for i in range(n_leads)]
    country = np.random.choice(["USA", "UK", "Canada", "Germany", "France"], size=n_leads, p=[0.5, 0.2, 0.1, 0.1, 0.1])
    company_size = np.random.choice(["Startup", "SMB", "Enterprise"], size=n_leads, p=[0.4, 0.4, 0.2])
    industry = np.random.choice(["Tech", "Finance", "Healthcare", "Retail"], size=n_leads, p=[0.3, 0.3, 0.2, 0.2])
    
    # Introduce some missing values intentionally for imputation testing
    country_series = pd.Series(country)
    country_series.loc[np.random.choice(n_leads, 50, replace=False)] = np.nan
    
    leads_df = pd.DataFrame({
        "lead_id": lead_ids,
        "country": country_series,
        "company_size": company_size,
        "industry": industry,
        "lead_creation_date": pd.to_datetime("2022-01-01") + pd.to_timedelta(np.random.randint(0, 450, size=n_leads), unit="D")
    })

    # Generate historical interaction logs (emails, demo requests, website visits)
    n_interactions = 10000
    interaction_lead_ids = np.random.choice(lead_ids, size=n_interactions)
    interaction_types = np.random.choice(["email_open", "demo_request", "website_visit", "support_ticket"], size=n_interactions, p=[0.5, 0.1, 0.3, 0.1])
    
    # Spread interactions across time, some before cutoff, some after
    interaction_dates = pd.to_datetime("2022-01-01") + pd.to_timedelta(np.random.randint(0, 600, size=n_interactions), unit="D")

    interactions_df = pd.DataFrame({
        "lead_id": interaction_lead_ids,
        "interaction_type": interaction_types,
        "interaction_date": interaction_dates
    })

    # Generate actual conversion dates
    # Conversion probability higher for demo requests and tech industry
    conversion_mask = np.random.rand(n_leads) < 0.25
    actual_conversion_dates = []
    
    for i, is_conv in enumerate(conversion_mask):
        if is_conv:
            # Convert sometime after lead creation
            conv_delay = np.random.randint(5, 120)
            conv_date = leads_df.loc[i, "lead_creation_date"] + pd.Timedelta(days=int(conv_delay))
            actual_conversion_dates.append(conv_date)
        else:
            actual_conversion_dates.append(pd.NaT)
            
    leads_df["_actual_conversion_date"] = pd.to_datetime(actual_conversion_dates)

    print(f"Generated {len(leads_df)} leads and {len(interactions_df)} interactions.")
    print(f"Global Prediction Cutoff Date: {GLOBAL_PREDICTION_CUTOFF_DATE.date()}")

    print("\n--- 2. Engineering Time-Series Features via SQL ---")
    # Load data into an in-memory SQLite database
    conn = sqlite3.connect(":memory:")
    leads_df.to_sql("leads", conn, index=False, if_exists="replace")
    interactions_df.to_sql("interactions", conn, index=False, if_exists="replace")

    cutoff_str = GLOBAL_PREDICTION_CUTOFF_DATE.strftime("%Y-%m-%d")

    sql_query = f"""
    WITH historical_interactions AS (
        SELECT 
            lead_id,
            interaction_type,
            interaction_date,
            julianday('{cutoff_str}') - julianday(interaction_date) as days_since_interaction
        FROM interactions
        WHERE interaction_date <= '{cutoff_str}'
    )
    SELECT 
        l.lead_id,
        l.country,
        l.company_size,
        l.industry,
        l._actual_conversion_date,
        -- Recency of any interaction
        MIN(hi.days_since_interaction) AS days_since_last_interaction,
        -- Total interactions prior to cutoff
        COUNT(hi.interaction_date) AS total_interactions_prev,
        -- Conditional rolling counts (e.g. past 60 days)
        SUM(CASE WHEN hi.days_since_interaction <= 60 THEN 1 ELSE 0 END) AS num_interactions_prev_60d,
        SUM(CASE WHEN hi.interaction_type = 'demo_request' AND hi.days_since_interaction <= 60 THEN 1 ELSE 0 END) AS num_demo_requests_prev_60d,
        SUM(CASE WHEN hi.interaction_type = 'email_open' AND hi.days_since_interaction <= 30 THEN 1 ELSE 0 END) AS num_email_opens_prev_30d,
        SUM(CASE WHEN hi.interaction_type = 'website_visit' THEN 1 ELSE 0 END) AS total_website_visits
    FROM leads l
    LEFT JOIN historical_interactions hi ON l.lead_id = hi.lead_id
    GROUP BY l.lead_id, l.country, l.company_size, l.industry, l._actual_conversion_date
    """

    feature_df = pd.read_sql(sql_query, conn)
    conn.close()

    print(f"Extracted features shape: {feature_df.shape}")

    print("\n--- 3. Deriving the Binary Target Variable ---")
    # will_convert_next_30d: conversion date is strictly between cutoff and cutoff + 30 days
    window_end_date = GLOBAL_PREDICTION_CUTOFF_DATE + pd.Timedelta(days=30)
    
    # Ensure datetime conversion
    feature_df["_actual_conversion_date"] = pd.to_datetime(feature_df["_actual_conversion_date"])

    feature_df["will_convert_next_30d"] = (
        (feature_df["_actual_conversion_date"] > GLOBAL_PREDICTION_CUTOFF_DATE) & 
        (feature_df["_actual_conversion_date"] <= window_end_date)
    ).astype(int)

    print("Target distribution:")
    print(feature_df["will_convert_next_30d"].value_counts(normalize=True))

    # Drop non-feature columns
    X = feature_df.drop(columns=["lead_id", "_actual_conversion_date", "will_convert_next_30d"])
    y = feature_df["will_convert_next_30d"]

    # Identify numeric and categorical columns
    numeric_features = X.select_dtypes(include=["int64", "float64", "int32", "float32"]).columns.tolist()
    categorical_features = X.select_dtypes(include=["object", "category"]).columns.tolist()

    print(f"Numeric features ({len(numeric_features)}): {numeric_features}")
    print(f"Categorical features ({len(categorical_features)}): {categorical_features}")

    print("\n--- 4. Designing Preprocessing and Imputation Pipeline ---")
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

    print("\n--- 5. Training and Evaluating the Classification Model ---")
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    clf = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", GradientBoostingClassifier(random_state=42))
    ])

    # Train model
    clf.fit(X_train, y_train)

    # Predict probabilities and classes
    y_pred_proba = clf.predict_proba(X_val)[:, 1]
    y_pred = clf.predict(X_val)

    # Evaluation metrics for imbalanced data
    precision, recall, _ = precision_recall_curve(y_val, y_pred_proba)
    pr_auc = auc(recall, precision)

    print(f"\nValidation PR-AUC: {pr_auc:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_val, y_pred))


if __name__ == "__main__":
    main()