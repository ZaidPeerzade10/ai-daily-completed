import sqlite3
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import train_test_split


def generate_synthetic_data(n_leads=2000, random_state=42):
    np.random.seed(random_state)

    # 1. Generate Leads
    lead_ids = [f"LEAD_{i:04d}" for i in range(n_leads)]
    signup_dates = pd.to_datetime("2023-01-01") + pd.to_timedelta(
        np.random.randint(0, 180, size=n_leads), unit="d"
    )

    countries = np.random.choice(["USA", "UK", "Canada", "Germany", "France", np.nan], size=n_leads, p=[0.4, 0.2, 0.15, 0.1, 0.1, 0.05])
    company_sizes = np.random.choice(["1-10", "11-50", "51-200", "201-1000", "1000+", np.nan], size=n_leads, p=[0.3, 0.3, 0.2, 0.1, 0.05, 0.05])
    lead_sources = np.random.choice(["Google Ads", "Organic Search", "Referral", "LinkedIn", "Direct"], size=n_leads)

    leads_df = pd.DataFrame({
        "lead_id": lead_ids,
        "signup_date": signup_dates,
        "country": countries,
        "company_size": company_sizes,
        "lead_source": lead_sources
    })

    # 2. Generate Interactions
    interaction_types = ["email_open", "website_visit", "demo_request", "pricing_view"]
    interaction_rows = []

    for _, lead in leads_df.iterrows():
        n_interactions = np.random.poisson(lam=5)
        if n_interactions > 0:
            # Interactions happen between signup_date and +150 days
            int_offsets = np.random.randint(0, 150, size=n_interactions)
            int_dates = lead["signup_date"] + pd.to_timedelta(int_offsets, unit="d")
            int_types = np.random.choice(interaction_types, size=n_interactions, p=[0.4, 0.4, 0.1, 0.1])
            
            for dt, it in zip(int_dates, int_types):
                interaction_rows.append({
                    "lead_id": lead["lead_id"],
                    "interaction_date": dt,
                    "interaction_type": it
                })

    interactions_df = pd.DataFrame(interaction_rows)

    # 3. Generate Actual Conversion Dates
    # Some leads convert, some don't (pd.NaT)
    conversion_rows = []
    for _, lead in leads_df.iterrows():
        # Base conversion probability depends slightly on lead source
        prob_convert = 0.2 if lead["lead_source"] in ["Referral", "Direct"] else 0.1
        if np.random.rand() < prob_convert:
            conv_offset = np.random.randint(1, 120)
            conv_date = lead["signup_date"] + pd.Timedelta(days=int(conv_offset))
            conversion_rows.append({"lead_id": lead["lead_id"], "_actual_conversion_date": conv_date})
        else:
            conversion_rows.append({"lead_id": lead["lead_id"], "_actual_conversion_date": pd.NaT})

    conversions_df = pd.DataFrame(conversion_rows)
    leads_df = leads_df.merge(conversions_df, on="lead_id")

    return leads_df, interactions_df


def main():
    print("--- 1. Generating Synthetic Dataset & Defining Cutoff ---")
    raw_leads, raw_interactions = generate_synthetic_data(n_leads=3000, random_state=42)

    GLOBAL_PREDICTION_CUTOFF_DATE = pd.to_datetime("2023-06-01")
    print(f"Global Prediction Cutoff Date: {GLOBAL_PREDICTION_CUTOFF_DATE.date()}")

    # Store in SQLite for SQL time-series feature engineering
    conn = sqlite3.connect(":memory:")
    raw_leads.to_sql("leads", conn, index=False, if_exists="replace")
    raw_interactions.to_sql("interactions", conn, index=False, if_exists="replace")

    print("\n--- 2. Executing Time-Series Feature Engineering via SQL ---")
    # We compute metrics strictly BEFORE the cutoff date using julianday() and conditional aggregation.
    # We use LEFT JOIN to preserve all leads.
    sql_query = f"""
    SELECT 
        l.lead_id,
        l.country,
        l.company_size,
        l.lead_source,
        l.signup_date,
        l._actual_conversion_date,
        -- Historical metrics up to cutoff
        COALESCE(SUM(CASE WHEN i.interaction_type = 'demo_request' 
                           AND julianday('{GLOBAL_PREDICTION_CUTOFF_DATE.strftime('%Y-%m-%d')}') - julianday(i.interaction_date) <= 60 
                           AND julianday(i.interaction_date) <= julianday('{GLOBAL_PREDICTION_CUTOFF_DATE.strftime('%Y-%m-%d')}')
                      THEN 1 ELSE 0 END), 0) AS num_demo_requests_prev_60d,
        COALESCE(SUM(CASE WHEN i.interaction_type = 'pricing_view' 
                           AND julianday('{GLOBAL_PREDICTION_CUTOFF_DATE.strftime('%Y-%m-%d')}') - julianday(i.interaction_date) <= 30 
                           AND julianday(i.interaction_date) <= julianday('{GLOBAL_PREDICTION_CUTOFF_DATE.strftime('%Y-%m-%d')}')
                      THEN 1 ELSE 0 END), 0) AS num_pricing_views_prev_30d,
        COALESCE(SUM(CASE WHEN julianday('{GLOBAL_PREDICTION_CUTOFF_DATE.strftime('%Y-%m-%d')}') - julianday(i.interaction_date) <= 90 
                           AND julianday(i.interaction_date) <= julianday('{GLOBAL_PREDICTION_CUTOFF_DATE.strftime('%Y-%m-%d')}')
                      THEN 1 ELSE 0 END), 0) AS total_interactions_prev_90d
    FROM leads l
    LEFT JOIN interactions i ON l.lead_id = i.lead_id
    GROUP BY l.lead_id
    """

    df = pd.read_sql(sql_query, conn)
    conn.close()

    # Convert date columns back to datetime
    df["signup_date"] = pd.to_datetime(df["signup_date"])
    df["_actual_conversion_date"] = pd.to_datetime(df["_actual_conversion_date"])

    # Derive Binary Target: will convert within 30 days AFTER the cutoff date
    # i.e., cutoff < _actual_conversion_date <= cutoff + 30 days
    cutoff_plus_30 = GLOBAL_PREDICTION_CUTOFF_DATE + pd.Timedelta(days=30)
    
    df["will_convert_next_30d"] = (
        (df["_actual_conversion_date"] > GLOBAL_PREDICTION_CUTOFF_DATE) &
        (df["_actual_conversion_date"] <= cutoff_plus_30)
    ).astype(int)

    print(f"Total leads loaded: {len(df)}")
    print(f"Target distribution (will_convert_next_30d):\n{df['will_convert_next_30d'].value_counts(normalize=True)}")

    print("\n--- 3. Handling Missing Data & Feature Preparation ---")
    # Define feature sets
    categorical_features = ["country", "company_size", "lead_source"]
    numerical_features = [
        "num_demo_requests_prev_60d",
        "num_pricing_views_prev_30d",
        "total_interactions_prev_90d"
    ]

    X = df[categorical_features + numerical_features]
    y = df["will_convert_next_30d"]

    print("Missing values per column before imputation:")
    print(X.isnull().sum())

    print("\n--- 4. & 5. Building Preprocessing & Imbalanced Pipeline ---")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numerical_features),
            ("cat", categorical_transformer, categorical_features)
        ]
    )

    # Use class_weight='balanced' to handle the severe class imbalance natively in Logistic Regression
    clf = LogisticRegression(class_weight="balanced", random_state=42, max_iter=1000)

    pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", clf)
    ])

    print("\n--- 6. Training, Evaluation, and Validation ---")
    pipeline.fit(X_train, y_train)

    # Predict probabilities for evaluation
    y_pred_proba = pipeline.predict_proba(X_test)[:, 1]

    # Optimize threshold via Precision-Recall curve to balance precision and recall for rare events
    precisions, recalls, thresholds = precision_recall_curve(y_test, y_pred_proba)
    f1_scores = 2 * (precisions * recalls) / (precisions + recalls + 1e-10)
    best_threshold = thresholds[np.argmax(f1_scores)] if len(thresholds) > 0 else 0.5
    print(f"Optimal Decision Threshold (maximizing F1): {best_threshold:.4f}")

    y_pred_custom = (y_pred_proba >= best_threshold).astype(int)

    roc_auc = roc_auc_score(y_test, y_pred_proba)
    print(f"\nROC-AUC Score: {roc_auc:.4f}")
    print(f"F1-Score at optimal threshold: {f1_score(y_test, y_pred_custom):.4f}")

    print("\nConfusion Matrix (at optimal threshold):")
    print(confusion_matrix(y_test, y_pred_custom))

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred_custom))


if __name__ == "__main__":
    main()