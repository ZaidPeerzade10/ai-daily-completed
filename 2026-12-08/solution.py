import sqlite3
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, average_precision_score, classification_report, confusion_matrix

def main():
    print("--- 1. Generating Synthetic Sales Lead Dataset ---")
    np.random.seed(42)
    n_leads = 2000

    lead_ids = [f"LEAD_{i:04d}" for i in range(n_leads)]
    creation_dates = pd.date_range(start="2023-01-01", end="2023-09-01", periods=n_leads)
    
    industries = np.random.choice(["Tech", "Finance", "Healthcare", "Retail", "Manufacturing"], size=n_leads, p=[0.3, 0.2, 0.2, 0.15, 0.15])
    regions = np.random.choice(["North America", "Europe", "APAC", "LATAM"], size=n_leads, p=[0.4, 0.3, 0.2, 0.1])
    company_sizes = np.random.choice(["Startup", "SMB", "Mid-Market", "Enterprise"], size=n_leads, p=[0.3, 0.4, 0.2, 0.1])

    # Conversion logic
    conversion_prob = np.where(industries == "Tech", 0.25, 0.10) + np.where(company_sizes == "Enterprise", 0.15, 0.0)
    conversion_prob = np.clip(conversion_prob, 0.01, 0.90)
    
    is_converted = np.random.binomial(1, conversion_prob, size=n_leads)
    
    actual_conversion_dates = []
    for i in range(n_leads):
        if is_converted[i] == 1:
            days_to_convert = np.random.randint(1, 120)
            conv_date = creation_dates[i] + pd.Timedelta(days=int(days_to_convert))
            actual_conversion_dates.append(conv_date)
        else:
            actual_conversion_dates.append(pd.NaT)

    leads_df = pd.DataFrame({
        "lead_id": lead_ids,
        "creation_date": creation_dates,
        "industry": industries,
        "region": regions,
        "company_size": company_sizes,
        "_actual_conversion_date": actual_conversion_dates
    })

    # Generate interactions
    interaction_types = ["email_open", "demo_request", "support_ticket", "pricing_view"]
    interactions = []
    
    for _, row in leads_df.iterrows():
        n_inter = np.random.poisson(lam=5)
        for _ in range(n_inter):
            days_offset = np.random.randint(0, 150)
            inter_date = row["creation_date"] + pd.Timedelta(days=int(days_offset))
            itype = np.random.choice(interaction_types, p=[0.5, 0.2, 0.1, 0.2])
            interactions.append({
                "lead_id": row["lead_id"],
                "interaction_date": inter_date,
                "interaction_type": itype
            })
            
    interactions_df = pd.DataFrame(interactions)

    print(f"Generated {len(leads_df)} leads and {len(interactions_df)} interactions.")

    print("\n--- 2. Setting Global Cutoff Date and Target Construction ---")
    global_cutoff_date = pd.Timestamp("2023-06-01")
    leads_df["global_cutoff_date"] = global_cutoff_date

    # Target: converted within 30 days after cutoff
    # i.e., _actual_conversion_date is between cutoff and cutoff + 30 days
    thirty_days_after = global_cutoff_date + pd.Timedelta(days=30)
    
    leads_df["will_convert_next_30d"] = (
        (leads_df["_actual_conversion_date"] >= global_cutoff_date) & 
        (leads_df["_actual_conversion_date"] <= thirty_days_after)
    ).astype(int)

    print(f"Global Cutoff Date: {global_cutoff_date.date()}")
    print(f"Target Distribution:\n{leads_df['will_convert_next_30d'].value_counts(normalize=True)}")

    print("\n--- 3. Time-Series Feature Engineering via SQL ---")
    conn = sqlite3.connect(":memory:")
    leads_df.to_sql("leads", conn, index=False, if_exists="replace")
    interactions_df.to_sql("interactions", conn, index=False, if_exists="replace")

    sql_query = """
    SELECT 
        l.lead_id,
        l.industry,
        l.region,
        l.company_size,
        l.will_convert_next_30d,
        COUNT(i.interaction_id) AS total_interactions_prev,
        SUM(CASE WHEN i.interaction_type = 'demo_request' THEN 1 ELSE 0 END) AS demo_requests_prev,
        SUM(CASE WHEN i.interaction_type = 'pricing_view' THEN 1 ELSE 0 END) AS pricing_views_prev,
        SUM(CASE WHEN i.interaction_type = 'email_open' THEN 1 ELSE 0 END) AS email_opens_prev,
        MIN(JULIANDAY('2023-06-01') - JULIANDAY(i.interaction_date)) AS days_since_last_interaction
    FROM leads l
    LEFT JOIN (
        SELECT rowid as interaction_id, lead_id, interaction_date, interaction_type
        FROM interactions
        WHERE interaction_date <= '2023-06-01'
    ) i ON l.lead_id = i.lead_id
    GROUP BY l.lead_id
    """

    features_df = pd.read_sql(sql_query, conn)
    conn.close()

    print(f"Engineered dataset shape: {features_df.shape}")
    print(features_df.head(3))

    print("\n--- 4. Data Preparation & Imputation ---")
    X = features_df.drop(columns=["lead_id", "will_convert_next_30d"])
    y = features_df["will_convert_next_30d"]

    numerical_cols = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
    categorical_cols = X.select_dtypes(include=["object"]).columns.tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    print(f"Training set shape: {X_train.shape}, Test set shape: {X_test.shape}")

    print("\n--- 5. Building Preprocessing and Model Pipeline ---")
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
            ("num", numeric_transformer, numerical_cols),
            ("cat", categorical_transformer, categorical_cols)
        ]
    )

    # Using Random Forest with class weighting to handle class imbalance
    classifier = RandomForestClassifier(
        n_estimators=100,
        class_weight="balanced",
        random_state=42
    )

    pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", classifier)
    ])

    print("\n--- 6. Training and Evaluating Model ---")
    pipeline.fit(X_train, y_train)

    y_pred_proba = pipeline.predict_proba(X_test)[:, 1]
    y_pred = pipeline.predict(X_test)

    roc_auc = roc_auc_score(y_test, y_pred_proba)
    pr_auc = average_precision_score(y_test, y_pred_proba)

    print(f"\nEvaluation Metrics on Test Set:")
    print(f"ROC-AUC: {roc_auc:.4f}")
    print(f"PR-AUC:  {pr_auc:.4f}")

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

if __name__ == "__main__":
    main()