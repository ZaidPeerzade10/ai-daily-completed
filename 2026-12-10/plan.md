Here is a step-by-step implementation plan for the machine learning pipeline:

1. **Synthetic Data Generation & Cutoff Definition**
   Generate synthetic datasets for leads, company attributes, and timestamped interaction logs (e.g., website visits, demo requests, emails). Establish a global prediction cutoff date, and deterministically assign actual conversion dates for converters while leaving non-converters as null to prevent data leakage.

2. **Time-Series Feature Engineering via SQL**
   Create a SQL-based feature store pipeline using window functions, conditional aggregations (`CASE WHEN`), and date arithmetic (`julianday()`). Extract historical interaction patterns over precise rolling windows (e.g., previous 30, 60, and 90 days) relative to the global cutoff date, ensuring all leads are retained via left joins.

3. **Target Variable Creation & Exploratory Data Analysis (EDA)**
   Derive the binary target variable by evaluating whether a lead's actual conversion date falls within the 30-day window following the global prediction cutoff date. Perform exploratory data analysis to inspect class imbalance ratios, missingness patterns, and feature distributions.

4. **Data Preprocessing & Imputation Strategy**
   Split the dataset chronologically or via stratified sampling into training, validation, and test sets to prevent data leakage. Implement a robust preprocessing pipeline that handles missing values using domain-specific imputation strategies (e.g., zero-imputation for interaction counts, median/mode for demographic attributes).

5. **Feature Encoding & Scaling**
   Transform categorical features using one-hot encoding while handling rare categories and unseen labels gracefully. Scale numerical features using robust scalers or standard scalers to stabilize gradient-based and distance-based model training.

6. **Model Training with Imbalanced Data Handling**
   Train baseline and advanced binary classification models (e.g., Logistic Regression, Random Forest, XGBoost or LightGBM). Address severe class imbalance by incorporating techniques such as class weight adjustments, focal loss, or oversampling methods like SMOTE strictly within the training folds.

7. **Model Evaluation & Threshold Tuning**
   Evaluate model performance on the validation and test sets using metrics suited for imbalanced classification, such as Precision-Recall AUC (PR-AUC), ROC-AUC, and F1-score rather than raw accuracy. Optimize the decision threshold using precision-recall curves to align with business tolerance for false positives.

8. **Pipeline Serialization & Monitoring Setup**
   Package the complete feature engineering, preprocessing, and inference steps into a unified production-ready pipeline artifact. Define monitoring protocols to track data drift, feature distribution shifts, and model performance decay over time.