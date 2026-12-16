Here is the structured implementation plan for developing the sales lead conversion prediction pipeline:

1. **Synthetic Data Generation & Cutoff Definition**
   * Generate realistic synthetic datasets for leads, company attributes, and timestamped interaction logs (e.g., emails, demo requests, website visits).
   * Define the global prediction cutoff date to simulate a production inference scenario, ensuring that target labels are assigned by checking if a lead's actual conversion date falls strictly within 30 days following this cutoff, while properly handling non-converters as missing values.

2. **Time-Series Feature Engineering via SQL**
   * Construct an in-memory SQL database or query structure to process historical interaction logs relative to the global prediction cutoff date.
   * Implement date arithmetic using day-difference functions and conditional aggregations (`CASE WHEN`) to extract rolling window features, such as the count of demo requests or support tickets over the previous 30, 60, and 90 days.
   * Perform a `LEFT JOIN` of these historical aggregates onto the master lead demographic table to guarantee that every lead is retained, filling missing interaction metrics with appropriate defaults (e.g., zeros).

3. **Data Preprocessing & Imputation Strategy**
   * Split the dataset into feature matrices and the binary target variable, then establish a robust train/validation/test split strategy that mirrors temporal validation if applicable.
   * Develop a systematic data imputation pipeline to handle missing values in demographic and company attributes (e.g., median/most-frequent imputation or indicator variables for missingness).
   * Apply one-hot encoding to categorical variables and feature scaling (such as standardization or min-max scaling) to continuous numerical features.

4. **Model Training & Handling Class Imbalance**
   * Select a robust binary classification algorithm (e.g., Gradient Boosting, XGBoost, or LightGBM) capable of handling tabular data with mixed feature types.
   * Address severe class imbalance—inherent to sales conversion datasets—by applying techniques such as class weighting, threshold tuning, or resampling methods on the training set.

5. **Model Evaluation & Performance Monitoring**
   * Evaluate the trained model on the held-out test set using metrics appropriate for imbalanced classification, prioritizing Precision, Recall, F1-Score, and Area Under the Precision-Recall Curve (PR-AUC) over standard accuracy.
   * Analyze feature importance and calibration curves to ensure the predicted probabilities are reliable for downstream sales prioritization and resource allocation.