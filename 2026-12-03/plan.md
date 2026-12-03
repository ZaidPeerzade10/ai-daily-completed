Here is the step-by-step implementation plan for the machine learning pipeline:

1. **Synthetic Data Generation and Cutoff Definition**
   Generate synthetic datasets for leads, company attributes, and timestamped interaction logs (e.g., emails, calls, demo requests). Define a strict `GLOBAL_PREDICTION_CUTOFF_DATE` to simulate a real-world scoring environment and prevent data leakage.

2. **Time-Series Feature Engineering via SQL**
   Construct rolling-window and historical features up to the cutoff date using SQL queries. Utilize conditional aggregations (`CASE WHEN`) to calculate metrics like previous interaction counts over specific lookback periods (e.g., past 30 or 60 days) and date differences using `julianday()`. Ensure all leads are preserved by using a `LEFT JOIN` against the aggregate interaction tables.

3. **Target Variable Construction**
   Derive the binary target variable (`will_convert_next_30d`) by comparing the generated synthetic `_actual_conversion_date` against the `GLOBAL_PREDICTION_CUTOFF_DATE` and a 30-day forward window. Ensure non-converters are properly represented with null-safe handling (`pd.NaT`).

4. **Data Preprocessing and Imputation Strategy**
   Split the dataset into training and evaluation sets using a temporal or stratified split. Handle missing values using domain-appropriate imputation strategies (e.g., median/mode imputation for numeric/categorical attributes, or specific default states for missing interaction histories).

5. **Feature Encoding and Scaling**
   Apply one-hot encoding to high-cardinality and nominal categorical features (such as industry or lead source) and scale numerical features using robust scalers to minimize the influence of outliers.

6. **Model Training with Imbalanced Data Handling**
   Train a binary classification model (such as Gradient Boosting or Random Forest) optimized for imbalanced datasets. Implement class weighting techniques, focal loss, or sampling strategies (like SMOTE) inside cross-validation folds to effectively manage the class imbalance between converters and non-converters.

7. **Comprehensive Model Evaluation**
   Evaluate model performance beyond standard accuracy by leveraging metrics suited for imbalanced binary classification, including Precision-Recall AUC (PR-AUC), ROC-AUC, F1-score, and precision-recall trade-off curves at optimal decision thresholds.