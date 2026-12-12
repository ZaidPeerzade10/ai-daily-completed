1. **Define the Global Cutoff Date and Target Variable Construction**  
   Establish the `GLOBAL_PREDICTION_CUTOFF_DATE` and create the binary target variable (`will_convert_next_30d`) by evaluating whether a lead's synthetic `_actual_conversion_date` falls strictly within the 30-day window following the cutoff date, ensuring non-converters are correctly labeled as `NaT` or zero.

2. **Extract Historical Features Using SQL Time-Series Aggregations**  
   Query the database using `LEFT JOIN` operations anchored to the prediction cutoff date to retain all leads, leveraging `julianday()` for date arithmetic and `CASE WHEN` conditional statements to compute rolling historical interaction metrics (e.g., demo requests, email opens) over prior time windows such as the preceding 60 days.

3. **Perform Exploratory Data Analysis and Handle Missing Data Imputation**  
   Analyze missingness patterns across demographic, firmographic, and interaction features, and implement robust imputation strategies—such as median/mode replacement or indicator variables for missing categorical data—to prevent data leakage prior to the cutoff date.

4. **Execute Categorical Encoding and Numerical Scaling**  
   Transform categorical attributes into numerical representations using one-hot encoding while managing high-cardinality features, and apply standard scaling or normalization to continuous numerical variables to prepare a uniform feature matrix for downstream machine learning algorithms.

5. **Split the Dataset with Temporal Integrity**  
   Partition the engineered dataset into training, validation, and test sets using a stratified split to preserve the minority conversion class ratio, ensuring that no future information leaks across the feature extraction and model validation boundaries.

6. **Train the Binary Classification Model on Imbalanced Data**  
   Initialize and train a robust gradient boosting classifier (or similar algorithm) designed for tabular data, incorporating class-weight adjustments, focal loss, or resampling techniques (such as SMOTE) applied strictly to the training split to effectively handle severe class imbalance.

7. **Evaluate Model Performance Using Imbalance-Aware Metrics**  
   Assess the model's predictive capability on the holdout test set by prioritizing metrics tailored for imbalanced classification—such as Precision-Recall AUC (PR-AUC), F1-score, and confusion matrix analysis—rather than relying solely on overall accuracy.