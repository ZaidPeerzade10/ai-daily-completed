1. **Generate Synthetic Dataset & Define Prediction Cutoff**  
   Simulate raw sales lead demographics, company attributes, and historical interaction logs up to a defined global prediction cutoff date. Ensure non-converting leads have null actual conversion dates (`pd.NaT`) and derive the binary target (`will_convert_next_30d`) based on whether the actual conversion occurs strictly within 30 days following the cutoff date.

2. **Execute Time-Series Feature Engineering via SQL**  
   Write SQL queries utilizing conditional aggregations (`CASE WHEN`) and date arithmetic (`julianday()`) to compute historical interaction metrics prior to the cutoff date (e.g., rolling counts of demo requests over the previous 60 days). Use a `LEFT JOIN` strategy from the base leads table to the aggregated logs to ensure zero data loss for leads with no prior interaction history.

3. **Handle Missing Data and Impute Features**  
   Inspect the merged dataset for missing values across demographic, firmographic, and engineered behavioral features. Apply appropriate imputation strategies—such as replacing missing categorical values with explicit "Unknown" categories and numeric features with domain-informed defaults or statistical estimators—to prevent downstream algorithmic failures.

4. **Encode Categorical Variables and Scale Numerical Features**  
   Transform high-cardinality and nominal categorical attributes into numerical formats using one-hot encoding. Standardize or normalize continuous numerical features to ensure all inputs contribute equally to distance-based or gradient-based machine learning algorithms.

5. **Split Data and Construct the Imbalanced Classification Pipeline**  
   Partition the processed feature matrix and target vector into training and testing sets, preserving temporal integrity if applicable. Design a modular machine learning pipeline that incorporates techniques to handle severe class imbalance (such as SMOTE for oversampling or adjusting class weights within the estimator) alongside the chosen binary classification model.

6. **Train, Evaluate, and Validate the Model**  
   Train the binary classification model on the training data and evaluate its predictive performance on the test set. Emphasize metrics tailored for imbalanced data—such as Precision-Recall AUC (PR-AUC), F1-score, and confusion matrices—rather than relying solely on accuracy, and tune decision thresholds to optimize business objectives.