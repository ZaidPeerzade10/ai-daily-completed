Here is the end-to-end implementation plan for the sales lead conversion prediction pipeline:

1. **Synthetic Data Generation and Cutoff Definition**
   Generate synthetic datasets for leads, company attributes, and timestamped interaction logs (e.g., emails, demo requests, website visits). Establish a fixed global prediction cutoff date to prevent data leakage and define the binary target variable by checking if a lead's actual conversion date falls within a 30-day window strictly after the cutoff date.

2. **Time-Series Feature Engineering via SQL**
   Construct retrospective features using windowed SQL aggregations up to the global prediction cutoff date. Compute rolling interaction metrics (such as counts of demo requests or support tickets over the previous 30, 60, and 90 days) utilizing conditional statements and date arithmetic, ensuring that all leads are retained via left joins against historical logs.

3. **Data Preprocessing and Missing Value Imputation**
   Perform exploratory data analysis to identify missing values and data types. Apply strategic imputation techniques—such as median/mean imputation for numerical demographics and assigning explicit categorical flags for missing text or categorical attributes—to prepare the feature matrix for modeling.

4. **Feature Encoding and Scaling**
   Transform processed features into machine-readable formats by applying one-hot encoding to high-cardinality and nominal categorical variables. Standardize numerical features using robust scalers to ensure all inputs are on a comparable scale for distance-based or gradient-based algorithms.

5. **Dataset Splitting and Class Imbalance Strategy**
   Split the processed dataset into training, validation, and test sets using stratified sampling to preserve the minority conversion class distribution. Address severe class imbalance by implementing techniques such as Synthetic Minority Over-sampling (SMOTE) on the training set or adjusting class weights within the model configuration.

6. **Model Training and Hyperparameter Tuning**
   Train a baseline binary classification model (such as Logistic Regression) followed by more advanced ensemble models like XGBoost or LightGBM. Optimize hyperparameters using cross-validation focused on maximizing metrics suitable for imbalanced datasets.

7. **Model Evaluation and Threshold Optimization**
   Evaluate the final model on the held-out test set using threshold-agnostic metrics such as Precision-Recall AUC (PR-AUC) and ROC-AUC, alongside confusion matrices and F1-scores. Optimize the classification decision threshold specifically to balance precision and recall based on business constraints for sales outreach.