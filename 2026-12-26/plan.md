Here is the 7-step implementation plan for building the sales lead conversion pipeline:

1. **Synthetic Data Generation and Cutoff Setup**
   Define the global prediction cutoff date and generate synthetic datasets for lead demographics, company attributes, and timestamped interaction logs. Ensure the actual conversion date field is properly populated for converted leads and set to missing (`pd.NaT`) for non-converters.

2. **Time-Series Feature Engineering via SQL**
   Construct SQL queries leveraging conditional aggregation (`CASE WHEN`) and date arithmetic (`julianday()`) to extract historical interaction patterns relative to the cutoff date. Use `LEFT JOIN` operations anchored on the lead dimension table to compute rolling windows (e.g., number of demo requests or emails in the preceding 60 days) while guaranteeing that all leads are retained regardless of interaction history.

3. **Target Variable Definition**
   Derive the binary target variable for classification by evaluating whether each lead's actual conversion date falls strictly within the 30-day window following the global prediction cutoff date.

4. **Data Cleaning and Imputation Strategy**
   Inspect the merged feature set for missing values across demographic, firmographic, and behavioral attributes. Implement a robust imputation strategy tailored to data types (e.g., median/mean for numerical features, dedicated missingness categories for categorical variables) to prevent data leakage from the future.

5. **Feature Encoding and Scaling**
   Preprocess the feature matrix by applying one-hot encoding to high-cardinality and nominal categorical variables. Standardize or normalize continuous numerical features to ensure algorithms sensitive to feature scales perform optimally.

6. **Dataset Splitting and Handling Class Imbalance**
   Partition the processed dataset into training, validation, and test sets using a temporal or stratified split to mirror real-world deployment conditions. Address the inherent class imbalance of sales conversions using resampling techniques (such as SMOTE) or by adjusting class weights within the model configuration.

7. **Model Training, Evaluation, and Iteration**
   Train a baseline binary classification model and iteratively optimize advanced algorithms (e.g., Gradient Boosting or XGBoost). Evaluate performance using metrics suited for imbalanced classification—such as Precision-Recall AUC (PR-AUC), F1-score, and ROC-AUC—rather than relying solely on overall accuracy.