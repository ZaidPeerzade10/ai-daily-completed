Here is the end-to-end implementation plan for the sales lead conversion pipeline:

1. **Synthetic Data Generation and Cutoff Setup**
   Generate synthetic datasets for leads, company attributes, and timestamped interaction logs (e.g., website visits, demo requests, emails). Establish a global prediction cutoff date, and deterministically assign actual conversion timestamps to a subset of leads while setting non-converters to missing values.

2. **Time-Series Feature Engineering via SQL**
   Construct a feature extraction query using a SQLite in-memory database. Perform left joins from the master lead table to historical interaction logs, utilizing date arithmetic (`julianday`) and conditional aggregation (`CASE WHEN`) to calculate rolling-window features (such as demo requests or email opens) strictly prior to the global prediction cutoff date.

3. **Target Variable Creation and Exploratory Data Split**
   Derive the binary classification target by evaluating whether each lead's actual conversion date falls within the 30-day window immediately following the global prediction cutoff date. Handle class imbalance awareness and perform a stratified train-validation-test split to preserve the conversion base rate across partitions.

4. **Missing Value Imputation and Data Preprocessing**
   Design a robust preprocessing pipeline using scikit-learn. Implement appropriate imputation strategies (e.g., median or constant filling for missing numerical metrics, categorical mode or missing-indicators for categorical attributes) and apply one-hot encoding to high-cardinality and nominal demographic features.

5. **Feature Scaling and Class Imbalance Mitigation**
   Apply standard scaling or robust scaling to numerical features to stabilize gradient-based or distance-based algorithms. Address the severe class imbalance typical of conversion datasets by integrating resampling techniques (such as SMOTE) strictly within the training folds or by configuring algorithmic class weight adjustments.

6. **Model Training and Hyperparameter Tuning**
   Train baseline and advanced binary classification models (such as Logistic Regression, Random Forest, and Gradient Boosting algorithms like XGBoost or LightGBM). Optimize hyperparameters using cross-validation while prioritizing ranking and precision-recall metrics suited for imbalanced distributions.

7. **Model Evaluation and Threshold Optimization**
   Evaluate the final model on the held-out test set using threshold-independent metrics (Area Under the ROC Curve and Precision-Recall AUC). Tune the decision threshold dynamically to maximize business utility (balancing precision and recall based on sales team capacity) and generate calibration curves to ensure reliable probability estimates.