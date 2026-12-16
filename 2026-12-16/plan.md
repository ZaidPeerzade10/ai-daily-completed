1. **Define the Global Prediction Cutoff and Generate Synthetic Data**: Establish the `GLOBAL_PREDICTION_CUTOFF_DATE` and generate a synthetic dataset comprising lead demographics, company attributes, historical interactions, and actual conversion dates (ensuring non-converters are marked as `pd.NaT`).

2. **Engineer Time-Series Features Using SQL**: Construct a SQL-based feature engineering pipeline using `LEFT JOIN` to preserve all leads, leveraging `julianday()` for date arithmetic and conditional aggregation (`CASE WHEN`) to calculate rolling-window metrics such as the number of demo requests over the previous 60 days relative to the cutoff date.

3. **Derive the Binary Target Variable**: Create the target label (`will_convert_next_30d`) by evaluating whether a lead's `_actual_conversion_date` falls strictly between the `GLOBAL_PREDICTION_CUTOFF_DATE` and exactly 30 days post-cutoff.

4. **Design the Data Preprocessing and Imputation Pipeline**: Build a robust preprocessing pipeline that handles missing values through appropriate imputation strategies for numerical and categorical features, applies one-hot encoding to high-cardinality and nominal categorical variables, and scales numerical features.

5. **Train the Binary Classification Model with Imbalance Handling**: Train a supervised classification model designed for tabular data, incorporating strategies to mitigate class imbalance—such as class weight adjustments, threshold tuning, or resampling techniques—to optimize performance on the minority conversion class.

6. **Evaluate Model Performance**: Assess the trained model using evaluation metrics tailored for imbalanced binary classification, focusing on Precision, Recall, F1-Score, and Area Under the Precision-Recall Curve (PR-AUC) alongside ROC-AUC to ensure reliable generalization on unseen data.