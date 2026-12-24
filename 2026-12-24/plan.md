Here is the step-by-step implementation guide for building the sales lead conversion prediction pipeline:

1. **Define the Global Prediction Cutoff and Target Generation**
   Establish the `GLOBAL_PREDICTION_CUTOFF_DATE` and process the synthetic dataset to generate the binary target variable (`will_convert_next_30d`). Ensure that leads with non-converting behavior or missing conversion dates are appropriately handled as `pd.NaT` and labeled with a negative class (`0`), while conversions occurring strictly within the 30-day window following the cutoff are labeled positive (`1`).

2. **Extract Time-Series Features via SQL Aggregations**
   Write SQL queries utilizing conditional aggregations (`CASE WHEN`) and date arithmetic functions (such as `julianday()`) to compute historical interaction metrics prior to the cutoff date. Focus on rolling-window features like the number of demo requests, email opens, and support tickets over preceding intervals (e.g., previous 30, 60, and 90 days).

3. **Construct the Master Analytical Dataset (MAD)**
   Perform a `LEFT JOIN` between the core lead demographic/company attribute table and the historical interaction aggregates derived in the previous step. This ensures that every lead in the universe is retained in the final dataset, systematically imputing missing interaction values with logical defaults (e.g., zeros for counts).

4. **Perform Exploratory Data Analysis and Data Imputation**
   Analyze missingness patterns and class imbalance within the feature space. Implement appropriate data imputation strategies—using median/mode for demographic and firmographic attributes and zero-fill for historical behavioral counts—while preserving distributions to prevent data leakage.

5. **Preprocess Features with Encoding and Scaling**
   Transform categorical variables (such as industry, lead source, and region) using one-hot encoding, and normalize numerical features (like company size and historical engagement frequencies) using robust scalers to mitigate the influence of outliers.

6. **Establish Cross-Validation Strategy for Imbalanced Data**
   Set up a stratified time-aware or k-fold cross-validation scheme to handle the inherent class imbalance of sales lead conversion data. Incorporate resampling techniques (such as SMOTE) or algorithmic adjustments (like class weight balancing) strictly within training folds to prevent target leakage.

7. **Train and Tune Binary Classification Models**
   Train baseline and advanced gradient-boosting models (e.g., XGBoost, LightGBM, or CatBoost). Optimize hyperparameters using validation performance metrics tailored for imbalanced classification rather than raw accuracy.

8. **Evaluate Model Performance and Business Impact**
   Assess the final model using robust evaluation metrics including Precision-Recall AUC (PR-AUC), ROC-AUC, Precision, and Recall at optimal decision thresholds. Translate these statistical metrics into business impact terms, such as expected cost savings and prioritization efficiency for the sales team.