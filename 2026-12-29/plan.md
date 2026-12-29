1. **Define the Global Prediction Cutoff and Generate Synthetic Data**: Establish the `GLOBAL_PREDICTION_CUTOFF_DATE` and create a synthetic dataset containing lead demographics, company attributes, historical interactions, and actual conversion dates (`_actual_conversion_date` set to `pd.NaT` for non-converters).

2. **Engineer Time-Series Features via SQL**: Construct an in-memory SQL pipeline to extract time-bounded behavioral features prior to the cutoff date. Use date arithmetic (such as `julianday()`) and conditional aggregations (via `CASE WHEN`) to calculate metrics like rolling interaction counts and recency, ensuring all leads are retained using a `LEFT JOIN`.

3. **Derive the Binary Target Variable**: Define the binary classification target (`will_convert_next_30d`) by evaluating whether a lead's `_actual_conversion_date` falls strictly within the 30-day window following the `GLOBAL_PREDICTION_CUTOFF_DATE`.

4. **Design the Preprocessing and Imputation Pipeline**: Handle missing data for both numerical and categorical features using appropriate imputation strategies, apply one-hot encoding to categorical attributes, and scale numerical features to prepare the feature matrix for modeling.

5. **Train and Evaluate the Classification Model**: Split the data into training and validation sets, train a binary classification model (such as Gradient Boosting or Random Forest) suitable for tabular data, and evaluate performance using metrics robust to class imbalance, specifically Precision-Recall AUC (PR-AUC) and F1-score rather than accuracy alone.