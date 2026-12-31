Here is the step-by-step implementation guide for building the sales lead conversion prediction pipeline:

1. **Define the Prediction Setup and Cutoff Date**
   Establish the global prediction cutoff date to simulate a realistic production deployment scenario. Use this date to filter historical data, prevent data leakage, and define the observation window for feature generation and the target variable horizon.

2. **Generate or Load Synthetic Dataset**
   Create or ingest the relational tables containing lead demographics, company attributes, and historical interaction logs (e.g., website visits, emails, demo requests). Ensure that non-converting leads have null values (`pd.NaT`) for their actual conversion dates.

3. **Engineer Time-Series Features via SQL**
   Query the interaction logs relative to the global cutoff date using conditional aggregations (`CASE WHEN`) and date arithmetic (`julianday()`). Extract rolling window metrics such as the number of demo requests or support tickets in the previous 30 and 60 days, ensuring you use a `LEFT JOIN` strategy so that every lead is retained even if they have zero historical interactions.

4. **Construct the Binary Target Variable**
   Derive the binary target (`will_convert_next_30d`) by comparing each lead's `_actual_conversion_date` against the `GLOBAL_PREDICTION_CUTOFF_DATE`. Assign a positive class (1) if the conversion occurred strictly within 30 days following the cutoff date, and a negative class (0) otherwise.

5. **Perform Exploratory Data Analysis and Handle Missing Data**
   Analyze feature distributions and class imbalance ratios. Implement a robust data imputation strategy tailored to both numerical and categorical attributes (e.g., median/mean imputation for continuous variables and explicit missing-value indicators for categorical lead attributes).

6. **Preprocess and Transform Features**
   Apply one-hot encoding to high-cardinality and nominal categorical features. Scale numerical features using standard or robust scalers to normalize distributions and ensure stable model convergence.

7. **Train the Binary Classification Model**
   Split the processed dataset into training and validation sets using stratified sampling to preserve the class imbalance ratio. Train a robust binary classification algorithm (such as Gradient Boosting or XGBoost), utilizing class weight adjustments or hyperparameter tuning to effectively handle the imbalanced nature of sales conversions.

8. **Evaluate Model Performance**
   Assess the model on the held-out validation set using metrics appropriate for imbalanced classification—such as Precision-Recall AUC (PR-AUC), F1-score, and Precision@K—rather than relying solely on overall accuracy. Analyze the confusion matrix to optimize the decision threshold based on business costs associated with false positives and false negatives.