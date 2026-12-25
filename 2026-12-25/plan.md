1. **Define the Global Prediction Cutoff and Generate Synthetic Data**: Establish the `GLOBAL_PREDICTION_CUTOFF_DATE` and create a synthetic dataset containing lead demographics, company attributes, and timestamped historical interaction events, ensuring non-converting leads have null actual conversion dates.

2. **Extract Time-Series Features via SQL**: Build an in-memory SQL database to aggregate historical interaction patterns up to the cutoff date using conditional counts and date arithmetic (such as calculating rolling window metrics like demo requests over the previous 60 days), utilizing left joins to preserve all leads.

3. **Construct the Binary Target Variable**: Derive the target column (`will_convert_next_30d`) by evaluating whether each lead's actual conversion date falls strictly between the global prediction cutoff date and exactly 30 days later.

4. **Design and Apply the Preprocessing Pipeline**: Handle missing data through appropriate imputation strategies, encode categorical demographic and company attributes using one-hot encoding, and scale numerical features to prepare the matrix for model training.

5. **Split Data and Handle Class Imbalance**: Partition the dataset into stratified training and testing sets to preserve the minority conversion class distribution, and optionally apply resampling techniques or adjust class weights to mitigate severe class imbalance.

6. **Train and Validate the Binary Classification Model**: Train a gradient boosting or tree-based classification algorithm on the processed training features and tune hyperparameters using cross-validation tailored for imbalanced metrics.

7. **Evaluate Model Performance**: Assess the final model on the held-out test set using robust evaluation metrics for imbalanced binary classification, focusing on Precision-Recall AUC (PR-AUC), F1-score, and Confusion Matrices alongside standard ROC-AUC.