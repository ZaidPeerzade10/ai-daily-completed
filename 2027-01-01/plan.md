1. **Define Cutoff and Target Generation**: Establish the global prediction cutoff date and derive the binary target variable by evaluating whether the actual conversion date occurs strictly within the 30-day window following the cutoff, while appropriately handling non-converters as nulls.

2. **Extract Historical Features via SQL**: Construct SQL queries utilizing conditional aggregations and date arithmetic to compute rolling interaction metrics—such as prior demo requests and communication frequencies—over predefined lookback windows prior to the cutoff date, ensuring all leads are retained via left joins.

3. **Design Imputation and Preprocessing Pipelines**: Construct data preprocessing workflows to handle missing values through domain-specific imputation strategies, apply robust scaling to numerical features, and encode categorical demographic and company attributes using one-hot encoding.

4. **Split Data and Handle Class Imbalance**: Partition the dataset into training, validation, and test sets using a stratified approach to preserve the minority conversion class ratio, and optionally integrate resampling techniques or cost-sensitive learning strategies to address severe class imbalance.

5. **Train and Tune Baseline Classifiers**: Train multiple classification algorithms (such as Logistic Regression, Random Forest, and Gradient Boosting) on the processed training data, optimizing hyperparameters using cross-validation tailored for imbalanced classification metrics.

6. **Evaluate Model Performance**: Assess the final models on the held-out test set using threshold-independent metrics like PR-AUC and ROC-AUC, alongside precision, recall, and F1-score evaluated at an optimal decision threshold aligned with business goals.