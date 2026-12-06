1. **Define Global Parameters and Data Generation**
   Establish the global prediction cutoff date and generate the synthetic dataset, ensuring lead demographics, company attributes, and interaction histories are created with realistic distributions and missing values. Explicitly handle conversion timestamps by assigning the actual conversion date for successful leads and setting it to missing (`pd.NaT`) for non-converters.

2. **Extract Time-Series Features via SQL**
   Build an in-memory SQL database from the synthetic data and write aggregation queries up to the global prediction cutoff date. Compute rolling window metrics—such as interaction counts over the previous 60 days using conditional statements and date arithmetic—while using left joins to ensure every lead from the base table is retained regardless of interaction history.

3. **Define Target Variable and Preprocess Data**
   Derive the binary classification target by evaluating whether a lead's actual conversion date falls within the 30-day window following the global prediction cutoff date. Concurrently, separate feature columns by data type and design a preprocessing pipeline that handles missing value imputation, scales continuous numerical features, and applies one-hot encoding to categorical attributes.

4. **Split Data and Train the Imbalanced Classification Model**
   Partition the preprocessed dataset into training and validation sets while preserving the class distribution of the target variable. Train a gradient-boosting binary classification model using techniques designed to handle class imbalance, such as applying algorithmic class weighting or adjusting decision thresholds.

5. **Evaluate Model Performance**
   Assess the trained model on the validation set using metrics appropriate for highly imbalanced binary classification, prioritizing Precision-Recall AUC (PR-AUC), the F1-score, and precision-recall curves over standard accuracy. Analyze the confusion matrix to evaluate the model's operational trade-offs between false positives and false negatives for sales lead prioritization.