1. **Define Global Parameters and Data Generation**  
   Establish the global prediction cutoff date, generate synthetic lead demographic and company attribute tables, and construct historical interaction logs ensuring realistic date distributions where non-converters have null conversion timestamps.

2. **Extract Features via Time-Aware SQL Aggregations**  
   Execute SQL queries utilizing conditional counts and date arithmetic (such as Julian day comparisons relative to the global cutoff date) to build time-windowed interaction features, using left joins to preserve all leads regardless of interaction history.

3. **Construct the Binary Target Variable**  
   Derive the binary classification label by evaluating whether each lead's actual conversion date falls strictly within the 30-day window following the global prediction cutoff date.

4. **Perform Data Imputation and Feature Preprocessing**  
   Handle missing values in demographic, categorical, and numerical features using domain-appropriate imputation strategies, followed by one-hot encoding for categorical variables and feature scaling for numerical attributes.

5. **Split Data and Establish Validation Strategy**  
   Partition the processed dataset into training and evaluation sets, ensuring stratification to preserve the severe class imbalance inherent in the conversion target.

6. **Train and Optimize the Binary Classification Model**  
   Train a robust gradient boosting model designed for imbalanced tabular data, addressing class imbalance through hyperparameter tuning and appropriate weighting strategies.

7. **Evaluate Model Performance Using Imbalance-Aware Metrics**  
   Assess the final model on the holdout set using threshold-independent metrics such as Precision-Recall AUC and ROC-AUC, alongside precision, recall, and F1-score at optimal decision thresholds tailored for lead conversion.