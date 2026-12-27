1. **Generate and Prepare Synthetic Relational Data**: Create synthetic datasets for sales leads (demographics and company attributes) and interaction history (timestamps, event types). Establish a global prediction cutoff date, and simulate actual conversion dates (`_actual_conversion_date`), ensuring non-converters are represented as missing values (`NaT`).

2. **Engineer Time-Series Features via SQL**: Construct historical aggregations up to the global prediction cutoff date using SQL. Implement conditional counting (e.g., tracking specific actions like demo requests over rolling windows such as the previous 60 days) using conditional statements, and use date arithmetic functions like Julian day comparisons. Ensure all base leads are preserved in the feature table by utilizing left joins.

3. **Derive the Binary Target Variable**: Define the binary classification target (`will_convert_next_30d`) by evaluating whether a lead's actual conversion date falls within the 30-day window immediately following the global prediction cutoff date.

4. **Design the Data Preprocessing Pipeline**: Set up a robust data transformation pipeline to handle missing values through appropriate imputation strategies for both numerical and categorical features, scale continuous variables, and apply one-hot encoding to categorical attributes.

5. **Split Data and Handle Class Imbalance**: Partition the dataset into training, validation, and test sets using a stratified approach to preserve the class distribution, and address the inherent class imbalance typical of conversion data (e.g., using class weights or sampling techniques within the training split).

6. **Train and Tune Baseline Classification Models**: Train initial binary classification models (such as Gradient Boosting or Random Forest) on the processed training data, and optimize hyperparameters using cross-validation.

7. **Evaluate Model Performance on Imbalanced Metrics**: Assess the trained models on the validation and test sets using metrics suited for imbalanced classification—such as Precision-Recall AUC (PR-AUC), F1-score, and confusion matrices—rather than relying solely on accuracy.