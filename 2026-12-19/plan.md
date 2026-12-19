1. **Define Global Parameters and Establish SQLite Database Setup**: Establish the `GLOBAL_PREDICTION_CUTOFF_DATE` and initialize an in-memory SQLite database to simulate the enterprise data warehouse environment containing raw lead profiles, company attributes, and timestamped interaction logs.

2. **Generate Synthetic Relational Data**: Populate the database with synthetic tables for sales leads, company attributes, and interaction logs, ensuring that a subset of leads contains realistic conversion timestamps while non-converters explicitly represent missing conversion dates (`pd.NaT`).

3. **Engineer Time-Series Features via SQL**: Write advanced SQL queries utilizing conditional aggregation (`CASE WHEN`), window functions, and date arithmetic (`julianday()`) relative to the `GLOBAL_PREDICTION_CUTOFF_DATE` to extract historical interaction metrics—such as activity counts over the preceding 60 days—while preserving the complete lead population using `LEFT JOIN` operations.

4. **Construct the Binary Target Variable**: Define the binary classification target (`will_convert_next_30d`) by evaluating whether a lead's actual conversion date falls strictly within the 30-day window following the `GLOBAL_PREDICTION_CUTOFF_DATE`.

5. **Perform Exploratory Data Analysis and Data Imputation**: Analyze the feature distributions and class imbalance inherent in the dataset, and implement robust imputation strategies to handle missing demographic and behavioral values without introducing data leakage.

6. **Execute Feature Preprocessing and Transformation**: Apply standard machine learning preprocessing pipelines, including one-hot encoding for categorical variables and numerical scaling, while ensuring transformers are strictly fit on training partitions and applied to validation and test sets.

7. **Train and Validate the Binary Classification Model**: Train a supervised classification model (such as a gradient boosting machine) designed to handle class imbalance, utilizing stratified cross-validation to optimize hyperparameters against appropriate performance metrics.

8. **Evaluate Model Performance**: Assess the final model on an unseen holdout test set using threshold-independent and imbalance-aware metrics such as Precision-Recall AUC (PR-AUC) and F1-score, and analyze the resulting feature importances to provide actionable insights for the sales team.