1. **Set Up the Global Prediction Environment and Synthetic Data Generation**: Define the global prediction cutoff date and generate a synthetic relational dataset containing lead demographics, company attributes, and timestamped historical interaction logs (e.g., emails, calls, demo requests) where a subset of leads includes actual conversion dates while non-converters are explicitly assigned null values.

2. **Execute Time-Series Feature Engineering via SQL**: Construct a SQL feature store extraction pipeline using date arithmetic and conditional aggregation up to the global cutoff date to generate behavioral features (such as rolling counts of interaction types over prior 30-day and 60-day windows), ensuring all base leads are preserved using outer joins.

3. **Formulate the Binary Target and Perform Exploratory Data Analysis**: Derive the binary target variable indicating whether a lead converted within 30 days following the cutoff date, and analyze the resulting class imbalance, feature distributions, and missingness patterns to inform downstream preprocessing strategies.

4. **Design the Data Preprocessing and Imputation Pipeline**: Build a robust preprocessing pipeline using column transformers and custom imputers to handle missing categorical and numerical values appropriately based on domain logic (e.g., zero-filling interaction counts and median-imputing demographic attributes).

5. **Apply Feature Encoding and Scaling**: Transform the processed features by scaling continuous numerical variables to standard distributions and applying one-hot encoding to categorical attributes, ensuring the transformations strictly fit on training data and transform validation/test sets to prevent data leakage.

6. **Train and Tune the Binary Classification Model**: Train a gradient boosting classifier (or similar robust algorithm) optimized for handling imbalanced data by tuning class weights and hyperparameters via cross-validation using precision, recall, and PR-AUC as the primary evaluation metrics.

7. **Evaluate Model Performance and Threshold Optimization**: Assess the final model on an out-of-time holdout set, generate precision-recall and ROC curves, and calibrate the decision probability threshold to maximize business value (e.g., balancing conversion capture against sales team outreach capacity).