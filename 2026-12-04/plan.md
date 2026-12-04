1. **Define Global Parameters and Synthetic Data Generation**: Establish the global prediction cutoff date and generate synthetic datasets for lead profiles, company attributes, and timestamped interaction histories, ensuring non-converting leads have null actual conversion dates.

2. **Extract Historical Features via SQL Aggregation**: Execute SQL queries using conditional aggregation and date arithmetic (such as date comparisons and windowed counts) up to the prediction cutoff date, utilizing left joins to guarantee that all leads—regardless of interaction history—are retained.

3. **Construct the Binary Target Variable**: Derive the target column by evaluating whether each lead's actual conversion date falls strictly within the 30-day window following the global prediction cutoff date, addressing class imbalance expectations.

4. **Perform Exploratory Data Analysis and Data Imputation**: Analyze feature distributions and missingness patterns within the dataset, then apply appropriate imputation strategies for numerical and categorical variables to handle missing lead and company attributes.

5. **Execute Feature Encoding and Scaling**: Transform categorical variables using one-hot encoding and standardize numerical features to prepare a uniform matrix for machine learning algorithms.

6. **Build and Train the Classification Model**: Set up a robust binary classification pipeline (such as gradient boosting) optimized for imbalanced data using techniques like class weight adjustments, threshold tuning, or resampling.

7. **Evaluate Model Performance**: Assess the trained model using metrics suited for imbalanced classification—such as Precision-Recall AUC, F1-score, and Confusion Matrices—via rigorous cross-validation.