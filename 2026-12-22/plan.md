1. **Setup and Database Initialization**
   Establish an in-memory SQLite database environment and ingest the synthetic raw tables for leads, company attributes, and historical interactions, ensuring all date columns are properly formatted for time-series querying.

2. **Time-Series Feature Engineering via SQL**
   Query the database using a fixed global prediction cutoff date to construct historical aggregates—such as rolling counts of demo requests, email opens, and support tickets over preceding windows (e.g., 30 and 60 days)—using conditional aggregation and date arithmetic, while preserving all leads via outer joins.

3. **Target Variable Generation and Train-Test Splitting**
   Derive the binary classification target by comparing the actual conversion date against the global prediction cutoff date (marking leads that converted within the next 30 days as positive), and split the resulting dataset into stratified training and testing sets to preserve the minority conversion class ratio.

4. **Data Imputation and Preprocessing Strategy**
   Design and fit a preprocessing pipeline on the training data that handles missing values for demographic and interaction features using domain-appropriate imputation strategies, followed by one-hot encoding for categorical attributes and robust scaling for numerical features.

5. **Model Training with Imbalanced Data Handling**
   Train a baseline binary classification model (such as Gradient Boosting or Random Forest), incorporating techniques to handle severe class imbalance—such as class weight adjustments, SMOTE, or specialized objective functions—to optimize learning on the minority conversion class.

6. **Model Evaluation and Threshold Tuning**
   Evaluate the trained pipeline on the test set using metrics suited for imbalanced classification (e.g., Precision-Recall AUC, F1-Score, and Average Precision) rather than mere accuracy, and tune the decision probability threshold to maximize business value based on conversion costs.