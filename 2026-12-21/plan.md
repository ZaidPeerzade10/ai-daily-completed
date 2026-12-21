1. **Data Generation and Schema Definition**: Generate synthetic datasets for leads, company attributes, and historical interaction events, establishing a fixed `GLOBAL_PREDICTION_CUTOFF_DATE` and ensuring non-converting leads have `pd.NaT` for their actual conversion dates.

2. **Time-Series Feature Engineering via SQL**: Construct historical aggregation queries using conditional counts and date arithmetic (such as `julianday`) to extract lead interaction features prior to the cutoff date (e.g., activity in the previous 30 and 60 days), utilizing `LEFT JOIN` operations to preserve all leads.

3. **Target Variable Creation and Exploratory Analysis**: Define the binary classification target (`will_convert_next_30d`) by evaluating whether the lead's actual conversion date falls within a 30-day window following the global prediction cutoff date, and analyze the class imbalance distribution.

4. **Data Preprocessing and Imputation**: Handle missing values in demographic and behavioral features using domain-appropriate imputation strategies, apply robust scaling to numerical features, and perform one-hot encoding on categorical attributes.

5. **Train-Validation Splitting**: Partition the processed dataset into training and validation sets, maintaining the temporal structure and class distribution of the target variable across splits to prevent data leakage.

6. **Model Training with Imbalance Handling**: Train a binary classification model (such as Gradient Boosting or Random Forest) incorporating techniques to handle class imbalance, such as class weight adjustments or threshold tuning.

7. **Model Evaluation and Threshold Optimization**: Evaluate the model on the validation set using metrics suited for imbalanced classification—such as Precision-Recall AUC, F1-score, and Confusion Matrices—and optimize the decision threshold based on business costs associated with false positives and false negatives.