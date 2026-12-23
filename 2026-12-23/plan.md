1. **Define Global Parameters and Generate Synthetic Data**  
   Establish the global prediction cutoff date and generate synthetic relational datasets for leads, company attributes, and timestamped interaction histories, ensuring non-converting leads have null actual conversion dates.

2. **Execute Time-Series Feature Engineering via SQL**  
   Query the database using conditional aggregation and date arithmetic (such as Julian day comparisons and conditional counts) to extract historical interaction features prior to the cutoff date, while preserving the full lead population via left joins.

3. **Construct the Binary Target Variable**  
   Derive the binary classification target by evaluating whether each lead's actual conversion date falls strictly within the 30-day window following the global prediction cutoff date.

4. **Perform Exploratory Data Analysis and Train-Test Splitting**  
   Analyze feature distributions and class imbalance within the dataset, then partition the data into training and evaluation sets using a robust splitting strategy that respects temporal boundaries if applicable.

5. **Execute Data Imputation and Feature Preprocessing**  
   Handle missing values in demographic and attribute columns using appropriate imputation strategies, and apply scaling to numerical features alongside one-hot encoding for categorical variables within a unified preprocessing pipeline.

6. **Train and Tune the Binary Classification Model**  
   Train an appropriate machine learning algorithm suitable for imbalanced tabular data, employing class-weight adjustments or resampling techniques, and optimize hyperparameters via cross-validation.

7. **Evaluate Model Performance Using Imbalance-Aware Metrics**  
   Assess the final model on the held-out test set using evaluation metrics optimized for imbalanced classification, such as Precision-Recall AUC, F1-score, and Confusion Matrices, rather than relying solely on overall accuracy.