1. **Define Global Parameters and Data Generation**  
   Establish the global prediction cutoff date and generate synthetic datasets for leads (demographics and company attributes) and historical interactions. Ensure conversion dates are properly formatted, assigning `pd.NaT` to non-converters, and define the binary target variable based on whether the actual conversion occurs within 30 days following the cutoff date.

2. **Extract Time-Series Features Using SQL**  
   Load the data into an in-memory SQL database and write aggregation queries using conditional logic (`CASE WHEN`) and date arithmetic (`julianday()`) to compute rolling historical interaction metrics (e.g., demo requests over the previous 60 days) relative to the cutoff date. Ensure a `LEFT JOIN` strategy is used to retain all leads, including those with zero interactions.

3. **Data Imputation and Preprocessing**  
   Merge the engineered SQL features with the core lead demographics. Handle missing values using appropriate imputation strategies tailored to numerical and categorical features, and encode categorical variables using one-hot encoding.

4. **Feature Scaling and Train-Test Splitting**  
   Separate the feature matrix from the binary target variable. Scale numerical features using appropriate scalers to ensure zero mean and unit variance, and split the dataset into training and validation sets while preserving the class distribution of the imbalanced target.

5. **Model Training with Imbalance Handling**  
   Train a binary classification model (such as Gradient Boosting or Random Forest) designed to handle tabular data. Implement techniques to address class imbalance—such as adjusting class weights, tuning decision thresholds, or applying resampling methods—to optimize performance on the minority conversion class.

6. **Model Evaluation and Threshold Tuning**  
   Evaluate the trained pipeline on the validation set using metrics suited for imbalanced classification, such as Precision-Recall AUC (PR-AUC), F1-score, and the confusion matrix. Adjust the classification probability threshold to align with business goals regarding false positives and false negatives.