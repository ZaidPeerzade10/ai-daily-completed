1. **Define the Prediction Setup and Cutoff Date**  
   Establish the global prediction cutoff date to partition historical behavior from future outcomes. Generate or load the synthetic dataset, ensuring actual conversion dates are properly formatted as timestamps for converters and set to missing/null (`pd.NaT`) for non-converters. Construct the binary target variable indicating whether a lead converted within the 30-day window following the cutoff date.

2. **Extract Time-Series Features via SQL Aggregations**  
   Query the lead interaction logs using SQL to compute historical behavioral metrics up to the cutoff date. Implement date arithmetic (such as day-difference functions) and conditional counting (e.g., aggregating support tickets, email opens, or demo requests over rolling windows like the previous 30, 60, or 90 days). Ensure all leads are retained by using left joins against the primary lead demographics table.

3. **Perform Exploratory Data Analysis and Data Imputation**  
   Analyze the distribution of the engineered features, demographic attributes, and class imbalance in the target variable. Handle missing values systematically—applying domain-specific imputation strategies for numerical features (e.g., median or zero-fill for interaction counts) and categorical placeholders for missing demographic attributes.

4. **Execute Preprocessing: Encoding and Feature Scaling**  
   Transform categorical variables (such as industry, lead source, or region) into numerical representations using one-hot encoding, ensuring high-cardinality features are appropriately managed. Standardize or normalize continuous numerical features to prepare them for distance-sensitive or gradient-based machine learning algorithms.

5. **Train and Tune the Binary Classification Model**  
   Split the preprocessed dataset into training and validation sets while preserving the temporal or class distribution structure. Train a robust gradient boosting classifier (such as XGBoost, LightGBM, or CatBoost) designed to handle tabular data and class imbalance, utilizing techniques like class weight adjustments or focal loss if necessary.

6. **Evaluate Model Performance on Imbalanced Data**  
   Assess the trained model using metrics appropriate for imbalanced binary classification, moving beyond standard accuracy. Evaluate performance using Precision-Recall AUC (PR-AUC), ROC-AUC, F1-score, and precision-recall curves at various decision thresholds to ensure the model effectively identifies true converters while minimizing false positives.