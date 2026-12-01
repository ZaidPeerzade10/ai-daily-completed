Here are the implementation steps for developing a machine learning pipeline to predict sales lead conversion:

1.  **Data Generation and Initial Setup:**
    *   Create synthetic datasets for `leads` (containing `lead_id`, `creation_date`, lead demographics, and company attributes) and `interactions` (containing `lead_id`, `interaction_date`, `interaction_type`).
    *   For each lead, simulate an `_actual_conversion_date`. Crucially, set `_actual_conversion_date` to `pd.NaT` for leads that do not convert to customers.
    *   Define a `GLOBAL_PREDICTION_CUTOFF_DATE`. This date acts as the "present" for both feature engineering and target variable creation, ensuring no future information "leaks" into the features.

2.  **Target Variable Creation:**
    *   For each lead, create the binary target variable `will_convert_next_30d`. This variable will be `True` if the `_actual_conversion_date` for that lead falls within the 30-day window *immediately following* the `GLOBAL_PREDICTION_CUTOFF_DATE` (i.e., `GLOBAL_PREDICTION_CUTOFF_DATE < _actual_conversion_date <= GLOBAL_PREDICTION_CUTOFF_DATE + 30 days`). Otherwise, `will_convert_next_30d` will be `False`.

3.  **Time-Series Feature Engineering (SQL/Pandas):**
    *   From the `interactions` dataset, engineer time-series features for each lead, aggregating interaction data *only up to* the `GLOBAL_PREDICTION_CUTOFF_DATE`.
    *   Examples of features to create include:
        *   Total number of interactions.
        *   Counts of specific `interaction_type` (e.g., 'demo_request', 'email_open', 'page_view') within various look-back windows (e.g., last 7, 30, 60 days before the cutoff). Use conditional counting (e.g., `CASE WHEN`) for specific interaction types.
        *   Time (in days) since the last interaction.
        *   Average interaction frequency in a given period.
    *   Use SQL-like aggregations (e.g., pandas `groupby` with `julianday()` for date arithmetic, or `pandasql`) and perform a `LEFT JOIN` with the `leads` DataFrame to ensure all leads are included, even those with no historical interactions.

4.  **Dataset Integration and Feature Identification:**
    *   Merge the `leads` DataFrame (which contains demographic and company attributes) with the newly engineered time-series features from Step 3 into a single master DataFrame.
    *   Identify and categorize features within this merged dataset into numerical, categorical, and the target variable.

5.  **Data Preprocessing: Imputation, Encoding, and Scaling:**
    *   **Missing Value Imputation:** Address `NaN` values in the dataset. For numerical features, consider imputation strategies like mean or median. For categorical features, use mode imputation or add a dedicated 'Missing' category.
    *   **Categorical Encoding:** Apply One-Hot Encoding to all identified categorical features to convert them into a numerical format suitable for machine learning models.
    *   **Numerical Scaling:** Apply a scaling technique (e.g., `StandardScaler` or `MinMaxScaler`) to all numerical features to normalize their ranges and prevent features with larger magnitudes from disproportionately influencing the model.

6.  **Model Training, Prediction, and Evaluation for Imbalanced Data:**
    *   **Data Splitting:** Split the preprocessed master DataFrame into training and testing sets.
    *   **Model Selection and Training:** Choose an appropriate binary classification model (e.g., Logistic Regression, Random Forest, Gradient Boosting like XGBoost or LightGBM). Train the chosen model on the training data. Given the likely class imbalance (fewer conversions than non-conversions), consider techniques like adjusting `class_weight` parameters in the model, using oversampling methods (e.g., SMOTE) for the minority class, or undersampling methods for the majority class during training.
    *   **Prediction:** Use the trained model to generate predictions (either class labels or probabilities) on the held-out test set.
    *   **Evaluation:** Evaluate the model's performance using metrics appropriate for imbalanced datasets, such as:
        *   **ROC AUC score**
        *   **Precision, Recall, and F1-score** (paying close attention to the positive class performance)
        *   **Confusion Matrix**
        *   **Precision-Recall Curve**.