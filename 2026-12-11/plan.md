1. **Data Generation and Schema Definition**: Set up a synthetic dataset simulating sales leads, company attributes, and timestamped interaction logs. Define the global prediction cutoff date and generate the ground-truth conversion dates (using `pd.NaT` for non-converters) to establish the binary classification target.

2. **Time-Series Feature Engineering via SQL**: Construct SQL queries using conditional aggregation (`CASE WHEN`) and date arithmetic (`julianday()`) to extract historical interaction patterns—such as demo requests or email opens—over specific lookback windows prior to the cutoff date. Ensure all leads are retained using a `LEFT JOIN` strategy.

3. **Target Labeling and Exploratory Data Analysis**: Create the binary target variable indicating whether a lead converted within 30 days following the cutoff date. Analyze class imbalance, missing value distributions, and feature correlations to inform downstream preprocessing decisions.

4. **Data Preprocessing and Imputation Strategy**: Build a robust transformation pipeline that handles missing values for both numerical and categorical features using domain-appropriate imputation techniques (e.g., median/constant filling for missing interaction counts or demographic attributes).

5. **Feature Encoding and Scaling**: Apply one-hot encoding to categorical company and demographic attributes while dropping the first category to avoid multicollinearity. Scale numerical features using standard or robust scalers to stabilize gradient-based and distance-based machine learning models.

6. **Model Selection and Handling Class Imbalance**: Initialize a binary classification algorithm (such as Gradient Boosting or Random Forest) and configure strategies to address severe class imbalance, such as incorporating class weight adjustments or implementing synthetic oversampling techniques.

7. **Model Training and Cross-Validation**: Set up a stratified cross-validation strategy to train the pipeline while preventing data leakage. Optimize model hyperparameters using appropriate search techniques evaluated against the imbalanced data distribution.

8. **Model Evaluation and Threshold Tuning**: Evaluate the final pipeline on an unseen test set using metrics suited for imbalanced classification—such as Precision-Recall AUC (PR-AUC) and F1-score—rather than relying solely on accuracy. Optimize the decision probability threshold to align with business objectives regarding false positives and false negatives.