# Credit Card Fraud Detection

A machine learning project focused on identifying fraudulent credit card transactions using supervised learning techniques, with particular attention to **class imbalance, preprocessing, model evaluation, and classification thresholds**.

## 🎯 Project Objective

The objective is to build a machine learning pipeline that can distinguish between legitimate and fraudulent credit card transactions.

Since fraudulent transactions represent a very small percentage of the dataset, the project focuses on identifying fraud effectively rather than relying only on overall accuracy.

## 📊 Dataset

**Source:** [Kaggle – Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)

The dataset contains credit card transactions made by European cardholders in September 2013.

| Description | Value |
|---|---:|
| Total transactions | 284,807 |
| Legitimate transactions | 284,315 |
| Fraudulent transactions | 492 |
| Total features | 30 |
| Target column | `Class` |
| Fraud percentage | 0.172% |

### Features

- `Time`: Seconds elapsed between the first transaction and each transaction.
- `V1` – `V28`: PCA-transformed anonymized features.
- `Amount`: Transaction amount.
- `Class`: Target variable.

**Target values:**
- `0` – Legitimate transaction
- `1` – Fraudulent transaction

## 🛠️ Technologies & Libraries

- Python
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- Imbalanced-learn

## 🔍 Project Workflow

### 1. Exploratory Data Analysis (EDA)
- Understanding dataset structure.
- Checking missing values and duplicates.
- Analyzing class distribution.
- Exploring feature distributions.
- Understanding relationships between features.

### 2. Data Preprocessing
- Separating features and target.
- Stratified train, validation, and test splitting.
- Scaling numerical features using `StandardScaler`.
- Applying `ColumnTransformer` for feature-specific preprocessing.
- Building reusable preprocessing pipelines.

### 3. Handling Class Imbalance

The dataset is highly imbalanced, so different approaches are explored:

- Baseline classification without imbalance handling.
- Class weighting.
- SMOTE (Synthetic Minority Over-sampling Technique).

### 4. Model Development

Different classification approaches are evaluated:

- Dummy Classifier (baseline).
- Logistic Regression.
- Random Forest Classifier.

### 5. Model Evaluation

Since accuracy can be misleading for imbalanced datasets, multiple evaluation metrics are considered:

- Precision
- Recall
- F1-Score
- Confusion Matrix
- ROC-AUC
- PR-AUC (Average Precision Score)

### 6. Threshold Analysis

Experimenting with different classification thresholds to understand the trade-off between precision and recall.

Thresholds explored:
- 0.1
- 0.5
- 0.9

### 7. Cross-Validation

Using `StratifiedKFold` to evaluate model performance across multiple folds while maintaining class proportions.

### 8. Feature Experiments

Comparing different preprocessing strategies:

- Baseline preprocessing.
- Log transformation of the `Amount` feature.
- Removing the `Time` feature.



## 💡 Key Learning Outcomes

Through this project, I explored:

- Working with highly imbalanced datasets.
- Building end-to-end Scikit-learn pipelines.
- Feature scaling and transformation.
- Stratified train-validation-test splitting.
- Cross-validation for model evaluation.
- Class weighting and SMOTE.
- Understanding precision-recall trade-offs.
- Selecting classification thresholds.
- Comparing multiple machine learning experiments.

## 🚀 Future Improvements

- Experiment with XGBoost and other ensemble models.
- Perform hyperparameter tuning.
- Explore feature importance and permutation importance.
- Compare additional resampling techniques.
- Optimize classification thresholds based on business requirements.
- Save and deploy the best-performing model.

## 📌 Project Status

Currently exploring different preprocessing strategies, imbalance-handling techniques, and model evaluation approaches to improve fraud detection performance.

---

**Disclaimer:** This is an educational machine learning project and is not intended for real-world financial transaction processing.
