# FraudLens
End-to-end credit card fraud detection in Python using ML, feature engineering, threshold tuning, and an interactive prediction UI.

# FraudLens — Credit Card Fraud Detection

##  Project Overview

FraudLens is a machine learning project designed to detect potentially fraudulent credit card transactions in a highly imbalanced dataset.

The project explores transaction behavior, applies statistical analysis and feature engineering, and builds supervised machine learning models to distinguish fraudulent transactions from legitimate ones.

Special attention is given to the class imbalance problem and the importance of selecting an appropriate classification threshold rather than relying only on the default threshold of 0.5.

##  Project Objectives

- Explore and understand credit card transaction data.
- Identify patterns and characteristics associated with fraudulent transactions.
- Apply feature engineering to extract useful information.
- Investigate relationships between transaction amounts and fraud probability.
- Apply statistical hypothesis testing.
- Explore transaction patterns using PCA and K-Means clustering.
- Train and compare multiple machine learning classification models.
- Optimize the classification threshold using validation data.
- Evaluate the selected model on unseen test data.
- Build an interactive interface for testing fraud predictions.

##  Dataset

The project uses a credit card transactions dataset stored as:

`creditcard.csv`

The dataset contains transaction-related features, including:

- `Time`: Time elapsed between transactions in the dataset.
- `Amount`: Transaction amount.
- `V1` to `V28`: Anonymized numerical features.
- `Class`: Target variable:
  - `0`: Legitimate transaction.
  - `1`: Fraudulent transaction.

The dataset is highly imbalanced, meaning fraudulent transactions represent a very small proportion of all transactions.

**Note:** The dataset file is not included in this repository. You must provide it before running the notebook.

##  Project Workflow

### 1. Data Loading and Cleaning

- Load the dataset using Pandas.
- Inspect the dataset structure and data types.
- Check for missing values.
- Detect and remove duplicate records.
- Examine the distribution of the target variable.

### 2. Exploratory Data Analysis (EDA)

Explore the characteristics of the dataset through visualizations and descriptive statistics:

- Fraudulent versus legitimate transaction counts.
- Transaction amount distributions.
- Transaction amount statistics for each class.
- Transaction time distribution.
- Fraud patterns across different hours.

### 3. Feature Engineering

Create additional features to support data analysis and modeling:

| Feature | Description |
|---|---|
| `Hour` | Extracted hour from the transaction time. |
| `Amount_Category` | Groups transactions into amount ranges. |
| `High_Amount_Flag` | Indicates whether the transaction amount exceeds 1000. |
| `Amount_log` | Log-transformed transaction amount using `log1p`. |
| `Time_Diff` | Difference between consecutive transaction times after sorting. |

### 4. Conditional Probability and Statistical Analysis

Investigate the relationship between transaction amounts and fraud occurrence.

The analysis includes:

- Conditional fraud probability across transaction amount categories.
- Fraud counts and fraud rates.
- Lift calculations.
- Normalized cross-tabulation.
- Welch's t-test.
- Mann–Whitney U test.
- Chi-square test.
- Cohen's d effect size.

These analyses help investigate whether transaction characteristics differ between fraudulent and legitimate transactions.

### 5. Dimensionality Reduction and Clustering

Apply unsupervised learning techniques to explore the dataset:

- StandardScaler for feature scaling.
- Principal Component Analysis (PCA) for dimensionality reduction.
- K-Means clustering to group transactions.
- Cluster summaries to explore differences between groups.

### 6. Supervised Machine Learning

The notebook uses a stratified train-validation-test split to preserve the class distribution across the three subsets.

The implemented classification models are:

| Model | Purpose |
|---|---|
| Logistic Regression | Baseline classification model. |
| Random Forest | Ensemble learning using multiple decision trees. |
| HistGradientBoosting | Gradient boosting-based classification. |

### 7. Model Evaluation and Threshold Optimization

Because the dataset is highly imbalanced, model evaluation focuses on metrics beyond accuracy.

The notebook investigates:

- Precision
- Recall
- F1-score
- Precision-Recall AUC (PR-AUC)
- Precision-Recall curves
- Confusion matrix and classification reports

The classification threshold is optimized using validation data to improve the balance between precision and recall.

The test set is reserved for evaluating the selected model after the validation-based selection process.

### 8. Final Model Selection and Export

The best-performing implemented model is selected based on validation performance.

The final artifact is saved as:

`fraud_detection_artifact.joblib`

It contains:

- The selected trained model.
- The selected model name.
- The optimized classification threshold.
- The feature names required for prediction.

### 9. Interactive Fraud Prediction Interface

The notebook includes an interactive interface built with `ipywidgets`.

The interface allows users to:

- Enter transaction feature values.
- Adjust the classification threshold.
- Generate predictions.
- View whether a transaction is classified as potentially fraudulent or legitimate.
- Test the interface using sample and randomly generated feature values.

The interface uses the saved model artifact for prediction.

##  Technologies and Libraries

- Python
- NumPy
- Pandas
- Matplotlib
- Seaborn
- SciPy
- Scikit-learn
- Joblib
- IPywidgets
- Jupyter Notebook / Google Colab

##  Getting Started

### 1. Clone the Repository

```bash
git clone <repository-url>
cd FraudLens
```

### 2. Install Dependencies

```bash
pip install numpy pandas matplotlib seaborn scipy scikit-learn joblib ipywidgets
```

### 3. Add the Dataset

Place `creditcard.csv` in the location expected by the notebook.

The current notebook contains Google Colab code that searches for the dataset in mounted Google Drive.

If you are running it locally, update the dataset-loading path and skip the Google Drive mounting cell.

### 4. Run the Notebook

Open the notebook using Google Colab or Jupyter Notebook and execute the cells in order.

The notebook will perform data analysis, feature engineering, model training, evaluation, and artifact export.

##  Repository Structure

```text
FraudLens/
│
├── FraudLenss_.ipynb
├── README.md
├── CELL_GUIDE.md
├── creditcard.csv
└── fraud_detection_artifact.joblib
```

The dataset and model artifact are generated or provided separately and may not be included in the repository.

##  Important Notes and Limitations

- The dataset is highly imbalanced, so accuracy alone is not sufficient to assess model quality.
- Threshold optimization is performed using validation data.
- The test set should remain separate from model selection and threshold tuning.
- `Time_Diff` represents the difference between consecutive rows after sorting by transaction time; it is not a per-card transaction interval.
- Some engineered features are used for analysis and are not necessarily included in the supervised model's feature set.
- The current notebook implements Logistic Regression, Random Forest, and HistGradientBoosting. XGBoost is not yet implemented.
- The interactive interface is based on `ipywidgets`, not Streamlit.
- Randomly generated interface inputs are synthetic examples and should not be interpreted as real transaction records.

##  Prepared by:

- **Yasmine Ibrahem Mohamed**
- **Salah Ahmed Abdelsabour**

---

**FraudLens — Exploring transaction patterns and applying machine learning to credit card fraud detection.**
