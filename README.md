#  FraudLens — Credit Card Fraud Detection

FraudLens is a machine learning project focused on detecting fraudulent credit card transactions in a highly imbalanced dataset.

The project explores transaction patterns, investigates the relationship between transaction characteristics and fraud, and compares different classification models. It also includes an interactive prediction interface built with `ipywidgets`.

The main challenge is not simply achieving high accuracy, but identifying fraudulent transactions while keeping false alarms under control.

---

##  Project Objectives

- Explore and understand credit card transaction patterns.
- Investigate the effect of transaction amount and time-related features on fraud.
- Apply statistical methods to examine differences between fraudulent and legitimate transactions.
- Explore transaction patterns using PCA and K-Means clustering.
- Train and compare supervised machine learning models.
- Optimize classification thresholds using validation data.
- Evaluate the selected model on an untouched test set.
- Build an interactive interface for testing transaction predictions.

---

##  Project Workflow

The project follows these main stages:

```text
                 Credit Card Dataset
                          |
                    Data Cleaning
                          |
                 Exploratory Data Analysis
                          |
                  Feature Engineering
                          |
              Statistical Analysis
                          |
                 PCA & K-Means
                          |
                Data Splitting
                          |
                Model Training
                          |
              Validation & Comparison
                          |
               Threshold Optimization
                          |
                 Model Selection
                          |
                 Final Test Evaluation
                          |
                 Model Serialization
                          |
               Interactive Prediction
```

---

##  Dataset Overview

The dataset contains credit card transactions with the following main features:

| Feature | Description |
|---|---|
| `Time` | Seconds elapsed between a reference point and the transaction |
| `V1` – `V28` | Anonymized numerical features |
| `Amount` | Transaction amount |
| `Class` | Target variable: 0 for legitimate, 1 for fraudulent |

### Dataset Statistics

After removing duplicate records:

| Metric | Value |
|---|---:|
| Original transactions | 284,807 |
| Duplicate records removed | 1,081 |
| Remaining transactions | 283,726 |
| Legitimate transactions | 283,253 |
| Fraudulent transactions | 473 |
| Fraud percentage | 0.1667% |

No missing values were found in the dataset.

### Class Imbalance

Fraudulent transactions represent only a very small portion of the data. This makes the problem a highly imbalanced classification task.

As a result, accuracy alone is not sufficient to evaluate model performance.

---

##  Exploratory Data Analysis

The EDA stage investigates:

- Class distribution.
- Transaction amount distribution.
- Amount differences between legitimate and fraudulent transactions.
- Transaction activity over time.
- Fraud counts and fraud rates across different hours.

### Key Findings

**1. Transaction Amounts**

The average transaction amount was higher for fraudulent transactions, but the median was lower.

| Statistic | Fraud | Legitimate |
|---|---:|---:|
| Mean amount | 123.87 | 88.41 |
| Median amount | 9.82 | 22.00 |

This difference suggests that a small number of large fraudulent transactions affect the average. Therefore, transaction amount alone is not a reliable indicator of fraud.

**2. Fraud Activity by Hour**

Fraud transactions are not evenly distributed throughout the day.

For example:
- Hour 2 recorded 48 fraudulent transactions, with a fraud rate of approximately 1.451%.
- Hour 11 recorded 53 fraudulent transactions, with a fraud rate of approximately 0.316%.

Looking at fraud rates alongside fraud counts gives a more meaningful picture because the total number of transactions differs between hours.

**3. Amount-Based Fraud Probability**

The overall fraud rate is approximately 0.1667%.

The Very High amount category (above 1,000) recorded a fraud rate of approximately 0.3066%, around 1.84 times the overall rate.

However, the absolute probability remains low. A high transaction amount should not automatically be treated as fraudulent.

---

##  Feature Engineering

Several additional features were created to explore transaction behavior:

| Feature | Purpose |
|---|---|
| `Hour` | Extract the hour of the transaction |
| `Amount_Category` | Group transactions into amount ranges |
| `High_Amount_Flag` | Flag transactions with an amount above 1,000 |
| `Amount_log` | Apply `log(1 + Amount)` to reduce amount skewness |
| `Time_Diff` | Calculate the time gap between consecutive transactions |

**Important:** Not all engineered features were used by the supervised models. The final model feature set consists of `V1`–`V28`, `Amount_log`, and `Time_Diff`.

---

##  Statistical Analysis

Statistical tests were used to investigate whether transaction characteristics differ between legitimate and fraudulent transactions.

The analysis includes:

- Welch's t-test for comparing means when variances may differ.
- Mann–Whitney U test as a non-parametric comparison.
- Welch's t-test on log-transformed transaction amounts.
- Cohen's d to examine effect size.
- Chi-square test for the relationship between amount category and transaction class.

### Selected Results

| Test | p-value |
|---|---:|
| Welch's t-test on Amount | 0.003217 |
| Mann–Whitney U on Amount | 0.00002686 |
| Welch's t-test on log Amount | 0.001973 |
| Mann–Whitney U on Time_Diff | 2.49 × 10⁻⁸ |
| Chi-square: Amount Category vs Class | 8.199 × 10⁻²⁰ |

These results indicate statistically significant differences or associations in the analyzed features. However, statistical significance does not necessarily mean that a feature is sufficiently useful for predicting fraud on its own.

---

##  Dimensionality Reduction & Clustering

PCA and K-Means were explored to investigate the structure of transaction data without relying on supervised labels for clustering.

### PCA
- StandardScaler was fitted using training data.
- PCA was fitted on scaled training data.
- The analysis found that 27 principal components were needed to explain 95% of the variance.

### K-Means
- Five principal components were used as input.
- K-Means was configured with four clusters.
- Clusters were analyzed according to transaction count, fraud count, fraud rate, and average amount.

The clustering analysis provided another perspective on transaction patterns, but it did not produce a clean separation between fraudulent and legitimate transactions.

---

##  Supervised Machine Learning

The supervised learning stage uses the following features:

```python
V1, V2, ..., V28, Amount_log, Time_Diff
```

The data was divided using stratified sampling:

| Split | Number of Transactions |
|---|---:|
| Training | 170,235 |
| Validation | 56,745 |
| Testing | 56,746 |

Stratification preserves the class distribution across the three sets.

### Models Compared

1. Logistic Regression
2. Random Forest
3. HistGradientBoosting
4. XGBoost

Logistic Regression uses a pipeline containing `StandardScaler` and `class_weight='balanced'`. Random Forest and HistGradientBoosting also use class-weighting strategies to account for class imbalance.

---

##  Model Evaluation & Comparison

The project uses several evaluation metrics:

- **Precision:** How many transactions predicted as fraud were actually fraudulent?
- **Recall:** How many actual fraudulent transactions were detected?
- **F1-score:** Harmonic mean of Precision and Recall.
- **PR-AUC:** Area under the Precision-Recall curve, particularly useful for imbalanced classification.
- **ROC-AUC:** Measures the model's ability to distinguish between the two classes.

### Validation Results — Best F1 Threshold

| Model | Threshold | Precision | Recall | F1-score | PR-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 1.0000 | 0.8642 | 0.7447 | 0.8000 | 0.6920 |
| Random Forest | 0.4647 | 0.9474 | 0.7660 | 0.8471 | 0.7863 |
| HistGradientBoosting | 0.9239 | 0.8537 | 0.7447 | 0.7955 | 0.6964 |
| XGBoost | 0.5175 | 0.8902 | 0.7766 | 0.8295 | 0.7982 |

These values are from the recorded validation outputs in the notebook.

### Why PR-AUC?

Because the dataset is highly imbalanced, a model can achieve high accuracy while still failing to detect fraudulent transactions.

PR-AUC focuses on the relationship between Precision and Recall, making it a useful primary metric for comparing models in this project.

---

##  Threshold Optimization

A classification model produces probabilities, but a threshold is needed to convert these probabilities into class predictions.

Instead of automatically using 0.5, the project searches for a threshold that maximizes the F1-score on the validation set.

This allows the model's Precision and Recall balance to be adjusted according to the validation results.

**Data leakage prevention:** Threshold selection is performed using validation data. The test set is kept separate for final evaluation.

---

##  Final Model & Test Results

Based on the recorded validation comparison, XGBoost was selected because it achieved the highest PR-AUC among the four compared models.

| Metric | Final Test Result |
|---|---:|
| Selected model | XGBoost |
| Decision threshold | 0.517452 |
| Precision (Fraud) | 0.9630 |
| Recall (Fraud) | 0.8211 |
| F1-score (Fraud) | 0.8864 |
| Accuracy | 0.9996 |
| ROC-AUC | 0.9764 |
| PR-AUC | 0.8647 |

### Confusion Matrix

| | Predicted Legitimate | Predicted Fraud |
|---|---:|---:|
| Actual Legitimate | 56,648 | 3 |
| Actual Fraud | 17 | 78 |

On the held-out test set, the recorded results show that 78 out of 95 fraudulent transactions were detected, with 3 legitimate transactions incorrectly classified as fraudulent.

---

##  Model Export

The selected model is saved using `joblib` in:

```text
fraud_detection_artifact.joblib
```

The saved artifact contains:

- Trained model.
- Model name.
- Selected decision threshold.
- Expected feature names and order.

This allows the prediction interface to load the trained model without retraining it every time.

---

##  Interactive Prediction Interface

An interactive interface was created using `ipywidgets`.

It provides:
- Input fields for the model's required features.
- A threshold slider.
- A reset button.
- A random sample button for demonstration.
- An analysis button to calculate the fraud probability and display the prediction.

The interface displays:
- Model name.
- Predicted transaction status.
- Fraud probability.
- Current decision threshold.
- Default saved threshold.

**Note:** Randomly generated inputs are synthetic demonstration values, not actual credit card transactions. The notebook also tests the interface using a genuine fraudulent transaction from the test set.

---

- Exploratory Data Analysis.
  
<img width="750" height="393" alt="Class_Distribution" src="https://github.com/user-attachments/assets/a3e62952-e2f5-4947-8e0a-109a6d7fc5a3" />


- PCA and K-Means results.
<img width="691" height="470" alt="PCA_with_Kmeans" src="https://github.com/user-attachments/assets/a5be981d-36f1-4bfa-a567-27b77fc68d3b" />

- Models comparison.

<img width="1971" height="590" alt="Models_Comparison" src="https://github.com/user-attachments/assets/3d48770a-a2da-4c19-9004-92bc526c93e1" />

- Feature importance.
  <img width="889" height="590" alt="Most 15 importance features" src="https://github.com/user-attachments/assets/4ad15617-835b-49d9-ba83-9e898c5a5de9" />

- Interactive prediction interface.
<img width="1392" height="621" alt="image" src="https://github.com/user-attachments/assets/b3aeff54-fe75-4f41-88a7-cecd610696c4" />

---

##  Limitations 

- The dataset is highly imbalanced, which makes fraud detection challenging.
- `Time_Diff` represents the gap between consecutive transactions in the entire dataset, not the gap between transactions from the same card. The dataset used here does not provide a card identifier.
- `Hour`, `Amount_Category`, and `High_Amount_Flag` are used in the exploratory analysis but are not part of the supervised model's final feature set.
- The XGBoost comparison and final test results appear in the notebook's saved outputs, but the XGBoost training implementation is not currently included in the notebook source. The corresponding training code must be added to make the full workflow reproducible from a fresh run.
- The PCA loading and summary cells reference `pca2`, which is not defined in the current notebook source and needs correction.
- The notebook currently uses Google Colab for mounting Google Drive. The dataset path must be adjusted when running locally.

---

##  Future Improvements

- Add the missing XGBoost training implementation and make the model comparison reproducible.
- Fix the PCA loading and summary cells.
- Explore additional feature engineering techniques.
- Investigate other approaches for handling class imbalance.
- Improve the interactive prediction interface.
- Evaluate the model on additional data to assess its generalization.
- Explore more robust validation strategies.

---

##  Technologies Used

- Python
- NumPy
- Pandas
- Matplotlib
- Seaborn
- SciPy
- Scikit-learn
- XGBoost (recorded comparison output; training code still needs to be added)
- Joblib
- Jupyter Notebook
- Google Colab
- ipywidgets

---

##  Project Structure

```text
FraudLens/
│
├── FraudLenss_.ipynb
├── README.md
├── .gitignore
├── requirements.txt
│
└── creditcard.csv
```

The dataset is not included in the repository and should be placed locally before running the notebook.

---

## Created by:

- Yasmine Ibrahem Mohamed
- Salah Ahmed Abdelsabour

---

**FraudLens — Exploring transaction behavior and building a machine learning approach to credit card fraud detection.**
