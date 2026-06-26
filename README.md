# Customer Churn Prediction — SVM vs KNN

A comparative study of **SVM** and **KNN** classifiers applied to bank customer churn prediction, with metric-based evaluation beyond plain accuracy. Completed as **ML: TASK-05**.

## Overview

The goal is to predict whether a bank customer will churn (`Exited = 1`) or stay (`Exited = 0`) based on their demographic and account information. Because churn datasets are typically imbalanced, this project goes past accuracy alone and evaluates both models on precision, recall, and F1-score.

## Dataset

- **Source:** `Churn_Modelling_ML.csv` — 10,000 bank customer records
- **Features:** Credit score, geography, gender, age, tenure, balance, number of products, credit card ownership, active-member status, estimated salary
- **Target:** `Exited` (1 = churned, 0 = retained)
- **Class distribution:** 7,963 retained vs. 2,037 churned (~20.4% churn rate — imbalanced)
- **Missing values:** None

## Workflow

1. **Preprocessing** — dropped non-predictive identifier columns (`RowNumber`, `CustomerId`, `Surname`), label-encoded categorical features (`Geography`, `Gender`), split the data 80/20 into train/test sets, and standardized features with `StandardScaler`.
2. **SVM** — trained with an RBF kernel, a strong default for non-linear classification boundaries.
3. **KNN — Elbow Method** — tested K values from 1 to 20 and plotted the error rate to find the optimal K.
4. **KNN (final)** — trained with the optimal K identified by the elbow curve.
5. **Evaluation** — accuracy, precision, recall, F1-score, full classification reports, and confusion matrices for both models, plus a grouped bar chart comparing all four metrics side by side.

## Results

| Metric    | SVM (RBF) | KNN (K=11) | Better          |
|-----------|:---------:|:----------:|-----------------|
| Accuracy  | 85.75%    | 84.65%     | SVM             |
| Precision | 80.00%    | 71.08%     | SVM             |
| Recall    | 36.64%    | 36.90%     | KNN (marginal)  |
| F1-Score  | 50.26%    | 48.58%     | SVM             |

**Optimal K:** The elbow method tested K=1 through K=20; the lowest error rate (0.1535) occurred at **K=11**, which was used for the final KNN model.

## Key Takeaways

- **SVM is the stronger overall model** here — higher accuracy, precision, and F1-score than KNN, while recall is essentially tied.
- **Both models struggle with recall on churned customers** (only ~144–145 of 393 actual churners correctly identified by either model). This is a direct consequence of class imbalance — with churners making up just ~20% of the data, both classifiers lean toward predicting the majority "not churned" class.
- **SVM's higher precision (80% vs. 71%)** means fewer false alarms when flagging a customer as likely to churn — valuable in a real-world setting like targeted retention campaigns, where contacting the wrong customer wastes budget.
- **Feature scaling matters** for both SVM and KNN since they rely on distance/margin calculations, so `StandardScaler` was applied before training either model.
- **Future improvements** to boost recall on the minority class could include SMOTE oversampling, class weighting, or trying ensemble methods like Random Forest.

## Repository Contents

```
.
├── Churn_Modelling_ML.csv     # Dataset
├── ML_final_report.ipynb      # Full notebook: preprocessing, training, evaluation, plots
└── README.md
```

## Tech Stack

- Python
- pandas, numpy
- scikit-learn (`train_test_split`, `StandardScaler`, `LabelEncoder`, `SVC`, `KNeighborsClassifier`, `accuracy_score`, `precision_score`, `recall_score`, `f1_score`, `classification_report`, `confusion_matrix`)
- matplotlib, seaborn

## Running the Notebook

```bash
pip install pandas numpy matplotlib seaborn scikit-learn
jupyter notebook ML_final_report.ipynb
```

Make sure `Churn_Modelling_ML.csv` is in the same directory as the notebook before running.
