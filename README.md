# Customer Churn Prediction in Banking

A supervised machine learning project that predicts customer churn in retail banking using Logistic Regression and Random Forest classifiers.

## Project Overview

Customer churn poses a major financial challenge to banks. This project builds and compares two classification models on a 5,000-record synthetic banking dataset to identify customers at risk of leaving — enabling proactive retention strategies.

## Repository Structure

```
├── CustomerChurnPrediction.ipynb   # Main notebook (EDA, preprocessing, modeling, evaluation)
├── CustomerChurnPrediction.pdf     # Full project report
└── README.md
```

## Dataset

| Property | Value |
|----------|-------|
| Records | 5,000 |
| Features | 11 |
| Target | `Exited` (0 = stayed, 1 = churned) |
| Class distribution | ~80% stayed / ~20% churned |
| Missing values | None |

**Key features:** CreditScore, Geography, Gender, Age, Tenure, Balance, NumOfProducts, HasCrCard, IsActiveMember, EstimatedSalary

## Methodology

- **EDA** — Churn distribution plot, correlation heatmap, age-based KDE plots
- **Preprocessing** — Label encoding, one-hot encoding, StandardScaler, stratified 80/20 train-test split
- **Models** — Logistic Regression (baseline) vs. Random Forest (ensemble)
- **Evaluation** — Accuracy, F1-Score, ROC-AUC, Confusion Matrix, Feature Importance

## Results

| Model | Accuracy | F1-Score | ROC-AUC |
|-------|----------|----------|---------|
| Logistic Regression | ~0.80 | ~0.25 | ~0.55 |
| Random Forest | ~0.82 | ~0.38 | ~0.70 |

**Random Forest outperformed Logistic Regression** across all metrics, with Age and Balance identified as the most influential churn predictors.

## Key Findings

- Older customers with high account balances are significantly more likely to churn
- Class imbalance (20% churn rate) makes accuracy a misleading metric — F1-Score and ROC-AUC are more informative
- Random Forest better captures non-linear relationships between features

## Future Improvements

- Apply **SMOTE** oversampling to address class imbalance
- Experiment with **XGBoost** and **LightGBM** for improved performance
- Use **SHAP values** for model interpretability
- Deploy model as a **REST API** for real-time scoring in banking CRM systems


## 👥 Authors (Me - Khayal Aliyev and my groupmates)

- Khayal Aliyev
- Aykhan Mirzazada
- Aysu Gadirova

**Course:** Artificial Intelligence | Azerbaijan State Oil and Industry University
