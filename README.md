# Credit Risk Modeling & Probability of Default Estimation

An end-to-end machine learning project for estimating loan default probabilities using historical LendingClub data, with a focus on predictive performance, probability calibration, and model explainability.

## Project Overview

Accurately estimating the probability of default (PD) is essential for managing credit risk and supporting informed lending decisions.

This project develops and evaluates machine learning models using borrower characteristics, financial information, credit history, and established loan terms to estimate default risk for originated loans.

The main objectives are to:

- Identify key factors associated with loan default.
- Compare statistical and machine learning models.
- Evaluate model performance across time.
- Improve probability estimates through calibration.
- Interpret global and individual predictions using SHAP.

## Dataset

**Source:** [LendingClub Loan Data — Kaggle](https://www.kaggle.com/datasets/wordsforthewise/lending-club)

| Dataset characteristic | Value |
|---|---:|
| Original records | 2,260,701 |
| Original variables | 151 |
| Cleaned loan records | 776,277 |
| Overall default rate | 15.15% |

The analysis focuses on loans that reached contractual maturity by the assumed observation cutoff and have resolved repayment outcomes.

**Target variable:**

- `0` — Fully Paid
- `1` — Charged Off or Default

### Chronological Data Split

| Dataset | Loan origination period | Observations | Proportion |
|---|---|---:|---:|
| Training | June 2007 – July 2015 | 555,120 | 71.51% |
| Validation | August – November 2015 | 101,131 | 13.03% |
| Test | December 2015 – March 2016 | 120,026 | 15.46% |

The chronological split provides a retrospective out-of-time evaluation, allowing model performance to be assessed on more recent loans.

## Methodology

### Data Cleaning and Exploratory Analysis

- Removed post-origination variables to prevent target leakage.
- Applied a maturity restriction to reduce bias associated with unresolved loan outcomes.
- Examined feature distributions, default patterns, missingness, and historical feature availability.
- Investigated feature relationships using Pearson and Spearman correlations and mutual information.

### Feature Engineering and Preprocessing

- Engineered loan-to-income ratio and credit history length.
- Created missingness indicators.
- Applied numerical imputation and categorical encoding.
- Used logarithmic transformations and standardization for Logistic Regression.
- Fitted preprocessing pipelines exclusively on training data.

### Model Development and Optimization

Three classification models were developed and compared:

- Logistic Regression
- Random Forest
- XGBoost

Hyperparameter tuning was performed using the chronological validation set, with ROC-AUC as the primary selection metric.

Spline-based Logistic Regression was also explored to assess the predictive value of nonlinear transformations.

### Probability Calibration

Platt scaling and isotonic regression were compared to improve XGBoost's probability estimates.

Platt scaling was selected based on validation performance and its ability to improve probability estimation while preserving discrimination.

## Final Model Performance

| Metric | Logistic Regression | XGBoost | Calibrated XGBoost |
|---|---:|---:|---:|
| ROC-AUC ↑ | 0.7113 | 0.7200 | **0.7200** |
| Average Precision ↑ | 0.3042 | 0.3226 | **0.3226** |
| KS Statistic ↑ | 0.3077 | 0.3198 | **0.3198** |
| Brier Score ↓ | 0.1248 | 0.1233 | **0.1229** |
| Log Loss ↓ | 0.4039 | 0.3988 | **0.3974** |

Calibrated XGBoost achieved the strongest overall test performance, combining better discrimination than Logistic Regression with improved probability estimation.

![Model Performance Curves](figures/test_performance_curves.png)

### Probability Calibration

| Measure | Value |
|---|---:|
| Observed default rate | 15.97% |
| Uncalibrated XGBoost mean PD | 13.85% |
| Calibrated XGBoost mean PD | 14.69% |

Calibration reduced the gap between predicted and observed default rates, although some underestimation remained.

### Classification Threshold Analysis

Different probability thresholds were evaluated to illustrate the trade-off between detecting defaults and incorrectly flagging non-defaulting borrowers.

At a 20% probability threshold, the model identified 49.87% of actual defaults while flagging 25.84% of the test portfolio.

No operational lending threshold was selected because financial costs and lender risk tolerance were not specified.

## Model Explainability

SHAP was used to interpret XGBoost predictions at both global and individual levels.

### Global Feature Importance

![SHAP Feature Importance](figures/shap_feature_importance.png)

The most influential individual features include loan sub-grade, recent credit activity, debt-to-income ratio, loan-to-income ratio, and FICO score.

The importance of loan-to-income highlights the contribution of the engineered affordability feature.

### Feature Effects

![SHAP Summary Plot](figures/shap_summary.png)

Higher debt burdens and recent credit activity generally contribute to higher predicted default risk, while higher income and FICO scores generally reduce predicted risk.

Individual SHAP waterfall plots are also included in the explainability notebook to illustrate how different borrower characteristics contribute to individual predictions.

SHAP contributions explain the underlying XGBoost model in log-odds and should not be interpreted as causal effects.

## Repository Structure

| Notebook | Description |
|---|---|
| [01 — Data Cleaning](notebooks/01_Data_Cleaning.ipynb) | Data quality, target definition, and leakage prevention |
| [02 — Exploratory Data Analysis](notebooks/02_EDA.ipynb) | Exploratory analysis and feature relationships |
| [03 — Data Preprocessing](notebooks/03_Data_Preprocessing.ipynb) | Feature engineering and preprocessing pipelines |
| [04 — Baseline Modeling](notebooks/04_Baseline_Modeling.ipynb) | Baseline model training and comparison |
| [05 — Model Optimization](notebooks/05_Model_Optimization.ipynb) | Hyperparameter tuning and probability calibration |
| [06 — Final Evaluation](notebooks/06_Final_Evaluation.ipynb) | Out-of-time evaluation and threshold analysis |
| [07 — Model Explainability](notebooks/07_Model_Explainability.ipynb) | Global and individual SHAP explanations |

## Limitations

- The dataset contains historically accepted loans, limiting generalization to the entire applicant population.
- The maturity restriction limits the test set to 36-month loans.
- The observation cutoff is inferred from available payment records.
- The chronological split accounts for origination dates but not when individual loan outcomes became known.
- Features such as sub-grade and interest rate incorporate LendingClub's existing underwriting decisions.
- Residual underestimation of default probabilities remains after calibration.
- The model is intended for analytical and educational purposes rather than operational lending decisions.

## Technologies Used

| Category | Tools |
|---|---|
| Programming | Python |
| Data Manipulation | Pandas, NumPy |
| Machine Learning | Scikit-learn, XGBoost |
| Statistical Analysis | SciPy |
| Visualization | Matplotlib, Seaborn |
| Model Explainability | SHAP |
| Development Environment | Google Colab |
| Data and Model Storage | Parquet, Joblib |
