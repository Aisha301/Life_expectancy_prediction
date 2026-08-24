# Life Expectancy Prediction Using Machine Learning

## Project Overview

This project develops and compares machine learning regression models to
predict an individual's **age at death** using demographic and
lifestyle-related characteristics.

The project uses the **Updated Quality of Life** dataset containing
10,000 observations. The analysis explores whether factors such as
gender, occupation, working hours, rest, sleep, and exercise can be used
to predict age at death.

The project follows a structured data preparation and modelling workflow
and compares **Support Vector Regression (SVR)** with **Ordinary Least
Squares (OLS) Linear Regression**.

## Objectives

-   Prepare and transform demographic and lifestyle data for machine
    learning.
-   Reduce feature dimensionality using Principal Component Analysis
    (PCA).
-   Build an SVR model capable of capturing non-linear relationships.
-   Optimise SVR hyperparameters using GridSearchCV and 5-fold
    cross-validation.
-   Compare SVR performance with OLS Linear Regression.
-   Evaluate models using the coefficient of determination (R²).
-   Apply the trained models to a new individual profile.
-   Save the trained SVR model as a reusable `.pkl` file.

## Dataset

The dataset contains **10,000 records** and includes:

-   `gender`
-   `occupation_type`
-   `avg_work_hours_per_day`
-   `avg_rest_hours_per_day`
-   `avg_sleep_hours_per_day`
-   `avg_exercise_hours_per_day`
-   `age_at_death` --- target variable

The `id` column was removed because it is a unique identifier and does
not provide predictive value.

## Methodology

### 1. Data Preparation

The dataset was prepared using the following steps:

1.  Loaded the CSV dataset using Pandas.
2.  Removed the non-predictive `id` column.
3.  Encoded `gender` as a binary variable.
4.  Applied one-hot encoding to `occupation_type`.
5.  Separated the predictors (`X`) from the target (`y`).
6.  Standardised the predictor variables using `StandardScaler`.
7.  Applied PCA to reduce the feature space from **18 variables to 12
    principal components**.
8.  The 12 components retained approximately **78.9% of the total
    variance**.
9.  Split the transformed data into **90% training and 10% testing
    data**.

## Machine Learning Models

### Support Vector Regression --- Method 1

An SVR model was trained using:

-   Kernel: `RBF`
-   C: `10`

The model was evaluated on the held-out 10% test set.

**R² Score: 55.49%**

### Support Vector Regression --- Method 2

GridSearchCV was used to identify the best SVR configuration.

Parameters tested:

-   Kernels: `linear`, `sigmoid`, `rbf`, `poly`
-   C values: `0.1`, `1`, `2`, `3`
-   Cross-validation: **5 folds**
-   Evaluation metric: **R²**

The best configuration was:

``` text
Kernel: RBF
C: 3
Cross-validated R²: 53.72%
```

### Ordinary Least Squares Regression

An OLS multiple linear regression model was also developed using the 12
PCA components.

**R²: 16.5%**\
**Adjusted R²: 16.4%**

The comparison indicated that the SVR models performed substantially
better than the linear regression model, suggesting that the
relationships in the dataset contain important non-linear patterns.

## Model Comparison

  Model                   Evaluation Method                   R²
  ----------------------- ------------------------- ------------
  SVR (RBF, C=10)         10% Hold-out Test Set       **55.49%**
  SVR (RBF, C=3)          5-Fold Cross-Validation     **53.72%**
  OLS Linear Regression   In-sample                    **16.5%**

The evaluation methods are different, so the scores should not be
treated as a perfectly like-for-like ranking. However, both SVR
approaches substantially outperformed OLS.

## Prediction on New Data

The models were also tested on a new individual profile with the
following characteristics:

-   Gender: Male
-   Occupation: Scientist
-   Average work hours: 5.58 hours/day
-   Average rest hours: 4.98 hours/day
-   Average sleep: 8.56 hours/day
-   Average exercise: 2 hours/day

The three models produced predictions of approximately **81--82 years**
for this profile.

## Model Export

The manually configured SVR model was saved using Joblib:

``` python
from joblib import dump
dump(SV_Regressor1, 'Life_Expentancy_Prediction.pkl')
```

This creates a reusable model file that can be loaded later for
prediction without retraining.

## Technologies Used

-   **Python**
-   **Pandas**
-   **Scikit-learn**
-   **Statsmodels**
-   **Joblib**
-   **Jupyter Notebook / Google Colab**

### Key Techniques

-   Data Cleaning
-   Categorical Encoding
-   Feature Scaling
-   Principal Component Analysis (PCA)
-   Support Vector Regression (SVR)
-   GridSearchCV
-   5-Fold Cross-Validation
-   Ordinary Least Squares (OLS)
-   Regression Model Evaluation
-   Predictive Modelling

## Project Structure

``` text
Life-Expectancy-Prediction/
│
├── Life-expectancy-model.ipynb
├── Life_Expentancy_Prediction.pkl
├── Updated Quality of Life Data.csv
└── README.md
```

## Conclusion

The project demonstrates an end-to-end machine learning workflow, from
data preparation and dimensionality reduction to model development,
optimisation, evaluation, and prediction on unseen data.

SVR achieved substantially stronger predictive performance than OLS on
this dataset, with the manually configured RBF SVR achieving an R² of
**55.49%** on the held-out test set. The project demonstrates how
non-linear machine learning techniques can provide stronger predictive
performance when relationships between variables are not adequately
captured by linear regression.
