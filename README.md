# 🛒 E-Commerce Customer Churn Classification

> A machine learning classification project to predict customer churn in an e-commerce setting — enabling targeted retention strategies and minimizing revenue loss.

---

## 📌 Background

Customer churn is one of the most critical challenges in the e-commerce industry. Losing a customer not only reduces immediate revenue but also increases the cost of acquiring new ones. At the same time, applying retention promotions (discounts, cashback, etc.) to all customers indiscriminately is both costly and inefficient.

This project builds a **churn prediction model** that helps e-commerce businesses identify which customers are likely to churn, so that retention efforts can be directed precisely and cost-effectively.

---

## 🎯 Objectives

- Predict whether a customer is at risk of churning (binary classification: `0 = Not Churn`, `1 = Churn`).
- Identify the key factors that drive customer churn.
- Minimize **False Negatives** (churners that go undetected) to prevent customer loss.
- Enable data-driven, targeted retention campaigns.

---

## 📊 Dataset

The dataset contains customer-level behavioral and demographic information from an e-commerce platform. Key features include:

| Feature | Description |
|---|---|
| `Tenure` | How long the customer has been with the company |
| `WarehouseToHome` | Distance from warehouse to customer's home |
| `NumberOfDeviceRegistered` | Number of registered devices |
| `PreferedOrderCat` | Customer's preferred order category last month |
| `SatisfactionScore` | Customer satisfaction rating |
| `MaritalStatus` | Customer's marital status |
| `NumberOfAddress` | Total registered addresses |
| `Complain` | Whether the customer raised a complaint last month |
| `DaySinceLastOrder` | Days since the customer's last order |
| `CashbackAmount` | Average cashback received last month |
| `Churn` | **Target variable** — 0: Not Churn, 1: Churn |

> **Class distribution:** ~17% churn (minority class) vs. ~83% non-churn → imbalanced dataset.

---

## 🧠 Methodology

The project follows a rigorous, **leakage-free machine learning pipeline**:

### 1. Exploratory Data Analysis (EDA)
- Univariate and bivariate analysis of all features.
- Identified key churn drivers: `Tenure`, `Complain`, `WarehouseToHome`, `CashbackAmount`, `PreferedOrderCat`, and `MaritalStatus`.
- Detected that rows with missing values had a **higher churn rate**, making imputation strategy important.

### 2. Train-Test Split
- Stratified 80/20 split to preserve class proportions in both sets.
- All preprocessing steps are performed **after** the split to prevent data leakage.

### 3. Missing Value Handling
- **Missing flags** (`Tenure_missing`, `WarehouseToHome_missing`, `DaySinceLastOrder_missing`) are created **before** imputation to preserve the signal that missingness itself carries.
- `Tenure` → **Iterative Imputation** (leverages correlation with other features).
- `WarehouseToHome` & `DaySinceLastOrder` → **Median Imputation** (robust to skewed distributions).
- All imputers are **fit on training data only**, then applied to the test set.

### 4. Feature Encoding
- Categorical features (`PreferedOrderCat`, `MaritalStatus`) → `OneHotEncoder(handle_unknown='ignore')`.
- Numerical and binary flag features → passed through for tree-based models; standardized via `StandardScaler` for Logistic Regression and KNN.
- Implemented via `ColumnTransformer` for a consistent, reusable preprocessing step.

### 5. Model Benchmarking (Cross-Validation)
Six classifiers were benchmarked using **StratifiedKFold (k=5)** with **PR AUC** (`average_precision_score`) as the primary metric:

| Model | Notes |
|---|---|
| Logistic Regression | With `class_weight='balanced'` |
| K-Nearest Neighbors | — |
| Decision Tree | With `class_weight='balanced'` |
| Random Forest | With `class_weight='balanced'` |
| XGBoost | With `scale_pos_weight` for imbalance |
| LightGBM | With `class_weight='balanced'` |

### 6. Test Set Evaluation
- Each pipeline was fit on the full training set and evaluated on the held-out test set.
- Metrics reported: **Recall**, **F1-Score**, **PR AUC**, and Classification Report.
- Models ranked by: Recall → PR AUC → F1.

### 7. Oversampling Experiment
- The best-performing model was further tested with **RandomOverSampler** applied exclusively on the training set via `imblearn.Pipeline`.
- **RandomOverSampler** was chosen over SMOTENC due to its stability with pipelines containing `OneHotEncoder`, avoiding interpolation errors in categorical feature space.
- The two versions (no oversampling vs. with oversampling) were compared on the test set.

### 8. Hyperparameter Tuning
- `RandomizedSearchCV` with `StratifiedKFold (k=5)` and `scoring='average_precision'`.
- Tuning performed **only on training data**; test set remains completely untouched.
- Best parameters and CV score reported.

### 9. Final Evaluation
- Final model evaluated on the untouched test set.
- Outputs: Classification Report, Confusion Matrix, Precision-Recall Curve, and business conclusion.

---

## 📏 Evaluation Metrics

| Metric | Reason for Use |
|---|---|
| **Recall** | Primary — minimizes False Negatives (churners that go undetected) |
| **PR AUC** | Captures model performance across all thresholds on imbalanced data |
| **F1-Score** | Balances Precision and Recall |

> Accuracy is **not** used as the primary metric due to class imbalance.

---

## ⚙️ Tech Stack

- **Python 3.x**
- `pandas`, `numpy` — data manipulation
- `scikit-learn` — preprocessing, modeling, evaluation
- `xgboost`, `lightgbm` — gradient boosting classifiers
- `imbalanced-learn` — oversampling pipeline
- `matplotlib`, `seaborn` — visualization
- `Jupyter Notebook` — development environment

---

## 🔑 Key Methodology Principles

```
✅ Split first → then impute (no leakage)
✅ Missing flags created before imputation
✅ All encoders/imputers/scalers fit on train only
✅ Oversampling applied on train only
✅ Test set used exclusively for final evaluation
```

---

## 📁 Project Structure

```
📦 e-commerce-churn-classification
 ┣ 📓 E_Commerce_Customer_Churn_Classification.ipynb  ← Main notebook
 ┣ 📄 README.md
 ┗ 📄 data_ecommerce_customer_churn.csv               ← Dataset
```

---

## 👤 Author

**Nabeel Farvez Fayzulhaq**  
Feel free to connect or raise an issue if you have questions about the project.

---

## 📝 License

This project is intended for educational and portfolio purposes.
