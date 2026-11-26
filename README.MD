# AI Customer Churn Prediction

## Project Overview

An end-to-end machine learning project that predicts customer churn using telecommunications customer data.

The project combines Python, machine learning, explainable AI (SHAP), and Power BI to analyze customer behavior, predict churn probabilities, and identify high-risk customers.

## Dataset

**Telco Customer Churn Dataset**

- Total Customers: 7,043
- Churned Customers: 1,869
- Retained Customers: 5,174
- Churn Rate: 26.54%

## Technologies Used

- Python
- Pandas and NumPy
- Matplotlib and Seaborn
- Scikit-learn
- SHAP
- Power BI and DAX
- Jupyter Notebook
- VS Code
- Git and GitHub
  SQLite and SQL

## Project Workflow

1. Data cleaning and preprocessing
2. Exploratory Data Analysis (EDA)
3. Feature engineering
4. Machine learning model training
5. Model evaluation and optimization
6. Customer churn probability prediction
7. SHAP explainability
8. Interactive Power BI dashboard development

## Power BI Dashboards

### 1. Executive Overview

Analyzes total customers, churn rate, customer retention, contract types, and payment methods.

### 2. Customer Segmentation

Analyzes customer churn across tenure groups, internet services, billing preferences, and demographic segments.

### 3. AI Customer Risk Analysis

Displays predicted churn, high-risk customer segments, churn probabilities, and customer-level predictions.

## Power BI Dashboard Screenshots

### 1. Executive Overview

![Executive Overview](ScreenShot/executive_overview.png)

### 2. Customer Segmentation

![Customer Segmentation](ScreenShot/customer_segmentation.png)

### 3. AI Customer Risk Analysis

![AI Customer Risk Analysis](ScreenShot/ai_risk_analysis.png)

## Key Insights

- Approximately 26.54% of customers in the dataset have churned.
- Month-to-month contract customers show higher churn rates than customers on longer contracts.
- Fiber optic customers have higher observed churn rates than DSL customers.
- AI predictions help identify customers for further retention analysis.

## Machine Learning Model Performance

The final model was evaluated using a held-out test dataset.

| Evaluation Metric | Result              |
| ----------------- | ------------------- |
| Best Model        | Logistic Regression |
| Accuracy          | 80.55%              |
| Precision         | 55.88%              |
| Recall            | 60.40%              |
| F1-Score          | 58.05%              |
| ROC-AUC           | 84.20%              |

These metrics are reported in `Report/final_model_test_results.csv`.

## Business Impact

This project demonstrates how machine learning and business intelligence can support customer retention analysis and help prioritize customers for follow-up.

## SQL Customer Churn Analysis

This project includes SQL-based customer churn analysis using SQLite.

### SQL Techniques Used

- SQL aggregation using `COUNT()`, `SUM()`, and `ROUND()`
- Conditional analysis using `CASE WHEN`
- Customer segmentation using `GROUP BY`
- Common Table Expressions (CTEs)
- Window functions using `DENSE_RANK()`
- Customer risk segmentation

### Key SQL Findings

- **Total customers:** 7,043
- **Churned customers:** 1,869
- **Overall churn rate:** 26.54%
- **Month-to-month contract churn rate:** 42.71%
- **One-year contract churn rate:** 11.27%
- **Two-year contract churn rate:** 2.83%

### Rule-Based Customer Risk Segmentation

| Risk Category | Customers | Churn Rate |
| ------------- | --------: | ---------: |
| High Risk     |       860 |     69.19% |
| Medium Risk   |     3,494 |     31.17% |
| Low Risk      |     2,689 |      6.88% |

These risk categories are based on SQL business rules and are separate from machine learning predictions.

### SQL Project Files

- `Sql/01_customer_churn_analysis.sql` — SQL queries for customer churn analysis.
- `Sql/create_database.py` — Creates the SQLite database from the cleaned customer dataset.

The SQLite database can be recreated locally by running:

```bash
python Sql/create_database.py
```

## Author

**Yash Raghav**

Data Analytics | Machine Learning | Power BI
