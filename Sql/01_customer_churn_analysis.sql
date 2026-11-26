-- AI Customer Churn Prediction
-- SQL Analysis: Customer Overview
-- 1. Total customers
SELECT COUNT(*) AS total_customers
FROM   customers;

-- 2. Customer churn distribution
SELECT   Churn,
         COUNT(*) AS total_customers
FROM     customers
GROUP BY Churn;

-- 3. Overall customer churn rate
SELECT ROUND(100.0 * SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END) / COUNT(*), 2) AS churn_rate_percentage
FROM   customers;

-- 4. Churn by contract type
SELECT   Contract,
         COUNT(*) AS total_customers,
         SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END) AS churned_customers,
         ROUND(100.0 * SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END) / COUNT(*), 2) AS churn_rate_percentage
FROM     customers
GROUP BY Contract
ORDER BY churn_rate_percentage DESC;

-- 5. Customer churn by payment method
SELECT   PaymentMethod,
         COUNT(*) AS total_customers,
         SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END) AS churned_customers,
         ROUND(100.0 * SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END) / COUNT(*), 2) AS churn_rate_percentage
FROM     customers
GROUP BY PaymentMethod
ORDER BY churn_rate_percentage DESC;

-- 6. Customer churn by internet service
SELECT   InternetService,
         COUNT(*) AS total_customers,
         SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END) AS churned_customers,
         ROUND(100.0 * SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END) / COUNT(*), 2) AS churn_rate_percentage
FROM     customers
GROUP BY InternetService
ORDER BY churn_rate_percentage DESC;

-- 7. Customer churn by tenure group
SELECT   CASE WHEN tenure <= 12 THEN '0-12 Months' WHEN tenure <= 24 THEN '13-24 Months' WHEN tenure <= 48 THEN '25-48 Months' ELSE '49+ Months' END AS tenure_group,
         COUNT(*) AS total_customers,
         SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END) AS churned_customers,
         ROUND(100.0 * SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END) / COUNT(*), 2) AS churn_rate_percentage
FROM     customers
GROUP BY tenure_group
ORDER BY CASE tenure_group WHEN '0-12 Months' THEN 1 WHEN '13-24 Months' THEN 2 WHEN '25-48 Months' THEN 3 ELSE 4 END;

-- 8. Customer churn by monthly charges
SELECT   CASE WHEN MonthlyCharges < 35 THEN 'Low (<35)' WHEN MonthlyCharges < 70 THEN 'Medium (35-69.99)' ELSE 'High (70+)' END AS monthly_charge_group,
         COUNT(*) AS total_customers,
         SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END) AS churned_customers,
         ROUND(100.0 * SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END) / COUNT(*), 2) AS churn_rate_percentage
FROM     customers
GROUP BY monthly_charge_group
ORDER BY CASE monthly_charge_group WHEN 'Low (<35)' THEN 1 WHEN 'Medium (35-69.99)' THEN 2 ELSE 3 END;

-- 9. Customer churn by payment method and contract type
SELECT   Contract,
         PaymentMethod,
         COUNT(*) AS total_customers,
         SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END) AS churned_customers,
         ROUND(100.0 * SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END) / COUNT(*), 2) AS churn_rate_percentage
FROM     customers
GROUP BY Contract, PaymentMethod
ORDER BY churn_rate_percentage DESC;

-- 10. Customer risk segmentation using SQL
WITH     customer_risk
AS       (SELECT customerID,
                 tenure,
                 Contract,
                 MonthlyCharges,
                 Churn,
                 CASE WHEN Contract = 'Month-to-month'
                           AND tenure <= 12
                           AND MonthlyCharges >= 70 THEN 'High Risk' WHEN Contract = 'Month-to-month'
                                                                          OR tenure <= 24 THEN 'Medium Risk' ELSE 'Low Risk' END AS risk_category
          FROM   customers)
SELECT   risk_category,
         COUNT(*) AS total_customers,
         SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END) AS churned_customers,
         ROUND(100.0 * SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END) / COUNT(*), 2) AS churn_rate_percentage
FROM     customer_risk
GROUP BY risk_category
ORDER BY CASE risk_category WHEN 'High Risk' THEN 1 WHEN 'Medium Risk' THEN 2 ELSE 3 END;

-- 11. Rank contract types by churn rate
-- Advanced SQL: CTE + Window Function
WITH     contract_churn
AS       (SELECT   Contract,
                   COUNT(*) AS total_customers,
                   SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END) AS churned_customers,
                   ROUND(100.0 * SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END) / COUNT(*), 2) AS churn_rate_percentage
          FROM     customers
          GROUP BY Contract)
SELECT   DENSE_RANK() OVER (ORDER BY churn_rate_percentage DESC) AS churn_rank,
         Contract,
         total_customers,
         churned_customers,
         churn_rate_percentage
FROM     contract_churn
ORDER BY churn_rank;