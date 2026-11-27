
# AI Customer Intelligence & Churn Prediction System

### Machine Learning | Explainable AI | Generative AI | RAG | Business Intelligence

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Scikit--learn-orange)
![OpenAI](https://img.shields.io/badge/OpenAI-GPT--5--mini-green)
![RAG](https://img.shields.io/badge/Generative%20AI-RAG-purple)
![ChromaDB](https://img.shields.io/badge/Vector%20Database-ChromaDB-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-Live%20Application-FF4B4B)
![Power BI](https://img.shields.io/badge/Power%20BI-Dashboard-F2C811)
![SQL](https://img.shields.io/badge/Database-SQLite-003B57)
![SHAP](https://img.shields.io/badge/Explainable%20AI-SHAP-red)

## Live Application

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://ai-customer-churn-prediction-w8adnctn8nhfqk6drenbxt.streamlit.app)

[Launch AI Customer Intelligence System](https://ai-customer-churn-prediction-w8adnctn8nhfqk6drenbxt.streamlit.app)

---

## Project Overview

An end-to-end AI-powered customer intelligence system that combines machine learning, explainable AI, large language models, retrieval-augmented generation, SQL analytics, and business intelligence to predict customer churn and support customer retention decisions.

The system goes beyond traditional churn prediction by explaining individual predictions, retrieving relevant business knowledge, answering customer-specific questions, and generating personalized retention recommendations.

The application is deployed using Streamlit Community Cloud.

## Business Problem

Customer churn is a major challenge for subscription-based businesses, particularly in the telecommunications industry.

Traditional churn prediction models identify customers who are likely to leave but often fail to explain why they are at risk or recommend appropriate retention strategies.

This project addresses these challenges through an integrated AI-driven decision support system.

## Project Objectives

- Predict customer churn probabilities.
- Identify high-risk customers.
- Explain individual predictions using SHAP.
- Analyze customer behavior using SQL and Power BI.
- Retrieve relevant customer retention knowledge using RAG.
- Generate personalized retention recommendations using an LLM.
- Provide an interactive AI-powered customer intelligence dashboard.
- Generate downloadable customer retention reports.

---

## Dataset

**Telco Customer Churn Dataset**

| Metric | Value |
|---|---:|
| Total Customers | 7,043 |
| Churned Customers | 1,869 |
| Retained Customers | 5,174 |
| Historical Churn Rate | 26.54% |
| Model Input Features | 19 |

The dataset contains customer demographics, subscription information, contract details, payment methods, tenure, service usage, and churn status.

---

## Key Features

### 1. Executive Intelligence Dashboard

- Customer population analysis.
- Churn and retention statistics.
- Predicted customer risk distribution.
- Churn probability visualization.
- High-risk customer identification.
- Customer-level risk analysis.

### 2. Customer Churn Prediction

- Individual customer selection.
- Machine learning-based churn prediction.
- Churn probability estimation.
- Retention probability estimation.
- High-risk and low-risk classification.
- Configured decision threshold of 55%.

### 3. Explainable AI — SHAP

- Individual prediction explanations.
- Customer-specific feature importance.
- Positive and negative feature contributions.
- Identification of major churn drivers.
- Improved model transparency.
- Downloadable SHAP analysis data.

### 4. AI Customer Intelligence Chatbot

An intelligent chatbot powered by OpenAI GPT-5-mini and Retrieval-Augmented Generation.

The chatbot combines:

- Customer information.
- Machine learning predictions.
- Churn probabilities.
- SHAP feature contributions.
- Retrieved business knowledge.
- Customer retention policies.

Example questions:

- Why is this customer likely to churn?
- What are the major churn risk factors?
- How can this customer be retained?
- Which retention strategy should be considered?
- What actions should the customer support team take?

### 5. Retrieval-Augmented Generation (RAG)

The RAG pipeline retrieves relevant business knowledge before generating AI responses.

- Text embeddings using OpenAI text-embedding-3-small.
- Vector storage using ChromaDB.
- Semantic similarity search.
- Context retrieval.
- Knowledge-grounded response generation.
- Source attribution.
- Business policy-aware recommendations.

### 6. AI Customer Retention Reports

- Personalized customer risk assessment.
- Customer-specific churn explanations.
- Recommended retention strategies.
- Business policy-based recommendations.
- Actionable customer support suggestions.
- Downloadable PDF reports using ReportLab.

### 7. Asynchronous AI Processing

- Background AI task execution.
- ThreadPoolExecutor-based processing.
- Non-blocking AI request handling.
- Customer-specific task management.
- Improved dashboard responsiveness during AI generation.

### 8. Business Intelligence and SQL Analytics

- SQL-based customer segmentation.
- Customer behavior analysis.
- Business rule-based risk classification.
- Interactive Power BI dashboards.
- Executive-level customer intelligence.

---

## System Architecture

```mermaid
flowchart TD
    A[Telco Customer Dataset] --> B[Data Cleaning and Preprocessing]
    B --> C[Exploratory Data Analysis]
    B --> D[SQL and SQLite Analytics]
    B --> E[Machine Learning Pipeline]

    E --> F[Optimized Logistic Regression Model]
    F --> G[Churn Probability Prediction]
    F --> H[SHAP Explainability]

    I[Business Knowledge Base] --> J[OpenAI Text Embeddings]
    J --> K[ChromaDB Vector Database]

    L[Customer Question] --> M[Semantic Retrieval]
    G --> M
    H --> M
    K --> M

    M --> N[Retrieved Business Context]
    N --> O[OpenAI GPT-5-mini]
    G --> O
    H --> O

    O --> P[AI Chatbot]
    O --> Q[Retention Recommendations]
    Q --> R[PDF Report]

    D --> S[Power BI Dashboards]
    G --> T[Streamlit Application]
    H --> T
    P --> T
    R --> T
```

---

## Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Data Analysis | Pandas, NumPy |
| Machine Learning | Scikit-learn, Logistic Regression |
| Explainable AI | SHAP |
| Generative AI | OpenAI GPT-5-mini |
| Embedding Model | text-embedding-3-small |
| AI Architecture | Retrieval-Augmented Generation |
| Vector Database | ChromaDB |
| Database | SQLite |
| Query Language | SQL |
| Business Intelligence | Power BI, DAX |
| Data Visualization | Plotly, Matplotlib, Seaborn |
| Application Framework | Streamlit |
| PDF Generation | ReportLab |
| Background Processing | ThreadPoolExecutor |
| Model Serialization | Joblib |
| Environment Management | Python-dotenv |
| Development Tools | VS Code, Jupyter Notebook |
| Version Control | Git, GitHub |
| Deployment | Streamlit Community Cloud |

---

## Project Workflow

1. Data collection.
2. Data cleaning and preprocessing.
3. Exploratory Data Analysis (EDA).
4. SQL-based customer analysis.
5. Feature engineering.
6. Machine learning model training.
7. Model evaluation and optimization.
8. Customer churn probability prediction.
9. SHAP-based model explainability.
10. Power BI dashboard development.
11. Business knowledge base creation.
12. Text embedding generation.
13. ChromaDB vector database integration.
14. Retrieval-Augmented Generation implementation.
15. OpenAI LLM integration.
16. AI chatbot development.
17. Automated retention report generation.
18. Asynchronous AI processing.
19. Streamlit application development.
20. Cloud deployment.

---

## Machine Learning Model Performance

The final model was evaluated using a held-out test dataset.

| Evaluation Metric | Result |
|---|---:|
| Best Model | Logistic Regression |
| Accuracy | 80.55% |
| Precision | 55.88% |
| Recall | 60.40% |
| F1-Score | 58.05% |
| ROC-AUC | 84.20% |

The evaluation results are available in:

`Report/final_model_test_results.csv`

The system uses a configured decision threshold of 0.55 for customer risk classification.

Historical churn labels, model-generated risk classifications, and SQL rule-based risk categories represent different analytical measurements.

---

## Retrieval-Augmented Generation Pipeline

```mermaid
flowchart TD
    A[Customer Question] --> B[Customer and Prediction Context]
    B --> C[Generate Query Embedding]
    C --> D[ChromaDB Similarity Search]
    D --> E[Retrieve Relevant Knowledge]
    E --> F[Combine Retrieved Context]
    G[ML Prediction] --> F
    H[SHAP Feature Contributions] --> F
    I[Business Policies] --> F
    F --> J[OpenAI GPT-5-mini]
    J --> K[Knowledge-Grounded AI Response]
    K --> L[Retention Recommendations and Sources]
```

### Knowledge Base

The system uses domain-specific business documents:

| Document | Purpose |
|---|---|
| business_policies.txt | Business policies and operational guidelines |
| churn_risk_factors.txt | Customer churn risk factors |
| customer_retention.txt | Customer retention strategies |
| customer_support.txt | Customer support guidelines |
| pricing_strategies.txt | Pricing and retention strategies |

These documents provide additional business context for AI-generated responses.

---

## SQL Customer Churn Analysis

This project includes SQL-based customer churn analysis using SQLite.

### SQL Techniques Used

- Aggregation using COUNT(), SUM(), and ROUND().
- Conditional analysis using CASE WHEN.
- Customer segmentation using GROUP BY.
- Common Table Expressions (CTEs).
- Window functions using DENSE_RANK().
- Customer risk segmentation.
- Business rule-based analysis.

### Key SQL Findings

| Metric | Result |
|---|---:|
| Total Customers | 7,043 |
| Churned Customers | 1,869 |
| Overall Churn Rate | 26.54% |
| Month-to-Month Contract Churn | 42.71% |
| One-Year Contract Churn | 11.27% |
| Two-Year Contract Churn | 2.83% |

### Rule-Based Customer Risk Segmentation

| Risk Category | Customers | Churn Rate |
|---|---:|---:|
| High Risk | 860 | 69.19% |
| Medium Risk | 3,494 | 31.17% |
| Low Risk | 2,689 | 6.88% |

These risk categories are based on SQL business rules and are separate from machine learning predictions.

### SQL Project Files

- `Sql/01_customer_churn_analysis.sql`
- `Sql/create_database.py`

The SQLite database can be recreated locally by running:

```bash
python Sql/create_database.py
```

---

## Power BI Dashboards

### 1. Executive Overview

Analyzes total customers, churn rate, customer retention, contract types, and payment methods.

![Executive Overview](ScreenShot/executive_overview.png)

### 2. Customer Segmentation

Analyzes customer churn across tenure groups, internet services, billing preferences, and demographic segments.

![Customer Segmentation](ScreenShot/customer_segmentation.png)

### 3. AI Customer Risk Analysis

Displays predicted churn, high-risk customer segments, churn probabilities, and customer-level predictions.

![AI Customer Risk Analysis](ScreenShot/ai_risk_analysis.png)

---

## Streamlit Application Modules

| Module | Description |
|---|---|
| Overview | Executive customer intelligence dashboard |
| Customer Prediction | Individual customer churn prediction |
| SHAP Analysis | Explainable AI and customer risk drivers |
| AI Chatbot | Customer-specific LLM and RAG-based assistance |
| AI Retention Report | Personalized recommendations and PDF reports |

---

## Key Business Insights

- Approximately 26.54% of customers in the dataset have churned.
- Month-to-month contract customers show significantly higher observed churn rates.
- Customers with longer contracts demonstrate lower historical churn rates.
- Fiber optic customers have higher observed churn rates than DSL customers.
- Machine learning helps identify customers for further retention analysis.
- SHAP provides visibility into customer-specific prediction drivers.
- Generative AI and RAG help translate analytical insights into actionable recommendations.

---

## Project Structure

```text
AI-Customer-Churn-Prediction/
│
├── .streamlit/
│   └── config.toml
│
├── Dashboard/
├── Data-raw/
├── Data-processed/
│
├── Knowledge_Base/
│   ├── business_policies.txt
│   ├── churn_risk_factors.txt
│   ├── customer_retention.txt
│   ├── customer_support.txt
│   └── pricing_strategies.txt
│
├── models/
│   ├── best_churn_model.pkl
│   ├── optimized_churn_model.pkl
│   ├── prediction_settings.json
│   └── preprocessor.pkl
│
├── Notebook/
├── Report/
├── ScreenShot/
│
├── Sql/
│   ├── 01_customer_churn_analysis.sql
│   └── create_database.py
│
├── Src/
│   ├── 12_LLM_Test.py
│   ├── 13_ML_LLM_Integration.py
│   ├── 14_SHAP_LLM_Integration.py
│   ├── 15_Generate_Embeddings.py
│   ├── 16_ChromaDB_Integration.py
│   ├── 17_ML_SHAP_RAG_LLM.py
│   └── pdf_generator.py
│
├── Vector_DB/
│   ├── chroma_db/
│   └── embeddings.json
│
├── .env.example
├── .gitignore
├── app.py
├── requirements.txt
└── README.MD
```

---

## Installation and Local Setup

### 1. Clone the Repository

```bash
git clone https://github.com/yashraghav-dev/AI-Customer-Churn-Prediction.git
cd AI-Customer-Churn-Prediction
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate the environment on Linux or WSL:

```bash
source .venv/bin/activate
```

On Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### 3. Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Configure Environment Variables

Create a `.env` file in the project root.

```env
OPENAI_API_KEY=your_openai_api_key
APP_PASSWORD=your_secure_password
```

Never commit API keys, passwords, or other sensitive credentials to GitHub.

### 5. Run the Application

```bash
python -m streamlit run app.py
```

Open the local application:

```text
http://localhost:8501
```

---

## Cloud Deployment

The application is deployed using Streamlit Community Cloud.

Deployment configuration:

- Repository: AI-Customer-Churn-Prediction
- Branch: main
- Main application file: app.py
- Dependency management: requirements.txt
- Credential management: Streamlit Secrets

Configure the required secrets through the Streamlit Cloud application settings.

---

## Performance Optimization

- Cached machine learning model loading.
- Cached dataset loading.
- Cached SHAP explainer initialization.
- Cached vector database connections.
- Cached customer prediction computations.
- Background LLM task execution.
- Asynchronous AI response generation.
- Optimized interactive dashboard rendering.

---

## Responsible AI and Security

- SHAP-based prediction transparency.
- Business policy-aware AI recommendations.
- Knowledge source attribution.
- Secure environment variable management.
- Sensitive credential exclusion from version control.
- Human review of AI-generated recommendations.

AI-generated recommendations are intended to support human decision-making and should not be treated as guaranteed business outcomes.

---

## Business Impact

The system demonstrates how predictive analytics, explainable AI, generative AI, and business intelligence can work together to support customer retention.

Potential business applications include:

- Proactive customer retention.
- Customer risk prioritization.
- Personalized customer engagement.
- Customer support decision assistance.
- Retention campaign planning.
- Customer behavior analysis.
- Data-driven business decision-making.
- Automated customer intelligence reporting.

---

## Future Enhancements

- FastAPI-based model serving.
- Docker containerization.
- Automated CI/CD pipelines.
- MLflow experiment tracking.
- Model monitoring and drift detection.
- Automated RAG evaluation.
- Role-based authentication.
- API usage monitoring and rate limiting.
- CRM integration.
- Real-time customer data processing.
- Automated model retraining.

---

## Skills Demonstrated

- Data Analytics
- SQL and Database Management
- Exploratory Data Analysis
- Statistical Analysis
- Machine Learning
- Feature Engineering
- Model Evaluation and Optimization
- Explainable Artificial Intelligence
- Large Language Model Integration
- Retrieval-Augmented Generation
- Vector Databases
- Semantic Search
- Prompt Engineering
- Generative AI Application Development
- Business Intelligence
- Interactive Dashboard Development
- Asynchronous Programming
- Cloud Application Deployment

---

## Author

**Yash Raghav**

Data Analytics | Data Science | Machine Learning | Generative AI

- GitHub: [yashraghav-dev](https://github.com/yashraghav-dev)
- Portfolio: [Personal Portfolio](https://cinematic-ai-portfolio.vercel.app)

---

**Predict. Explain. Retrieve. Recommend.**
