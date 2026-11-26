
import os
import json
import joblib
import shap
import chromadb
import numpy as np
import pandas as pd

from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI

# 1. Project setup
ROOT = Path(__file__).resolve().parent.parent

load_dotenv(ROOT / ".env")

client = OpenAI(
    api_key=os.getenv("OPENAI_API_KEY")
)

# 2. Load trained ML model
model = joblib.load(
    ROOT / "models/optimized_churn_model.pkl"
)

with open(
    ROOT / "models/prediction_settings.json"
) as f:
    settings = json.load(f)

threshold = settings["threshold"]

# 3. Load customer data
X_test = pd.read_csv(
    ROOT / "Data-processed/X_test.csv"
)

X_train = pd.read_csv(
    ROOT / "Data-processed/X_train.csv"
)

customer = X_test.iloc[[0]]

# 4. Predict customer churn
probability = float(
    model.predict_proba(customer)[0][1]
)

risk = (
    "High Risk"
    if probability >= threshold
    else "Low Risk"
)

print("\n--- ML PREDICTION ---")
print(f"Churn Probability: {probability:.2%}")
print("Threshold:", threshold)
print("Customer Status:", risk)

# 5. SHAP explanation
preprocessor = model.named_steps["preprocessing"]
classifier = model.named_steps["classifier"]

background = X_train.sample(
    n=min(100, len(X_train)),
    random_state=42
)

background_transformed = preprocessor.transform(
    background
)

customer_transformed = preprocessor.transform(
    customer
)

if hasattr(background_transformed, "toarray"):
    background_transformed = (
        background_transformed.toarray()
    )

if hasattr(customer_transformed, "toarray"):
    customer_transformed = (
        customer_transformed.toarray()
    )

feature_names = (
    preprocessor.get_feature_names_out()
)

explainer = shap.LinearExplainer(
    classifier,
    background_transformed
)

shap_values = explainer(
    customer_transformed
)

explanation = pd.DataFrame({
    "Feature": feature_names,
    "Feature_Value": customer_transformed[0],
    "SHAP_Value": shap_values.values[0]
})

explanation["Importance"] = (
    explanation["SHAP_Value"].abs()
)

top_features = explanation.sort_values(
    "Importance",
    ascending=False
).head(10)

print("\n--- SHAP EXPLANATION ---")
print(top_features.to_string(index=False))

# 6. Connect ChromaDB
chroma_client = chromadb.PersistentClient(
    path=str(ROOT / "Vector_DB/chroma_db")
)

collection = chroma_client.get_collection(
    name="customer_churn_knowledge",
    embedding_function=None
)

# 7. Generate dynamic retrieval query
query = f"""
Customer churn risk: {risk}
Predicted churn probability: {probability:.2%}

Model feature contributions:
{top_features.to_string(index=False)}

Find suitable customer retention strategies,
pricing recommendations and support actions.
"""

print("\nRetrieving business knowledge...")

# 8. Generate query embedding
query_response = client.embeddings.create(
    model="text-embedding-3-small",
    input=query
)

query_embedding = (
    query_response.data[0].embedding
)

# 9. Retrieve relevant documents
results = collection.query(
    query_embeddings=[query_embedding],
    n_results=3
)

context_parts = []

print("\n--- RAG RETRIEVED SOURCES ---")

for document, metadata in zip(
    results["documents"][0],
    results["metadatas"][0]
):

    source = metadata["source"]

    print("Source:", source)

    context_parts.append(
        f"Source: {source}\n{document}"
    )

context = "\n\n".join(context_parts)

# Always include business policies
policies = (
    ROOT / "Knowledge_Base/business_policies.txt"
).read_text(encoding="utf-8")

# 10. Build grounded LLM prompt
prompt = f"""
You are an AI customer retention analyst.

CUSTOMER PREDICTION:
Churn probability: {probability:.2%}
Classification threshold: {threshold}
Risk category: {risk}

SHAP EXPLANATION:
{top_features.to_string(index=False)}

RETRIEVED BUSINESS KNOWLEDGE:
{context}

MANDATORY BUSINESS POLICIES:
Source: business_policies.txt
{policies}

Generate a professional customer retention report.

Include:

1. Customer risk summary
2. Factors increasing predicted churn risk
3. Factors decreasing predicted churn risk
4. Three personalized retention strategies
5. Recommended business action
6. Knowledge base sources used

Rules:
- Use the supplied prediction and SHAP values.
- Do not invent customer information.
- SHAP values explain model contributions,
  not causal relationships.
- A zero encoded category value means that
  category is absent, not present.
- Cite the relevant source filename for
  each business recommendation.
- Follow the mandatory business policies.
- Do not promise unauthorized discounts.
- State when information is insufficient.
"""

# 11. Generate AI retention report
print("\nGenerating RAG-based AI report...")

response = client.responses.create(
    model="gpt-5-mini",
    input=prompt
)

report = response.output_text

print("\n--- AI CUSTOMER RETENTION REPORT ---")
print(report)

# 12. Save generated report
report_folder = ROOT / "Report"
report_folder.mkdir(exist_ok=True)

output_file = (
    report_folder / "AI_RAG_Retention_Report.txt"
)

output_file.write_text(
    report,
    encoding="utf-8"
)

print("\nReport saved to:", output_file)

print("\nML + SHAP + RAG + LLM integration successful!")
