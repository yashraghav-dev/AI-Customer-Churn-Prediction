
import os
import json
import joblib
import shap
import numpy as np
import pandas as pd
from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI

# Project root
ROOT = Path(__file__).resolve().parent.parent

# Load OpenAI API
load_dotenv(ROOT / ".env")
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# Load trained ML pipeline
model = joblib.load(
    ROOT / "models/optimized_churn_model.pkl"
)

# Load prediction settings
with open(ROOT / "models/prediction_settings.json") as f:
    settings = json.load(f)

threshold = settings["threshold"]

# Load training and testing datasets
X_train = pd.read_csv(
    ROOT / "Data-processed/X_train.csv"
)

X_test = pd.read_csv(
    ROOT / "Data-processed/X_test.csv"
)

# Match model features
columns = list(model.feature_names_in_)

X_train = X_train[columns]
X_test = X_test[columns]

# Select customer
customer = X_test.iloc[[0]].copy()

# Predict churn probability
positive_index = list(model.classes_).index(1)

probability = float(
    model.predict_proba(customer)[0][positive_index]
)

risk = "High Risk" if probability >= threshold else "Low Risk"

print("\n--- ML PREDICTION ---")
print(f"Churn Probability: {probability:.2%}")
print(f"Customer Status: {risk}")

# Extract pipeline components
preprocessor = model.named_steps["preprocessing"]
classifier = model.named_steps["classifier"]

# Select background training data for SHAP
background = X_train.sample(
    n=min(100, len(X_train)),
    random_state=42
)

# Transform data
background_transformed = preprocessor.transform(
    background
)

customer_transformed = preprocessor.transform(
    customer
)

# Convert sparse matrices if necessary
if hasattr(background_transformed, "toarray"):
    background_transformed = background_transformed.toarray()

if hasattr(customer_transformed, "toarray"):
    customer_transformed = customer_transformed.toarray()

# Extract transformed feature names
feature_names = preprocessor.get_feature_names_out()

# Create SHAP explainer
explainer = shap.LinearExplainer(
    classifier,
    background_transformed
)

# Calculate SHAP values
explanation = explainer(customer_transformed)
shap_values = explanation.values[0]

# Create feature importance table
shap_df = pd.DataFrame({
    "Feature": feature_names,
    "SHAP_Value": shap_values
})

shap_df["Importance"] = np.abs(
    shap_df["SHAP_Value"]
)

shap_df["Impact"] = np.where(
    shap_df["SHAP_Value"] > 0,
    "Increases churn risk",
    np.where(
        shap_df["SHAP_Value"] < 0,
        "Decreases churn risk",
        "Neutral"
    )
)

# Sort features by importance
top_features = shap_df.sort_values(
    "Importance",
    ascending=False
).head(10)

print("\n--- SHAP EXPLANATION ---")
print(top_features.to_string(index=False))

# Exclude demographic factors from LLM recommendations
business_features = shap_df[
    ~shap_df["Feature"].str.contains(
        "gender|SeniorCitizen",
        case=False
    )
].sort_values(
    "Importance",
    ascending=False
).head(10)

# Prepare LLM prompt
prompt = f"""
You are an expert customer retention analyst.

Analyze the following machine learning results.

Model: Logistic Regression
Churn probability: {probability:.2%}
Classification threshold: {threshold}
Customer status: {risk}

SHAP feature contributions:
{business_features.to_string(index=False)}

SHAP values are expressed in log-odds.
Positive values increase the model's churn score.
Negative values decrease the model's churn score.

Generate a professional report containing:

1. Customer risk summary
2. Factors increasing churn risk
3. Factors decreasing churn risk
4. Three suitable retention strategies
5. Recommended business action

Use only the provided evidence.
Do not invent customer information.
Do not interpret SHAP values as percentages.
Explain that SHAP contributions are not causal proof.
Do not recommend discriminatory treatment.
"""

# Generate AI retention report
print("\nGenerating SHAP-based AI report...")

response = client.responses.create(
    model="gpt-5-mini",
    input=prompt
)

print("\n--- AI CUSTOMER RETENTION REPORT ---")
print(response.output_text)
