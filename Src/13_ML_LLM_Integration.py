
import os
import json
import joblib
import pandas as pd
from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI

# Project root
ROOT = Path(__file__).resolve().parent.parent

# Load API key
load_dotenv(ROOT / ".env")
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# Load trained ML pipeline
model = joblib.load(
    ROOT / "models/optimized_churn_model.pkl"
)

# Load prediction threshold
with open(ROOT / "models/prediction_settings.json") as f:
    settings = json.load(f)

threshold = settings["threshold"]

# Load customer dataset
X_test = pd.read_csv(
    ROOT / "Data-processed/X_test.csv"
)

# Select one customer
customer = X_test.iloc[[0]].copy()

# Match model features
if hasattr(model, "feature_names_in_"):
    customer = customer[list(model.feature_names_in_)]

# Verify feature count
if customer.shape[1] != model.n_features_in_:
    raise ValueError("Customer feature count does not match model")

# Predict churn probability
positive_index = list(model.classes_).index(1)

probability = float(
    model.predict_proba(customer)[0][positive_index]
)

risk = "High Risk" if probability >= threshold else "Low Risk"

print("\n--- ML PREDICTION ---")
print(f"Churn Probability: {probability:.2%}")
print(f"Threshold: {threshold}")
print(f"Customer Status: {risk}")

# Create LLM prompt
prompt = f"""
You are a customer retention analyst.

Churn probability: {probability:.2%}
Classification threshold: {threshold}
Customer status: {risk}

Provide:
1. Customer risk summary
2. Three suitable retention strategies
3. Recommended business action

Do not invent customer details or claim to know
the exact reasons behind the prediction.
"""

# Generate AI recommendations
print("\nGenerating AI recommendations...")

response = client.responses.create(
    model="gpt-5-mini",
    input=prompt
)

print("\n--- AI CUSTOMER RETENTION REPORT ---")
print(response.output_text)
