import os
from dotenv import load_dotenv
from openai import OpenAI

# Load API key
load_dotenv()

api_key = os.getenv("OPENAI_API_KEY")

if not api_key:
    raise ValueError("API key not found in .env")

# Connect to OpenAI
client = OpenAI(api_key=api_key)

# Test the LLM
response = client.responses.create(
    model="gpt-5-mini",
    input="Explain customer churn in simple words."
)

print("LLM connected successfully!")
print(response.output_text)