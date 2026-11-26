
import os
import json
from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI

# Project root
ROOT = Path(__file__).resolve().parent.parent

# Load OpenAI API key
load_dotenv(ROOT / ".env")

client = OpenAI(
    api_key=os.getenv("OPENAI_API_KEY")
)

# Knowledge base folder
knowledge_folder = ROOT / "Knowledge_Base"

# Vector database folder
vector_folder = ROOT / "Vector_DB"
vector_folder.mkdir(exist_ok=True)

# Read all text documents
documents = []

for file in sorted(knowledge_folder.glob("*.txt")):

    content = file.read_text(
        encoding="utf-8"
    ).strip()

    if content:
        documents.append({
            "source": file.name,
            "content": content
        })

if not documents:
    raise ValueError("Knowledge base is empty")

print("Documents loaded:", len(documents))

# Generate embeddings
print("\nGenerating embeddings...")

response = client.embeddings.create(
    model="text-embedding-3-small",
    input=[doc["content"] for doc in documents]
)

# Store embeddings with source information
for item in response.data:

    documents[item.index]["embedding"] = item.embedding

    print(
        documents[item.index]["source"],
        "- Embedding generated"
    )

# Save embeddings
output_file = vector_folder / "embeddings.json"

with open(output_file, "w", encoding="utf-8") as f:
    json.dump(documents, f, indent=2)

print("\n--- EMBEDDING SUMMARY ---")
print("Total documents:", len(documents))
print("Vector dimensions:",
      len(documents[0]["embedding"]))
print("Saved to:", output_file)
print("\nEmbeddings generated successfully!")
