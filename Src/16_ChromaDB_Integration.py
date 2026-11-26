
import os
import json
import chromadb
from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI

# Project root
ROOT = Path(__file__).resolve().parent.parent

# Load OpenAI API key
load_dotenv(ROOT / ".env")
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# Load previously generated embeddings
with open(
    ROOT / "Vector_DB/embeddings.json",
    encoding="utf-8"
) as f:
    documents = json.load(f)

# Create persistent vector database
chroma_client = chromadb.PersistentClient(
    path=str(ROOT / "Vector_DB/chroma_db")
)

# Create collection
collection = chroma_client.get_or_create_collection(
    name="customer_churn_knowledge",
    embedding_function=None
)

# Store documents and embeddings
collection.upsert(
    ids=[doc["source"] for doc in documents],
    documents=[doc["content"] for doc in documents],
    embeddings=[doc["embedding"] for doc in documents],
    metadatas=[
        {"source": doc["source"]}
        for doc in documents
    ]
)

print("\n--- VECTOR DATABASE SUMMARY ---")
print("Collection:", collection.name)
print("Documents stored:", collection.count())

# Test semantic search
query = "How can we retain customers with high monthly charges?"

print("\nSearch query:", query)

# Convert query into embedding
query_response = client.embeddings.create(
    model="text-embedding-3-small",
    input=query
)

query_embedding = query_response.data[0].embedding

# Retrieve relevant documents
results = collection.query(
    query_embeddings=[query_embedding],
    n_results=3
)

print("\n--- RETRIEVED KNOWLEDGE ---")

for i, document in enumerate(results["documents"][0]):

    source = results["metadatas"][0][i]["source"]

    print(f"\nResult {i + 1}")
    print("Source:", source)
    print("Content:", document)

print("\nChromaDB integration successful!")
