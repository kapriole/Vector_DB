import os
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec

# Load environment variables from .env
load_dotenv()

# Get Pinecone API key from environment
api_key = os.getenv("PINECONE_API_KEY")
if not api_key:
    raise ValueError("PINECONE_API_KEY not found. Please set it in your .env file.")

# Initialize Pinecone client
pc = Pinecone(api_key=api_key)

# Index name
index_name = "berlin-politicians"

# Create index if it doesn't exist
if index_name not in [idx["name"] for idx in pc.list_indexes()]:
    pc.create_index(
        name=index_name,
        dimension=384,  # matches MiniLM-L6-v2 embedding
        metric="cosine",
        spec=ServerlessSpec(cloud="aws", region="us-east-1")
    )

print("Index created or already exists")
