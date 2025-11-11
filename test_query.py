import os
from sentence_transformers import SentenceTransformer
from pinecone import Pinecone, ServerlessSpec

# Load Pinecone API key from environment
api_key = os.environ.get("PINECONE_API_KEY")
if not api_key:
    raise ValueError("Set your PINECONE_API_KEY in the environment.")

# Connect to Pinecone
pc = Pinecone(api_key=api_key)
index_name = "berlin-politicians"

# Create index if it doesn't exist
if index_name not in [idx["name"] for idx in pc.list_indexes()]:
    pc.create_index(
        name=index_name,
        dimension=384,
        metric="cosine",
        spec=ServerlessSpec(cloud="aws", region="us-east-1")
    )
    print(f"Index '{index_name}' created.")

# Connect to the index
index = pc.Index(index_name)

# Show how many vectors are in the index
stats = index.describe_index_stats()
print("Index stats:", stats)

# Load embedding model
model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')

# If the index is empty, insert a test vector
if stats['total_vector_count'] == 0:
    test_text = "Ich interessiere mich für Wohnen und Schule."
    vector = model.encode(test_text).tolist()
    vector_id = "test1"
    metadata = {"politician_id": "0000", "text": test_text}
    index.upsert(vectors=[(vector_id, vector, metadata)])
    print("Inserted one test vector.")

# Perform a test query
query_text = "Haus"
query_vector = model.encode(query_text).tolist()

results = index.query(
    vector=query_vector,
    top_k=5,
    include_metadata=True
)

print(f"Top results for query '{query_text}':")
for match in results['matches']:
    print(match['metadata'])
