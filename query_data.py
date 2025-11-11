import os
from sentence_transformers import SentenceTransformer
from pinecone import Pinecone

# connect
api_key = os.environ.get("PINECONE_API_KEY")
pc = Pinecone(api_key=api_key)
index_name = "berlin-politicians"
index = pc.Index(index_name)

# show stats
stats = index.describe_index_stats()
print("Index stats:", stats)

# load embedding model --> change to German model
model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')

#example query
query_text = "Jobcenter  Miete  Eigentümer"
query_vector = model.encode(query_text).tolist()

# search
results = index.query(
    vector=query_vector,
    top_k=5,
    include_metadata=True
)

print(f"\nTop results for query '{query_text}':")
for i, match in enumerate(results['matches'], 1):
    print(f"{i}. Politician ID: {match['metadata']['politician_id']}")
    print(f"   Text snippet: {match['metadata']['text'][:300]}...")  # first 300 chars
    print(f"   Score: {match['score']:.4f}\n")
