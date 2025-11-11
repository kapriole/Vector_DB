import os
import json
from glob import glob
from dotenv import load_dotenv
from pinecone import Pinecone
from sentence_transformers import SentenceTransformer

# Load environment variables
load_dotenv()
api_key = os.getenv("PINECONE_API_KEY")
if not api_key:
    raise ValueError("PINECONE_API_KEY not found. Check your .env file.")

# Initialize Pinecone
pc = Pinecone(api_key=api_key)
index_name = "berlin-politicians"
index = pc.Index(index_name)

# Initialize embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")  # outputs 384-dim vectors

# Path to test JSON folder
data_folder = "./json/berlin-test/"
files = glob(os.path.join(data_folder, "*.json"))

print(f"Found {len(files)} JSON files in {data_folder}")

for file_path in files:
    with open(file_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    politician_id = data["politician"]["id"]
    questions_answers = data.get("questions_answers", {}).get("questions_answers", [])

    for i, qa in enumerate(questions_answers):
        # Combine question + addition + answer
        text = qa["question"] + " " + (qa.get("question_addition") or "") + " " + (qa.get("answer") or "")
        vector = model.encode(text).tolist()  # embedding

        # Use a unique ID for each Q&A, already exists in json?
        vector_id = f"{politician_id}_{i}"

        # Upsert into Pinecone
        index.upsert(vectors=[(vector_id, vector, {"politician_id": politician_id, "text": text})])

print("All Q&A data uploaded successfully!")
