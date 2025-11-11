import os
from pinecone import Pinecone

# Load API key from environment variable
api_key = os.getenv("PINECONE_API_KEY")

if not api_key:
    raise ValueError("API key not found. Did you run 'export PINECONE_API_KEY=...' ?")

pc = Pinecone(api_key=api_key)

assistant = pc.assistant.create_assistant(
    assistant_name="example-assistant",
    instructions="Answer in polite, short sentences. Use American English spelling and vocabulary.",
    timeout=30
)

print("Assistant created successfully!")
print("Assistant ID:", assistant.id)


