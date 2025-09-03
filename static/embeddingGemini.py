import google.generativeai as genai
import os
from dotenv import load_dotenv
load_dotenv()
genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))

# --- The Sentences to Embed ---
texts_to_embed = [
    "What is the capital of France?",
    "Paris is the capital of France.",
    "How does a car engine work?",
]

# --- Generate the Embeddings ---
# The model name for the latest embedding model is 'models/embedding-004'
# The result is a dictionary containing the list of embeddings.
result = genai.embed_content(
    model="models/text-embedding-004",
    content=texts_to_embed,
    task_type="RETRIEVAL_DOCUMENT" # or "SEMANTIC_SIMILARITY", "CLUSTERING", etc.
)

# --- Print the Results ---
# The embeddings are under the 'embedding' key in the result dictionary.
embeddings = result['embedding']

for text, embedding in zip(texts_to_embed, embeddings):
    print("Text:", text)
    # The vector for text-embedding-004 has 768 dimensions. We'll show the first 5.
    print(f"Embedding (first 5 values): {embedding[:5]}")
    print(f"Vector dimensions: {len(embedding)}") # This will be 768
    print("-" * 30)