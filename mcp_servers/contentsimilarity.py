from dotenv import load_dotenv
import google.generativeai as genai
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
import os

load_dotenv()
genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))

# Use the correct embedding model (see previous answer for how to list available models)
EMBED_MODEL = "models/embedding-001"

documents = [
    "Virat Kohli is an Indian cricketer known for his aggressive batting and leadership.",
    "MS Dhoni is a former Indian captain famous for his calm demeanor and finishing skills.",
    "Sachin Tendulkar, also known as the 'God of Cricket', holds many batting records.",
    "Rohit Sharma is known for his elegant batting and record-breaking double centuries.",
    "Jasprit Bumrah is an Indian fast bowler known for his unorthodox action and yorkers."
]

query = 'tell me about bumrah'

# Get document embeddings
doc_result = genai.embed_content(
    model=EMBED_MODEL,
    content=documents,
    task_type="RETRIEVAL_DOCUMENT"
)
doc_embeddings = np.array(doc_result['embedding'])

# Get query embedding
query_result = genai.embed_content(
    model=EMBED_MODEL,
    content=query,
    task_type="RETRIEVAL_QUERY"
)
query_embedding = np.array(query_result['embedding'])

# Compute cosine similarity
scores = cosine_similarity([query_embedding], doc_embeddings)[0]
index, score = sorted(list(enumerate(scores)), key=lambda x: x[1])[-1]

print(query)
print(documents[index])
print("similarity score is:", score)