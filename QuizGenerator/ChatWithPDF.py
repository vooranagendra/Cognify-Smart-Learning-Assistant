import cassio
import os
import sys
from dotenv import load_dotenv
from PyPDF2 import PdfReader
from langchain_google_genai import GoogleGenerativeAI
from langchain_text_splitters import CharacterTextSplitter
from langchain_community.vectorstores.cassandra import Cassandra
from langchain.indexes.vectorstore import VectorStoreIndexWrapper

# --- Path and Custom Model Import ---
# This assumes your custom class 'MyRemoteEmbeddings' is in a file
# inside the '../ChatModels' directory.
custom_model_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'ChatModels'))
sys.path.append(custom_model_path)
from my_custom_embeddings import MyRemoteEmbeddings

# --- Initialization ---
load_dotenv()

# Initialize LLM and Database Connection
model = GoogleGenerativeAI(model="gemini-1.5-flash")
cassio.init(
    token=os.environ["ASTRA_DB_APPLICATION_TOKEN"],
    database_id=os.environ["ASTRA_DB_ID"]
)

# --- PDF Processing ---
print("Reading PDF...")
pdfreader = PdfReader("ICICI.pdf")

# 1. CORRECTLY EXTRACT TEXT FROM PDF
raw_text = ""
for i, page in enumerate(pdfreader.pages):
    content = page.extract_text()
    if content:
        raw_text += content
print("PDF text extracted successfully.")

# Initialize the text splitter
text_splitter = CharacterTextSplitter(
    separator='\n',
    chunk_size=700,
    chunk_overlap=200,
    length_function=len,
)
texts = text_splitter.split_text(raw_text)
print(f"Text split into {len(texts)} chunks.")

# --- Vector Store Setup ---
embedding_model = MyRemoteEmbeddings()
astra_vector_store = Cassandra(embedding=embedding_model, table_name="qabot")

# 2. USE "add_texts" (PLURAL) FOR A LIST OF CHUNKS
astra_vector_store.add_texts(texts)
print("Text chunks added to the vector store.")

# 3. CORRECT CASE for VectorStoreIndexWrapper
astra_vector_index = VectorStoreIndexWrapper(vectorstore=astra_vector_store)

# --- Query Loop ---
while True:
    question = input("\nEnter your Question (or type 'exit' to quit): ")
    if question.lower() == 'exit':
        break
    
    # 4. USE "query" (NOT "aquery") for synchronous code
    answer = astra_vector_index.query(question=question, llm=model)
    print("\nAnswer:", answer)