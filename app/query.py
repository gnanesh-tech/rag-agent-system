from sentence_transformers import SentenceTransformer
import chromadb
import cohere
import os
from dotenv import load_dotenv

# 🔐 Load environment variables
load_dotenv()

# 🔑 Initialize Cohere client
co = cohere.Client(os.getenv("COHERE_API_KEY"))

# 🔹 Load embedding model
model = SentenceTransformer('all-MiniLM-L6-v2')

# 🔹 Load ChromaDB
client = chromadb.PersistentClient(path="db")
collection = client.get_collection(name="my_docs")

# 🔹 User query
query = input("Ask your question: ")

# 🔹 Convert query to embedding
query_embedding = model.encode([query]).tolist()

# 🔹 Retrieve relevant chunks
results = collection.query(
    query_embeddings=query_embedding,
    n_results=3
)

retrieved_docs = results["documents"][0]

# 🔹 Combine context
context = "\n".join(retrieved_docs)

# 🔹 Create prompt
prompt = f"""
Answer the question based only on the context below.

Context:
{context}

Question:
{query}
"""

# 🔹 Call Cohere LLM
response = co.chat(
    model="command-a-03-2025",
    message=prompt
)

# 🔹 Print answer
print("\n🤖 AI Answer:\n")
print(response.text)