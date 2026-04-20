from sentence_transformers import SentenceTransformer
import chromadb

# Load model once
model = SentenceTransformer('all-MiniLM-L6-v2')

# Load DB
client = chromadb.PersistentClient(path="db")
collection = client.get_collection(name="my_docs")


def retrieve_docs(query: str) -> str:
    """
    Retrieve relevant documents from ChromaDB
    """

    query_embedding = model.encode([query]).tolist()

    results = collection.query(
        query_embeddings=query_embedding,
        n_results=3
    )

    docs = results["documents"][0]

    return "\n".join(docs)

def retrieve_docs(query: str) -> str:
    """
    Use this tool to search and retrieve relevant information from the document.
    Always use this before answering any user question.
    Returns relevant document content.
    """

    query_embedding = model.encode([query]).tolist()

    results = collection.query(
        query_embeddings=query_embedding,
        n_results=3
    )

    docs = results["documents"][0]

    return "\n".join(docs)