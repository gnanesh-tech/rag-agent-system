from sentence_transformers import SentenceTransformer
import chromadb
from pypdf import PdfReader

# 1. Load embedding model
model = SentenceTransformer('all-MiniLM-L6-v2')

# 2. Setup ChromaDB (persistent)
client = chromadb.PersistentClient(path="db")
collection = client.get_or_create_collection(name="my_docs")

# 3. Read PDF
reader = PdfReader("data/Tachyon-Leave-Policy-India.pdf")

text = ""
for page in reader.pages:
    text += page.extract_text() + "\n"

# 4. Chunking (by paragraphs)
chunks = text.split("\n")
chunks = [chunk.strip() for chunk in chunks if chunk.strip() != ""]

# 5. Convert to embeddings
embeddings = model.encode(chunks).tolist()

# 6. Store in ChromaDB
collection.add(
    documents=chunks,
    embeddings=embeddings,
    ids=[str(i) for i in range(len(chunks))]
)

print("✅ PDF data stored in ChromaDB")