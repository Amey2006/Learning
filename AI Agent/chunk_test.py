import chromadb

client = chromadb.PersistentClient(
    path="./chroma_chunks"
)

collection = client.get_or_create_collection(
    name="python_knowledge"
)

chunks = [
    "Python is a programming language.",
    "Python was created by Guido van Rossum.",
    "Python is widely used in data science.",
    "NumPy is used for numerical computing.",
    "Pandas is used for data analysis."
]

ids = [
    "chunk0",
    "chunk1",
    "chunk2",
    "chunk3",
    "chunk4"
]

collection.upsert(
    ids=ids,
    documents=chunks
)

print("Number of chunks:", collection.count())
results = collection.query(
    query_texts=["Who created Python?"],
    n_results=1
)

print("Documents:", results["documents"][0])
print("Distances:", results["distances"][0])