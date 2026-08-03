import chromadb

client = chromadb.PersistentClient(
    path="./chroma_db"
)

collection = client.get_or_create_collection(
    name="my_collection"
)

collection.upsert(
    ids=["doc1", "doc2", "doc3"],
    documents=[
        "I love programming in Python.",
        "Python is my favorite programming language.",
        "I watched a football match yesterday."
    ]
)

print("Number of documents:", collection.count())