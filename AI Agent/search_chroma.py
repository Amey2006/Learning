import chromadb

client = chromadb.PersistentClient(
    path="./chroma_db"
)

collection = client.get_collection(
    name="my_collection"
)

results = collection.query(
    query_texts=["Tell me something about Python"],
    n_results=2
)
# print(results)
print(results["documents"])
print(results["distances"])