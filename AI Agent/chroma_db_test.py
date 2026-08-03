import chromadb
from chromadb.utils import embedding_functions

# 1. Define the embedding function and explicitly specify the GPU device ('cuda' or 'mps')
gpu_ef = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name="all-MiniLM-L6-v2",
    device="cuda"  # Use "mps" for Apple Silicon Macs, "cuda" for NVIDIA GPUs
)
client=chromadb.Client()

collection=client.create_collection(
    name="my_collection",
    embedding_function=gpu_ef
)
print(collection.name)
collection.add(
    ids=["doc1", "doc2", "doc3"],
    documents=[
        "I love programming in Python.",
        "Python is my favorite programming language.",
        "I watched a football match yesterday."
    ]
)
print(collection.count())
print("Documents added!")

result=collection.query(
    query_texts=["I watched a cricket match"],
    n_results=2
)
print(result)