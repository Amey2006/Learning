import chromadb

client = chromadb.PersistentClient(
    path="./chroma_metadata"
)

collection = client.get_or_create_collection(
    name="python_knowledge"
)

collection.upsert(
    ids=["chunk0", "chunk1", "chunk2"],
    documents=[
        "Python is a programming language.",
        "NumPy is used for numerical computing.",
        "Pandas is used for data analysis."
    ],
    metadatas=[
        {
            "source": "python_guide.txt",
            "topic": "basics"
        },
        {
            "source": "python_guide.txt",
            "topic": "libraries"
        },
        {
            "source": "python_guide.txt",
            "topic": "libraries"
        }
    ]
)

print(collection.count())