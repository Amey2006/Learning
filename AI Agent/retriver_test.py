from langchain_chroma import Chroma
from sentence_transformers import SentenceTransformer
from langchain_core.documents import Document
import torch
from langchain_huggingface import HuggingFaceEmbeddings

device="cuda" if torch.cuda.is_available() else "cpu"
embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    model_kwargs={"device": device}
)
print("Using : ",device)

documents = [
    Document(
        page_content="Python is a programming language.",
        metadata={"topic": "programming"}
    ),

    Document(
        page_content="NumPy is used for numerical computing.",
        metadata={"topic": "libraries"}
    ),

    Document(
        page_content="Pandas is used for data analysis.",
        metadata={"topic": "libraries"}
    )
]
vector_store = Chroma.from_documents(
    documents=documents,
    embedding=embedding_model,
    collection_name="python_knowledge_demo"
)

retriever = vector_store.as_retriever()

docs = retriever.invoke(
    "What is NumPy used for?"
)

for doc in docs:
    print(doc.page_content)
    print(doc.metadata)
    print()