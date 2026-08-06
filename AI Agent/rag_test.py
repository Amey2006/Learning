from langchain_chroma import Chroma
from sentence_transformers import SentenceTransformer
from langchain_core.documents import Document
import torch
from langchain_huggingface import HuggingFaceEmbeddings


documents = [
    Document(
        page_content="Python is a high-level, general-purpose programming language renowned for its clear, readable syntax and versatile ecosystem. Created by Guido van Rossum and released in 1991, Python emphasizes code readability through its distinct use of significant whitespace, allowing developers to express concepts in fewer lines of code than languages like C++ or Java. Its extensive collection of standard and third-party libraries supports a vast spectrum of applications, ranging from backend web development and automation scripting to machine learning, scientific research, and artificial intelligence.",
        metadata={"topic": "programming"}
    ),
    Document(
        page_content="NumPy, short for Numerical Python, is the fundamental library for numerical and scientific computing in the Python ecosystem. At its core is the ndarray, a powerful $N$-dimensional array object that provides fast, memory-efficient storage and manipulated operations on homogeneous data blocks. Built primarily in C, NumPy enables high-performance vectorized operations that eliminate the overhead of traditional Python loops, making mathematical computations drastically faster. It serves as the primary building block for virtually every major data science, machine learning, and computational library in Python, including Pandas, SciPy, and Scikit-Learn.",
        metadata={"topic": "libraries"}
    ),
    Document(
        page_content="Pandas is Python's premier open-source library for data manipulation and analysis, built directly on top of NumPy to provide flexible, high-level data structures designed for practical structured data handling. Its primary objects—the one-dimensional Series and two-dimensional DataFrame—allow programmers to seamlessly load, clean, transform, aggregate, and reshape tabular datasets from formats like CSVs, SQL databases, and Excel spreadsheets. By handling missing data gracefully, supporting fast alignment of indexed data, and providing powerful time-series functionality, Pandas has become an indispensable tool across data science, quantitative finance, and business analytics workflows.",
        metadata={"topic": "libraries"}
    ),
    Document(
        page_content="Ollama allows language models to run locally.",
        metadata={"topic": "AI"}
    )
]

device="cuda" if torch.cuda.is_available() else "cpu"

embeddings=HuggingFaceEmbeddings(
     model_name="sentence-transformers/all-MiniLM-L6-v2",
    model_kwargs={"device": device}
)

vector_store = Chroma.from_documents(
    documents=documents,
    embedding=embeddings,
    collection_name="rag_demo"
)

retriever = vector_store.as_retriever(
    search_kwargs={"k": 2}
)

query = "What is python?"

docs = retriever.invoke(query)

# for doc in docs:
#     print(doc.page_content)

context = "\n\n".join(
    doc.page_content
    for doc in docs
)

prompt = f"""
Use the following context to answer the question,say I don't know if question is out of context.

Context:
{context}

Question:
{query}

Answer:
"""

from langchain_ollama import ChatOllama

model = ChatOllama(
    model="llama3.2:3b"
)

response = model.invoke(prompt)
print("*"*70)
print(response.content)
print("*"*70)
