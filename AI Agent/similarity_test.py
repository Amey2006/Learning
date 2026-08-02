from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import torch


device="cuda" if torch.cuda.is_available() else "cpu"
embedding_model=SentenceTransformer("all-MiniLM-L6-v2",device=device)

texts = [
    "I love programming in Python.",
    "Python is my favorite programming language.",
    "I watched a football match yesterday."
]

embeddings=embedding_model.encode(texts)
similarity_matrix = cosine_similarity(embeddings)

print("A with A ",similarity_matrix[0][0])
print("A with B ",similarity_matrix[0][1])
print("A with c ",similarity_matrix[0][2])



