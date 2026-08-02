from sentence_transformers import SentenceTransformer
import torch
device="cuda" if torch.cuda.is_available() else "cpu"
embedding_model=SentenceTransformer("all-MiniLM-L6-v2",device=device)

text="Sample text to to embed"

vector=embedding_model.encode(text)

print(f"Running on: {embedding_model.device}")
print("Length : ",len(vector))
print("="*40)
print(vector)

