from app.rag.embeddings import Qwen3_Embedding

model = Qwen3_Embedding()

text = "What time is check-in?"

vector = model.embed_query(text)

print("Vector type:", type(vector))
print("Vector shape:", vector.shape)
print("First 5 values:", vector[:5])