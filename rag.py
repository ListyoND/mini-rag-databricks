from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# 1. Load model embedding ringan (jalan lokal, otomatis download sekali di awal)
print("Loading model...")
model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")

# 2. Load & Chunk: baca docs.txt lalu pecah per paragraf
with open("docs.txt", "r", encoding="utf-8") as f:
    text = f.read()

chunks = [p.strip() for p in text.split("\n\n") if p.strip()]
print(f"Total chunk dimuat: {len(chunks)}")

# 3. Embed semua chunk jadi vektor angka
chunk_embeddings = model.encode(chunks)

# 4. Loop tanya jawab (Retrieval + Guardrail sederhana)
THRESHOLD = 0.45  # batas minimal kemiripan biar nggak asal ambil konteks

while True:
    query = input("\nTanya (ketik 'exit' untuk keluar): ").strip()
    if query.lower() == "exit":
        break

    query_embedding = model.encode([query])
    scores = cosine_similarity(query_embedding, chunk_embeddings)[0]

    # Urutkan dari skor tertinggi, ambil Top-2
    top_indices = scores.argsort()[::-1][:2]
    best_score = scores[top_indices[0]]

    print(f"\n--- Hasil Retrieval (Top Score: {best_score:.2f}) ---")
    if best_score < THRESHOLD:
        print("Maaf, informasi tidak ditemukan di dokumen.")
    else:
        for i, idx in enumerate(top_indices, start=1):
            print(f"[{i}] (Skor: {scores[idx]:.2f}) {chunks[idx]}\n")