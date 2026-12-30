# Mini RAG Retrieval Demo — Databricks GenAI Fundamentals

Implementasi **local Retrieval-Augmented Generation (retrieval stage)** sederhana berbasis Python untuk menerjemahkan konsep dari *Databricks Academy Accreditation – Generative AI Fundamentals* (AI Agent, MCP, Agentic Toolkit, dan Governance) ke dalam bentuk praktik teknis.

## 🎯 Tujuan Proyek
- Memahami cara kerja **embedding**, **cosine similarity**, dan **threshold guardrail** tanpa *wrapper* kotak hitam (seperti LangChain).
- Mengevaluasi masalah *false positive retrieval* pada teks berbahasa Indonesia serta cara mengatasinya dengan pemilihan model *embedding* yang tepat.

## 🛠️ Tech Stack
- **Python 3**
- **Sentence Transformers** (`paraphrase-multilingual-MiniLM-L12-v2`)
- **Scikit-learn** (`cosine_similarity`)

## ⚙️ Arsitektur Pipeline (`rag.py`)
1. **Load & Chunk:** Membaca `docs.txt` dan memecahnya per paragraf (`7 chunks`).
2. **Embed:** Mengubah seluruh paragraf dan pertanyaan *user* menjadi vektor numerik.
3. **Retrieve:** Menghitung skor kemiripan (*cosine similarity*) lalu mengurutkan dari skor tertinggi (*Top-2*).
4. **Guardrail (`THRESHOLD`):** Jika skor tertinggi di bawah batas ambang, sistem menolak menjawab untuk mencegah konteks yang tidak relevan (*out-of-scope*).

> *Catatan: Versi ini fokus pada tahap **Retrieval (R)**. Tahap **Generation (G)** menggunakan LLM sengaja belum ditambahkan agar evaluasi kualitas pencarian konteks terlihat jelas.*

## 📊 Hasil Evaluasi (Before vs After Ganti Model)

Awalnya, pengujian menggunakan model dominan bahasa Inggris (`all-MiniLM-L6-v2`) menghasilkan *false positive* pada pertanyaan berbahasa Indonesia di luar konteks. Setelah diganti ke model *multilingual* (`paraphrase-multilingual-MiniLM-L12-v2`), jarak skor antara pertanyaan relevan dan di luar konteks menjadi jauh lebih jelas.

| Pertanyaan | Kategori | Model Awal (`all-MiniLM-L6-v2`) | Model Multilingual (`MiniLM-L12-v2`) | Status (Threshold ~0.45) |
| :--- | :--- | :---: | :---: | :--- |
| *"Siapa Presiden Amerika?"* | Out-of-scope | `0.39` (False Positive) | `0.09` | ✅ Ditolak (Aman) |
| *"Kapan pakai pendekatan non-agentic?"* | In-scope | - | `0.73` | ✅ Relevan (Chunk tepat) |

## 🚀 Cara Menjalankan di Lokal

```bash
# 1. Buat & aktifkan virtual environment
python -m venv venv
venv\Scripts\activate  # Windows

# 2. Install dependensi
pip install sentence-transformers scikit-learn

# 3. Jalankan skrip
python rag.py
```

## 📌 Referensi
- [Databricks Academy Accreditation – Generative AI Fundamentals](https://www.databricks.com/learn/training/generative-ai-fundamentals-accreditation)
