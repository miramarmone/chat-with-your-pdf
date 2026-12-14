"""Per-document FAISS index for normalized Gemini text embeddings."""
import faiss
import numpy as np
from google.genai import types

from config import EMBEDDING_MODEL, gemini_request, get_client


def _embed(texts):
    # Separate Content objects keep batch items independent for Embedding 2.
    contents = [types.Content(parts=[types.Part.from_text(text=text)]) for text in texts]
    response = gemini_request(EMBEDDING_MODEL, lambda: get_client().models.embed_content(
        model=EMBEDDING_MODEL, contents=contents,
        config=types.EmbedContentConfig(output_dimensionality=768),
    ))
    vectors = np.asarray([item.values for item in response.embeddings], dtype=np.float32)
    if vectors.shape != (len(texts), 768) or not np.isfinite(vectors).all():
        raise ValueError("Gemini returned incomplete embeddings. Please retry.")
    faiss.normalize_L2(vectors)
    return vectors


class PassageStore:
    def __init__(self, chunks):
        self.chunks = chunks
        self.index = faiss.IndexFlatIP(768)
        for start in range(0, len(chunks), 32):
            batch = chunks[start:start + 32]
            self.index.add(_embed([f"title: none | text: {c['content']}" for c in batch]))

    def search(self, question):
        vector = _embed([f"task: question answering | query: {question}"])
        _, indices = self.index.search(vector, min(3, len(self.chunks)))
        return [self.chunks[i] for i in indices[0]]
