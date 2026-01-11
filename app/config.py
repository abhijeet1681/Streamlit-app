from dataclasses import dataclass

@dataclass(frozen=True)
class Settings:
    # Ollama LLM
    ollama_model: str = "mistral"

    # Embeddings (open-source, lightweight)
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"

    # Chunking strategy
    chunk_size: int = 900
    chunk_overlap: int = 150

    # Retrieval
    top_k: int = 4

    # Guardrail: if retrieved chunks are weak, refuse
    # (Lower is more strict depending on distance metric; we’ll implement a simple heuristic)
    min_chars_context: int = 250  # if retrieved context is too small, likely not found

    # Persistence
    chroma_dir: str = "data/chroma"
    upload_dir: str = "data/uploads"

settings = Settings()
