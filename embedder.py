from langchain_community.embeddings import HuggingFaceEmbeddings
import config

_embedding_model = None

def get_embedding_model():
    """Initializes and returns the shared local embedding model (cached)."""
    global _embedding_model
    if _embedding_model is None:
        print(f"Loading embedding model: {config.EMBEDDING_MODEL_NAME}...")
        _embedding_model = HuggingFaceEmbeddings(
            model_name=config.EMBEDDING_MODEL_NAME,
            model_kwargs={'device': 'cpu'}  # Run on CPU to avoid CUDA dependency issues
        )
    return _embedding_model
