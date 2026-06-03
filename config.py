import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables from .env file if it exists
load_dotenv()

# Base directories
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
VECTOR_STORE_DIR = BASE_DIR / "vector_store"

# Ensure directories exist
DATA_DIR.mkdir(parents=True, exist_ok=True)
VECTOR_STORE_DIR.mkdir(parents=True, exist_ok=True)

# File Extensions to load
SUPPORTED_EXTENSIONS = {
    # Python
    ".py",
    # JavaScript & TypeScript
    ".js", ".jsx", ".ts", ".tsx",
    # Java & Kotlin
    ".java", ".kt",
    # C/C++
    ".c", ".cpp", ".h", ".hpp",
    # Go, Rust, C#
    ".go", ".rs", ".cs",
    # Documentation & Web
    ".md", ".html", ".css", ".json", ".yaml", ".yml"
}

# Directories to exclude during clone traversal
EXCLUDED_DIRS = {
    "node_modules",
    "venv",
    ".venv",
    "env",
    ".git",
    "__pycache__",
    ".pytest_cache",
    "build",
    "dist",
    ".github"
}

# RAG Settings
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"

# Gemini LLM Settings
GEMINI_MODEL_NAME = "gemini-2.5-flash"

def get_gemini_api_key():
    """Gets the Gemini API key from environment variables."""
    return os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
