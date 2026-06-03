import os
import shutil
from git import Repo
from pathlib import Path
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter, Language
import config

def get_repo_name(repo_url: str) -> str:
    """Extracts the repository name from a GitHub URL."""
    name = repo_url.rstrip("/").split("/")[-1]
    if name.endswith(".git"):
        name = name[:-4]
    return name

def clone_repo(repo_url: str) -> Path:
    """Clones a GitHub repository to the local data directory if it doesn't exist."""
    repo_name = get_repo_name(repo_url)
    local_path = config.DATA_DIR / repo_name
    
    if not local_path.exists():
        print(f"Cloning {repo_url} to {local_path}...")
        Repo.clone_from(repo_url, local_path)
    else:
        print(f"Repository already exists locally at: {local_path}")
        
    return local_path

def load_code_files(repo_path: Path) -> list[Document]:
    """Traverses the repo directory and loads all supported code files."""
    documents = []
    repo_path = Path(repo_path)
    
    for root, dirs, files in os.walk(repo_path):
        # Modify dirs in-place to prevent os.walk from entering excluded directories
        dirs[:] = [d for d in dirs if d not in config.EXCLUDED_DIRS and not d.startswith(".")]
        
        for file in files:
            file_path = Path(root) / file
            ext = file_path.suffix.lower()
            
            if ext in config.SUPPORTED_EXTENSIONS:
                try:
                    # Use utf-8 with ignore error handler to prevent crash on non-utf-8 chars
                    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                        content = f.read()
                    
                    # Compute a path relative to the repo root for clean display/metadata
                    relative_path = file_path.relative_to(repo_path)
                    
                    documents.append(
                        Document(
                            page_content=content,
                            metadata={
                                "source": str(relative_path),
                                "full_path": str(file_path),
                                "filename": file,
                                "extension": ext
                            }
                        )
                    )
                except Exception as e:
                    # Silent ignore or log error
                    print(f"Error reading file {file_path}: {e}")
                    
    return documents

def get_language_from_ext(ext: str) -> Language | None:
    """Maps a file extension to a LangChain Language enum for splitting."""
    mapping = {
        ".py": Language.PYTHON,
        ".js": Language.JS,
        ".jsx": Language.JS,
        ".ts": Language.TS,
        ".tsx": Language.TS,
        ".java": Language.JAVA,
        ".kt": Language.KOTLIN,
        ".cpp": Language.CPP,
        ".c": Language.C,
        ".cs": Language.CSHARP,
        ".go": Language.GO,
        ".rs": Language.RUST,
        ".html": Language.HTML,
        ".md": Language.MARKDOWN,
    }
    return mapping.get(ext)

def split_documents(documents: list[Document]) -> list[Document]:
    """Splits code documents into smaller chunks using language-aware splitters where possible."""
    split_docs = []
    
    # We can group documents by language to use the specialized Language splitters,
    # and fall back to the recursive character splitter for other files.
    for doc in documents:
        ext = doc.metadata.get("extension", "")
        lang = get_language_from_ext(ext)
        
        if lang:
            splitter = RecursiveCharacterTextSplitter.from_language(
                language=lang,
                chunk_size=config.CHUNK_SIZE,
                chunk_overlap=config.CHUNK_OVERLAP
            )
        else:
            splitter = RecursiveCharacterTextSplitter(
                chunk_size=config.CHUNK_SIZE,
                chunk_overlap=config.CHUNK_OVERLAP
            )
            
        chunks = splitter.split_documents([doc])
        split_docs.extend(chunks)
        
    return split_docs

def detect_frameworks(repo_path: Path) -> list[str]:
    """Scans repository files to detect frameworks."""
    frameworks = []
    repo_path = Path(repo_path)
    
    # Check JS/TS package.json
    package_json_path = repo_path / "package.json"
    if package_json_path.exists():
        try:
            with open(package_json_path, "r", encoding="utf-8", errors="ignore") as f:
                content = f.read().lower()
                if "next" in content:
                    frameworks.append("Next.js")
                elif "react" in content:
                    frameworks.append("React")
                if "express" in content:
                    frameworks.append("Express.js")
                if "vue" in content:
                    frameworks.append("Vue.js")
                if "angular" in content:
                    frameworks.append("Angular")
                if "svelte" in content:
                    frameworks.append("Svelte")
        except:
            pass

    # Check Python dependencies
    py_files = ["requirements.txt", "pyproject.toml", "Pipfile", "setup.py"]
    for file in py_files:
        p = repo_path / file
        if p.exists():
            try:
                with open(p, "r", encoding="utf-8", errors="ignore") as f:
                    content = f.read().lower()
                    if "django" in content:
                        frameworks.append("Django")
                    if "flask" in content:
                        frameworks.append("Flask")
                    if "fastapi" in content:
                        frameworks.append("FastAPI")
                    if "streamlit" in content:
                        frameworks.append("Streamlit")
            except:
                pass
                
    # Check Java dependencies
    pom_xml = repo_path / "pom.xml"
    build_gradle = repo_path / "build.gradle"
    if pom_xml.exists() or build_gradle.exists():
        for p in [pom_xml, build_gradle]:
            if p.exists():
                try:
                    with open(p, "r", encoding="utf-8", errors="ignore") as f:
                        content = f.read().lower()
                        if "spring-boot" in content or "springboot" in content:
                            frameworks.append("Spring Boot")
                        if "android" in content:
                            frameworks.append("Android SDK")
                except:
                    pass

    # Check Go dependencies
    go_mod = repo_path / "go.mod"
    if go_mod.exists():
        try:
            with open(go_mod, "r", encoding="utf-8", errors="ignore") as f:
                content = f.read().lower()
                if "gin-gonic" in content:
                    frameworks.append("Gin (Go)")
                if "fiber" in content:
                    frameworks.append("Fiber (Go)")
        except:
            pass

    # Check Rust Cargo.toml
    cargo_toml = repo_path / "Cargo.toml"
    if cargo_toml.exists():
        try:
            with open(cargo_toml, "r", encoding="utf-8", errors="ignore") as f:
                content = f.read().lower()
                if "actix-web" in content:
                    frameworks.append("Actix Web")
                if "axum" in content:
                    frameworks.append("Axum")
        except:
            pass
            
    # Default fallback if no specific framework detected
    if not frameworks:
        # Check standard static project indicators or patterns
        html_files = list(repo_path.glob("**/index.html"))
        if html_files:
            frameworks.append("Static HTML/CSS/JS")
        else:
            frameworks.append("Vanilla / Scripting")
            
    return sorted(list(set(frameworks)))

def analyze_repository(repo_path: Path, documents: list[Document]) -> dict:
    """Computes stats and details of the codebase."""
    total_files = len(documents)
    
    # Map extensions to languages
    ext_mapping = {
        ".py": "Python",
        ".js": "JavaScript",
        ".jsx": "JavaScript",
        ".ts": "TypeScript",
        ".tsx": "TypeScript",
        ".java": "Java",
        ".kt": "Kotlin",
        ".cpp": "C++",
        ".c": "C",
        ".h": "C/C++ Header",
        ".hpp": "C/C++ Header",
        ".go": "Go",
        ".rs": "Rust",
        ".cs": "C#",
        ".html": "HTML",
        ".css": "CSS",
        ".md": "Markdown",
        ".json": "JSON Configuration",
        ".yaml": "YAML Configuration",
        ".yml": "YAML Configuration"
    }
    
    language_chars = {}
    for doc in documents:
        ext = doc.metadata.get("extension", "").lower()
        lang = ext_mapping.get(ext, "Other")
        char_count = len(doc.page_content)
        language_chars[lang] = language_chars.get(lang, 0) + char_count
        
    # Calculate percentages
    total_chars = sum(language_chars.values())
    language_percentages = {}
    if total_chars > 0:
        for lang, count in language_chars.items():
            pct = round((count / total_chars) * 100, 1)
            if pct > 0:
                language_percentages[lang] = pct
                
    # Sort languages by percentage descending
    sorted_languages = sorted(language_percentages.items(), key=lambda x: x[1], reverse=True)
    
    # Detect frameworks
    frameworks = detect_frameworks(repo_path)
    
    return {
        "total_files": total_files,
        "languages": sorted_languages,
        "frameworks": frameworks
    }

if __name__ == "__main__":
    # Quick visual check
    url = "https://github.com/langchain-ai/langchain"
    print("Testing get_repo_name:", get_repo_name(url))
