import os
import json
from pathlib import Path
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
import google.generativeai as genai
import config
from embedder import get_embedding_model

def get_repo_vector_store_path(repo_name: str) -> Path:
    """Returns the local path for a specific repository's vector store."""
    return config.VECTOR_STORE_DIR / repo_name

def get_repo_metadata_path(repo_name: str) -> Path:
    """Returns the path to the repository's metadata.json file."""
    return get_repo_vector_store_path(repo_name) / "metadata.json"

def load_repo_metadata(repo_name: str) -> dict | None:
    """Loads the cached metadata.json if it exists."""
    path = get_repo_metadata_path(repo_name)
    if not path.exists():
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        print(f"Error loading metadata: {e}")
        return None

def save_repo_metadata(repo_name: str, metadata: dict):
    """Saves metadata to metadata.json in the repo's vector store path."""
    path = get_repo_metadata_path(repo_name)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=4)
        print(f"Metadata cached at {path}")
    except Exception as e:
        print(f"Error saving metadata: {e}")

def build_vector_store(docs: list[Document], repo_name: str) -> FAISS:
    """Builds and saves a FAISS vector store for a specific repository."""
    embedding_model = get_embedding_model()
    
    print(f"Building vector store for {repo_name} with {len(docs)} chunks...")
    db = FAISS.from_documents(docs, embedding_model)
    
    save_path = get_repo_vector_store_path(repo_name)
    db.save_local(str(save_path))
    print(f"Vector store saved to {save_path}")
    return db

def load_vector_store(repo_name: str) -> FAISS | None:
    """Loads an existing FAISS vector store for a specific repository."""
    save_path = get_repo_vector_store_path(repo_name)
    if not save_path.exists():
        return None
    
    embedding_model = get_embedding_model()
    # allow_dangerous_deserialization is required for loading local FAISS files
    return FAISS.load_local(str(save_path), embedding_model, allow_dangerous_deserialization=True)

def retrieve_context(query: str, repo_name: str, k: int = 6) -> tuple[str, list[Document]]:
    """Retrieves relevant code chunks and formats them as context."""
    db = load_vector_store(repo_name)
    if not db:
        raise ValueError(f"Vector store for repo '{repo_name}' not found. Please index it first.")
    
    # Retrieve top K docs
    docs = db.similarity_search(query, k=k)
    
    # Format context with file path references
    context_parts = []
    for idx, doc in enumerate(docs):
        source = doc.metadata.get("source", "Unknown file")
        part = f"--- File: {source} (Chunk {idx+1}) ---\n{doc.page_content}\n"
        context_parts.append(part)
        
    return "\n".join(context_parts), docs

def ask_gemini(question: str, context: str, api_key: str) -> str:
    """Queries Gemini 2.5 Flash using the official google-generativeai SDK with codebase context."""
    if not api_key:
        raise ValueError("Gemini API key is required to query the model.")
        
    # Configure the Gemini SDK
    genai.configure(api_key=api_key)
    
    # Create the model instance
    model = genai.GenerativeModel(config.GEMINI_MODEL_NAME)
    
    # Construct a helpful prompt instructing the LLM to use the source file references
    prompt = f"""You are GitHub Mentor, an expert developer AI assistant. Your goal is to explain codebases clearly and accurately using the context provided.

Below is the relevant code context retrieved from the repository:
{context}

Based on the code snippets above, please answer this question:
{question}

Requirements:
1. Refer to specific files and paths in your answer where appropriate.
2. Be precise and write out code structures if it helps explain the logic.
3. If the context does not contain enough information to answer the question, clearly state that, and then provide a general answer if possible based on common programming practices.
4. Format your answer nicely in Markdown.
"""

    response = model.generate_content(prompt)
    return response.text

def generate_architecture_summary(repo_name: str, docs: list[Document], api_key: str) -> str:
    """Queries Gemini 2.5 Flash to generate a high-level architecture overview based on files and folder structure."""
    if not api_key:
        raise ValueError("Gemini API key is required to query the model.")
        
    # Extract unique file paths
    file_paths = sorted(list(set([doc.metadata.get("source") for doc in docs if doc.metadata.get("source")])))
    file_list_str = "\n".join(file_paths[:120])
    if len(file_paths) > 120:
        file_list_str += f"\n... and {len(file_paths) - 120} more files."

    # Try to find a README chunk
    readme_snippet = ""
    for doc in docs:
        source = doc.metadata.get("source", "").lower()
        if "readme.md" in source:
            readme_snippet = doc.page_content[:1500]
            break

    prompt = f"""You are GitHub Mentor, an expert developer AI assistant. Your goal is to explain a codebase's high-level architecture.

Below is the repository name: {repo_name}
Here is the file structure and key code files in this repository:
{file_list_str}

{"Here is a snippet of the README.md content to help you understand:" if readme_snippet else ""}
{readme_snippet}

Please write a beautiful codebase architecture and structure summary (2-3 paragraphs). Explain:
1. What the project does.
2. The folder structure convention and where key logic (routes, components, utilities, etc.) resides.
3. How a developer should think about this codebase.

Format your response nicely in Markdown.
"""
    genai.configure(api_key=api_key)
    model = genai.GenerativeModel(config.GEMINI_MODEL_NAME)
    response = model.generate_content(prompt)
    return response.text

def generate_specialized_doc(repo_name: str, doc_type: str, api_key: str) -> str:
    """Generates a specialized markdown document (README Improvements, API Documentation, or Architecture Documentation) using Gemini."""
    if not api_key:
        raise ValueError("Gemini API key is required to query the model.")

    queries = {
        "readme": "installation configuration setup how to run usage quickstart features",
        "api": "endpoints api routes controller handlers router schema functions request response",
        "architecture": "design pattern system components architecture layout folder modules logic flow database config",
        "learning_path": "entrypoint main index startup routes workflow onboarding beginner start guide"
    }
    
    search_query = queries.get(doc_type.lower(), "codebase overview")
    
    # Retrieve top 10 chunks to get rich context
    context, _ = retrieve_context(search_query, repo_name, k=10)
    
    prompts = {
        "readme": f"""You are GitHub Mentor, an expert developer AI assistant.
Your goal is to generate a comprehensive, professional, and visually stunning README.md for the codebase '{repo_name}'.

Below is key code context retrieved from the repository:
{context}

Please write a premium README.md containing:
1. **Title and Description** (Make it clean and modern).
2. **Key Features**.
3. **Project Structure** (Detailed tree and explanation).
4. **Getting Started** (Dependencies, Installation, Configuration, Running, Testing).
5. **Usage Guide** (Code snippets or commands on how to interact with it).
6. **Technologies Used**.

Format the output strictly in beautiful Markdown. Do not include external conversational filler, start directly with the markdown.
""",
        "api": f"""You are GitHub Mentor, an expert developer AI assistant.
Your goal is to generate comprehensive API and interface documentation for the codebase '{repo_name}'.

Below is key code context retrieved from the repository:
{context}

Please write premium API Reference Documentation:
1. **Summary** of the endpoints, interfaces, or entry point functions.
2. **List of endpoints or key modules** with paths/methods, parameter descriptions, request/response models or examples.
3. **Core function interfaces** (arguments, return types, exceptions/errors).
4. **Example integration/usage** code.

Format the output strictly in beautiful Markdown. Do not include external conversational filler, start directly with the markdown.
""",
        "architecture": f"""You are GitHub Mentor, an expert developer AI assistant.
Your goal is to generate a deep System Architecture and Design document for the codebase '{repo_name}'.

Below is key code context retrieved from the repository:
{context}

Please write a premium System Architecture document:
1. **System Overview**: Design patterns used (MVC, Microservices, Layered, Clean Architecture, etc.).
2. **Component Breakdown**: Role of each folder/module and how they interact.
3. **Data Flow**: Trace how a request or main execution starts, passes through modules, and completes.
4. **Technology Stack**: Why each dependency/technology is used.
5. **Design Decisions**: Critique of the structure and suggestions for scaling.

Format the output strictly in beautiful Markdown. Do not include external conversational filler, start directly with the markdown.
"""
    }
    
    prompt = prompts.get(doc_type.lower())
    if not prompt:
        raise ValueError(f"Unknown document type: {doc_type}")
        
    genai.configure(api_key=api_key)
    model = genai.GenerativeModel(config.GEMINI_MODEL_NAME)
    response = model.generate_content(prompt)
    return response.text
