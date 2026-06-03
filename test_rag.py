import os
import sys
from pathlib import Path
import config
from repo_loader import clone_repo, load_code_files, split_documents, get_repo_name, analyze_repository
from rag import build_vector_store, load_vector_store, retrieve_context, save_repo_metadata, load_repo_metadata

def main():
    print("=== GitHub Mentor RAG & Stats Verification Test ===")
    
    # 1. Test Repo Cloning
    test_repo_url = "https://github.com/octocat/Spoon-Knife"
    repo_name = get_repo_name(test_repo_url)
    
    print(f"\n1. Testing repo cloning for {test_repo_url}...")
    try:
        local_path = clone_repo(test_repo_url)
        print(f"Success: Cloned to {local_path}")
    except Exception as e:
        print(f"Error cloning repo: {e}")
        sys.exit(1)
        
    # 2. Test File Loading
    print("\n2. Testing loading code files...")
    try:
        documents = load_code_files(local_path)
        print(f"Success: Loaded {len(documents)} document(s) from repo.")
    except Exception as e:
        print(f"Error loading files: {e}")
        sys.exit(1)
        
    # 3. Test Repository Analytics
    print("\n3. Testing repository analytics & framework detection...")
    try:
        stats = analyze_repository(local_path, documents)
        print("Success: Repository analyzed.")
        print(f" - Total files detected: {stats['total_files']}")
        print(f" - Detected frameworks: {stats['frameworks']}")
        print(f" - Language breakdown: {stats['languages']}")
    except Exception as e:
        print(f"Error during repository analysis: {e}")
        sys.exit(1)

    # 4. Test Document Splitting
    print("\n4. Testing document splitting...")
    try:
        split_docs = split_documents(documents)
        print(f"Success: Created {len(split_docs)} chunks.")
    except Exception as e:
        print(f"Error splitting documents: {e}")
        sys.exit(1)
        
    # 5. Test Vector Store Creation
    print("\n5. Testing FAISS vector store creation...")
    try:
        db = build_vector_store(split_docs, repo_name)
        print("Success: FAISS Vector store created and saved locally.")
    except Exception as e:
        print(f"Error building vector store: {e}")
        sys.exit(1)
        
    # 6. Test Metadata Caching
    print("\n6. Testing metadata loading and saving...")
    try:
        test_meta = {
            "total_files": stats["total_files"],
            "languages": stats["languages"],
            "frameworks": stats["frameworks"],
            "architecture_summary": "This is a mock architecture overview for testing."
        }
        save_repo_metadata(repo_name, test_meta)
        loaded_meta = load_repo_metadata(repo_name)
        if loaded_meta and loaded_meta["total_files"] == stats["total_files"]:
            print("Success: Metadata cached and retrieved correctly.")
        else:
            raise ValueError("Loaded metadata did not match saved metadata.")
    except Exception as e:
        print(f"Error caching/loading metadata: {e}")
        sys.exit(1)

    # 7. Test Retrieval
    print("\n7. Testing retrieval query...")
    try:
        query = "fork"
        print(f"Querying vector store for: '{query}'")
        context, docs = retrieve_context(query, repo_name, k=2)
        print(f"Success: Retrieved {len(docs)} matching chunks.")
    except Exception as e:
        print(f"Error performing similarity search: {e}")
        sys.exit(1)

    print("\n=== All backend verification tests completed successfully! ===")

if __name__ == "__main__":
    main()
