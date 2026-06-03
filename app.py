import streamlit as st
import os
from pathlib import Path
import config
from repo_loader import clone_repo, load_code_files, split_documents, get_repo_name, analyze_repository
from rag import (
    build_vector_store, 
    load_vector_store, 
    retrieve_context, 
    ask_gemini,
    save_repo_metadata,
    load_repo_metadata,
    generate_architecture_summary,
    generate_specialized_doc
)

# ----------------------------------------------------
# 1. Page Configuration & Custom CSS (Premium Theme)
# ----------------------------------------------------
st.set_page_config(
    page_title="GitHub Mentor",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom premium styling
custom_css = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=Outfit:wght@500;600;700;800&display=swap');

/* Global Font Override */
html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

h1, h2, h3, h4, h5, h6 {
    font-family: 'Outfit', sans-serif;
    background: linear-gradient(135deg, #A5B4FC, #6366F1, #3B82F6);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    font-weight: 800;
}

/* Sidebar Custom Styling */
section[data-testid="stSidebar"] {
    background-color: #0B0D13;
    border-right: 1px solid rgba(255, 255, 255, 0.08);
}

section[data-testid="stSidebar"] .element-container {
    margin-bottom: 0.8rem;
}

/* Glassmorphism cards */
.onboarding-card {
    background: rgba(255, 255, 255, 0.02);
    border: 1px solid rgba(255, 255, 255, 0.05);
    border-radius: 12px;
    padding: 24px;
    margin-bottom: 20px;
    backdrop-filter: blur(10px);
}

.dashboard-card {
    background: rgba(255, 255, 255, 0.02);
    border: 1px solid rgba(255, 255, 255, 0.05);
    border-radius: 12px;
    padding: 20px;
    margin-bottom: 16px;
}

.onboarding-step {
    display: flex;
    align-items: center;
    gap: 12px;
    margin-bottom: 12px;
}

.step-num {
    background: linear-gradient(135deg, #6366F1, #3B82F6);
    color: white;
    font-weight: bold;
    width: 28px;
    height: 28px;
    border-radius: 50%;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 14px;
}

.step-text {
    color: #E2E8F0;
    font-size: 14px;
}

/* Glowing Badges */
.indexed-badge {
    background: rgba(16, 185, 129, 0.1);
    color: #10B981;
    border: 1px solid rgba(16, 185, 129, 0.3);
    padding: 4px 10px;
    border-radius: 16px;
    font-size: 12px;
    font-weight: 600;
    display: inline-block;
}

.auth-badge-success {
    background: rgba(16, 185, 129, 0.08);
    color: #10B981;
    border: 1px solid rgba(16, 185, 129, 0.2);
    padding: 6px 12px;
    border-radius: 8px;
    font-size: 13px;
    font-weight: 600;
    text-align: center;
    margin-bottom: 15px;
}

.auth-badge-fail {
    background: rgba(239, 68, 68, 0.08);
    color: #EF4444;
    border: 1px solid rgba(239, 68, 68, 0.2);
    padding: 6px 12px;
    border-radius: 8px;
    font-size: 13px;
    font-weight: 600;
    text-align: center;
    margin-bottom: 15px;
}

.stat-value {
    font-family: 'Outfit', sans-serif;
    font-size: 24px;
    font-weight: 700;
    color: #F8FAFC;
    margin-top: 4px;
}

.stat-label {
    font-size: 12px;
    color: #94A3B8;
    text-transform: uppercase;
    letter-spacing: 0.5px;
}

/* Custom Progress Bar for languages */
.lang-row {
    margin-bottom: 8px;
}
.lang-name-pct {
    display: flex;
    justify-content: space-between;
    font-size: 13px;
    color: #E2E8F0;
    margin-bottom: 3px;
}
.lang-bar-bg {
    background: rgba(255, 255, 255, 0.05);
    height: 6px;
    border-radius: 3px;
    width: 100%;
    overflow: hidden;
}
.lang-bar-fill {
    background: linear-gradient(90deg, #6366F1, #3B82F6);
    height: 100%;
    border-radius: 3px;
}

/* Quick Action Suggestion Buttons */
.suggestion-btn-container {
    display: flex;
    gap: 10px;
    flex-wrap: wrap;
    margin-top: 10px;
    margin-bottom: 15px;
}
</style>
"""
st.markdown(custom_css, unsafe_allow_html=True)

# ----------------------------------------------------
# 2. Session State Initialization
# ----------------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []
if "current_repo" not in st.session_state:
    st.session_state.current_repo = None
if "api_key" not in st.session_state:
    st.session_state.api_key = config.get_gemini_api_key() or ""
if "doc_output" not in st.session_state:
    st.session_state.doc_output = None
if "doc_type_generated" not in st.session_state:
    st.session_state.doc_type_generated = None

# Fallback: Check if config key changed or was set
if not st.session_state.api_key:
    st.session_state.api_key = config.get_gemini_api_key() or ""

# ----------------------------------------------------
# 3. Helper Functions
# ----------------------------------------------------
def scan_indexed_repos() -> list[str]:
    """Scans the vector store folder to see which repositories are already indexed."""
    if not config.VECTOR_STORE_DIR.exists():
        return []
    indexed = []
    for path in config.VECTOR_STORE_DIR.iterdir():
        if path.is_dir() and (path / "index.faiss").exists():
            indexed.append(path.name)
    return sorted(indexed)

# ----------------------------------------------------
# 4. Sidebar Controls
# ----------------------------------------------------
with st.sidebar:
    st.image("https://img.icons8.com/nolan/96/artificial-intelligence.png", width=64)
    st.markdown("<h2 style='margin-top: 0;'>GitHub Mentor</h2>", unsafe_allow_html=True)
    st.markdown("<p style='color: #94A3B8; font-size: 13px;'>Understand any codebase instantly using local embeddings & Gemini.</p>", unsafe_allow_html=True)
    st.markdown("---")
    
    # 4.1. Secure API Key Check (Silent when configured, warning only if missing)
    if not st.session_state.api_key:
        st.markdown('<div class="auth-badge-fail">⚠️ API Connection Offline</div>', unsafe_allow_html=True)
        st.info("Backend configuration required: Please set the GEMINI_API_KEY environment variable.")
        st.markdown("---")

    # 4.2. Repository Selection
    st.markdown("### 📦 Repository Manager")
    
    existing_repos = scan_indexed_repos()
    selected_existing = st.selectbox(
        "Select Indexed Repository",
        options=["-- Choose --"] + existing_repos,
        index=0 if not st.session_state.current_repo else (existing_repos.index(st.session_state.current_repo) + 1 if st.session_state.current_repo in existing_repos else 0)
    )
    
    if selected_existing != "-- Choose --":
        if st.session_state.current_repo != selected_existing:
            st.session_state.current_repo = selected_existing
            st.session_state.messages = [] # Clear history
            st.session_state.doc_output = None # Clear doc generator cache
            st.rerun()

    st.markdown("<div style='text-align: center; color: #64748B; font-size: 12px; margin: 8px 0;'>— OR INDEX NEW —</div>", unsafe_allow_html=True)

    # Clone new repo
    new_repo_url = st.text_input(
        "GitHub Repo URL",
        placeholder="https://github.com/username/repo",
        help="Paste a public GitHub repository link."
    )
    
    if st.button("Clone & Index Repository", use_container_width=True):
        if not new_repo_url:
            st.error("Please enter a valid GitHub Repository URL.")
        elif not st.session_state.api_key:
            st.error("Missing backend API Key. Make sure GEMINI_API_KEY is configured in your backend environment.")
        else:
            repo_name = get_repo_name(new_repo_url)
            
            with st.spinner("1. Cloning Repository..."):
                try:
                    local_path = clone_repo(new_repo_url)
                except Exception as e:
                    st.error(f"Error cloning repository: {e}")
                    st.stop()
                    
            with st.spinner("2. Loading code files..."):
                docs = load_code_files(local_path)
                if not docs:
                    st.warning("No supported code files found in the repository.")
                    st.stop()
                    
            with st.spinner(f"3. Splitting {len(docs)} documents into chunks..."):
                chunks = split_documents(docs)
                
            with st.spinner(f"4. Generating embeddings & building FAISS index..."):
                try:
                    build_vector_store(chunks, repo_name)
                except Exception as e:
                    st.error(f"Error building vector index: {e}")
                    st.stop()

            with st.spinner(f"5. Calculating stats and generating architecture summary..."):
                try:
                    # Calculate stats
                    stats = analyze_repository(local_path, docs)
                    
                    # Generate overview using Gemini
                    arch_summary = generate_architecture_summary(repo_name, docs, st.session_state.api_key)
                    
                    # Save cached metadata
                    metadata = {
                        "total_files": stats["total_files"],
                        "languages": stats["languages"],
                        "frameworks": stats["frameworks"],
                        "architecture_summary": arch_summary
                    }
                    save_repo_metadata(repo_name, metadata)
                    
                    # Clean up raw cloned repository files to keep the disk clean
                    try:
                        import shutil
                        if local_path.exists():
                            shutil.rmtree(local_path)
                    except Exception as clean_err:
                        print(f"Failed to clean up raw files: {clean_err}")
                    
                    st.session_state.current_repo = repo_name
                    st.session_state.messages = [] # Clear history on new repo
                    st.session_state.doc_output = None
                    st.success(f"Success! {repo_name} fully indexed.")
                    st.rerun()
                except Exception as e:
                    st.error(f"Error calculating stats/summary: {e}")

# ----------------------------------------------------
# 5. Main Area Presentation
# ----------------------------------------------------
if not st.session_state.current_repo:
    # Onboarding view
    st.markdown("<h1>Welcome to GitHub Mentor</h1>", unsafe_allow_html=True)
    st.markdown("<p style='font-size:18px; color:#94A3B8; margin-bottom: 30px;'>Your AI partner for exploring, understanding, and documenting codebases.</p>", unsafe_allow_html=True)
    
    st.markdown("""
    <div class="onboarding-card">
        <h3 style="margin-top: 0; color: #FFFFFF;">How to get started:</h3>
        <div class="onboarding-step">
            <div class="step-num">1</div>
            <div class="step-text">Choose an already indexed repository from the dropdown OR paste a new public <b>GitHub Repository URL</b>.</div>
        </div>
        <div class="onboarding-step">
            <div class="step-num">2</div>
            <div class="step-text">Click <b>"Clone & Index Repository"</b> to download, analyze, and ingest the codebase.</div>
        </div>
        <div class="onboarding-step">
            <div class="step-num">3</div>
            <div class="step-text">Ask the AI Mentor anything, generate documentation, or explore the codebase dashboard!</div>
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    # Pre-indexed repository prompt
    if scan_indexed_repos():
        st.info("💡 Hint: Select an existing repository from the sidebar dropdown to start querying instantly.")
    else:
        st.warning("⚠️ No repositories indexed yet. Enter a GitHub Repo URL in the sidebar to create your first index.")

else:
    # Active Repository View
    repo_name = st.session_state.current_repo
    
    # Load metadata (stats, languages, frameworks, architecture overview)
    repo_metadata = load_repo_metadata(repo_name) or {
        "total_files": 0,
        "languages": [],
        "frameworks": ["Unknown"],
        "architecture_summary": "No architecture overview generated. Re-index this repository to generate one."
    }
    
    # Title & Status Bar
    col_t1, col_t2 = st.columns([3, 1])
    with col_t1:
        st.markdown(f"<h1 style='margin-bottom: 0;'>GitHub Mentor: <span style='color: #6366F1;'>{repo_name}</span></h1>", unsafe_allow_html=True)
    with col_t2:
        st.markdown(f"<div style='text-align: right; margin-top: 24px;'><span class='indexed-badge'>🟢 Active Index</span></div>", unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Create Tabs for Chat and Dashboard
    tab_chat, tab_dashboard = st.tabs(["💬 Chat Mentor", "📋 Codebase Dashboard & Docs"])
    
    # ----------------------------------------------------
    # TAB 1: Chat Mentor
    # ----------------------------------------------------
    with tab_chat:
        # Prompt Suggestion Buttons (Beginner / Learning Path trigger)
        st.markdown("<p style='font-size: 13px; color: #94A3B8; margin-bottom: 8px;'>💡 Quick suggestions:</p>", unsafe_allow_html=True)
        
        col_s1, col_s2, col_s3 = st.columns([1, 1, 1])
        with col_s1:
            start_here = st.button("🚀 Where should I start? (Learning Path)", use_container_width=True)
        with col_s2:
            explain_structure = st.button("📁 Explain the folder structure", use_container_width=True)
        with col_s3:
            auth_flow = st.button("🔐 How does authentication work?", use_container_width=True)
            
        st.markdown("---")
        
        # Render chat messages
        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])
                if "references" in message and message["references"]:
                    with st.expander("🔍 Explored Code References", expanded=False):
                        for r_idx, ref in enumerate(message["references"]):
                            st.markdown(f"**Ref {r_idx+1}:** `{ref['source']}`")
                            st.code(ref["content"][:400] + "..." if len(ref["content"]) > 400 else ref["content"], language=None)

        # Trigger logic if suggestion button is clicked
        input_query = None
        if start_here:
            input_query = "Where should I start? Generate a beginner learning path to understand this repository."
        elif explain_structure:
            input_query = "Explain the folder structure of this repository and what the main directories contain."
        elif auth_flow:
            input_query = "How does authentication and authorization work in this codebase? Which files are responsible?"
            
        # Chat input box
        user_query = st.chat_input(placeholder=f"Ask a question about {repo_name}...")
        
        # Override user_query if a suggestion button was pressed
        if input_query:
            user_query = input_query

        if user_query:
            # Display user message in chat
            st.session_state.messages.append({"role": "user", "content": user_query})
            with st.chat_message("user"):
                st.markdown(user_query)
                
            # Generate response
            with st.chat_message("assistant"):
                if not st.session_state.api_key:
                    err_msg = "Gemini API key is missing. Please configure GEMINI_API_KEY in the backend environment variables."
                    st.error(err_msg)
                    st.session_state.messages.append({"role": "assistant", "content": err_msg})
                else:
                    with st.spinner("Analyzing codebase..."):
                        try:
                            # 1. Retrieve context
                            context, matched_docs = retrieve_context(user_query, repo_name)
                            
                            # 2. Query Gemini
                            response_text = ask_gemini(user_query, context, st.session_state.api_key)
                            
                            # 3. Present response
                            st.markdown(response_text)
                            
                            references = [{"source": doc.metadata.get("source", "unknown"), "content": doc.page_content} for doc in matched_docs]
                            
                            # 4. Show references under expander
                            with st.expander("🔍 Explored Code References", expanded=False):
                                for r_idx, ref in enumerate(references):
                                    st.markdown(f"**Ref {r_idx+1}:** `{ref['source']}`")
                                    st.code(ref["content"][:400] + "..." if len(ref["content"]) > 400 else ref["content"], language=None)
                                    
                            # Save in session state
                            st.session_state.messages.append({
                                "role": "assistant",
                                "content": response_text,
                                "references": references
                            })
                        except Exception as e:
                            err_msg = f"An error occurred: {e}"
                            st.error(err_msg)
                            st.session_state.messages.append({"role": "assistant", "content": err_msg})

    # ----------------------------------------------------
    # TAB 2: Codebase Dashboard & Docs (Repository Overview)
    # ----------------------------------------------------
    with tab_dashboard:
        # Col 1: Repository Overview Stats (Language, File counts, Frameworks)
        col_db1, col_db2 = st.columns([1, 2])
        
        with col_db1:
            st.markdown("### 📊 Codebase Analytics")
            
            # File count card
            st.markdown(f"""
            <div class="dashboard-card">
                <div class="stat-label">Indexed Files</div>
                <div class="stat-value">{repo_metadata["total_files"]}</div>
            </div>
            """, unsafe_allow_html=True)
            
            # Framework card
            framework_badges = ", ".join(repo_metadata["frameworks"])
            st.markdown(f"""
            <div class="dashboard-card">
                <div class="stat-label">Detected Frameworks</div>
                <div class="stat-value" style="font-size: 18px; color: #818CF8;">{framework_badges}</div>
            </div>
            """, unsafe_allow_html=True)
            
            # Language breakdown card
            with st.container(border=True):
                st.markdown("<div class='stat-label' style='margin-bottom: 8px;'>Language Breakdown</div>", unsafe_allow_html=True)
                if repo_metadata["languages"]:
                    for lang, pct in repo_metadata["languages"]:
                        st.markdown(f"""
                        <div class="lang-row">
                            <div class="lang-name-pct">
                                <span>{lang}</span>
                                <span>{pct}%</span>
                            </div>
                            <div class="lang-bar-bg">
                                <div class="lang-bar-fill" style="width: {pct}%;"></div>
                            </div>
                        </div>
                        """, unsafe_allow_html=True)
                else:
                    st.write("No language data available.")
        
        with col_db2:
            st.markdown("### 🏛️ Architecture Overview")
            # Render cached architecture summary
            st.markdown(repo_metadata["architecture_summary"])
            
        st.markdown("---")
        
        # Section 3: Documentation Mode Generators
        st.markdown("### 📝 Documentation Mode Generators")
        st.markdown("<p style='color: #94A3B8; font-size: 14px;'>Select a documentation template below to automatically generate technical documentation tailored to this codebase using Gemini.</p>", unsafe_allow_html=True)
        
        col_btn1, col_btn2, col_btn3 = st.columns(3)
        with col_btn1:
            gen_readme = st.button("📝 Generate README Improvements", use_container_width=True)
        with col_btn2:
            gen_api = st.button("🔌 Generate API Reference Docs", use_container_width=True)
        with col_btn3:
            gen_arch = st.button("🏛️ Generate Architecture & Design Guide", use_container_width=True)
            
        doc_type_mapping = {
            "readme": ("README_improvements.md", "README Improvements"),
            "api": ("API_reference.md", "API Reference Docs"),
            "architecture": ("Architecture_design_guide.md", "Architecture & Design Guide")
        }
        
        # Document generation trigger logic
        trigger_doc = None
        if gen_readme:
            trigger_doc = "readme"
        elif gen_api:
            trigger_doc = "api"
        elif gen_arch:
            trigger_doc = "architecture"
            
        if trigger_doc:
            if not st.session_state.api_key:
                st.error("Missing backend API Key. Ensure GEMINI_API_KEY is configured in your backend environment.")
            else:
                filename, doc_title = doc_type_mapping[trigger_doc]
                with st.spinner(f"Generating {doc_title} (this may take up to a minute)..."):
                    try:
                        doc_content = generate_specialized_doc(repo_name, trigger_doc, st.session_state.api_key)
                        st.session_state.doc_output = doc_content
                        st.session_state.doc_type_generated = trigger_doc
                    except Exception as e:
                        st.error(f"Error generating document: {e}")
                        
        # Render the generated documentation output with a download button
        if st.session_state.doc_output and st.session_state.doc_type_generated:
            g_filename, g_title = doc_type_mapping[st.session_state.doc_type_generated]
            st.markdown("---")
            st.markdown(f"#### 📂 Generated Draft: {g_title}")
            
            # Download button
            st.download_button(
                label=f"💾 Download {g_filename}",
                data=st.session_state.doc_output,
                file_name=f"{repo_name}_{g_filename}",
                mime="text/markdown",
                use_container_width=True
            )
            
            # Show markdown preview
            with st.container(border=True):
                st.markdown(st.session_state.doc_output)
