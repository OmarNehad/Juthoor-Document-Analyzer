import streamlit as st
from streamlit_option_menu import option_menu
import tempfile
import os
from io import BytesIO
from PIL import Image
import pymupdf

# Import backend modules
from extractor import extract_document_spans, get_page_image, get_page_count, extract_text_from_spans, extract_text_by_page
from summarizer import summarize_text
from heading_detector import extract_headings
from search import semantic_search

# Page configuration
st.set_page_config(
    page_title="Document Analyzer",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Initialize session state
if "uploaded_file" not in st.session_state:
    st.session_state.uploaded_file = None
if "file_path" not in st.session_state:
    st.session_state.file_path = None
if "extracted_spans" not in st.session_state:
    st.session_state.extracted_spans = None
if "document_data" not in st.session_state:
    st.session_state.document_data = None
if "page_count" not in st.session_state:
    st.session_state.page_count = 0
if "current_page" not in st.session_state:
    st.session_state.current_page = 0

# Sidebar navigation
with st.sidebar:
    st.title("📄 Document Analyzer")
    st.divider()
    
    page = option_menu(
        menu_title="Navigation",
        options=["Upload", "Document Viewer", "Headings Extraction", "Summarization", "Semantic Search"],
        icons=["cloud-upload", "file-text", "scissors", "list", "search"],
        menu_icon="cast",
        default_index=0
    )
    
    st.divider()
    
    # Show current file info
    if st.session_state.uploaded_file:
        st.subheader("📁 Current File")
        st.write(f"**Name:** {st.session_state.uploaded_file.name}")
        st.write(f"**Size:** {st.session_state.uploaded_file.size / 1024:.2f} KB")
        st.write(f"**Pages:** {st.session_state.page_count}")

# ============ PAGE 1: UPLOAD ============
if page == "Upload":
    st.title("📤 Upload Document")
    st.write("Upload a PDF file to analyze")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        uploaded_file = st.file_uploader(
            "Choose a PDF file",
            type="pdf",
            key="pdf_uploader"
        )
        
        if uploaded_file is not None:
            if uploaded_file.name != st.session_state.uploaded_file.name if st.session_state.uploaded_file else True:
                # Save to temporary file
                with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
                    tmp_file.write(uploaded_file.getbuffer())
                    tmp_path = tmp_file.name
                
                # Store in session state
                st.session_state.uploaded_file = uploaded_file
                st.session_state.file_path = tmp_path
                st.session_state.headings = []
                st.session_state.summary = ""
                st.session_state.search_results = []
                # Extract document data
                try:
                    doc_data, spans = extract_document_spans(tmp_path)
                    st.session_state.document_data = doc_data
                    st.session_state.extracted_spans = spans
                    st.session_state.page_count = get_page_count(tmp_path)
                    st.session_state.current_page = 0
                    
                    st.success("✅ File uploaded and processed successfully!")
                except Exception as e:
                    st.error(f"Error processing file: {str(e)}")
    
    with col2:
        if st.session_state.uploaded_file:
            st.success("✅ File Ready")
            st.write(f"**{st.session_state.uploaded_file.name}**")
    
    # Show file metadata
    if st.session_state.uploaded_file:
        st.divider()
        st.subheader("📊 File Metadata")
        
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("File Name", st.session_state.uploaded_file.name.split('.')[0])
        with col2:
            st.metric("File Size", f"{st.session_state.uploaded_file.size / 1024:.2f} KB")
        with col3:
            st.metric("Pages", st.session_state.page_count)
        with col4:
            st.metric("Extracted Spans", len(st.session_state.extracted_spans) if st.session_state.extracted_spans else 0)

# ============ PAGE 2: DOCUMENT VIEWER ============
elif page == "Document Viewer":
    if not st.session_state.uploaded_file:
        st.warning("⚠️ Please upload a document first on the Upload page")
    else:
        st.title("👀 Document Viewer")
        
        # Page navigation
        col1, col2, col3 = st.columns([1, 2, 1])
        with col1:
            if st.button("⬅️ Previous"):
                if st.session_state.current_page > 0:
                    st.session_state.current_page -= 1
        with col2:
            st.session_state.current_page = st.slider(
                "Go to page",
                0,
                st.session_state.page_count - 1,
                st.session_state.current_page
            )
        with col3:
            if st.button("Next ➡️"):
                if st.session_state.current_page < st.session_state.page_count - 1:
                    st.session_state.current_page += 1
        
        st.write(f"Page {st.session_state.current_page + 1} of {st.session_state.page_count}")
        st.divider()
        
        # Two-column layout
        col_viewer, col_text = st.columns([1, 1])
        
        # Left column: PDF preview
        with col_viewer:
            st.subheader("📄 PDF Preview")
            try:
                img_bytes = get_page_image(st.session_state.file_path, st.session_state.current_page)
                image = Image.open(BytesIO(img_bytes))
                st.image(image)
            except Exception as e:
                st.error(f"Error loading page image: {str(e)}")
        
        # Right column: Extracted text
        with col_text:
            st.subheader("📝 Extracted Text")
            
            # Get text for current page
            page_text = ""
            if st.session_state.extracted_spans:
                for span in st.session_state.extracted_spans:
                    if span.get("page") == st.session_state.current_page:
                        page_text += span.get("text", "") + " "
            
            # Display text in scrollable area
            st.text_area(
                "Page text",
                value=page_text.strip(),
                height=400,
                disabled=True,
                label_visibility="collapsed"
            )


# ============ PAGE 3: HEADINGS EXTRACTION ============
elif page == "Headings Extraction":
    if not st.session_state.uploaded_file:
        st.warning("⚠️ Please upload a document first on the Upload page")
    else:
        st.title("📑 Headings Extraction")
        
        # Control panel
        col1, col2 = st.columns([1, 1])
        
        with col1:
            min_font_size = st.slider(
                "Minimum Font Size",
                min_value=10,
                max_value=20,
                value=12,
                help="Font size threshold for headings"
            )
        
        with col2:
            if st.button("🔍 Extract Headings"):
                with st.spinner("Extracting headings..."):
                    try:
                        headings = extract_headings(
                            st.session_state.extracted_spans,
                            min_font_size=min_font_size
                        )
                        st.session_state.headings = headings
                        st.success(f"Found {len(headings)} headings!")
                    except Exception as e:
                        st.error(f"Error extracting headings: {str(e)}")
        
        st.divider()
        
        # Display headings
        if "headings" in st.session_state:
            st.subheader(f"📋 Table of Contents ({len(st.session_state.headings)} items)")
            
            if st.session_state.headings:
                # Display as nested list
                for i, heading in enumerate(st.session_state.headings, 1):
                    # Indent based on font size (larger = higher level)
                    font_size = int(heading.get("font_size") or 12)
                    indent = "  " * max(0, (20 - font_size) // 2)
                    
                    # Create clickable item with page reference
                    page_num = heading.get("page", 0)
                    bold_indicator = "**🔤 " if heading.get("is_bold") else "• "
                    
                    st.markdown(
                        f"{indent}{bold_indicator}{heading.get('text', 'Untitled')} "
                        f"<span style='color: gray; font-size: 0.9em'>(Page {page_num + 1})</span>",
                        unsafe_allow_html=True
                    )
            else:
                st.info("No headings found with current settings. Click 'Extract Headings' to analyze the document, or try adjusting the minimum font size.")
        else:
            st.info("👆 Click 'Extract Headings' to analyze the document")

# ============ PAGE 4: SUMMARIZATION ============
elif page == "Summarization":
    if not st.session_state.uploaded_file:
        st.warning("⚠️ Please upload a document first on the Upload page")
    else:
        st.title("✂️ Document Summarization")
 
        # ── Method descriptions shown to user ──
        METHOD_INFO = {
            "basic": {
                "label": "🔵 Basic (First-N)",
                "description": (
                    "Selects the first N sentences of the document. "
                    "No scoring — assumes the document is front-loaded with important information. "
                    "Fastest but least intelligent."
                ),
            },
            "tfidf": {
                "label": "🟣 TF-IDF",
                "description": (
                    "Scores each sentence by the TF-IDF weight of its words. "
                    "Words that are frequent in this document but rare in general get higher weight. "
                    "Scores are normalized by sentence length to avoid bias."
                ),
            },
            "textrank": {
                "label": "🟠 TextRank",
                "description": (
                    "Builds a similarity graph between all sentences and runs PageRank on it. "
                    "A sentence is important if many other similar sentences 'vote' for it. "
                    "Good for capturing central ideas across the whole document."
                ),
            },
            "lexrank": {
                "label": "🟢 LexRank",
                "description": (
                    "Like TextRank but applies a similarity threshold — weak connections are cut entirely. "
                    "This produces a sparser, cleaner graph and reduces noise. "
                    "Works especially well on formal and technical documents."
                ),
            },
            "lsa": {
                "label": "🔴 LSA (Latent Semantic Analysis)",
                "description": (
                    "Applies SVD to decompose the document into latent topics. "
                    "Sentences that strongly represent the most important topics are selected. "
                    "Understands synonyms — 'car' and 'automobile' are treated as related."
                ),
            },
        }
 
        # ── Controls ──
        col1, col2 = st.columns([1, 2])
 
        with col1:
            summary_length = st.slider(
                "Summary Length (%)",
                min_value=10,
                max_value=50,
                value=30,
                step=5,
                help="Percentage of sentences to include in summary"
            )
 
        with col2:
            method_key = st.selectbox(
                "Summarization Method",
                options=list(METHOD_INFO.keys()),
                format_func=lambda k: METHOD_INFO[k]["label"],
                index=1,   # default to tfidf
            )
 
        # ── Method explainer card ──
        info = METHOD_INFO[method_key]
        st.info(f"**{info['label']}** — {info['description']}")
 
        st.divider()
 
        # ── Generate button ──
        if st.button("🔄 Generate Summary"):
            with st.spinner("Generating summary..."):
                try:
                    from extractor import extract_text_from_spans
                    full_text = extract_text_from_spans(st.session_state.extracted_spans)
                    summary, viz_bytes, used_method, stats = summarize_text(
                        full_text,
                        compression_ratio=summary_length / 100,
                        method=method_key,
                    )
                    st.session_state.summary = summary
                    st.session_state.summary_viz = viz_bytes
                    st.session_state.summary_stats = stats
                    st.success(
                        f"Summary generated using **{METHOD_INFO[used_method]['label']}** — "
                        f"{stats['selected_sentences']} sentences selected from {stats['total_sentences']} total."
                    )
                except Exception as e:
                    st.error(f"Error generating summary: {str(e)}")
 
        # ── Visualization ──
        if "summary_viz" in st.session_state and st.session_state.summary_viz:
            st.subheader("📊 Statistical Visualization")
            st.caption(
                "This chart shows what the algorithm computed internally before selecting sentences. "
                "Blue / highlighted bars or points = selected sentences."
            )
            st.image(st.session_state.summary_viz, use_container_width=True)
            st.divider()
 
        # ── Summary output ──
        if "summary" in st.session_state and st.session_state.summary:
            st.subheader("📌 Summary")
            st.text_area(
                "Generated Summary",
                value=st.session_state.summary,
                height=300,
                disabled=True,
                label_visibility="collapsed"
            )
 
            # Stats row
            from extractor import extract_text_from_spans
            original_text = extract_text_from_spans(st.session_state.extracted_spans)
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Original", f"{len(original_text):,} chars")
            with col2:
                st.metric("Summary", f"{len(st.session_state.summary):,} chars")
            with col3:
                compression = (
                    len(st.session_state.summary) / len(original_text) * 100
                    if original_text else 0
                )
                st.metric("Compression", f"{compression:.1f}%")
            with col4:
                stats = st.session_state.get("summary_stats", {})
                st.metric(
                    "Sentences kept",
                    f"{stats.get('selected_sentences', '?')} / {stats.get('total_sentences', '?')}"
                )
        else:
            st.info("👆 Choose a method and click 'Generate Summary'")

# ============ PAGE 5: SEMANTIC SEARCH ============
elif page == "Semantic Search":
    if not st.session_state.uploaded_file:
        st.warning("⚠️ Please upload a document first on the Upload page")
    else:
        st.title("🔎 Semantic Search")
 
        METHOD_INFO = {
            "tfidf": {
                "label": "🟣 TF-IDF",
                "description": (
                    "Converts the query and each page into TF-IDF vectors, then ranks pages "
                    "by cosine similarity. Fast and reliable for keyword-heavy queries. "
                    "Won't match synonyms — 'car' won't find 'automobile'."
                ),
            },
            "embeddings": {
                "label": "🟢 Sentence Embeddings (MiniLM)",
                "description": (
                    "Uses the all-MiniLM-L6-v2 model to encode the query and pages into "
                    "dense semantic vectors. Understands meaning, not just words — "
                    "'car' will match 'automobile'. Slower but significantly more accurate."
                ),
            },
        }
 
        # ── Controls ──
        col1, col2 = st.columns([2, 1])
 
        with col1:
            query = st.text_input(
                "Search query",
                placeholder="Enter a keyword, topic, or full sentence...",
            )
 
        with col2:
            method_key = st.selectbox(
                "Search Method",
                options=list(METHOD_INFO.keys()),
                format_func=lambda k: METHOD_INFO[k]["label"],
                index=1,  # default to embeddings
            )
 
        # Method explainer
        info = METHOD_INFO[method_key]
        st.info(f"**{info['label']}** — {info['description']}")
 
        col1, col2, col3 = st.columns([1, 1, 1])
        with col1:
            top_k = st.slider("Max Results", min_value=1, max_value=10, value=5)
        with col2:
            similarity_threshold = st.slider(
                "Min Similarity (%)",
                min_value=0,
                max_value=80,
                value=10,
                step=5,
                help="Results below this threshold are hidden"
            )
 
        with col3:
            search_clicked = st.button("🔍 Search", use_container_width=True)
 
        st.divider()
 
        # ── Run search ──
        if search_clicked:
            if not query.strip():
                st.warning("Please enter a search query.")
            else:
                with st.spinner(
                    "Computing embeddings..." if method_key == "embeddings"
                    else "Searching..."
                ):
                    try:
                        results, viz_bytes = semantic_search(
                            query,
                            st.session_state.extracted_spans,
                            top_k=top_k,
                            similarity_threshold=similarity_threshold / 100,
                            method=method_key,
                        )
                        st.session_state.search_results = results
                        st.session_state.search_viz = viz_bytes
                        st.session_state.search_query = query
                    except Exception as e:
                        st.error(f"Search error: {str(e)}")
 
        # ── Visualization ──
        if "search_viz" in st.session_state and st.session_state.search_viz:
            st.subheader("📊 Statistical Visualization")
            st.caption(
                "Each bar represents one page. Height = similarity to your query. "
                "The 2D plot shows how close your query sits to each page in vector space."
            )
            st.image(st.session_state.search_viz, use_container_width=True)
            st.divider()
 
        # ── Results ──
        if "search_results" in st.session_state:
            results = st.session_state.search_results
            query_display = st.session_state.get("search_query", "")
 
            if results:
                st.subheader(f"🎯 {len(results)} result(s) for \"{query_display}\"")
 
                for i, result in enumerate(results, 1):
                    with st.container(border=True):
                        col1, col2 = st.columns([3, 1])
 
                        with col1:
                            st.markdown(f"**Result {i} — Page {result['page'] + 1}**")
 
                        with col2:
                            similarity = result["similarity"]
                            color = (
                                "🟢" if similarity >= 60
                                else "🟡" if similarity >= 30
                                else "🔴"
                            )
                            st.markdown(f"{color} **{similarity}%** match")
 
                        st.progress(result["similarity"] / 100)
                        st.write(result["text"][:600] + ("..." if len(result["text"]) > 600 else ""))
 
            else:
                st.info(
                    f"No results found for \"{query_display}\" above {similarity_threshold}% similarity. "
                    "Try lowering the threshold or using Embeddings method."
                )
        else:
            st.info("👆 Enter a query and click Search")