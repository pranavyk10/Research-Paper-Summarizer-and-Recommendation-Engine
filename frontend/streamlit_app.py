import streamlit as st
import requests
import os

API_URL = os.getenv("API_URL", "http://localhost:8000/api/v1")

st.set_page_config(
    page_title="Research Paper AI",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .paper-card {
        background: #1e1e2e;
        border: 1px solid #313244;
        border-radius: 10px;
        padding: 1.2rem;
        margin-bottom: 1rem;
    }
    .score-badge {
        background: #a6e3a1;
        color: #1e1e2e;
        padding: 2px 10px;
        border-radius: 12px;
        font-size: 0.8rem;
        font-weight: bold;
    }
    .summary-box {
        background: #1e1e2e;
        border-left: 4px solid #a6e3a1;
        border-radius: 6px;
        padding: 1rem 1.4rem;
        margin: 0.8rem 0;
        line-height: 1.8;
        font-size: 1.02rem;
    }
    .answer-box {
        background: #1e1e2e;
        border-left: 4px solid #89b4fa;
        border-radius: 6px;
        padding: 1rem 1.4rem;
        margin: 0.8rem 0;
        line-height: 1.8;
        font-size: 1.02rem;
    }
    .source-tag {
        background: #313244;
        color: #cdd6f4;
        padding: 2px 8px;
        border-radius: 8px;
        font-size: 0.78rem;
    }
    .metric-row {
        display: flex;
        gap: 1rem;
        margin-top: 0.5rem;
    }
</style>
""", unsafe_allow_html=True)


# ── Helpers ───────────────────────────────────────────────────────────────────

def api_get(path: str, params: dict = None):
    try:
        r = requests.get(f"{API_URL}{path}", params=params, timeout=60)
        r.raise_for_status()
        return r.json(), None
    except requests.exceptions.ConnectionError:
        return None, "❌ Cannot connect to backend. Is it running on port 8000?"
    except Exception as e:
        return None, str(e)


def api_post(path: str, payload: dict):
    try:
        r = requests.post(f"{API_URL}{path}", json=payload, timeout=180)
        r.raise_for_status()
        return r.json(), None
    except requests.exceptions.ConnectionError:
        return None, "❌ Cannot connect to backend. Is it running on port 8000?"
    except Exception as e:
        try:
            detail = e.response.json().get("detail", str(e))
        except Exception:
            detail = str(e)
        return None, detail


def render_paper_card(paper: dict, score: float = None, rank: int = None, show_summarize_btn: bool = False, tab_prefix: str = "default"):
    """Render a paper as a card. Returns arxiv_id if summarize was clicked."""
    title = paper.get("title", "Unknown Title")
    authors = paper.get("authors", [])
    abstract = paper.get("abstract", "")
    categories = paper.get("categories", [])
    published = paper.get("published", "")[:10]
    arxiv_id = paper.get("arxiv_id", "")
    pdf_url = paper.get("pdf_url", "")
    summary = paper.get("summary", "")

    authors_str = ", ".join(authors[:3])
    if len(authors) > 3:
        authors_str += f" +{len(authors) - 3} more"
    cats = " · ".join(categories[:3])

    score_html = f'<span class="score-badge">Score: {score:.3f}</span>' if score is not None else ""
    rank_str = f"**#{rank}** " if rank else ""

    st.markdown(f"""
    <div class="paper-card">
        <div style="display:flex; justify-content:space-between; align-items:start;">
            <div style="flex:1;">
                <strong>{rank_str}{title}</strong><br>
                <small style="color:#a6adc8;">
                    👤 {authors_str} &nbsp;|&nbsp;
                    📅 {published} &nbsp;|&nbsp;
                    🏷️ {cats}
                </small>
            </div>
            <div style="margin-left:1rem;">{score_html}</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    with st.expander(f"📄 Details — {title[:60]}{'...' if len(title) > 60 else ''}"):
        st.markdown("**Abstract:**")
        st.write(abstract)
        if summary:
            st.markdown("**🤖 Cached AI Summary:**")
            st.info(summary)
        c1, c2 = st.columns(2)
        with c1:
            if pdf_url:
                st.markdown(f"[📥 PDF]({pdf_url})")
        with c2:
            if arxiv_id:
                st.markdown(f"[🔗 arXiv](https://arxiv.org/abs/{arxiv_id})")
        if show_summarize_btn and arxiv_id:
            if st.button(f"📝 Summarize this paper", key=f"sum_btn_{tab_prefix}_{arxiv_id}"):
                st.session_state["summarize_target"] = arxiv_id
                st.session_state["active_tab"] = "summarize"
                st.rerun()


# ── Session State Init ────────────────────────────────────────────────────────
if "summarize_target" not in st.session_state:
    st.session_state["summarize_target"] = ""
if "last_summary" not in st.session_state:
    st.session_state["last_summary"] = {}
if "lib_papers" not in st.session_state:
    st.session_state["lib_papers"] = []
if "lib_total" not in st.session_state:
    st.session_state["lib_total"] = 0


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("🔬 Research Paper AI")
    st.caption("BART · FAISS + MMR · flan-t5")
    st.divider()

    # Backend health
    try:
        r = requests.get(
            f"{API_URL.replace('/api/v1', '')}/health", timeout=4
        )
        st.success("🟢 Backend Online") if r.status_code == 200 else st.error("🔴 Backend Error")
    except Exception:
        st.error("🔴 Backend Offline")

    # Index status
    idx_data, _ = api_get("/recommend/status")
    if idx_data:
        st.metric("📊 Papers Indexed", idx_data.get("indexed_papers", 0))

    st.divider()
    st.markdown("### ⚡ Quick Actions")

    if st.button("🔄 Rebuild FAISS Index", use_container_width=True):
        with st.spinner("Rebuilding index..."):
            result, err = api_post("/recommend/build-index", {})
        if err:
            st.error(err)
        else:
            st.success(result.get("message", "Done!"))

    st.divider()
    st.markdown("""
    **Tabs:**
    - 🔍 Search arXiv
    - 📚 Library
    - 🎯 Recommendations
    - 📝 Summarize + Ask AI
    """)


# ── Tabs ──────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs([
    "🔍 Search",
    "📚 Library",
    "🎯 Recommend",
    "📝 Summarize + Ask AI",
])


# ══════════════════════════════════════════════════════════════════
# TAB 1 — SEARCH
# ══════════════════════════════════════════════════════════════════
with tab1:
    st.header("🔍 Search arXiv Papers")
    st.caption("Fetches from arXiv → stores in MongoDB → auto-indexes in FAISS")

    with st.form("search_form"):
        c1, c2, c3 = st.columns([3, 1, 1])
        with c1:
            query = st.text_input("Search Query", placeholder="e.g. transformer attention mechanism")
        with c2:
            max_results = st.number_input("Max Results", min_value=1, max_value=100, value=10)
        with c3:
            category = st.text_input("Category", placeholder="cs.AI")
        submitted = st.form_submit_button("🔍 Search", use_container_width=True)

    if submitted and query:
        payload = {"query": query, "max_results": max_results}
        if category:
            payload["category"] = category
        with st.spinner(f"Searching arXiv for '{query}'..."):
            result, err = api_post("/papers/search", payload)

        if err:
            st.error(f"Search failed: {err}")
        elif result:
            st.success(
                f"✅ Found **{result.get('count', 0)}** papers | "
                f"Stored: **{result.get('stored', 0)}**"
            )
            for paper in result.get("papers", []):
                render_paper_card(paper, show_summarize_btn=True, tab_prefix="search")



# ══════════════════════════════════════════════════════════════════
# TAB 2 — LIBRARY (FIXED)
# ══════════════════════════════════════════════════════════════════
with tab2:
    st.header("📚 Paper Library")
    st.caption("All papers stored in your MongoDB database")

    # ── Controls ──────────────────────────────────────────────────
    c1, c2, c3, c4 = st.columns([2, 1, 1, 1])
    with c1:
        lib_category = st.text_input(
            "Filter by Category", placeholder="e.g. cs.AI", key="lib_cat_input"
        )
    with c2:
        lib_limit = st.selectbox("Per Page", [10, 20, 50], index=0)
    with c3:
        lib_page = st.number_input("Page", min_value=1, value=1, step=1)
    with c4:
        st.markdown("<br>", unsafe_allow_html=True)
        load_btn = st.button("📂 Load", use_container_width=True, key="lib_load_btn")

    lib_skip = (lib_page - 1) * lib_limit

    # Auto-load on first visit OR when Load button pressed
    if load_btn or (not st.session_state["lib_papers"] and not load_btn):
        params = {"skip": lib_skip, "limit": lib_limit}
        if lib_category.strip():
            params["category"] = lib_category.strip()

        with st.spinner("Loading papers from database..."):
            result, err = api_get("/papers/", params)

        if err:
            st.error(err)
        elif result:
            st.session_state["lib_papers"] = result.get("papers", [])
            st.session_state["lib_total"] = result.get("total", 0)

    # ── Display ───────────────────────────────────────────────────
    papers = st.session_state["lib_papers"]
    total = st.session_state["lib_total"]

    if total > 0:
        total_pages = max(1, (total + lib_limit - 1) // lib_limit)
        st.info(
            f"📊 **{total}** total papers | "
            f"Page **{lib_page}** of **{total_pages}** | "
            f"Showing **{len(papers)}**"
        )

        # Sort controls
        sort_col = st.selectbox(
            "Sort by",
            ["Default", "Title A→Z", "Title Z→A", "Published (Newest)", "Published (Oldest)"],
            key="lib_sort",
        )
        if sort_col == "Title A→Z":
            papers = sorted(papers, key=lambda x: x.get("title", ""))
        elif sort_col == "Title Z→A":
            papers = sorted(papers, key=lambda x: x.get("title", ""), reverse=True)
        elif sort_col == "Published (Newest)":
            papers = sorted(papers, key=lambda x: x.get("published", ""), reverse=True)
        elif sort_col == "Published (Oldest)":
            papers = sorted(papers, key=lambda x: x.get("published", ""))

        for paper in papers:
            render_paper_card(paper, show_summarize_btn=True, tab_prefix="library")

        # Pagination hint
        if total_pages > 1:
            st.caption(
                f"Use the **Page** control above to navigate. "
                f"Press **Load** after changing page or filters."
            )
    elif load_btn:
        st.warning(
            "No papers found. Use the **🔍 Search** tab to fetch papers from arXiv first."
        )


# ══════════════════════════════════════════════════════════════════
# TAB 3 — RECOMMENDATIONS (IMPROVED)
# ══════════════════════════════════════════════════════════════════
with tab3:
    st.header("🎯 Semantic Recommendations")
    st.markdown("""
    **Engine:** FAISS cosine similarity + keyword boost + MMR diversity reranking
    **Score:** 1.0 = identical · 0.0 = unrelated
    """)

    rec_mode = st.radio(
        "Find papers by:",
        ["📝 Text Description", "🔖 Paper ID (similar papers)"],
        horizontal=True,
        key="rec_mode_radio",
    )

    with st.form("rec_form"):
        if "Text Description" in rec_mode:
            rec_input = st.text_area(
                "Describe the topic you want",
                placeholder=(
                    "e.g. attention mechanisms for long-range dependencies in NLP\n"
                    "e.g. protein structure prediction using deep learning\n"
                    "e.g. efficient training of large language models"
                ),
                height=110,
            )
        else:
            rec_input = st.text_input(
                "arXiv Paper ID",
                placeholder="e.g. 2301.12345",
            )

        c1, c2, c3 = st.columns(3)
        with c1:
            rec_k = st.slider("Number of results", 1, 20, 8)
        with c2:
            rec_cat = st.text_input("Filter by Category", placeholder="cs.LG (optional)")
        with c3:
            rec_min_date = st.text_input("Min Date (optional)", placeholder="2023-01-01")

        rec_submit = st.form_submit_button("🎯 Get Recommendations", use_container_width=True)

    if rec_submit and rec_input:
        payload = {"k": rec_k}
        filters = {}
        if rec_cat.strip():
            filters["category"] = rec_cat.strip()
        if rec_min_date.strip():
            filters["min_date"] = rec_min_date.strip()
        if filters:
            payload["filters"] = filters

        if "Text Description" in rec_mode:
            payload["query"] = rec_input
        else:
            payload["paper_id"] = rec_input.strip()

        with st.spinner("Finding similar papers with MMR reranking..."):
            result, err = api_post("/recommend/", payload)

        if err:
            st.error(f"Recommendation failed: {err}")
        elif result:
            recs = result.get("recommendations", [])
            q_info = result.get("query_info", {})
            st.success(
                f"✅ **{result.get('count', 0)}** recommendations | "
                f"Type: `{q_info.get('type', 'unknown')}`"
            )

            if not recs:
                st.warning(
                    "No recommendations found. "
                    "Ensure papers are indexed — use **Rebuild FAISS Index** in sidebar."
                )
            else:
                # Score distribution bar
                scores = [r.get("score", 0) for r in recs]
                avg_score = sum(scores) / len(scores)
                st.caption(
                    f"Avg similarity: **{avg_score:.3f}** | "
                    f"Top score: **{max(scores):.3f}** | "
                    f"MMR diversity reranking applied ✓"
                )

                for rec in recs:
                    paper = rec.get("paper")
                    if paper:
                        render_paper_card(
                            paper,
                            score=rec.get("score"),
                            rank=rec.get("rank"),
                            show_summarize_btn=True,
                            tab_prefix="recommend",
                    )

                    else:
                        st.warning(f"Paper `{rec.get('paper_id')}` missing from DB")

    elif rec_submit and not rec_input:
        st.warning("Please enter a description or paper ID.")


# ══════════════════════════════════════════════════════════════════
# TAB 4 — SUMMARIZE + ASK AI
# ══════════════════════════════════════════════════════════════════
with tab4:
    st.header("📝 Summarize Paper + Ask AI")

    # ── Mode selector ─────────────────────────────────────────────
    sum_mode = st.radio(
        "What would you like to summarize?",
        ["📄 Paper by arXiv ID (Full Paper)", "✏️ Custom Text"],
        horizontal=True,
        key="sum_mode_radio",
    )

    # ─────────────────────────────────────────────────────────────
    # MODE A — Full Paper by arXiv ID
    # ─────────────────────────────────────────────────────────────
    if "arXiv ID" in sum_mode:
        st.markdown("""
        Fetches the full HTML version of the paper from arXiv for richer summarization.
        Falls back to abstract if full text is unavailable.
        """)

        # Pre-fill from "Summarize this paper" buttons in other tabs
        prefill_id = st.session_state.get("summarize_target", "")

        with st.form("full_sum_form"):
            arxiv_id_input = st.text_input(
                "arXiv Paper ID",
                value=prefill_id,
                placeholder="e.g. 2301.12345",
            )

            c1, c2 = st.columns(2)
            with c1:
                max_words = st.slider(
                    "📏 Summary Length (words)",
                    min_value=100,
                    max_value=500,
                    value=200,
                    step=50,
                    help="100 = concise overview | 500 = detailed breakdown",
                )
            with c2:
                force_refresh = st.checkbox(
                    "🔄 Force regenerate (ignore cache)",
                    value=False,
                    help="Uncheck to return cached summary if available (faster)"
                )

            # Word count visual guide
            st.caption(
                f"**{max_words} words** → "
                + ("Quick overview" if max_words <= 150 else
                   "Standard summary" if max_words <= 250 else
                   "Detailed summary" if max_words <= 350 else
                   "Comprehensive breakdown")
            )

            sum_submit = st.form_submit_button(
                "📝 Generate Summary", use_container_width=True
            )

        if sum_submit and arxiv_id_input.strip():
            arxiv_id_clean = arxiv_id_input.strip()

            with st.spinner(
                f"Summarizing '{arxiv_id_clean}' (~{max_words} words)... "
                "First run loads BART (~1.6GB), may take 60s."
            ):
                payload = {
                    "arxiv_id": arxiv_id_clean,
                    "max_words": max_words,
                    "force_refresh": force_refresh,
                }
                result, err = api_post("/summarize/full", payload)

            if err:
                st.error(f"Summarization failed: {err}")
            elif result:
                # Store for follow-up Q&A
                st.session_state["last_summary"] = {
                    "arxiv_id": arxiv_id_clean,
                    "summary": result.get("summary", ""),
                    "max_words": max_words,
                }
                st.session_state["summarize_target"] = ""  # Clear prefill

                # ── Summary Display ────────────────────────────
                cached_tag = "⚡ Cached" if result.get("cached") else "✨ Freshly Generated"
                source_tag = result.get("source", "unknown")
                source_label = (
                    "📄 Full Paper HTML"
                    if source_tag == "full_paper"
                    else "📋 Abstract"
                )

                st.markdown(
                    f"**{cached_tag}** &nbsp;|&nbsp; Source: **{source_label}** &nbsp;|&nbsp; "
                    f"Target: **{max_words} words**"
                )

                st.markdown(
                    f'<div class="summary-box">{result.get("summary", "")}</div>',
                    unsafe_allow_html=True,
                )

                # Word count metrics
                c1, c2, c3 = st.columns(3)
                with c1:
                    st.metric("Original (words)", result.get("original_length", "—"))
                with c2:
                    st.metric("Summary (words)", result.get("summary_length", "—"))
                with c3:
                    compression = (
                        f"{100 - round(result.get('summary_length', 0) / max(result.get('original_length', 1), 1) * 100)}%"
                        if result.get("original_length")
                        else "—"
                    )
                    st.metric("Compression", compression)

                # ── Try different length ───────────────────────
                st.info(
                    "💡 Want a different length? Adjust the slider above "
                    "and click **Generate Summary** again."
                )

        elif sum_submit and not arxiv_id_input.strip():
            st.warning("Please enter an arXiv paper ID.")

        # ── Follow-Up Q&A Section ─────────────────────────────────
        st.divider()
        st.subheader("🤖 Ask AI About This Paper")

        last = st.session_state.get("last_summary", {})

        if last.get("arxiv_id"):
            st.markdown(
                f"**Paper:** `{last['arxiv_id']}` &nbsp;|&nbsp; "
                f"Summary length: **{len(last.get('summary', '').split())} words**"
            )
            st.caption(
                "Questions are answered strictly from the paper's summary and abstract. "
                "No hallucination from external sources."
            )

            with st.form("followup_form"):
                followup_q = st.text_area(
                    "Your question about this paper",
                    placeholder=(
                        "e.g. What dataset was used in experiments?\n"
                        "e.g. What are the main contributions of this paper?\n"
                        "e.g. How does this compare to previous methods?\n"
                        "e.g. What are the limitations mentioned?"
                    ),
                    height=100,
                )
                ask_submit = st.form_submit_button("🤖 Ask AI", use_container_width=True)

            if ask_submit and followup_q.strip():
                with st.spinner("Generating answer... (first run loads flan-t5 ~990MB)"):
                    payload = {
                        "arxiv_id": last["arxiv_id"],
                        "question": followup_q.strip(),
                        "summary_context": last.get("summary", ""),
                    }
                    result, err = api_post("/summarize/followup", payload)

                if err:
                    st.error(f"Q&A failed: {err}")
                elif result:
                    st.markdown("**💡 Answer:**")
                    st.markdown(
                        f'<div class="answer-box">{result.get("answer", "No answer.")}</div>',
                        unsafe_allow_html=True,
                    )
                    st.caption(f"🤖 Model: `{result.get('model_used', 'google/flan-t5-base')}`")

            elif ask_submit and not followup_q.strip():
                st.warning("Please type a question.")

            # Q&A history in session
            if "qa_history" not in st.session_state:
                st.session_state["qa_history"] = []

            if ask_submit and followup_q.strip() and result:
                st.session_state["qa_history"].append({
                    "q": followup_q.strip(),
                    "a": result.get("answer", ""),
                })

            if st.session_state.get("qa_history"):
                with st.expander(
                    f"📜 Q&A History ({len(st.session_state['qa_history'])} questions)"
                ):
                    for i, qa in enumerate(reversed(st.session_state["qa_history"]), 1):
                        st.markdown(f"**Q{i}:** {qa['q']}")
                        st.markdown(
                            f'<div class="answer-box" style="font-size:0.9rem;">'
                            f'{qa["a"]}</div>',
                            unsafe_allow_html=True,
                        )

        else:
            st.info(
                "👆 Generate a summary above first, then come back here "
                "to ask follow-up questions about the paper."
            )

    # ─────────────────────────────────────────────────────────────
    # MODE B — Custom Text
    # ─────────────────────────────────────────────────────────────
    else:
        st.markdown("Paste any research text — abstract, introduction, excerpt.")

        with st.form("custom_sum_form"):
            custom_text = st.text_area(
                "Paste text here",
                height=200,
                placeholder="Paste abstract, introduction, or any research paragraph...",
            )
            c1, c2 = st.columns(2)
            with c1:
                cust_max = st.slider(
                    "Max summary length (words)", 50, 500, 150, step=25
                )
            with c2:
                cust_min = st.slider(
                    "Min summary length (words)", 20, 150, 50, step=10
                )
            cust_submit = st.form_submit_button(
                "📝 Summarize", use_container_width=True
            )

        if cust_submit and custom_text.strip():
            # Guard: min must always be less than max
            safe_min = min(cust_min, cust_max - 20)
            with st.spinner("Generating summary..."):
                payload = {
                    "text": custom_text.strip(),
                    "max_length": cust_max,
                    "min_length": safe_min,
                }
                result, err = api_post("/summarize/", payload)

            if err:
                st.error(f"Failed: {err}")
            elif result:
                st.markdown("**📋 Summary:**")
                st.markdown(
                    f'<div class="summary-box">{result.get("summary", "")}</div>',
                    unsafe_allow_html=True,
                )
                c1, c2 = st.columns(2)
                with c1:
                    st.metric("Original Words", result.get("original_length", 0))
                with c2:
                    st.metric("Summary Words", result.get("summary_length", 0))

        elif cust_submit:
            st.warning("Please paste some text first.")
