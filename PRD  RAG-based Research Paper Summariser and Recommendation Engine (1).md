# PRD: RAG-based Research Paper Summariser and Recommendation Engine

## 1. Product Overview

This product is a web-based research assistant that lets users search academic papers from arXiv, generate controllable-length summaries using an LLM with RAG, and get recommendations for similar or follow‑up papers.
It is designed as a final-year project with clear, demonstrable features across information retrieval, LLM integration, and recommendation systems.

### 1.1 Vision

Build an intelligent assistant that helps students and researchers quickly understand, compare, and explore research papers without manually reading dozens of PDFs end‑to‑end.[^1][^2][^3]

### 1.2 Problem Statement

Researchers and students spend significant time:
- Searching across many papers to find relevant ones.
- Skimming long PDFs to understand contributions and limitations.
- Discovering related work and next papers to read.

Existing search (including arXiv search) mainly provides keyword‑based results and abstracts, but not context‑aware summarisation or personalised recommendations.[^4][^5][^6][^7]

### 1.3 Objectives and Goals

- Allow users to search and browse arXiv papers via an integrated UI using arXiv APIs.[^5][^6][^4]
- Provide controllable, high‑quality summaries of full papers using RAG and LLMs, with user‑selected word ranges (e.g., 100–800 words).
- Enable interactive summary operations: shorten, lengthen, highlight key points, extract sections (e.g., contributions, methodology, limitations).
- Offer recommendations of similar or follow‑up papers based on content similarity and metadata.
- Demonstrate a clear RAG architecture (retriever + vector store + generator) in the implementation.[^8][^9][^2][^3][^1]

## 2. Target Users and Use Cases

### 2.1 Target Users

- Undergraduate and postgraduate students exploring new topics.
- Final‑year project students doing literature surveys.
- Early‑career researchers or engineers who need quick overviews.

### 2.2 Primary Use Cases

1. **Topic exploration**
   - User searches "RAG for LLMs".
   - System retrieves recent arXiv papers, shows key metadata and short summaries.
   - User opens a paper, generates a 200‑word summary, and then expands to 600 words.

2. **Literature survey support**
   - User saves a set of candidate papers into a "collection".
   - System generates structured summaries (problem, method, results) for each.
   - User exports a consolidated view to support related‑work writing.

3. **Finding similar and follow‑up work**
   - On a paper detail page, user clicks "Find similar papers".
   - System computes embedding‑based similarity over a corpus of arXiv papers and shows recommendations.

## 3. Scope

### 3.1 In Scope

- Integration with arXiv APIs for search and metadata retrieval.[^6][^7][^4][^5]
- Retrieval‑augmented generation pipeline over paper content (title, abstract, possibly full text where accessible).
- LLM‑based summarisation with controllable length.
- Recommendation of similar papers using embedding similarity.
- Basic user accounts (optional for demo) and saved paper lists.

### 3.2 Out of Scope (for now)

- Editing or annotating PDFs directly.
- Non‑arXiv sources (e.g., IEEE, ACM) due to access constraints.
- Full production‑grade scaling (focus is on functional prototype and clean architecture).

## 4. Functional Requirements

### 4.1 arXiv Integration and Paper Search

1. The system shall allow users to search papers using keywords, authors, categories, and date ranges, using arXiv APIs.[^7][^4][^5][^6]
2. The system shall display search results with:
   - Title
   - Authors
   - Abstract
   - arXiv ID and link
   - Publication date
   - Primary category
3. The system shall support sorting and simple filters (e.g., newest first, category filter).

### 4.2 Paper Detail View

1. The system shall provide a paper detail page with:
   - Full metadata (title, authors, abstract, categories, date, arXiv link).
   - Link to download the PDF from arXiv.
2. The system shall show previously generated summaries (if any) for that paper (per user or globally, depending on design).

### 4.3 RAG-based Summarisation

1. The system shall ingest and index paper text into a vector store for retrieval‑augmented generation.[^9][^2][^3][^1][^8]
2. The system shall support specifying target summary length ranges (e.g., 100, 200, 400, 600, 800 words) before generating a summary.
3. The system shall call an LLM (via chosen API or open‑source model) with retrieved chunks as context to generate a summary constrained to the chosen length range.
4. The system shall allow the user to:
   - Shorten an existing summary (compress to a smaller word range).
   - Lengthen an existing summary (expand to a larger word range with more details).
   - Regenerate the summary if unsatisfied.
5. The system shall enforce guardrails to avoid including content not present in the paper (e.g., instruct the LLM explicitly to stay faithful to retrieved text).

### 4.4 Advanced Summary Controls (Nice‑to‑Have)

1. The system should support multiple summary "modes":
   - High‑level overview.
   - Methodology‑focused.
   - Results and conclusions.
   - Limitations and future work.
2. The system should extract key elements such as:
   - Problem statement.
   - Main contributions.
   - Datasets and methods used.
   - Key results and metrics.

### 4.5 Recommendation Engine

1. The system shall compute vector embeddings for each indexed paper based on title + abstract (+ optional sections) using an embedding model.
2. On the paper detail page, the system shall present a "You may also like" list of similar papers by cosine similarity or another similarity metric.
3. The system shall support basic controls like:
   - Minimum relevance threshold.
   - Maximum number of recommendations (e.g., top 5–10).
4. Optionally, the system should include filters for recommended papers (e.g., year, category).

### 4.6 User Accounts and Collections (Optional but Strong for FYP)

1. Users may sign up and log in (via email/password, or university SSO if available).
2. Authenticated users shall be able to:
   - Save papers to collections (e.g., "Thesis", "RAG", "RL").
   - View all saved papers in a dashboard.
   - Store generated summaries for later viewing.
3. The system may track basic usage statistics per user (number of summaries, favourite topics) for evaluation.

## 5. Non‑Functional Requirements

### 5.1 Performance

- Search results should load within a few seconds, depending on arXiv API latency.[^4][^5][^6][^7]
- Summary generation may take several seconds, but the UI should show progress/loader.
- Recommendation computation should be near‑real‑time using pre‑computed embeddings when possible.

### 5.2 Reliability and Availability

- The system should handle arXiv API rate limits gracefully (e.g., caching, backoff).[^5][^6][^4]
- Fallback behaviour when arXiv is unavailable (e.g., show cached results or an informative error).

### 5.3 Security

- Secure management of API keys for LLM providers.
- Basic authentication and authorisation for user features.
- HTTPS for all endpoints in a deployed environment.

### 5.4 Usability

- Clean, minimal UI focused on search, reading, and summarisation workflows.
- Clear indication of current summary length and mode.
- Explanations/tooltips about how summaries and recommendations are generated.

### 5.5 Scalability (Conceptual)

- Architecture should allow swapping the LLM or embedding model without large changes.
- Vector store and indexing should scale to at least thousands of papers for demo.
- RAG pipeline designed so that new document sources could be added in future.[^2][^3][^1][^8][^9]

## 6. High-Level Architecture

### 6.1 Components

- **Frontend web app**: Search UI, paper detail pages, summary controls, recommendation display.
- **Backend API service**:
  - Orchestrates calls to arXiv APIs.
  - Manages the RAG pipeline (retriever + prompt construction + LLM call).
  - Exposes endpoints for search, summarisation, and recommendations.
- **LLM and embedding services**:
  - External LLM API or self‑hosted model for generation.
  - Embedding model for indexing and similarity search.
- **Vector store**:
  - Stores embeddings for paper chunks and for paper‑level representations.
- **Database**:
  - Stores user data, saved papers, cached summaries, and system metadata.

RAG combines an information retrieval stage (from the vector store) with a generation stage using the LLM, enabling the model to use up‑to‑date paper content rather than only its pre‑training knowledge.[^3][^1][^8][^9][^2]

### 6.2 Data Flow (Typical Summary Request)

1. User selects a paper and chooses a target summary length.
2. Backend checks if the paper is already indexed and summarised; if not, fetches metadata/content from arXiv.[^6][^7][^4][^5]
3. Backend chunks the paper text, generates embeddings, and stores them in the vector store.
4. For the given summary request, backend retrieves top‑k relevant chunks and builds an augmented prompt with instructions and length constraints.
5. LLM generates a summary which is returned to the user and optionally cached.

## 7. API Integrations

### 7.1 arXiv API

- Use arXiv API endpoints for:
  - Search queries with parameters such as `search_query`, `start`, `max_results`.
  - Retrieving metadata for specific arXiv IDs.
- Respect arXiv’s usage policies and rate limits.[^7][^4][^5][^6]

### 7.2 LLM / Embedding API

- Choice of provider (e.g., OpenAI, local open‑source models) is configurable.
- Summarisation endpoints must support system and user prompts with context.
- Embedding endpoints must support batch processing for indexing.

## 8. Feature Ideas to Strengthen FYP

### 8.1 Comparison View Across Papers

- Allow users to select multiple papers and generate a comparative table that shows:
  - Problem addressed.
  - Approach/architecture.
  - Datasets.
  - Results/metrics.
  - Key pros/cons.
- This can be implemented via LLM prompting over retrieved contexts for each paper.

### 8.2 Citation Graph and Influence View

- Build a simple citation or co‑citation graph using references if available or using arXiv metadata.
- Visualise which papers are central for a topic.

### 8.3 Query‑Focused Summaries

- Instead of generic summaries, allow the user to ask a question like "How does this paper improve over prior RAG methods?" and generate a query‑focused answer using RAG.

### 8.4 Multi‑Document Summarisation

- For a collection of papers, generate a literature‑review‑style summary.
- Useful for showing that the system can aggregate knowledge from multiple sources.

### 8.5 Explainability and Faithfulness Checks

- Highlight spans in the original text that support each sentence in the summary (reference‑style highlighting) to show faithfulness.
- Optionally, run a separate LLM check that flags potential hallucinations.

### 8.6 Personalised Recommendations

- Use implicit feedback (clicks, time spent, saves) to slightly re‑rank recommendations for a logged‑in user.

### 8.7 Export and Integration

- Export summaries and comparison tables to Markdown/LaTeX for easy inclusion in reports.
- Simple API so others could call your summarisation/recommendation service.

## 9. Success Metrics (Project Level)

- Functional completeness: All core flows (search, summary, recommendation) working end‑to‑end.
- Summary quality: Informal user study (e.g., students rating usefulness and correctness on a Likert scale).
- Recommendation quality: Users rate whether recommended papers are relevant to the current one.
- System performance: Average latency for search, summarisation, and recommendation within acceptable bounds.
- Architecture clarity: Well‑documented RAG pipeline, clean service boundaries, and readable code.

## 10. Risks and Mitigations

- **Risk**: arXiv rate limits or API changes.
  - **Mitigation**: Local caching of results and modular API wrapper.[^4][^5][^6]
- **Risk**: LLM hallucinations or low‑quality summaries.
  - **Mitigation**: Strong instructions, retrieval‑based grounding, and optional evaluation prompts.[^1][^8][^9][^2][^3]
- **Risk**: Limited compute resources for indexing many PDFs.
  - **Mitigation**: Restrict to a subset of categories, limit max number of indexed papers for demo.

This PRD can be refined with concrete UI mockups, detailed API contracts, and implementation milestones as you finalise your tech stack and deployment plan.

---

## References

1. [Retrieval-augmented generation - Wikipedia](https://en.wikipedia.org/wiki/Retrieval-augmented_generation) - Retrieval-augmented generation (RAG) is a technique that enables large language models (LLMs) to ret...

2. [What are the benefits of RAG?](https://www.ibm.com/think/topics/retrieval-augmented-generation) - Retrieval augmented generation (RAG) is an architecture for optimizing the performance of an artific...

3. [Retrieval-Augmented Generation for Large Language Models - arXiv](https://arxiv.org/abs/2312.10997) - Large Language Models (LLMs) showcase impressive capabilities but encounter challenges like hallucin...

4. [arXiv API Access](https://info.arxiv.org/help/api/index.html) - arXiv offers public API access in order to maximize its openness and interoperability. Many projects...

5. [arXiv API User's Manual](https://info.arxiv.org/help/api/user-manual.html) - This manual is meant to provide an introduction to using the API, as well as documentation describin...

6. [arXiv API Basics](https://info.arxiv.org/help/api/basics.html) - The goal of the API is to allow application developers access to all of the arXiv data, search and l...

7. [arxiv-docs/source/help/api/basics.md at develop · arXiv/arxiv-docs](https://github.com/arXiv/arxiv-docs/blob/develop/source/help/api/basics.md) - Help, about and other static pages. Contribute to arXiv/arxiv-docs development by creating an accoun...

8. [RAG Architecture Explained: A Comprehensive Guide [2026] - Orq.ai](https://orq.ai/blog/rag-architecture) - RAG architecture enhances LLM performance by integrating real-time, external knowledge for more accu...

9. [测试内容-A Comprehensive Survey on Retrieval-Augmented Large Language Models: Architectures, Application-腾讯云开发者社区-腾讯云](https://cloud.tencent.com/developer/article/2520969) - Retrieval-Augmented Generation (RAG) has emerged as a transformative paradigm in natural language pr...

