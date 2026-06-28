export interface Paper {
  arxiv_id: string;
  title: string;
  authors: string[];
  abstract: string;
  categories: string[];
  published: string;
  pdf_url: string;
  id?: string;
  summary?: string;
  inserted_at?: string;
  index_status?: string;
  chunk_count?: number;
}

export interface PapersListResponse {
  success: boolean;
  total: number;
  skip: number;
  limit: number;
  sort_by: string;
  papers: Paper[];
}

export interface SearchQuery {
  query: string;
  max_results?: number;
  category?: string;
  author?: string;
  date_from?: string;
  date_to?: string;
  sort_by?: "relevance" | "submitted_date";
  use_cache?: boolean;
}

export interface SearchResponse {
  success: boolean;
  count: number;
  stored: number;
  papers: Paper[];
}

export interface IndexStatusResponse {
  arxiv_id: string;
  index_status: string;
  chunk_count: number;
  indexed_at?: string;
}

export interface IndexPaperResponse {
  success: boolean;
  arxiv_id: string;
  status: string;
  chunk_count: number;
  source: string;
  message: string;
}

export interface PaperDetailResponse {
  success: boolean;
  paper: Paper;
  index_status?: string;
  chunk_count?: number;
  cached_summaries?: Array<{ max_words: number; mode: string; summary: string }>;
  recommendations_preview?: RecommendationItem[];
}

export type SummaryMode = "overview" | "methodology" | "results" | "limitations";
export type SummaryOperation = "generate" | "regenerate" | "shorten" | "lengthen";

export interface SummarizeFullRequest {
  arxiv_id: string;
  max_words?: number;
  mode?: SummaryMode;
  operation?: SummaryOperation;
  existing_summary?: string;
  force_refresh?: boolean;
}

export interface SummarizeFullResponse {
  success: boolean;
  cached: boolean;
  arxiv_id: string;
  summary: string;
  max_words: number;
  mode: string;
  operation: string;
  source: string;
  original_length: number;
  summary_length: number;
  faithfulness_score?: number;
  faithfulness_label?: string;
  chunks_used: number;
  model?: string;
}

export interface SummarizeRequest {
  text: string;
  max_length?: number;
  min_length?: number;
}

export interface SummarizeResponse {
  summary: string;
  original_length: number;
  summary_length: number;
  faithfulness_score?: number;
  faithfulness_label?: string;
  source?: string;
  model?: string;
}

export interface RAGFollowUpRequest {
  arxiv_id: string;
  question: string;
  summary_context?: string;
}

export interface RAGFollowUpResponse {
  arxiv_id: string;
  question: string;
  answer: string;
  model_used: string;
  title?: string;
}

export interface UserSummaryHistoryItem {
  summary: string;
  mode: string;
  max_words: number;
  operation: string;
  faithfulness_score?: number;
  faithfulness_label?: string;
  created_at: string;
}

export interface RecommendRequest {
  paper_id?: string;
  query?: string;
  k?: number;
  filters?: Record<string, string>;
}

export interface RecommendationItem {
  paper_id: string;
  score: number;
  rank: number;
  paper?: Paper;
}

export interface RecommendResponse {
  success?: boolean;
  recommendations: RecommendationItem[];
  query_info: Record<string, unknown>;
}

export interface RAGQuery {
  question: string;
  top_k?: number;
  filters?: Record<string, string>;
}

export interface RAGSourceDocument {
  arxiv_id: string;
  title: string;
  abstract: string;
  score: number;
  rank: number;
}

export interface RAGResponse {
  question: string;
  answer: string;
  sources: RAGSourceDocument[];
  model_used: string;
}

export interface UserProfile {
  id: string;
  email: string;
  created_at: string;
  summary_count: number;
  papers_saved_count: number;
}

export interface TokenResponse {
  access_token: string;
  token_type: string;
}

export interface RegisterResponse {
  success: boolean;
  access_token: string;
  token_type: string;
  user: UserProfile;
}

export interface Collection {
  name: string;
  paper_count: number;
  created_at: string;
  updated_at: string;
}

export interface CollectionPaperItem {
  arxiv_id: string;
  paper?: Paper;
}

export interface CollectionDetail {
  name: string;
  papers: CollectionPaperItem[];
  paper_count: number;
}

export interface ExportResponse {
  name: string;
  format: string;
  content: string;
}

export interface SystemStatus {
  status: string;
  version?: string;
  models?: Record<string, unknown>;
  faiss?: Record<string, unknown>;
  auth_configured?: boolean;
}

export interface RecommendStatus {
  success?: boolean;
  indexed_papers?: number;
  paper_count?: number;
  status?: string;
}
