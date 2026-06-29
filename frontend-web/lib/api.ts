import { authHeaders, clearToken, setToken } from "./auth";
import type {
  Collection,
  CollectionDetail,
  ExportResponse,
  IndexPaperResponse,
  IndexStatusResponse,
  PaperDetailResponse,
  PapersListResponse,
  RAGFollowUpRequest,
  RAGFollowUpResponse,
  RAGQuery,
  RAGResponse,
  RecommendRequest,
  RecommendResponse,
  RecommendStatus,
  RegisterResponse,
  SearchQuery,
  SearchResponse,
  SummarizeFullRequest,
  SummarizeFullResponse,
  SummarizeRequest,
  SummarizeResponse,
  SystemStatus,
  TokenResponse,
  UserProfile,
  UserSummaryHistoryItem,
} from "./types";

const API_URL = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000/api/v1";
const API_BASE = process.env.NEXT_PUBLIC_API_BASE ?? "http://localhost:8000";

export class ApiError extends Error {
  constructor(
    message: string,
    public status: number,
  ) {
    super(message);
    this.name = "ApiError";
  }
}

async function parseError(response: Response): Promise<string> {
  try {
    const data = await response.json();
    if (typeof data.detail === "string") return data.detail;
    if (Array.isArray(data.detail)) {
      return data.detail.map((d: { msg?: string }) => d.msg ?? JSON.stringify(d)).join(", ");
    }
    return data.message ?? response.statusText;
  } catch {
    return response.statusText || "Request failed";
  }
}

async function request<T>(
  path: string,
  options: RequestInit & { timeout?: number } = {},
): Promise<T> {
  const { timeout = 60000, ...fetchOptions } = options;
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeout);

  try {
    const response = await fetch(`${API_URL}${path}`, {
      ...fetchOptions,
      signal: controller.signal,
      headers: {
        "Content-Type": "application/json",
        ...authHeaders(),
        ...fetchOptions.headers,
      },
    });

    if (!response.ok) {
      throw new ApiError(await parseError(response), response.status);
    }

    if (response.status === 204) return {} as T;
    return response.json() as Promise<T>;
  } catch (error) {
    if (error instanceof ApiError) throw error;
    if (error instanceof DOMException && error.name === "AbortError") {
      throw new ApiError("Request timed out. The server may still be processing.", 408);
    }
    throw new ApiError(
      "Cannot connect to backend. Is it running on port 8000?",
      0,
    );
  } finally {
    clearTimeout(timer);
  }
}

function get<T>(path: string, params?: Record<string, string | number | undefined>) {
  const search = new URLSearchParams();
  if (params) {
    Object.entries(params).forEach(([k, v]) => {
      if (v !== undefined && v !== "") search.set(k, String(v));
    });
  }
  const qs = search.toString();
  return request<T>(`${path}${qs ? `?${qs}` : ""}`);
}

function post<T>(path: string, body?: unknown, timeout = 180000) {
  return request<T>(path, {
    method: "POST",
    body: body !== undefined ? JSON.stringify(body) : undefined,
    timeout,
  });
}

function del<T>(path: string) {
  return request<T>(path, { method: "DELETE" });
}

// Health & status
export async function getHealth() {
  const response = await fetch(`${API_BASE}/health`, { signal: AbortSignal.timeout(10000) });
  if (!response.ok) throw new ApiError("Backend unhealthy", response.status);
  return response.json();
}

export const getSystemStatus = () => get<SystemStatus>("/status");
export const getRecommendStatus = () => get<RecommendStatus>("/recommend/status");
export const rebuildIndex = () => post<{ success: boolean; message?: string }>("/recommend/build-index", {});

// Papers
export const listPapers = (params: {
  skip?: number;
  limit?: number;
  category?: string;
  sort_by?: string;
}) => get<PapersListResponse>("/papers/", params);

export const searchPapers = (query: SearchQuery) =>
  post<SearchResponse>("/papers/search", query);

export const getPaper = (arxivId: string, includeRecommendations = false) =>
  get<PaperDetailResponse>(`/papers/${encodeURIComponent(arxivId)}`, {
    include_recommendations: includeRecommendations ? "true" : undefined,
    include_summaries: "true",
  });

export const getIndexStatus = (arxivId: string) =>
  get<IndexStatusResponse>(`/papers/${encodeURIComponent(arxivId)}/index-status`);

export const indexPaper = (arxivId: string, force = false) =>
  post<IndexPaperResponse>(
    `/papers/${encodeURIComponent(arxivId)}/index?force=${force}`,
    {},
  );

export const deletePaper = (arxivId: string) =>
  del<{ success: boolean }>(`/papers/${encodeURIComponent(arxivId)}`);

// Summarize
export const summarizeText = (body: SummarizeRequest) =>
  post<SummarizeResponse>("/summarize/", body);

export const summarizeFull = (body: SummarizeFullRequest) =>
  post<SummarizeFullResponse>("/summarize/full", body);

export const summarizeFollowUp = (body: RAGFollowUpRequest) =>
  post<RAGFollowUpResponse>("/summarize/followup", body);

export const getSummaryHistory = (arxivId: string) =>
  get<{ success: boolean; history: UserSummaryHistoryItem[] }>(
    `/summarize/history/${encodeURIComponent(arxivId)}`,
  );

// Recommend
export const getRecommendations = (body: RecommendRequest) =>
  post<RecommendResponse>("/recommend/", body);

// RAG
export const askRAG = (body: RAGQuery) => post<RAGResponse>("/rag/ask", body);
export const getRAGHealth = () => get<{ status: string }>("/rag/health");

// Auth
export const login = async (email: string, password: string) => {
  const result = await post<TokenResponse>("/auth/login", { email, password });
  setToken(result.access_token);
  return result;
};

export const register = async (email: string, password: string) => {
  const result = await post<RegisterResponse>("/auth/register", { email, password });
  setToken(result.access_token);
  return result;
};

export const getMe = () => get<UserProfile>("/auth/me");

export const changePassword = (currentPassword: string, newPassword: string) =>
  post<{ success: boolean }>("/auth/change-password", {
    current_password: currentPassword,
    new_password: newPassword,
  });

export const logout = () => {
  clearToken();
};

// Collections
export const listCollections = () =>
  get<{ success: boolean; collections: Collection[] }>("/collections/");

export const createCollection = (name: string) =>
  post<Collection>("/collections/", { name });

export const getCollection = (name: string) =>
  get<CollectionDetail>(`/collections/${encodeURIComponent(name)}`);

export const addPaperToCollection = (name: string, arxivId: string) =>
  post<{ success: boolean }>(
    `/collections/${encodeURIComponent(name)}/papers/${encodeURIComponent(arxivId)}`,
    {},
  );

export const removePaperFromCollection = (name: string, arxivId: string) =>
  del<{ success: boolean }>(
    `/collections/${encodeURIComponent(name)}/papers/${encodeURIComponent(arxivId)}`,
  );

export const deleteCollection = (name: string) =>
  del<{ success: boolean }>(`/collections/${encodeURIComponent(name)}`);

export const exportCollection = (name: string) =>
  get<ExportResponse>(`/collections/${encodeURIComponent(name)}/export`);
