import type {
  AnalyticsResponse,
  BatchPredictionSummary,
  HealthResponse,
  ModelInfoResponse,
  PaginatedTransactions,
  PredictionResponse,
  TransactionDetailOut,
  TransactionFilters,
  TransactionInput,
} from "./types";

const BASE_URL = import.meta.env.VITE_API_BASE_URL ?? "http://localhost:8000";

export class ApiError extends Error {
  status: number;
  constructor(status: number, message: string) {
    super(message);
    this.status = status;
    this.name = "ApiError";
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`${BASE_URL}${path}`, {
      ...init,
      headers: {
        ...(init?.body && !(init.body instanceof FormData) ? { "Content-Type": "application/json" } : {}),
        ...init?.headers,
      },
    });
  } catch {
    throw new ApiError(0, "Could not reach the API. Is the backend running?");
  }

  if (!response.ok) {
    let detail = response.statusText;
    try {
      const body = await response.json();
      detail = body.detail ?? detail;
    } catch {
      // response wasn't JSON; fall back to statusText
    }
    throw new ApiError(response.status, detail);
  }

  if (response.status === 204) return undefined as T;
  return (await response.json()) as T;
}

export const api = {
  health: () => request<HealthResponse>("/health"),

  predict: (input: TransactionInput) =>
    request<PredictionResponse>("/predict", {
      method: "POST",
      body: JSON.stringify(input),
    }),

  predictBatch: (file: File) => {
    const formData = new FormData();
    formData.append("file", file);
    return request<BatchPredictionSummary>("/predict/batch", {
      method: "POST",
      body: formData,
    });
  },

  listTransactions: (filters: TransactionFilters) => {
    const params = new URLSearchParams();
    Object.entries(filters).forEach(([key, value]) => {
      if (value !== undefined && value !== "" && value !== null) {
        params.set(key, String(value));
      }
    });
    return request<PaginatedTransactions>(`/transactions?${params.toString()}`);
  },

  getTransaction: (transactionId: string) =>
    request<TransactionDetailOut>(`/transactions/${encodeURIComponent(transactionId)}`),

  modelInfo: () => request<ModelInfoResponse>("/model/info"),

  analytics: (days = 30) => request<AnalyticsResponse>(`/analytics?days=${days}`),
};
