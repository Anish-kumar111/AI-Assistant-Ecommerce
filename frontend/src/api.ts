// Thin client for the Ecommerce Support Agent API.
// In dev, requests are same-origin and proxied to the backend by Vite
// (see vite.config.ts). Set VITE_API_BASE to call a different host directly.

const API_BASE = import.meta.env.VITE_API_BASE ?? "";

export type Role = "user" | "assistant";

export interface ChatMessage {
  role: Role;
  content: string;
}

export interface RouteInfo {
  skill: string;
  confidence: number;
  reason: string;
  method: string;
}

export interface ChatResponse {
  request_id: string;
  answer: string;
  skill: string;
  route: RouteInfo;
  latency_ms: number;
  tools_used: string[];
  metadata: Record<string, unknown>;
}

export interface HealthResponse {
  status: string;
  environment: string;
  llm_loaded: boolean;
  vector_backend: string;
}

export async function sendChat(
  query: string,
  history: ChatMessage[],
  signal?: AbortSignal
): Promise<ChatResponse> {
  const res = await fetch(`${API_BASE}/v1/chat`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ query, history, metadata: {} }),
    signal,
  });

  if (!res.ok) {
    let detail = `Request failed (${res.status})`;
    try {
      const body = await res.json();
      if (body?.detail) detail = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail);
    } catch {
      /* non-JSON error body */
    }
    throw new Error(detail);
  }

  return (await res.json()) as ChatResponse;
}

export async function getHealth(signal?: AbortSignal): Promise<HealthResponse> {
  const res = await fetch(`${API_BASE}/health`, { signal });
  if (!res.ok) throw new Error(`health ${res.status}`);
  return (await res.json()) as HealthResponse;
}
