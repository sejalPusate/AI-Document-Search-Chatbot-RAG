import { request } from "./api";

export interface Citation {
  citation_id: number;
  document_id: number;
  filename: string;
  page_number: number | null;
  chunk_index: number;
  excerpt: string;
  similarity_score: number;
}

export interface AskResponse {
  answer: string;
  sources: string[];
  citations: Citation[];
  citation_status:
    "cited" | "insufficient" | "missing" | "malformed" | "unsupported";
}

export function ask(
  body: {
    question: string;
    document_id?: number;
    conversation_id?: string;
    request_id?: string;
  },
  signal: AbortSignal,
) {
  return request<AskResponse>("ask", {
    method: "POST",
    signal,
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
}
