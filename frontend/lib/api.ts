import { account } from "./session";

export class ApiError extends Error {}

export class RateLimitError extends ApiError {
  constructor(
    message: string,
    readonly retryAt: number,
  ) {
    super(message);
  }
}

export function errorMessage(error: unknown) {
  return error instanceof ApiError
    ? error.message
    : "Connection failed. Check your network and try again.";
}

async function failure(response: Response, path: string) {
  const detail = (await response.json().catch(() => null))?.detail;
  const limited =
    typeof detail === "string" && detail.includes("upstream_http=429");
  if (limited || response.status === 429) {
    const seconds = Number(response.headers.get("Retry-After"));
    const wait =
      Number.isInteger(seconds) && seconds > 0 && seconds <= 31536000
        ? seconds
        : 0;
    const upstream = limited && detail.includes("rate_scope=upstream_provider");
    const message = upstream
      ? "The AI provider is temporarily busy."
      : "Request limit reached.";
    throw new RateLimitError(
      message + (wait ? "" : " Please try again later."),
      Date.now() + wait * 1000,
    );
  }
  if (
    path === "ask" &&
    response.status === 503 &&
    typeof detail === "string" &&
    (detail.startsWith("Live generation is disabled") ||
      detail.startsWith("LLM credentials"))
  ) {
    return "AI generation is not configured. You can still manage documents in Knowledge Base.";
  }
  if (
    response.status === 404 &&
    (path.startsWith("conversations") || detail === "Conversation not found.")
  )
    return "Conversation unavailable. Open another chat.";
  if (response.status === 409 && path !== "upload")
    return "This conversation is busy or changed. Reopen it before trying again.";
  if (response.status === 409)
    return "This document is already indexed in your knowledge base.";
  if (response.status === 413) return "Choose a file up to 5 MiB.";
  if (response.status === 404)
    return "Document unavailable. Refresh your knowledge base or choose another document.";
  if (response.status === 403)
    return "Request blocked. Check your site address and sign in again.";
  if (response.status === 400 && path === "upload")
    return "This file could not be indexed. Use a readable, unencrypted PDF or UTF-8 text file.";
  if (
    response.status === 400 &&
    typeof detail === "string" &&
    detail.startsWith("No document")
  )
    return "Upload a document in Knowledge Base before asking a question.";
  if (response.status === 400 || response.status === 422)
    return "Check your input and try a shorter question or another file.";
  if (response.status === 504)
    return "The request timed out. Check the result before trying again.";
  if (path === "ask" && response.status === 502)
    return "The AI provider could not return a complete answer. Try again later.";
  return "Service unavailable. Please try again later.";
}

export async function request<T>(
  path: string,
  init: RequestInit = {},
): Promise<T> {
  const timeout = AbortSignal.timeout(230000);
  const signal = init.signal
    ? AbortSignal.any([init.signal, timeout])
    : timeout;
  const send = () =>
    fetch("/api/" + path, {
      ...init,
      signal,
      credentials: "same-origin",
      cache: "no-store",
      headers: { "X-Knowvia-Request": "1", ...init.headers },
    });
  try {
    let result = await send();
    // Only a rejected authentication check is safe to replay.
    if (result.status === 401) {
      const user = await account();
      signal.throwIfAborted();
      if (user) result = await send();
      if (result.status === 401) {
        window.location.replace("/login?expired=1");
        throw new ApiError("Your session expired. Please sign in.");
      }
    }
    if (!result.ok) throw new ApiError(await failure(result, path));
    return result.status === 204
      ? (undefined as T)
      : ((await result.json()) as T);
  } catch (error) {
    if (timeout.aborted)
      throw new ApiError(
        "Request timed out. Check the result before trying again.",
      );
    if (signal.aborted) throw new ApiError("Request cancelled.");
    throw error;
  }
}

export interface DocumentInfo {
  id: number;
  filename: string;
  file_type: "pdf" | "txt" | null;
  file_size: number | null;
  indexed_at: string;
  content_hash: string | null;
}

export function listDocuments(
  offset: number,
  limit: number,
  signal: AbortSignal,
) {
  return request<DocumentInfo[]>(
    "documents?offset=" + offset + "&limit=" + limit,
    { signal },
  );
}

export function upload(file: File, signal: AbortSignal) {
  const body = new FormData();
  body.append("file", file);
  return request<{ message: string }>("upload", {
    method: "POST",
    body,
    signal,
  });
}
