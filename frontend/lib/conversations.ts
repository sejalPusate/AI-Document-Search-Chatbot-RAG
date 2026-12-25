import { useState, useEffect } from "react";
import { request, errorMessage } from "./api";
import type { AskResponse } from "./ask";
import type { Turn } from "@/components/messages";

export interface HistoryItem {
  id: string;
  title: string;
  message_count: number;
  busy: boolean;
}
interface Message {
  request_id: string;
  position: number;
  role: "user" | "assistant";
  content: string;
  document_id: number | null;
  filename: string | null;
  citations: AskResponse["citations"];
  citation_status: AskResponse["citation_status"] | null;
}

export function createConversation(id: string, signal: AbortSignal) {
  return request<HistoryItem>("conversations", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ id }),
    signal,
  });
}

export async function loadTurns(
  id: string,
  signal: AbortSignal,
  before?: number,
) {
  const rows = await request<Message[]>(
    "conversations/" +
      id +
      "/messages?limit=20" +
      (before ? "&before=" + before : ""),
    { signal },
  );
  const turns: Turn[] = [];
  for (let i = 0; i < rows.length; i += 2) {
    const user = rows[i],
      answer = rows[i + 1];
    if (
      user.role !== "user" ||
      !answer?.citation_status ||
      answer.request_id !== user.request_id
    )
      throw new Error("Incomplete history");
    turns.push({
      question: user.content,
      requestId: user.request_id,
      documentId: user.document_id ?? undefined,
      response: {
        answer: answer.content,
        citations: answer.citations,
        citation_status: answer.citation_status,
        sources: [],
      },
    });
  }
  const last = rows.at(-1);
  return {
    turns,
    before: rows[0]?.position > 1 ? rows[0].position : undefined,
    scope:
      last?.document_id && last.filename
        ? { id: last.document_id, filename: last.filename }
        : undefined,
  };
}

const PAGE = 15;
export function useHistory() {
  const [items, setItems] = useState<HistoryItem[]>([]);
  const [more, setMore] = useState(false);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [query, setQuery] = useState({ offset: 0 });
  useEffect(() => {
    const controller = new AbortController();
    request<HistoryItem[]>(
      "conversations?limit=" + (PAGE + 1) + "&offset=" + query.offset,
      { signal: controller.signal },
    )
      .then((rows) => {
        if (controller.signal.aborted) return;
        setItems((old) =>
          query.offset
            ? [
                ...old,
                ...rows
                  .slice(0, PAGE)
                  .filter((r) => !old.some((o) => o.id === r.id)),
              ]
            : rows.slice(0, PAGE),
        );
        setMore(rows.length > PAGE);
      })
      .catch((e) => {
        if (!controller.signal.aborted) setError(errorMessage(e));
      })
      .finally(() => {
        if (!controller.signal.aborted) setLoading(false);
      });
    return () => controller.abort();
  }, [query]);
  function refresh(offset = 0) {
    setLoading(true);
    setError("");
    setQuery({ offset });
  }
  return { items, more, loading, error, refresh };
}
