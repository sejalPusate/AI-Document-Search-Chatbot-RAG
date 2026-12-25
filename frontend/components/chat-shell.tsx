"use client";

import { useEffectEvent, useEffect, useRef, useState } from "react";
import { Menu, PanelLeft, BookOpen, Upload } from "lucide-react";
import { Sidebar } from "@/components/sidebar";
import { Composer, Welcome } from "@/components/composer";
import {
  UserMessage,
  AssistantMessage,
  type Turn,
} from "@/components/messages";
import { Button } from "@/components/ui/button";
import type { Account } from "@/lib/session";
import { ask } from "@/lib/ask";

import { KnowledgeBase, useDocuments } from "./knowledge-base";
import { RateLimitError, errorMessage, type DocumentInfo } from "@/lib/api";

import { createConversation, loadTurns, useHistory } from "@/lib/conversations";
type Scope = Pick<DocumentInfo, "id" | "filename">;
interface Chat {
  id: string;
  saved: boolean;
  before?: number;
  scope?: Scope;
  turns: Turn[];
}

export default function ChatShell({
  account,
  logout,
}: {
  account: Account;
  logout: () => void;
}) {
  const [collapsed, setCollapsed] = useState(false);
  const [chats, setChats] = useState<Chat[]>([]);
  const [active, setActive] = useState<string | null>(null);
  const history = useHistory();
  const reading = useRef<AbortController | null>(null);
  const [loading, setLoading] = useState(false);
  const [readError, setReadError] = useState("");
  const [draft, setDraft] = useState("");
  const [retryAt, setRetryAt] = useState(0);
  const [wait, setWait] = useState(0);
  useEffect(() => {
    if (!retryAt) return;
    const timer = window.setInterval(() => {
      const seconds = Math.max(0, Math.ceil((retryAt - Date.now()) / 1000));
      setWait(seconds);
      if (!seconds) window.clearInterval(timer);
    }, 1000);
    return () => window.clearInterval(timer);
  }, [retryAt]);
  const drawer = useRef<HTMLDialogElement>(null);
  const docs = useDocuments();
  const [library, setLibrary] = useState(false);
  const [scope, setScope] = useState<Scope>();
  const requests = useRef(new Map<string, AbortController>());
  const empty = !docs.loading && !docs.error && !docs.rows.length;

  function navigate(show: boolean) {
    drawer.current?.close();
    window.location.hash = show
      ? "knowledge-base"
      : active
        ? "chat/" + active
        : "assistant";
    setLibrary(show);
  }

  const feed = useRef<HTMLDivElement>(null);

  const chat = chats.find((c) => c.id === active);
  const last = chat?.turns.at(-1);
  const busy = !!last && !last.response && !last.failed;

  async function openChat(id: string, before?: number) {
    reading.current?.abort();
    const controller = new AbortController();
    reading.current = controller;
    setReadError("");
    setLoading(true);
    try {
      const page = await loadTurns(id, controller.signal, before);
      if (controller.signal.aborted) return;
      if (!before) setScope(page.scope);
      setChats((old) => {
        const previous = old.find((c) => c.id === id);
        const restored = {
          id,
          saved: true,
          scope: before ? previous?.scope : page.scope,
          before: page.before,
          turns: before
            ? [...page.turns, ...(previous?.turns ?? [])]
            : page.turns,
        };
        return [...old.filter((c) => c.id !== id), restored];
      });
    } catch (error) {
      if (!controller.signal.aborted) setReadError(errorMessage(error));
    } finally {
      if (!controller.signal.aborted) setLoading(false);
    }
  }

  function select(id: string | null, doc?: DocumentInfo) {
    drawer.current?.close();
    reading.current?.abort();
    setLoading(false);
    setReadError("");
    setLibrary(false);
    window.location.hash = id ? "chat/" + id : "assistant";
    setActive(id);
    setDraft("");
    const cached = chats.find((c) => c.id === id);
    setScope(doc ?? cached?.scope);
    if (id && !requests.current.has(id)) void openChat(id);
    else
      requestAnimationFrame(() => document.getElementById("question")?.focus());
  }

  const restore = useEffectEvent(() => {
    const hash = window.location.hash;
    if (hash === "#knowledge-base") {
      setLibrary(true);
      return;
    }
    setLibrary(false);
    const id = hash.match(/^#chat\/([a-f0-9-]{36})$/i)?.[1] ?? null;
    if (id !== active) select(id);
  });

  useEffect(() => {
    const controllers = requests.current;
    const sync = () => restore();
    sync();
    window.addEventListener("hashchange", sync);
    return () => {
      window.removeEventListener("hashchange", sync);
      reading.current?.abort();
      controllers.forEach((c) => c.abort());
    };
  }, []);
  const newChat = useEffectEvent(() => select(null));
  useEffect(() => {
    function shortcut(event: KeyboardEvent) {
      if (
        (event.ctrlKey || event.metaKey) &&
        event.key.toLowerCase() === "k" &&
        !document.querySelector("dialog[open]")
      ) {
        event.preventDefault();
        newChat();
      }
    }
    function resize() {
      if (window.innerWidth >= 768) drawer.current?.close();
    }
    window.addEventListener("keydown", shortcut);
    window.addEventListener("resize", resize);
    return () => {
      window.removeEventListener("keydown", shortcut);
      window.removeEventListener("resize", resize);
    };
  }, []);
  useEffect(() => {
    if (feed.current) feed.current.scrollTop = feed.current.scrollHeight;
  }, [last, active, library]);

  async function send(text: string) {
    const question = text.trim();
    if (
      !question ||
      loading ||
      readError ||
      busy ||
      wait ||
      empty ||
      docs.loading ||
      docs.error
    )
      return;
    const id = active ?? crypto.randomUUID();
    if (requests.current.has(id)) return;
    const previous = chat?.turns ?? [];
    const repeat =
      last?.failed &&
      last.question === question &&
      last.documentId === scope?.id;
    const requestId = repeat && last ? last.requestId : crypto.randomUUID();
    const turns = [
      ...(repeat ? previous.slice(0, -1) : previous),
      { question, requestId, documentId: scope?.id },
    ];
    const updated = {
      id,
      scope,
      saved: chat?.saved ?? false,
      before: chat?.before,
      turns,
    };
    setChats((old) => [updated, ...old.filter((c) => c.id !== id)]);
    setActive(id);
    window.history.replaceState(null, "", "#chat/" + id);
    setDraft("");
    const controller = new AbortController();
    requests.current.set(id, controller);
    let result: Turn;
    let saved = updated.saved;
    try {
      if (!saved) {
        await createConversation(id, controller.signal);
        saved = true;
      }
      result = {
        question,
        requestId,
        documentId: scope?.id,
        response: await ask(
          {
            question,
            document_id: scope?.id,
            conversation_id: id,
            request_id: requestId,
          },
          controller.signal,
        ),
      };
    } catch (error) {
      const limited = error instanceof RateLimitError;
      if (limited) {
        setRetryAt(error.retryAt);
        setWait(Math.max(0, Math.ceil((error.retryAt - Date.now()) / 1000)));
      }
      result = {
        question,
        requestId,
        failed: errorMessage(error),
        limited,
        documentId: scope?.id,
      };
    } finally {
      requests.current.delete(id);
      if (saved) history.refresh();
    }
    setChats((old) =>
      old.map((c) =>
        c.id === id
          ? { ...c, saved, turns: [...turns.slice(0, -1), result] }
          : c,
      ),
    );
  }

  const sidebar = (
    <Sidebar
      library={library}
      navigate={navigate}
      email={account.email}
      logout={logout}
      history={history}
      onDeleted={(id) => {
        requests.current.get(id)?.abort();
        if (id === active) select(null);
        setChats((old) => old.filter((c) => c.id !== id));
      }}
      active={active}
      select={select}
      close={() => drawer.current?.close()}
    />
  );
  const composer = (
    <Composer
      value={draft}
      change={setDraft}
      busy={busy}
      send={send}
      disabled={loading || !!readError || empty || docs.loading || !!docs.error}
      wait={wait}
      cancel={() => {
        if (active) requests.current.get(active)?.abort();
      }}
      scope={
        <label className="flex min-w-0 items-center gap-2 text-[13px] text-muted-foreground">
          <BookOpen size={16} className="shrink-0" />
          <select
            className="min-w-0 max-w-[48vw] truncate bg-card sm:max-w-xs"
            aria-label="Search documents"
            value={scope?.id ?? ""}
            disabled={busy}
            onChange={(event) => {
              const value = event.target.value;
              if (value === "more") return navigate(true);
              const selected = docs.rows.find(
                (doc) => doc.id === Number(value),
              );
              setScope(selected);
              setChats((old) =>
                old.map((c) =>
                  c.id === active ? { ...c, scope: selected } : c,
                ),
              );
            }}
          >
            <option value="">All documents</option>
            {scope && !docs.rows.some((d) => d.id === scope.id) && (
              <option value={scope.id}>{scope.filename}</option>
            )}
            {docs.rows.map((doc) => (
              <option key={doc.id} value={doc.id}>
                {doc.filename}
              </option>
            ))}
            {(docs.more || docs.page > 0) && (
              <option value="more">Browse all files&hellip;</option>
            )}
          </select>
        </label>
      }
    />
  );
  return (
    <div className="shell">
      {!collapsed && <aside className="hidden md:flex">{sidebar}</aside>}
      <dialog
        ref={drawer}
        aria-label="Navigation"
        className="drawer"
        onClick={(e) => {
          if (e.target === e.currentTarget) drawer.current?.close();
        }}
      >
        {sidebar}
      </dialog>
      <main>
        <header>
          <Button
            size="icon"
            variant="ghost"
            aria-label="Toggle sidebar"
            aria-expanded={!collapsed}
            className="hidden md:inline-flex"
            onClick={() => setCollapsed(!collapsed)}
          >
            <PanelLeft size={19} />
          </Button>
          <Button
            size="icon"
            variant="ghost"
            aria-label="Open navigation"
            className="md:hidden"
            onClick={() => drawer.current?.showModal()}
          >
            <Menu size={20} />
          </Button>
          <span className="divider" />
          {library ? "Knowledge Base" : "AI Assistant"}
          {!library && (
            <Button
              className="ml-auto"
              size="sm"
              variant="outline"
              onClick={() => navigate(true)}
            >
              <Upload size={15} />
              Upload
            </Button>
          )}
        </header>
        {library ? (
          <KnowledgeBase
            docs={docs}
            start={(doc) => select(null, doc)}
            removed={(id) => {
              if (scope?.id === id) setScope(undefined);
              setChats((old) =>
                old.map((c) =>
                  c.scope?.id === id ? { ...c, scope: undefined } : c,
                ),
              );
            }}
          />
        ) : (
          <>
            {docs.error && (
              <p role="alert" className="notice">
                {docs.error}{" "}
                <Button size="sm" variant="outline" onClick={docs.reload}>
                  Retry
                </Button>
              </p>
            )}
            {empty && chat && (
              <p className="notice">
                Upload a document to continue asking questions.
              </p>
            )}
            {readError && active && (
              <div className="notice" role="alert">
                {readError}{" "}
                <Button size="sm" onClick={() => openChat(active)}>
                  Reload
                </Button>
              </div>
            )}
            {loading && !chat?.before ? (
              <div className="feed p-6" role="status">
                Loading conversation...
              </div>
            ) : chat?.turns.length ? (
              <>
                <div
                  className="feed"
                  ref={feed}
                  role="log"
                  aria-label="Conversation"
                >
                  <div className="column">
                    {chat.before && (
                      <Button
                        className="mb-5"
                        disabled={loading || busy}
                        variant="outline"
                        onClick={() => openChat(chat.id, chat.before)}
                      >
                        {loading ? "Loading..." : "Load earlier messages"}
                      </Button>
                    )}
                    {chat.turns.map((turn) => (
                      <div key={turn.requestId}>
                        <UserMessage question={turn.question} />
                        <AssistantMessage
                          turn={turn}
                          retryNow={
                            turn === last &&
                            turn.failed &&
                            turn.documentId === scope?.id &&
                            !draft &&
                            !empty &&
                            !docs.error &&
                            !docs.loading
                              ? () => send(turn.question)
                              : undefined
                          }
                          waiting={wait > 0}
                          retry={() => {
                            setDraft(turn.question);
                            document.getElementById("question")?.focus();
                          }}
                        />
                      </div>
                    ))}
                  </div>
                </div>
                <div className="column dock">{composer}</div>
              </>
            ) : (
              <div className="landing">
                <div className="column">
                  <Welcome
                    send={send}
                    suggestions={
                      !empty && !docs.error && !docs.loading && !wait
                    }
                  >
                    {loading || readError ? null : docs.loading ? (
                      <p role="status">Loading documents&hellip;</p>
                    ) : empty ? (
                      <div className="rounded-2xl border bg-card p-6">
                        <h2 className="mb-1 font-semibold">
                          Start with your first document
                        </h2>
                        <div className="mb-4 text-sm text-muted-foreground">
                          Add a PDF or TXT file to get answers with sources.
                        </div>
                        <Button onClick={() => navigate(true)}>
                          <Upload size={16} />
                          Upload document
                        </Button>
                      </div>
                    ) : (
                      composer
                    )}
                  </Welcome>
                </div>
              </div>
            )}
            <footer>Knowvia uses AI, can make mistakes</footer>
          </>
        )}
      </main>
    </div>
  );
}
