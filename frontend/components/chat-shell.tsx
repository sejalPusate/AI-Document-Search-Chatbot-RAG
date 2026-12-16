"use client";

import { useEffect, useRef, useState } from "react";
import { Menu, PanelLeft, X, FlaskConical } from "lucide-react";
import { Sidebar, type HistoryItem } from "@/components/sidebar";
import { Composer, Welcome } from "@/components/composer";
import {
  UserMessage,
  AssistantMessage,
  type Turn,
} from "@/components/messages";
import { Button } from "@/components/ui/button";
import { ask } from "@/lib/ask";

interface Chat extends HistoryItem {
  turns: Turn[];
}

import type { Account } from "@/lib/session";

export default function ChatShell({
  account,
  logout,
}: {
  account: Account;
  logout: () => void;
}) {
  const [collapsed, setCollapsed] = useState(false);
  const [chats, setChats] = useState<Chat[]>([]);
  const [active, setActive] = useState<number | null>(null);
  const [draft, setDraft] = useState("");
  const drawer = useRef<HTMLDialogElement>(null);
  const info = useRef<HTMLDialogElement>(null);
  const feed = useRef<HTMLDivElement>(null);
  const nextId = useRef(0);
  const chat = chats.find((c) => c.id === active);
  const last = chat?.turns.at(-1);
  const busy = !!last && !last.response && !last.failed;

  function select(id: number | null) {
    setActive(id);
    setDraft("");
    drawer.current?.close();
    requestAnimationFrame(() => document.getElementById("question")?.focus());
  }

  useEffect(() => {
    function shortcut(event: KeyboardEvent) {
      if (
        (event.ctrlKey || event.metaKey) &&
        event.key.toLowerCase() === "k" &&
        !info.current?.open
      ) {
        event.preventDefault();
        select(null);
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
  }, [last, active]);

  async function send(text: string) {
    const question = text.trim();
    if (!question || busy) return;
    const id = active ?? ++nextId.current;
    const turns = [...(chat?.turns ?? []), { question }];
    const updated = { id, title: chat?.title ?? question, turns };
    setChats((old) => [updated, ...old.filter((c) => c.id !== id)]);
    select(id);
    let result: Turn;
    try {
      result = { question, response: await ask({ question }) };
    } catch {
      result = { question, failed: true };
    }
    setChats((old) =>
      old.map((c) =>
        c.id === id ? { ...c, turns: [...turns.slice(0, -1), result] } : c,
      ),
    );
  }

  const sidebar = (
    <Sidebar
      email={account.email}
      logout={logout}
      items={chats}
      active={active}
      select={select}
      close={() => drawer.current?.close()}
    />
  );
  const composer = (
    <Composer value={draft} change={setDraft} busy={busy} send={send} />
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
          AI Assistant
          <button className="demo" onClick={() => info.current?.showModal()}>
            <span />
            Demo mode
          </button>
        </header>
        <dialog className="info" ref={info} aria-labelledby="demo-title">
          <div className="flex items-center gap-2">
            <FlaskConical size={19} />
            <h2 id="demo-title" className="font-semibold">
              Demo mode
            </h2>
            <Button
              size="icon"
              variant="ghost"
              className="ml-auto"
              aria-label="Close"
              onClick={() => info.current?.close()}
            >
              <X size={18} />
            </Button>
          </div>
          <p className="mt-3 text-sm leading-6 text-muted-foreground">
            Answers come from sample policies on leave, remote work, expenses
            and IT security. No live AI or company documents are connected.
            Chats stay in this tab until you refresh or close it.
          </p>
        </dialog>
        {chat ? (
          <>
            <div
              className="feed"
              ref={feed}
              role="log"
              aria-label="Conversation"
            >
              <div className="column">
                {chat.turns.map((turn, i) => (
                  <div key={chat.id + "-" + i}>
                    <UserMessage question={turn.question} />
                    <AssistantMessage
                      turn={turn}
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
              <Welcome send={send}>{composer}</Welcome>
            </div>
          </div>
        )}
        <footer>
          Demo only. Responses use sample documents and may be inaccurate.
        </footer>
      </main>
    </div>
  );
}
