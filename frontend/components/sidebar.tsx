import { useSyncExternalStore, useRef, useState } from "react";
import {
  Library,
  Pencil,
  Trash2,
  LogOut,
  CircleUserRound,
  MessageSquare,
  MessagesSquare,
  Moon,
  Plus,
  Sun,
  X,
} from "lucide-react";
import { Button } from "./ui/button";
import { Mark } from "./brand";

import type { HistoryItem, useHistory } from "@/lib/conversations";
import { request, errorMessage } from "@/lib/api";

function subscribe(callback: () => void) {
  window.addEventListener("themechange", callback);
  return () => window.removeEventListener("themechange", callback);
}

export function Sidebar({
  library,
  navigate,
  history,
  onDeleted,
  email,
  logout,
  active,
  select,
  close,
}: {
  library: boolean;
  navigate: (library: boolean) => void;
  history: ReturnType<typeof useHistory>;
  onDeleted: (id: string) => void;
  email: string;
  logout: () => void;
  active: string | null;
  select: (id: string | null) => void;
  close: () => void;
}) {
  const dialog = useRef<HTMLDialogElement>(null);
  const [target, setTarget] = useState<HistoryItem>();
  const [title, setTitle] = useState("");
  const [remove, setRemove] = useState(false);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState("");
  function edit(item: HistoryItem, deleting: boolean) {
    setTarget(item);
    setTitle(item.title);
    setRemove(deleting);
    setError("");
    dialog.current?.showModal();
  }
  async function save() {
    if (!target || saving || (!remove && !title.trim())) return;
    setSaving(true);
    try {
      await request(
        "conversations/" + target.id,
        remove
          ? { method: "DELETE" }
          : {
              method: "PATCH",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({ title: title.trim() }),
            },
      );
      dialog.current?.close();
      if (remove) onDeleted(target.id);
      history.refresh();
    } catch (e) {
      setError(errorMessage(e));
    } finally {
      setSaving(false);
    }
  }
  const dark = useSyncExternalStore(
    subscribe,
    () => document.documentElement.dataset.theme === "dark",
    () => false,
  );
  function theme(next: boolean) {
    const name = next ? "dark" : "light";
    document.documentElement.dataset.theme = name;
    window.dispatchEvent(new Event("themechange"));
    try {
      localStorage.setItem("knowvia-theme", name);
    } catch {
      /* Session only. */
    }
  }

  return (
    <div className="sidebar">
      <div className="wordmark">
        <Mark />
        Knowvia AI
        <Button
          size="icon"
          variant="ghost"
          className="ml-auto md:hidden"
          aria-label="Close navigation"
          onClick={close}
        >
          <X size={20} />
        </Button>
      </div>
      <Button
        onClick={() => select(null)}
        className="new-chat"
        aria-keyshortcuts="Control+K Meta+K"
      >
        <Plus size={18} />
        New chat<kbd>Ctrl K</kbd>
      </Button>
      <nav aria-label="Workspace">
        <button
          className={library ? "nav-item" : "nav-item current"}
          aria-current={!library ? "page" : undefined}
          onClick={() => navigate(false)}
        >
          <MessagesSquare size={18} /> AI Assistant
        </button>
        <button
          className={library ? "nav-item current" : "nav-item"}
          aria-current={library ? "page" : undefined}
          onClick={() => navigate(true)}
        >
          <Library size={18} /> Knowledge Base
        </button>
      </nav>
      <h2>Recent chats</h2>
      <div className="min-h-0 flex-1 overflow-y-auto">
        {!history.loading && !history.error && !history.items.length && (
          <p className="empty-history">Your chats will appear here.</p>
        )}
        {history.items.map((item) => (
          <div
            key={item.id}
            className="flex items-center rounded-lg hover:bg-muted"
          >
            <button
              className="history min-w-0 flex-1"
              title={item.title}
              aria-current={item.id === active}
              onClick={() => select(item.id)}
            >
              <MessageSquare size={15} className="shrink-0" />
              <span className="truncate">{item.title}</span>
            </button>
            <Button
              size="sm"
              variant="ghost"
              aria-label={"Rename " + item.title}
              onClick={() => edit(item, false)}
            >
              <Pencil size={14} />
            </Button>
            <Button
              size="sm"
              variant="ghost"
              aria-label={"Delete chat " + item.title}
              onClick={() => edit(item, true)}
            >
              <Trash2 size={14} />
            </Button>
          </div>
        ))}
        {history.loading ? (
          <p role="status" className="empty-history">
            Loading chats...
          </p>
        ) : history.error ? (
          <div role="alert" className="empty-history">
            {history.error}
            <Button size="sm" variant="ghost" onClick={() => history.refresh()}>
              Retry
            </Button>
          </div>
        ) : (
          history.more && (
            <Button
              size="sm"
              variant="ghost"
              onClick={() => history.refresh(history.items.length)}
            >
              Load more chats
            </Button>
          )
        )}
      </div>
      <dialog
        ref={dialog}
        className="info"
        aria-label={remove ? "Delete chat" : "Rename chat"}
        onCancel={(e) => {
          if (saving) e.preventDefault();
        }}
      >
        <form
          onSubmit={(e) => {
            e.preventDefault();
            void save();
          }}
        >
          <h2 className="font-semibold">
            {remove ? "Delete this chat?" : "Rename chat"}
          </h2>
          {remove ? (
            <p className="my-4 break-words text-sm">
              All messages and saved citations in &ldquo;{target?.title}&rdquo;
              will be permanently deleted.
            </p>
          ) : (
            <input
              aria-label="Chat title"
              maxLength={120}
              required
              value={title}
              onChange={(e) => setTitle(e.target.value)}
              className="my-4 w-full rounded-lg border bg-background p-3"
            />
          )}
          {error && <p role="alert">{error}</p>}
          <div className="flex justify-end gap-2">
            <Button
              type="button"
              variant="outline"
              disabled={saving}
              onClick={() => dialog.current?.close()}
            >
              Cancel
            </Button>
            <Button
              type="submit"
              disabled={saving || (!remove && !title.trim())}
            >
              {remove ? "Delete chat" : "Save"}
            </Button>
          </div>
        </form>
      </dialog>
      <div className="flex items-center gap-2 border-t px-1 pt-4 text-sm">
        <CircleUserRound size={20} className="shrink-0 text-muted-foreground" />
        <div className="min-w-0 flex-1">
          <div className="text-xs text-muted-foreground">Signed in as</div>
          <div className="break-all text-xs font-medium">{email}</div>
        </div>
        <Button
          variant="ghost"
          size="icon"
          title="Sign out"
          aria-label="Sign out"
          onClick={logout}
        >
          <LogOut size={17} />
        </Button>
      </div>
      <div className="theme-switch" role="group" aria-label="Color theme">
        <button aria-pressed={!dark} onClick={() => theme(false)}>
          <Sun size={16} />
          Light
        </button>
        <button aria-pressed={dark} onClick={() => theme(true)}>
          <Moon size={16} />
          Dark
        </button>
      </div>
    </div>
  );
}
