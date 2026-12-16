import { useSyncExternalStore } from "react";
import {
  Library,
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

export interface HistoryItem {
  id: number;
  title: string;
}

function subscribe(callback: () => void) {
  window.addEventListener("themechange", callback);
  return () => window.removeEventListener("themechange", callback);
}

export function Sidebar({
  library,
  navigate,
  items,
  email,
  logout,
  active,
  select,
  close,
}: {
  library: boolean;
  navigate: (library: boolean) => void;
  items: HistoryItem[];
  email: string;
  logout: () => void;
  active: number | null;
  select: (id: number | null) => void;
  close: () => void;
}) {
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
        {!items.length && (
          <p className="empty-history">Your chats will appear here.</p>
        )}
        {items.map((item) => (
          <button
            key={item.id}
            className="history"
            aria-current={item.id === active}
            onClick={() => select(item.id)}
          >
            <MessageSquare size={15} className="shrink-0" />
            <span className="truncate">{item.title}</span>
          </button>
        ))}
      </div>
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
