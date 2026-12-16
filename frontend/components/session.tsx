"use client";

import { useEffect, useState } from "react";
import { account, auth, notifyTabs, type Account } from "@/lib/session";
import ChatShell from "./chat-shell";
import { Button } from "./ui/button";

export function Session() {
  const [user, setUser] = useState<Account | null>(null);
  const [error, setError] = useState("");
  const [leaving, setLeaving] = useState(false);

  useEffect(() => {
    let cancelled = false;
    let pending = false;
    async function verify() {
      if (pending || document.hidden) return;
      pending = true;
      try {
        const result = await account();
        if (cancelled) return;
        if (!result) {
          setUser(null);
          window.location.replace("/login?expired=1");
        } else setUser(result);
      } catch {
        if (!cancelled)
          setError("We couldn’t verify your session. Check your connection.");
      } finally {
        pending = false;
      }
    }
    void verify();
    const timer = window.setInterval(verify, 5 * 60 * 1000);
    const channel = new BroadcastChannel("knowvia-auth");
    channel.onmessage = () => window.location.reload();
    document.addEventListener("visibilitychange", verify);
    window.addEventListener("pageshow", verify);
    return () => {
      cancelled = true;
      clearInterval(timer);
      channel.close();
      document.removeEventListener("visibilitychange", verify);
      window.removeEventListener("pageshow", verify);
    };
  }, []);

  async function logout() {
    setLeaving(true);
    try {
      const result = await auth("logout");
      if (!result.ok) throw new Error();
      notifyTabs();
      window.location.replace("/login");
    } catch {
      setError("Sign out failed. Reconnect and try again.");
      setLeaving(false);
    }
  }

  if (error || !user || leaving)
    return (
      <div className="grid min-h-dvh place-content-center gap-4 p-6 text-center">
        <p role="status">
          {error || (leaving ? "Signing out…" : "Checking your session…")}
        </p>
        {error && (
          <Button onClick={() => window.location.reload()}>Reload</Button>
        )}
      </div>
    );
  return <ChatShell key={user.id} account={user} logout={logout} />;
}
