export type Account = { id: string; email: string };

export async function auth(
  action: "login" | "signup" | "me" | "refresh" | "logout",
  body?: { email: string; password: string },
) {
  return fetch("/api/auth/" + action, {
    method: action === "me" ? "GET" : "POST",
    headers: { "X-Knowvia-Request": "1", "Content-Type": "application/json" },
    credentials: "same-origin",
    cache: "no-store",
    signal: AbortSignal.timeout(30000),
    body: body ? JSON.stringify(body) : undefined,
  });
}

export async function account(): Promise<Account | null> {
  async function check() {
    let result = await auth("me");
    if (result.status === 401) result = await auth("refresh");
    if (result.status === 401) return null;
    if (!result.ok) throw new Error("Session check failed");
    return (await result.json()) as Account;
  }
  // Serialize across tabs so a second tab observes the rotated cookies.
  return navigator.locks
    ? navigator.locks.request("knowvia-session", check)
    : check();
}

export function notifyTabs() {
  const channel = new BroadcastChannel("knowvia-auth");
  channel.postMessage("changed");
  channel.close();
}
