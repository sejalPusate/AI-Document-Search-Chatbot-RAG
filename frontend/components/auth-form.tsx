"use client";

import Link from "next/link";
import { useState, type FormEvent } from "react";
import { ArrowRight, Eye, EyeOff, LoaderCircle } from "lucide-react";
import { Mark } from "./brand";
import { Button } from "./ui/button";
import { auth, notifyTabs } from "@/lib/session";

export function AuthForm({
  mode,
  expired,
}: {
  mode: "login" | "signup";
  expired?: boolean;
}) {
  const signup = mode === "signup";
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const [visible, setVisible] = useState(false);
  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (busy) return;
    const data = new FormData(event.currentTarget);
    setError("");
    setBusy(true);
    try {
      const result = await auth(mode, {
        email: String(data.get("email")).trim(),
        password: String(data.get("password")),
      });
      if (result.ok) {
        notifyTabs();
        window.location.replace("/");
        return;
      }
      const messages: Record<number, string> = {
        401: "Incorrect email or password.",
        403: "Request blocked. Check the site address and try again.",
        409: "Unable to register this email. Try signing in.",
        422: "Enter a valid email and a password of 12–128 characters.",
        429: "Too many attempts. Try again in five minutes.",
      };
      setError(
        messages[result.status] ??
          "Authentication is unavailable. Please try again.",
      );
    } catch {
      setError("Unable to connect. Please try again.");
    }
    setBusy(false);
  }
  return (
    <div className="grid min-h-dvh place-items-center bg-[var(--sidebar)] px-4 py-10">
      <section className="w-full max-w-[422px]">
        <div className="mb-7 flex items-center justify-center gap-3 text-2xl font-semibold tracking-tight">
          <Mark size={40} /> Knowvia AI
        </div>
        <form
          onSubmit={submit}
          method="post"
          className="rounded-2xl border bg-card p-6 shadow-[var(--shadow)] sm:p-9"
        >
          <h1 className="text-2xl font-semibold tracking-tight">
            {signup ? "Create your account" : "Welcome back"}
          </h1>
          <p className="mt-2 mb-7 text-sm text-muted-foreground">
            {signup
              ? "Get started with your knowledge assistant."
              : "Sign in to your Knowvia AI account."}
          </p>
          <label className="block text-sm font-medium" htmlFor="email">
            Email address
          </label>
          <input
            id="email"
            name="email"
            type="email"
            required
            maxLength={254}
            autoComplete="email"
            placeholder="you@company.com"
            className="mt-2 mb-5 h-11 w-full rounded-lg border border-strong bg-background px-3 text-base"
          />
          <label className="block text-sm font-medium" htmlFor="password">
            Password
          </label>
          <div className="relative mt-2">
            <input
              id="password"
              name="password"
              type={visible ? "text" : "password"}
              required
              minLength={12}
              maxLength={128}
              autoComplete={signup ? "new-password" : "current-password"}
              className="h-11 w-full rounded-lg border border-strong bg-background pr-12 pl-3 text-base"
            />
            <Button
              type="button"
              variant="ghost"
              size="icon"
              className="absolute top-1 right-1"
              aria-label={visible ? "Hide password" : "Show password"}
              onClick={() => setVisible(!visible)}
            >
              {visible ? <EyeOff size={18} /> : <Eye size={18} />}
            </Button>
          </div>
          {signup && (
            <p className="mt-2 text-xs text-muted-foreground">
              Use 12–128 characters.
            </p>
          )}
          {(error || expired) && (
            <p
              role="alert"
              className="mt-4 rounded-lg bg-[var(--tint)] p-3 text-sm"
            >
              {error || "Your session expired. Sign in again."}
            </p>
          )}
          <Button type="submit" disabled={busy} className="mt-6 h-11 w-full">
            {signup ? "Create account" : "Sign in"}
            {busy ? (
              <LoaderCircle className="animate-spin" size={17} />
            ) : (
              <ArrowRight size={17} />
            )}
          </Button>
        </form>
        <p className="mt-6 text-center text-sm text-muted-foreground">
          {signup ? "Already have an account?" : "New to Knowvia AI?"}{" "}
          <Link
            className="font-medium text-foreground underline underline-offset-4"
            href={signup ? "/login" : "/signup"}
          >
            {signup ? "Sign in" : "Create account"}
          </Link>
        </p>
      </section>
    </div>
  );
}
