import type { NextConfig } from "next";

const config: NextConfig = {
  async rewrites() {
    const backend = process.env.FASTAPI_ORIGIN || "http://127.0.0.1:8000";
    return [
      "auth/signup",
      "auth/login",
      "auth/me",
      "auth/refresh",
      "auth/logout",
      "ask",
      "upload",
      "conversations",
      "conversations/:id",
      "conversations/:id/messages",
      "documents",
      "documents/:id",
    ].map((action) => ({
      source: "/api/" + action,
      destination: backend + "/" + action,
    }));
  },
  devIndicators: false,
  agentRules: false,
  experimental: { agentUpgrade: false, proxyTimeout: 240000 },
};
export default config;
