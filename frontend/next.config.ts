import type { NextConfig } from "next";

const config: NextConfig = {
  async rewrites() {
    const backend = process.env.FASTAPI_ORIGIN || "http://127.0.0.1:8000";
    return ["signup", "login", "me", "refresh", "logout"].map((action) => ({
      source: "/api/auth/" + action,
      destination: backend + "/auth/" + action,
    }));
  },
  devIndicators: false,
  agentRules: false,
  experimental: { agentUpgrade: false },
};
export default config;
