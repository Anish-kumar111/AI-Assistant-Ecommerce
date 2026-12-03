import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// During dev, proxy API calls to the FastAPI backend so the browser makes
// same-origin requests (no CORS needed). Override the target with
// VITE_PROXY_TARGET if your backend runs elsewhere.
const target = process.env.VITE_PROXY_TARGET || "http://localhost:8000";

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      "/v1": { target, changeOrigin: true },
      "/health": { target, changeOrigin: true },
    },
  },
});
