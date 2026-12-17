/// <reference types="vitest/config" />
import react from "@vitejs/plugin-react";
import { defineConfig, loadEnv } from "vite";

// In development the Vite server (port 5173) forwards /api to the FastAPI chat API
// (VITE_API_PROXY, default http://127.0.0.1:8001).
// In production `npm run build` writes dist/, which the chat API serves itself.
export default defineConfig(({ mode }) => ({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: { "/api": loadEnv(mode, ".", "VITE_").VITE_API_PROXY || "http://127.0.0.1:8001" },
  },
  test: {
    environment: "jsdom",
    globals: true,
    setupFiles: ["./src/test-setup.ts"],
  },
}));
