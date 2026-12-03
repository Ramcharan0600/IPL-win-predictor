import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// In development the API runs on :8000; requests to the API paths are proxied there.
const API = "http://localhost:8000";
export default defineConfig({
  plugins: [react()],
  server: {
    port: 5180,
    proxy: Object.fromEntries(["/health", "/predict", "/predict-score", "/win-curve", "/model-info", "/models", "/samples", "/options", "/project", "/figures", "/documentation"].map((p) => [p, API])),
  },
});
