# Support Assistant — Web UI

A minimal React + TypeScript (Vite) chat front-end for the Ecommerce Support Agent API.

## Run

1. Start the backend (from the repo root) so it listens on `http://localhost:8000`:
   ```bash
   uvicorn app.main:app --host 0.0.0.0 --port 8000
   ```
2. Install + start the UI:
   ```bash
   cd frontend
   npm install
   npm run dev
   ```
3. Open http://localhost:5173

## How it talks to the backend

- In dev, Vite proxies `/v1/*` and `/health` to the backend (see `vite.config.ts`), so the
  browser makes same-origin requests — no CORS issues.
- It calls `POST /v1/chat` with `{ query, history, metadata }` and renders the
  `answer`, plus the routed `skill`, any `tools_used`, and `latency_ms`.
- It polls `GET /health` to show whether the local LLM has finished loading.

## Config

- `VITE_PROXY_TARGET` — backend URL for the dev proxy (default `http://localhost:8000`).
- `VITE_API_BASE` — set this to call the API directly instead of via the proxy
  (e.g. a deployed backend). Requires CORS to allow the UI origin.

## Build

```bash
npm run build      # outputs to dist/
npm run preview    # serve the production build locally
```
