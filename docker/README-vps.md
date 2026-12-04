# Deploying on a small Linux VPS (2 vCPU / 4 GB RAM)

This deployment runs on CPU only. The LLM is served by OpenRouter, so the VPS only runs the API,
the embeddings and SQLite. The GPU setup (`Dockerfile`, `docker-compose.yml`) is left unchanged.

| Image | Embeddings | Use it when |
|---|---|---|
| `EMBEDDINGS=local` (default) | MiniLM on CPU, baked into the image | You want free, offline embeddings, or you run the original app (`--profile main`). |
| `EMBEDDINGS=openrouter` | OpenRouter `text-embedding-3-small` | You want the smallest image and RAM use. Embeddings cost fractions of a cent. |

## 1. Prepare the server (Ubuntu/Debian)

```bash
# Docker Engine + compose plugin
curl -fsSL https://get.docker.com | sudo sh
sudo usermod -aG docker $USER && newgrp docker

# 2 GB swap: a safety net for image builds and traffic spikes
sudo fallocate -l 2G /swapfile && sudo chmod 600 /swapfile
sudo mkswap /swapfile && sudo swapon /swapfile
echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab
```

## 2. Configure and start

```bash
git clone <your repo> assistant && cd assistant
cp .env.example .env          # set OPENROUTER_API_KEY; adjust RATE_LIMIT_PER_DAY etc.
chmod 600 .env

docker compose -f docker-compose.vps.yml up -d --build            # or: make vps-up
# smaller image, no torch:
# EMBEDDINGS=openrouter docker compose -f docker-compose.vps.yml up -d --build

curl localhost:8000/health
curl -X POST localhost:8000/chat -H 'content-type: application/json' \
     -d '{"message":"How long do UPI refunds take?"}'
```

On first start, the container seeds the shop database and indexes the policy PDFs into the
`assistant_state` volume. Startup takes about 10-20 s, mostly loading the embedding model.

## 3. HTTPS with Caddy (recommended)

Point your domain's DNS A record at the VPS, then add these lines to `.env`:

```env
DOMAIN=support.example.com
API_BIND=127.0.0.1          # API reachable only through Caddy
TRUSTED_PROXY_IP=172.30.0.10  # Caddy's fixed IP; real client IPs then reach the rate limiter
```

```bash
docker compose -f docker-compose.vps.yml --profile https up -d
```

Caddy obtains and renews the Let's Encrypt certificate itself. Open ports 80 and 443 in your
firewall, and keep port 8000 closed.

## 4. Update policies without a redeploy

`./data/docs` is mounted into the container. Replace or edit a PDF on the host (or edit
`data/docs_src/*.md` and run `python scripts/build_policy_pdfs.py`). Within
`DOCS_WATCH_SECONDS`, the assistant re-indexes that file and clears its answer cache.

## 5. Operate

```bash
make vps-logs                                                # app logs (JSON lines)
docker stats --no-stream                                     # memory / CPU per container
curl localhost:8000/stats                                    # routes, costs, guardrails, latency
docker compose -f docker-compose.vps.yml exec assistant python scripts/seed_shop_db.py   # fresh demo orders
docker compose -f docker-compose.vps.yml pull caddy && make vps-up                      # update
```

State (shop DB, vector index, rate-limit counters, eval logs) lives in the `assistant_state`
volume. To back it up:
`docker run --rm -v bazaarly_assistant_state:/s -v $PWD:/b alpine tar czf /b/state.tgz -C /s .`

## Optional: original app + Qdrant

```bash
docker compose -f docker-compose.vps.yml --profile main up -d
docker compose -f docker-compose.vps.yml --profile main run --rm main-api python scripts/seed_all.py
curl localhost:8001/health
```

## What's tuned for 2 vCPU / 4 GB

- **CPU-only torch, or none at all.** The default PyPI torch would pull in about 3 GB of CUDA
  libraries. Test suites and C headers are also removed from the venv.
- **Embedding model baked into the image.** The container starts without network access to
  Hugging Face.
- **One uvicorn worker with uvloop/httptools.** `--limit-concurrency 64` returns 503 under
  overload instead of exhausting memory. LLM calls are I/O-bound, so one worker serves many
  users.
- **Capped threads and memory.** `OMP_NUM_THREADS=2`, `MALLOC_ARENA_MAX=2` and per-container
  memory/CPU limits keep the box responsive (and SSH usable) under load.
- **Disk-safe logging.** Docker logs rotate at 3 × 10 MB, and the app's JSONL logs rotate at
  `LOG_MAX_MB`.
- **Hardened containers.** Non-root user, read-only root filesystem, all capabilities
  dropped, `no-new-privileges`, and secrets passed at runtime instead of baked into the image.
