#!/bin/sh
# Prepares the persistent state volume, then runs the given command (uvicorn by default).
set -eu

mkdir -p "$STATE_DIR/logs" "$INDEX_DIR"

# First boot: create the demo shop database inside the volume (kept across restarts).
# Re-seed with fresh, relative order dates:  docker compose ... exec assistant python scripts/seed_shop_db.py
if [ ! -f "$SHOP_DB" ]; then
    echo "entrypoint: seeding $SHOP_DB"
    python scripts/seed_shop_db.py
fi

exec "$@"
