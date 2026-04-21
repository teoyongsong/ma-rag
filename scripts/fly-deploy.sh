#!/usr/bin/env bash
# One-shot Fly.io deploy for the LangGraph Multi-Agent RAG app.
# Handles auth, app registration, secrets, volume, deploy, and initial ingest.
set -euo pipefail

# -----------------------------------------------------------------------------
# Config
# -----------------------------------------------------------------------------
APP_NAME="${APP_NAME:-ma-rag}"
REGION="${REGION:-sin}"
VOLUME_NAME="${VOLUME_NAME:-chroma_data}"
VOLUME_SIZE_GB="${VOLUME_SIZE_GB:-1}"

# -----------------------------------------------------------------------------
# Project root + local flyctl
# -----------------------------------------------------------------------------
cd "$(dirname "$0")/.."
PROJECT_ROOT="$(pwd)"

FLYCTL="${PROJECT_ROOT}/.fly/bin/flyctl"
if [ ! -x "$FLYCTL" ]; then
  echo "flyctl not found at $FLYCTL — run the installer first." >&2
  exit 1
fi

# flyctl needs a writable HOME for its config.
export HOME="${PROJECT_ROOT}/.fly-home"
mkdir -p "$HOME"

step() { printf "\n\033[1;34m==> %s\033[0m\n" "$*"; }
warn() { printf "\033[1;33m[warn]\033[0m %s\n" "$*"; }
fail() { printf "\033[1;31m[fail]\033[0m %s\n" "$*" >&2; exit 1; }

# -----------------------------------------------------------------------------
# Preflight: GROQ_API_KEY
# -----------------------------------------------------------------------------
step "Reading GROQ_API_KEY from .env"
if [ ! -f .env ]; then fail ".env not found in $PROJECT_ROOT"; fi
# shellcheck disable=SC1091
set -a; . ./.env; set +a
if [[ -z "${GROQ_API_KEY:-}" || "${GROQ_API_KEY}" != gsk_* ]]; then
  fail "GROQ_API_KEY in .env is missing or malformed (must start with gsk_)."
fi
echo "GROQ_API_KEY: ${GROQ_API_KEY:0:6}...${GROQ_API_KEY: -4} (masked)"

# -----------------------------------------------------------------------------
# Step 1 — Auth
# -----------------------------------------------------------------------------
step "Checking Fly.io auth"
if ! "$FLYCTL" auth whoami >/dev/null 2>&1; then
  echo "You are not logged in to Fly.io."
  echo "A browser window will open. Complete the login, then come back here."
  "$FLYCTL" auth login
fi
echo "Logged in as: $("$FLYCTL" auth whoami)"

# -----------------------------------------------------------------------------
# Step 2 — App exists?
# -----------------------------------------------------------------------------
step "Ensuring app '$APP_NAME' exists"
if "$FLYCTL" status -a "$APP_NAME" >/dev/null 2>&1; then
  echo "App '$APP_NAME' already exists; skipping launch."
else
  "$FLYCTL" launch \
    --no-deploy \
    --copy-config \
    --name "$APP_NAME" \
    --region "$REGION" \
    --yes
fi

# -----------------------------------------------------------------------------
# Step 3 — Secrets
# -----------------------------------------------------------------------------
step "Setting GROQ_API_KEY secret"
"$FLYCTL" secrets set -a "$APP_NAME" "GROQ_API_KEY=${GROQ_API_KEY}" --stage

# -----------------------------------------------------------------------------
# Step 4 — Volume
# -----------------------------------------------------------------------------
step "Ensuring volume '$VOLUME_NAME' exists in region '$REGION'"
if "$FLYCTL" volumes list -a "$APP_NAME" 2>/dev/null | grep -qE "\\b${VOLUME_NAME}\\b.*\\b${REGION}\\b"; then
  echo "Volume '$VOLUME_NAME' already exists in '$REGION'; skipping."
else
  "$FLYCTL" volumes create "$VOLUME_NAME" \
    -a "$APP_NAME" \
    --size "$VOLUME_SIZE_GB" \
    --region "$REGION" \
    --yes
fi

# -----------------------------------------------------------------------------
# Step 5 — Deploy (remote build)
# -----------------------------------------------------------------------------
step "Deploying (remote build — first build takes 3-5 minutes)"
"$FLYCTL" deploy -a "$APP_NAME" --remote-only

# -----------------------------------------------------------------------------
# Step 6 — Post-deploy verification + initial ingest
# -----------------------------------------------------------------------------
URL="https://${APP_NAME}.fly.dev"

step "Waiting for /api/health at $URL"
for i in {1..30}; do
  if curl -fsS "${URL}/api/health" >/dev/null 2>&1; then
    echo "Health endpoint responded."
    break
  fi
  sleep 3
done
curl -fsS "${URL}/api/health" || warn "Health endpoint not reachable yet."

step "Triggering initial /api/ingest (may take ~30-60s)"
curl -fsS -X POST "${URL}/api/ingest" || warn "Ingest call failed — you can retry manually."

cat <<EOF

===============================================================================
Deploy complete.

  URL:      $URL
  Health:   $URL/api/health
  Chat UI:  $URL

Useful next commands:
  $FLYCTL logs   -a $APP_NAME
  $FLYCTL status -a $APP_NAME
  $FLYCTL ssh console -a $APP_NAME

Remember: your GROQ_API_KEY has been visible in chat — consider rotating it at
https://console.groq.com/keys and re-running:
  $FLYCTL secrets set -a $APP_NAME GROQ_API_KEY=gsk_new_key_here
===============================================================================
EOF
